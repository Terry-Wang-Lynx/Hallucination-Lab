// Differentiate the final AF3 trunk pass with respect to the input channels.
//
// Adapts frozen colabfold-cuda (commit 11f29c46747a7c20627436b85bf5c46a70245545)
// strictly read-only without rewriting upstream headers, allocating weight
// gradients (every Param.g is NULL), running carrier-atom chemistry backward,
// or linking NCCL (grad/of3train.cuh is optimizer/EMA/checkpoint code pulling
// <nccl.h> via grad/of3dist.cuh and is intentionally excluded; upstream AF3
// reverse-mode uses explicit *Save records + grad::ARENA remat rather than
// grad/tape.cuh, which is only used by BioEmu2).
//
// Compile with -Xcompiler=-fPIC,-fvisibility=hidden via build.sh so internal
// upstream globals (::M, ::STREAM, grad::ARENA, grad::BLAS, grad::STREAM) stay
// isolated from sibling forward/libsbp_af3_trunk_r10.so in the same process.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.cuh"
#include "af3_weights.h"
#include "msa_draw.h"
#include "af3embed.cuh"
#include "af3tmpl.cuh"

#include "../forward/sbp_trunk_forward.h"
#include "../forward/sbp_trunk_host.h"
#include "../packing/hybrid_io.h"
#include "sbp_trunk_grad.h"
#include "sbp_trunk_grad_host.h"

namespace g = grad;

namespace {

thread_local std::string g_last_error;
std::mutex g_api_mu;
SbpGradEngine* g_active_engine = nullptr;

int32_t fail(SbpGradStatus code, const std::string& msg) {
  g_last_error = msg;
  return static_cast<int32_t>(code);
}

int32_t cudaFail(cudaError_t err, const char* what) {
  return fail(err == cudaErrorMemoryAllocation ? SBP_GRAD_ERR_OOM : SBP_GRAD_ERR_CUDA,
              std::string(what) + ": " + cudaGetErrorString(err));
}

int32_t cublasFail(cublasStatus_t st, const char* what) {
  return fail(SBP_GRAD_ERR_CUBLAS, std::string(what) + ": cuBLAS status " + std::to_string(static_cast<int>(st)));
}

#define TRY_CUDA(expr, what)                           \
  do {                                                 \
    cudaError_t _e = (expr);                           \
    if (_e != cudaSuccess) return cudaFail(_e, what);  \
  } while (0)

#define TRY_CUBLAS(expr, what)                               \
  do {                                                       \
    cublasStatus_t _s = (expr);                              \
    if (_s != CUBLAS_STATUS_SUCCESS) return cublasFail(_s, what); \
  } while (0)

inline size_t align64(size_t elems) { return (elems + 63u) & ~size_t(63u); }

inline cudaMemcpyKind toDevKind(int32_t space) {
  return space == SBP_TRUNK_MEM_DEVICE ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
}

inline cudaMemcpyKind fromDevKind(int32_t space) {
  return space == SBP_TRUNK_MEM_DEVICE ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
}

template <class T>
void freeDevPtr(T*& p) {
  if (p) {
    cudaFree(p);
    p = nullptr;
  }
}

template <class T>
int32_t ensureBuf(T*& ptr, size_t& cap, size_t need, const char* what) {
  if (need <= cap && (ptr != nullptr || need == 0)) return SBP_GRAD_OK;
  freeDevPtr(ptr);
  cap = 0;
  const size_t alloc_n = std::max<size_t>(need, 1u);
  TRY_CUDA(cudaMalloc(&ptr, alloc_n * sizeof(T)), what);
  cap = alloc_n;
  return SBP_GRAD_OK;
}

// ---------------------------------------------------------------- device kernels

__global__ void f32ToRealK(const float* __restrict__ src, g::real* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = static_cast<g::real>(src[i]);
}

__global__ void realToF32K(const g::real* __restrict__ src, float* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = static_cast<float>(src[i]);
}

__global__ void i32ToRealK(const int32_t* __restrict__ src, g::real* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = static_cast<g::real>(src[i]);
}

// Bit-exact IEEE-754 BF16 -> FP32 -> g::real widening (works in both FP32 and -DGRAD_F64 builds).
__global__ void bf16BitsToRealK(const uint16_t* __restrict__ src, g::real* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const uint32_t word = static_cast<uint32_t>(src[i]) << 16;
    dst[i] = static_cast<g::real>(__uint_as_float(word));
  }
}

__global__ void stridedF32ToRealK(const float* __restrict__ src,
                                  int32_t src_stride,
                                  int32_t src_col_offset,
                                  g::real* __restrict__ dst,
                                  int32_t rows,
                                  int32_t cols) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(rows) * static_cast<size_t>(cols)) return;
  const int32_t r = static_cast<int32_t>(t / static_cast<size_t>(cols));
  const int32_t c = static_cast<int32_t>(t % static_cast<size_t>(cols));
  dst[t] = static_cast<g::real>(src[static_cast<size_t>(r) * static_cast<size_t>(src_stride) +
                                    static_cast<size_t>(src_col_offset + c)]);
}

__global__ void makePairMaskK(const g::real* __restrict__ seq_mask, g::real* __restrict__ pair_mask, int32_t n) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  if (t >= nn) return;
  const int32_t i = static_cast<int32_t>(t / static_cast<size_t>(n));
  const int32_t j = static_cast<int32_t>(t % static_cast<size_t>(n));
  pair_mask[t] = seq_mask[i] * seq_mask[j];
}

__global__ void scatterPseudo20K(const g::real* __restrict__ pseudo20,
                                 const int32_t* __restrict__ design_tokens,
                                 g::real* __restrict__ pseudo_full,
                                 int32_t design_count) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(design_count) * SBP_GRAD_PSEUDO20_WIDTH) return;
  const int32_t r = static_cast<int32_t>(t / SBP_GRAD_PSEUDO20_WIDTH);
  const int32_t k = static_cast<int32_t>(t % SBP_GRAD_PSEUDO20_WIDTH);
  const int32_t tok = design_tokens[r];
  pseudo_full[static_cast<size_t>(tok) * SBP_GRAD_RESTYPE_WIDTH + k] = pseudo20[t];
}

__global__ void rawTargetFeatK(const int32_t* __restrict__ aatype,
                               const g::real* __restrict__ profile,
                               const g::real* __restrict__ del_mean,
                               const g::real* __restrict__ atom_act,
                               const int32_t* __restrict__ design_mask,
                               const g::real* __restrict__ pseudo_full,
                               const g::real* __restrict__ profile_full,
                               int32_t replace_profile,
                               g::real* __restrict__ out,
                               int32_t n) {
  constexpr int32_t kW = SBP_GRAD_TARGET_FEAT_WIDTH;
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(n) * kW) return;
  const int32_t i = static_cast<int32_t>(t / kW);
  const int32_t c = static_cast<int32_t>(t % kW);
  const bool active = design_mask[i] != 0;
  g::real v = static_cast<g::real>(0);
  if (c < 31) {
    v = active ? pseudo_full[static_cast<size_t>(i) * 31 + c]
               : (aatype[i] == c ? static_cast<g::real>(1) : static_cast<g::real>(0));
  } else if (c < 62) {
    const int32_t k = c - 31;
    const g::real* psrc = profile_full ? profile_full : pseudo_full;
    v = (active && replace_profile != 0) ? psrc[static_cast<size_t>(i) * 31 + k]
                                         : profile[static_cast<size_t>(i) * 31 + k];
  } else if (c == 62) {
    v = del_mean[i];
  } else {
    v = atom_act[static_cast<size_t>(i) * SBP_GRAD_ATOM_ACT_WIDTH + (c - 63)];
  }
  out[t] = v;
}

__global__ void denseTargetFeatK(const g::real* __restrict__ tok63,
                                 const g::real* __restrict__ atom_act,
                                 g::real* __restrict__ out,
                                 int32_t n) {
  constexpr int32_t kW = SBP_GRAD_TARGET_FEAT_WIDTH;
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(n) * kW) return;
  const int32_t i = static_cast<int32_t>(t / kW);
  const int32_t c = static_cast<int32_t>(t % kW);
  out[t] = c < SBP_GRAD_TARGET_TOKEN_WIDTH
               ? tok63[static_cast<size_t>(i) * SBP_GRAD_TARGET_TOKEN_WIDTH + c]
               : atom_act[static_cast<size_t>(i) * SBP_GRAD_ATOM_ACT_WIDTH + (c - SBP_GRAD_TARGET_TOKEN_WIDTH)];
}

__global__ void buildMsaSoftMaskK(const g::real* __restrict__ msa_mask,
                                  const int32_t* __restrict__ design_mask,
                                  int32_t query_only_msa,
                                  g::real* __restrict__ out,
                                  int32_t S,
                                  int32_t n) {
  const size_t cell = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cell >= static_cast<size_t>(S) * static_cast<size_t>(n)) return;
  const int32_t r = static_cast<int32_t>(cell / static_cast<size_t>(n));
  const int32_t i = static_cast<int32_t>(cell % static_cast<size_t>(n));
  const bool row_on = query_only_msa != 0 ? (msa_mask[cell] > static_cast<g::real>(0)) : (r == 0);
  out[cell] = (design_mask[i] != 0 && row_on) ? static_cast<g::real>(1) : static_cast<g::real>(0);
}

// Soft-query MSA projection matching packing/hybrid_pack.py:331-344 (class 31 zero on soft cells).
__global__ void softMsaEmbedK(const int32_t* __restrict__ rows,
                              const g::real* __restrict__ deletion,
                              const g::real* __restrict__ msa_soft_mask,
                              const g::real* __restrict__ pseudo_full,
                              const g::real* __restrict__ w_msa,
                              const g::real* __restrict__ from_target,
                              g::real* __restrict__ msa_out,
                              size_t count,
                              int32_t n,
                              int32_t Cm) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= count * static_cast<size_t>(Cm)) return;
  const int32_t c = static_cast<int32_t>(t % static_cast<size_t>(Cm));
  const size_t cell = t / static_cast<size_t>(Cm);
  const int32_t tok = static_cast<int32_t>(cell % static_cast<size_t>(n));
  const g::real sw = msa_soft_mask[cell];
  g::real hard_v = static_cast<g::real>(0);
  const int32_t code = rows[cell];
  if (sw != static_cast<g::real>(1) && code >= 0 && code < 32) {
    hard_v = w_msa[static_cast<size_t>(code) * static_cast<size_t>(Cm) + c];
  }
  g::real soft_v = static_cast<g::real>(0);
  if (sw != static_cast<g::real>(0)) {
    const g::real* ps = pseudo_full + static_cast<size_t>(tok) * 31;
    for (int32_t k = 0; k < 31; ++k) {
      soft_v += ps[k] * w_msa[static_cast<size_t>(k) * static_cast<size_t>(Cm) + c];
    }
  }
  const g::real d = deletion[cell];
  const g::real cd = fmin(fmax(d, static_cast<g::real>(0)), static_cast<g::real>(1));
  const g::real ad = atan(d / static_cast<g::real>(3)) * static_cast<g::real>(2.0 / 3.14159265358979323846);
  msa_out[t] = (static_cast<g::real>(1) - sw) * hard_v + sw * soft_v +
               cd * w_msa[static_cast<size_t>(32) * static_cast<size_t>(Cm) + c] +
               ad * w_msa[static_cast<size_t>(33) * static_cast<size_t>(Cm) + c] +
               from_target[static_cast<size_t>(tok) * static_cast<size_t>(Cm) + c];
}

__global__ void addTokenBroadcastK(g::real* __restrict__ msa,
                                   const g::real* __restrict__ from_target,
                                   size_t count,
                                   int32_t n,
                                   int32_t Cm) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= count * static_cast<size_t>(Cm)) return;
  const int32_t c = static_cast<int32_t>(t % static_cast<size_t>(Cm));
  const int32_t tok = static_cast<int32_t>((t / static_cast<size_t>(Cm)) % static_cast<size_t>(n));
  msa[t] += from_target[static_cast<size_t>(tok) * static_cast<size_t>(Cm) + c];
}

// Double-accumulated row reduction: out[tok, c] = sum_s soft_mask[s, tok] * dmsa[s, tok, c].
__global__ void weightedMsaSumK(const g::real* __restrict__ dmsa,
                                const g::real* __restrict__ soft_mask,
                                g::real* __restrict__ out,
                                int32_t S,
                                int32_t n,
                                int32_t Cm) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(n) * static_cast<size_t>(Cm)) return;
  const int32_t tok = static_cast<int32_t>(t / static_cast<size_t>(Cm));
  const int32_t c = static_cast<int32_t>(t % static_cast<size_t>(Cm));
  double acc = 0.0;
  for (int32_t s = 0; s < S; ++s) {
    const size_t cell = static_cast<size_t>(s) * static_cast<size_t>(n) + static_cast<size_t>(tok);
    const double w = static_cast<double>(soft_mask[cell]);
    if (w != 0.0) acc += w * static_cast<double>(dmsa[cell * static_cast<size_t>(Cm) + c]);
  }
  out[t] = static_cast<g::real>(acc);
}

__global__ void reducePseudoGradK(const g::real* __restrict__ d_tf,
                                  const g::real* __restrict__ d_msa_pseudo,
                                  const int32_t* __restrict__ design_mask,
                                  int32_t fold_profile,
                                  int32_t emit_profile,
                                  g::real* __restrict__ d_pseudo_full,
                                  g::real* __restrict__ d_profile_full,
                                  int32_t n) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(n) * 31) return;
  const int32_t i = static_cast<int32_t>(t / 31);
  const int32_t k = static_cast<int32_t>(t % 31);
  const bool active = design_mask[i] != 0;
  const g::real* dtf_row = d_tf + static_cast<size_t>(i) * SBP_GRAD_TARGET_FEAT_WIDTH;
  if (!active) {
    d_pseudo_full[t] = static_cast<g::real>(0);
    if (d_profile_full) d_profile_full[t] = static_cast<g::real>(0);
    return;
  }
  double val = static_cast<double>(dtf_row[k]) + static_cast<double>(d_msa_pseudo[t]);
  if (fold_profile != 0) val += static_cast<double>(dtf_row[31 + k]);
  d_pseudo_full[t] = static_cast<g::real>(val);
  if (d_profile_full) {
    d_profile_full[t] = emit_profile != 0 ? dtf_row[31 + k] : static_cast<g::real>(0);
  }
}

__global__ void gatherPseudo20K(const g::real* __restrict__ d_pseudo_full,
                                const int32_t* __restrict__ design_tokens,
                                g::real* __restrict__ d_pseudo20,
                                int32_t design_count) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(design_count) * SBP_GRAD_PSEUDO20_WIDTH) return;
  const int32_t r = static_cast<int32_t>(t / SBP_GRAD_PSEUDO20_WIDTH);
  const int32_t k = static_cast<int32_t>(t % SBP_GRAD_PSEUDO20_WIDTH);
  const int32_t tok = design_tokens[r];
  d_pseudo20[t] = d_pseudo_full[static_cast<size_t>(tok) * 31 + k];
}

__global__ void checkFiniteRealK(const g::real* __restrict__ x, size_t n, int32_t* __restrict__ bad_flag) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && !isfinite(x[i])) *bad_flag = 1;
}

// Temporary zeroed discard sinks for grad/af3tmpl.cuh:119-120,223-225, which writes
// dW0/dW1/dW4/dW5/dW6/dW7 unconditionally when template_gradient != 0 on a slot with
// geometry (slots[k].bin != nullptr). Declare AFTER an enclosing grad::Scratch scope.
struct TmplGeomSinkGuard {
  g::af3::TemplateEmbedder* tm = nullptr;
  bool active = false;
  void bind(g::af3::TemplateEmbedder& m) {
    tm = &m;
    tm->w0.g = g::ARENA.zeros(static_cast<size_t>(m.bins) * static_cast<size_t>(m.Ct));
    tm->w1.g = g::ARENA.zeros(static_cast<size_t>(m.Ct));
    tm->w4.g = g::ARENA.zeros(static_cast<size_t>(m.Ct));
    tm->w5.g = g::ARENA.zeros(static_cast<size_t>(m.Ct));
    tm->w6.g = g::ARENA.zeros(static_cast<size_t>(m.Ct));
    tm->w7.g = g::ARENA.zeros(static_cast<size_t>(m.Ct));
    active = true;
  }
  ~TmplGeomSinkGuard() {
    if (active && tm) {
      tm->w0.g = tm->w1.g = tm->w4.g = tm->w5.g = tm->w6.g = tm->w7.g = nullptr;
    }
  }
};

struct GradModeGuard {
  bool prev_bf16 = false;
  bool prev_tf32 = false;
  bool prev_flash = false;
  bool prev_det = false;
  GradModeGuard(bool bf16, bool tf32, bool flash, bool det)
      : prev_bf16(g::BF16), prev_tf32(g::TF32), prev_flash(g::FLASH), prev_det(g::DETERMINISTIC) {
    g::setBf16(bf16);
    g::setTf32(tf32);
    g::FLASH = flash;
    g::setDeterministic(det);
  }
  ~GradModeGuard() {
    g::setBf16(prev_bf16);
    g::setTf32(prev_tf32);
    g::FLASH = prev_flash;
    g::setDeterministic(prev_det);
  }
};

struct DevGather {
  int32_t* idx = nullptr;
  g::real* mask = nullptr;
  int32_t count = 0;
  void release() {
    freeDevPtr(idx);
    freeDevPtr(mask);
    count = 0;
  }
  g::af3::Gather view() const { return g::af3::Gather{idx, mask, count}; }
};

struct DevTmplSlot {
  g::real repeat = 0;
  bool has_geom = false;
  int32_t* aatype = nullptr;
  int32_t* bin = nullptr;
  g::real* pb = nullptr;
  g::real* uv = nullptr;
  g::real* bb = nullptr;
  void release() {
    freeDevPtr(aatype);
    freeDevPtr(bin);
    freeDevPtr(pb);
    freeDevPtr(uv);
    freeDevPtr(bb);
    repeat = 0;
    has_geom = false;
  }
  g::af3::TemplateSlot view() const {
    g::af3::TemplateSlot s{};
    s.repeat = repeat;
    s.aatype = aatype;
    if (has_geom) {
      s.bin = bin;
      s.pb = pb;
      s.uv = uv;
      s.bb = bb;
    }
    return s;
  }
};

struct CarrierState {
  bool loaded = false;
  int32_t tokens = 0;
  int32_t dense = 0;
  int32_t subsets = 0;
  int32_t queries = 0;
  int32_t keys = 0;
  int32_t msa_rows = 0;
  int32_t template_total_slots = 0;
  bool has_bonds = false;
  bool has_atom_key = false;
  sbp_trunk::AtomCacheKey atom_key{};

  int32_t* d_aatype = nullptr;
  int32_t* d_ri = nullptr;
  int32_t* d_ti = nullptr;
  int32_t* d_asym = nullptr;
  int32_t* d_ent = nullptr;
  int32_t* d_sym = nullptr;
  int32_t* d_msa_rows = nullptr;
  int32_t* d_ref_elem = nullptr;
  int32_t* d_ref_name = nullptr;
  g::real* d_profile = nullptr;
  g::real* d_del_mean = nullptr;
  g::real* d_seq_mask = nullptr;
  g::real* d_pair_mask = nullptr;
  g::real* d_bonds = nullptr;
  g::real* d_deletion = nullptr;
  g::real* d_msa_mask = nullptr;
  g::real* d_ref_pos = nullptr;
  g::real* d_ref_mask = nullptr;
  g::real* d_ref_charge = nullptr;
  g::real* d_uid = nullptr;
  DevGather t2q, q2k, q2t, tq, tk;
  std::vector<DevTmplSlot> tmpl_owned;
  std::vector<g::af3::TemplateSlot> tmpl_slots;

  // Host mirrors for validation, chemistry guard, and Cbeta/atom index queries.
  std::vector<float> h_seq_mask;
  std::vector<int32_t> h_is_ligand;
  std::vector<int32_t> h_is_dna;
  std::vector<int32_t> h_is_rna;
  std::vector<int32_t> h_is_modified;
  bool has_pseudo_beta = false;
  int32_t pseudo_beta_valid_count = 0;
  std::vector<int32_t> h_pb_indices;
  std::vector<int32_t> h_pb_slots;
  std::vector<float> h_pb_mask;

  void release() {
    freeDevPtr(d_aatype);
    freeDevPtr(d_ri);
    freeDevPtr(d_ti);
    freeDevPtr(d_asym);
    freeDevPtr(d_ent);
    freeDevPtr(d_sym);
    freeDevPtr(d_msa_rows);
    freeDevPtr(d_ref_elem);
    freeDevPtr(d_ref_name);
    freeDevPtr(d_profile);
    freeDevPtr(d_del_mean);
    freeDevPtr(d_seq_mask);
    freeDevPtr(d_pair_mask);
    freeDevPtr(d_bonds);
    freeDevPtr(d_deletion);
    freeDevPtr(d_msa_mask);
    freeDevPtr(d_ref_pos);
    freeDevPtr(d_ref_mask);
    freeDevPtr(d_ref_charge);
    freeDevPtr(d_uid);
    t2q.release();
    q2k.release();
    q2t.release();
    tq.release();
    tk.release();
    for (auto& sl : tmpl_owned) sl.release();
    tmpl_owned.clear();
    tmpl_slots.clear();
    h_seq_mask.clear();
    h_is_ligand.clear();
    h_is_dna.clear();
    h_is_rna.clear();
    h_is_modified.clear();
    h_pb_indices.clear();
    h_pb_slots.clear();
    h_pb_mask.clear();
    has_pseudo_beta = false;
    pseudo_beta_valid_count = 0;
    loaded = false;
    has_bonds = false;
    has_atom_key = false;
    tokens = dense = subsets = queries = keys = msa_rows = template_total_slots = 0;
  }

  g::af3::AtomBatch atomBatch() const {
    g::af3::AtomBatch b{};
    b.tokens = tokens;
    b.dense = dense;
    b.subsets = subsets;
    b.Q = queries;
    b.K = keys;
    b.t2q = t2q.view();
    b.q2k = q2k.view();
    b.q2t = q2t.view();
    b.tq = tq.view();
    b.tk = tk.view();
    b.refPos = d_ref_pos;
    b.refMask = d_ref_mask;
    b.refCharge = d_ref_charge;
    b.atomMask = d_ref_mask;
    b.uid = d_uid;
    b.refElement = d_ref_elem;
    b.nameChars = d_ref_name;
    return b;
  }

  g::af3::EmbedBatch embedBatch() const {
    g::af3::EmbedBatch eb{};
    eb.ri = d_ri;
    eb.ti = d_ti;
    eb.asym = d_asym;
    eb.ent = d_ent;
    eb.sym = d_sym;
    eb.bonds = has_bonds ? d_bonds : nullptr;
    eb.bondOrders = nullptr;
    eb.msaRows = d_msa_rows;
    eb.deletion = d_deletion;
    eb.n = tokens;
    eb.S = msa_rows;
    eb.firstPass = false;
    return eb;
  }

  bool anyActiveTemplateGeometry() const {
    for (const auto& sl : tmpl_owned) {
      if (sl.repeat != static_cast<g::real>(0) && sl.has_geom) return true;
    }
    return false;
  }
};

struct LoadedHybridOverlay {
  bool loaded = false;
  int32_t tokens = 0;
  int32_t msa_rows = 0;
  int32_t profile_mode = SBP_TRUNK_PROFILE_QUERY_ONLY;
  bool query_only_msa = true;
  bool template_gradient = false;
  std::vector<int32_t> h_design_mask;
  std::vector<int32_t> h_design_tokens;
  g::real* d_target_tok63 = nullptr;
  g::real* d_msa_feat = nullptr;
  g::real* d_msa_mask = nullptr;
  g::real* d_msa_soft_mask = nullptr;
  void release() {
    freeDevPtr(d_target_tok63);
    freeDevPtr(d_msa_feat);
    freeDevPtr(d_msa_mask);
    freeDevPtr(d_msa_soft_mask);
    h_design_mask.clear();
    h_design_tokens.clear();
    loaded = false;
    tokens = msa_rows = 0;
  }
};

struct CachedAtomAct {
  g::real* dev = nullptr;
  int32_t tokens = 0;
};

inline bool fileExists(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return static_cast<bool>(f);
}

inline void unloadAllModelSegments() {
  for (int seg = static_cast<int>(::M.segs.size()); seg-- > 0;) {
    ::forgetEntries(::M.unload(seg));
  }
  ::M.segs.clear();
  ::M.index.clear();
}

}  // namespace

struct SbpGradEngine {
  int32_t device_id = 0;
  int32_t compute_capability = 0;
  int32_t precision = SBP_GRAD_PREC_BF16;
  int32_t msa_cap = SBP_GRAD_DEFAULT_MSA_CAP;
  int32_t keep_pf_saves = 0;
  uint64_t transition_chunk_elems = 0;
  bool enable_flash = true;
  bool deterministic = false;
  bool growable_arena = false;

  int32_t pair_channels = 0;
  int32_t single_channels = 0;
  int32_t msa_channels = 0;
  int32_t target_feat_width = 0;
  int32_t distogram_bins = 0;
  int32_t msa_blocks = 0;
  int32_t pairformer_blocks = 0;
  int32_t template_blocks = 0;
  int32_t template_channels = 0;
  int32_t template_bins = 0;
  float distogram_sym_scale = 1.0f;

  cudaStream_t own_stream = nullptr;
  int32_t* d_bad_flag = nullptr;

  g::real* weight_slab = nullptr;
  uint64_t weight_device_bytes = 0;
  g::Params params;
  g::af3::TargetFeat tfm;
  g::af3::TrunkEmbedder te;
  g::af3::TemplateEmbedder tm;
  g::af3::DistogramHead dh;
  g::af3::Dialect dl{};
  std::vector<g::af3::MsaBlock> msa_b;
  std::vector<g::af3::Pairformer> pf;

  CarrierState carrier;
  LoadedHybridOverlay hybrid;

  sbp_trunk::LruCache<CachedAtomAct> atom_cache{SBP_GRAD_DEFAULT_ATOM_CACHE};
  g::real* d_atom_uncached = nullptr;
  size_t atom_uncached_cap = 0;

  // Persistent reusable float staging buffers (for FP64 widening / narrowing and BF16 widening).
  float* d_f32_stage = nullptr;
  size_t f32_stage_cap = 0;
  uint16_t* d_bf16_stage = nullptr;
  size_t bf16_stage_cap = 0;
  int32_t* d_i32_stage = nullptr;
  size_t i32_stage_cap = 0;

  // Persistent reusable checkpoint activation buffers across forward_save -> backward.
  size_t pair_slot_stride = 0;
  size_t single_slot_stride = 0;
  size_t msa_slot_stride = 0;
  g::real* d_pairs_slab = nullptr;
  size_t pairs_slab_cap = 0;
  g::real* d_singles_slab = nullptr;
  size_t singles_slab_cap = 0;
  g::real* d_msas_slab = nullptr;
  size_t msas_slab_cap = 0;
  g::real* d_z_emb = nullptr;
  size_t z_emb_cap = 0;
  g::real* d_tf = nullptr;
  size_t tf_cap = 0;
  g::real* d_prev_pair = nullptr;
  size_t prev_pair_cap = 0;
  g::real* d_prev_single = nullptr;
  size_t prev_single_cap = 0;
  g::real* d_logits = nullptr;
  size_t logits_cap = 0;
  g::real* d_dlogits = nullptr;
  size_t dlogits_cap = 0;

  // Staging buffers for resolved soft inputs (kept live from forward_save through backward).
  g::real* d_pseudo_buf = nullptr;
  size_t pseudo_buf_cap = 0;
  g::real* d_pseudo20_buf = nullptr;
  size_t pseudo20_buf_cap = 0;
  g::real* d_profile_buf = nullptr;
  size_t profile_buf_cap = 0;
  g::real* d_target_tok_buf = nullptr;
  size_t target_tok_buf_cap = 0;
  g::real* d_msa_feat_buf = nullptr;
  size_t msa_feat_buf_cap = 0;
  g::real* d_msa_mask_buf = nullptr;
  size_t msa_mask_buf_cap = 0;
  g::real* d_msa_soft_mask_buf = nullptr;
  size_t msa_soft_mask_buf_cap = 0;
  int32_t* d_design_mask_buf = nullptr;
  size_t design_mask_buf_cap = 0;
  int32_t* d_design_tokens_buf = nullptr;
  size_t design_tokens_buf_cap = 0;

  // Standalone pairformer_vjp mask buffers.
  g::real* d_pf_seq_mask = nullptr;
  size_t pf_seq_mask_cap = 0;
  g::real* d_pf_pair_mask = nullptr;
  size_t pf_pair_mask_cap = 0;

  // State saved by sbp_grad_forward_save for sbp_grad_backward.
  bool saved_valid = false;
  uint64_t saved_generation = 0;
  int32_t saved_tokens = 0;
  int32_t saved_msa_rows = 0;
  int32_t saved_design_count = 0;
  int32_t saved_profile_mode = SBP_TRUNK_PROFILE_QUERY_ONLY;
  bool saved_tie_profile = false;
  bool saved_template_grad = false;
  int32_t saved_precision = SBP_GRAD_PREC_BF16;
  int32_t saved_keep_pf_saves = 0;
  const g::real* saved_msa_mask = nullptr;
  const g::real* saved_msa_soft_mask = nullptr;
  g::af3::EmbedSave saved_em{};
  g::af3::TemplateSave saved_tm{};
  std::vector<g::af3::PairformerSave> saved_pf;

  int32_t bindStream(void* user_stream) {
    const cudaStream_t st = user_stream ? static_cast<cudaStream_t>(user_stream) : own_stream;
    g::STREAM = st;
    ::STREAM = st;
    if (g::BLAS) TRY_CUBLAS(cublasSetStream(g::BLAS, st), "cublasSetStream");
    return SBP_GRAD_OK;
  }

  g::real* pairAt(int32_t idx) { return d_pairs_slab + static_cast<size_t>(idx) * pair_slot_stride; }
  g::real* singleAt(int32_t idx) { return d_singles_slab + static_cast<size_t>(idx) * single_slot_stride; }
  g::real* msaAt(int32_t idx) { return d_msas_slab + static_cast<size_t>(idx) * msa_slot_stride; }

  int32_t copyFloatToReal(const float* src, int32_t space, g::real* dst, size_t n) {
    if (n == 0) return SBP_GRAD_OK;
#ifndef GRAD_F64
    TRY_CUDA(cudaMemcpyAsync(dst, src, n * sizeof(float), toDevKind(space), g::STREAM), "copy f32 to device");
    return SBP_GRAD_OK;
#else
    const float* dev_src = src;
    if (space == SBP_TRUNK_MEM_HOST) {
      int32_t rc = ensureBuf(d_f32_stage, f32_stage_cap, n, "alloc f32 stage");
      if (rc != SBP_GRAD_OK) return rc;
      TRY_CUDA(cudaMemcpyAsync(d_f32_stage, src, n * sizeof(float), cudaMemcpyHostToDevice, g::STREAM),
               "stage f32 for f64 widen");
      dev_src = d_f32_stage;
    }
    f32ToRealK<<<g::blocks(n), 256, 0, g::STREAM>>>(dev_src, dst, n);
    TRY_CUDA(cudaPeekAtLastError(), "f32ToRealK");
    return SBP_GRAD_OK;
#endif
  }

  int32_t copyPairToReal(const void* src, int32_t dtype, int32_t space, g::real* dst, size_t n) {
    if (n == 0 || dtype == SBP_TRUNK_DTYPE_NONE) {
      if (n > 0) TRY_CUDA(cudaMemsetAsync(dst, 0, n * sizeof(g::real), g::STREAM), "zero pair buffer");
      return SBP_GRAD_OK;
    }
    if (dtype == SBP_TRUNK_DTYPE_F32) {
      return copyFloatToReal(static_cast<const float*>(src), space, dst, n);
    }
    const uint16_t* dev_src = static_cast<const uint16_t*>(src);
    if (space == SBP_TRUNK_MEM_HOST) {
      int32_t rc = ensureBuf(d_bf16_stage, bf16_stage_cap, n, "alloc bf16 stage");
      if (rc != SBP_GRAD_OK) return rc;
      TRY_CUDA(cudaMemcpyAsync(d_bf16_stage, src, n * sizeof(uint16_t), cudaMemcpyHostToDevice, g::STREAM),
               "stage bf16 pair");
      dev_src = d_bf16_stage;
    }
    bf16BitsToRealK<<<g::blocks(n), 256, 0, g::STREAM>>>(dev_src, dst, n);
    TRY_CUDA(cudaPeekAtLastError(), "bf16BitsToRealK");
    return SBP_GRAD_OK;
  }

  int32_t copyI32ToReal(const int32_t* src, int32_t space, g::real* dst, size_t n) {
    if (n == 0) return SBP_GRAD_OK;
    const int32_t* dev_src = src;
    if (space == SBP_TRUNK_MEM_HOST) {
      int32_t rc = ensureBuf(d_i32_stage, i32_stage_cap, n, "alloc i32 stage");
      if (rc != SBP_GRAD_OK) return rc;
      TRY_CUDA(cudaMemcpyAsync(d_i32_stage, src, n * sizeof(int32_t), cudaMemcpyHostToDevice, g::STREAM),
               "stage i32 for real cast");
      dev_src = d_i32_stage;
    }
    i32ToRealK<<<g::blocks(n), 256, 0, g::STREAM>>>(dev_src, dst, n);
    TRY_CUDA(cudaPeekAtLastError(), "i32ToRealK");
    return SBP_GRAD_OK;
  }

  int32_t copyAllocI32(const int32_t* src, int32_t space, size_t n, int32_t*& out, const char* what) {
    freeDevPtr(out);
    TRY_CUDA(cudaMalloc(&out, std::max<size_t>(n, 1u) * sizeof(int32_t)), what);
    if (n > 0) TRY_CUDA(cudaMemcpyAsync(out, src, n * sizeof(int32_t), toDevKind(space), g::STREAM), what);
    return SBP_GRAD_OK;
  }

  int32_t copyAllocReal(const float* src, int32_t space, size_t n, g::real*& out, const char* what) {
    freeDevPtr(out);
    TRY_CUDA(cudaMalloc(&out, std::max<size_t>(n, 1u) * sizeof(g::real)), what);
    return copyFloatToReal(src, space, out, n);
  }

  int32_t copyAllocGather(const SbpTrunkGather& src, int32_t space, int32_t count, DevGather& out, const char* what) {
    out.release();
    out.count = count;
    int32_t rc = copyAllocI32(src.indices, space, static_cast<size_t>(count), out.idx, what);
    if (rc != SBP_GRAD_OK) return rc;
    return copyAllocReal(src.mask, space, static_cast<size_t>(count), out.mask, what);
  }

  int32_t exportRealToFloat(const g::real* src,
                            float* dst,
                            int32_t out_space,
                            size_t n,
                            bool check_finite,
                            const char* what) {
    if (!dst) return SBP_GRAD_OK;
    if (check_finite && n > 0) {
      checkFiniteRealK<<<g::blocks(n), 256, 0, g::STREAM>>>(src, n, d_bad_flag);
      TRY_CUDA(cudaPeekAtLastError(), "checkFiniteRealK");
    }
    if (n == 0) return SBP_GRAD_OK;
#ifndef GRAD_F64
    TRY_CUDA(cudaMemcpyAsync(dst, src, n * sizeof(float), fromDevKind(out_space), g::STREAM), what);
    return SBP_GRAD_OK;
#else
    if (out_space == SBP_TRUNK_MEM_DEVICE) {
      realToF32K<<<g::blocks(n), 256, 0, g::STREAM>>>(src, dst, n);
      TRY_CUDA(cudaPeekAtLastError(), "realToF32K");
      return SBP_GRAD_OK;
    }
    int32_t rc = ensureBuf(d_f32_stage, f32_stage_cap, n, "alloc f32 export stage");
    if (rc != SBP_GRAD_OK) return rc;
    realToF32K<<<g::blocks(n), 256, 0, g::STREAM>>>(src, d_f32_stage, n);
    TRY_CUDA(cudaPeekAtLastError(), "realToF32K");
    TRY_CUDA(cudaMemcpyAsync(dst, d_f32_stage, n * sizeof(float), cudaMemcpyDeviceToHost, g::STREAM), what);
    return SBP_GRAD_OK;
#endif
  }

  int32_t ensureTrunkBuffers(int32_t n, int32_t S, int32_t pair_slots, int32_t single_slots, int32_t msa_slots) {
    const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t pair_elems = nn * static_cast<size_t>(pair_channels);
    const size_t single_elems = static_cast<size_t>(n) * static_cast<size_t>(single_channels);
    const size_t msa_elems = static_cast<size_t>(std::max(S, 0)) * static_cast<size_t>(n) *
                             static_cast<size_t>(msa_channels);
    pair_slot_stride = align64(pair_elems);
    single_slot_stride = align64(single_elems);
    msa_slot_stride = align64(msa_elems);
    int32_t rc = SBP_GRAD_OK;
    if ((rc = ensureBuf(d_pairs_slab, pairs_slab_cap, static_cast<size_t>(pair_slots) * pair_slot_stride,
                        "alloc pairs checkpoint slab")) != SBP_GRAD_OK ||
        (rc = ensureBuf(d_singles_slab, singles_slab_cap, static_cast<size_t>(single_slots) * single_slot_stride,
                        "alloc singles checkpoint slab")) != SBP_GRAD_OK ||
        (rc = ensureBuf(d_logits, logits_cap, nn * static_cast<size_t>(distogram_bins), "alloc distogram logits")) !=
            SBP_GRAD_OK ||
        (rc = ensureBuf(d_dlogits, dlogits_cap, nn * static_cast<size_t>(distogram_bins),
                        "alloc distogram cotangent")) != SBP_GRAD_OK) {
      return rc;
    }
    if (msa_slots > 0 && msa_elems > 0) {
      if ((rc = ensureBuf(d_msas_slab, msas_slab_cap, static_cast<size_t>(msa_slots) * msa_slot_stride,
                          "alloc msa checkpoint slab")) != SBP_GRAD_OK ||
          (rc = ensureBuf(d_z_emb, z_emb_cap, pair_elems, "alloc z_emb")) != SBP_GRAD_OK ||
          (rc = ensureBuf(d_tf, tf_cap, static_cast<size_t>(n) * static_cast<size_t>(target_feat_width),
                          "alloc target_feat")) != SBP_GRAD_OK ||
          (rc = ensureBuf(d_prev_pair, prev_pair_cap, pair_elems, "alloc prev_pair")) != SBP_GRAD_OK ||
          (rc = ensureBuf(d_prev_single, prev_single_cap, single_elems, "alloc prev_single")) != SBP_GRAD_OK) {
        return rc;
      }
    }
    return SBP_GRAD_OK;
  }

  int32_t resolveAtomTokenAct(const SbpGradPrevState* prev,
                              const g::real*& out_ptr,
                              bool& reused_external,
                              bool& cache_hit,
                              double& atom_ms) {
    reused_external = false;
    cache_hit = false;
    atom_ms = 0.0;
    const int32_t n = carrier.tokens;
    const size_t atom_tok_elems = static_cast<size_t>(n) * SBP_GRAD_ATOM_ACT_WIDTH;
    if (prev && prev->atom_token_act != nullptr) {
      int32_t rc = ensureBuf(d_atom_uncached, atom_uncached_cap, atom_tok_elems, "alloc external atom_act stage");
      if (rc != SBP_GRAD_OK) return rc;
      const int32_t stride = prev->atom_act_stride == 0 ? SBP_GRAD_ATOM_ACT_WIDTH : prev->atom_act_stride;
      const int32_t off = prev->atom_act_col_offset;
      if (stride == SBP_GRAD_ATOM_ACT_WIDTH && off == 0) {
        rc = copyFloatToReal(prev->atom_token_act, prev->memory_space, d_atom_uncached, atom_tok_elems);
        if (rc != SBP_GRAD_OK) return rc;
      } else {
        const size_t total_src = static_cast<size_t>(n) * static_cast<size_t>(stride);
        const float* dev_src = prev->atom_token_act;
        if (prev->memory_space == SBP_TRUNK_MEM_HOST) {
          rc = ensureBuf(d_f32_stage, f32_stage_cap, total_src, "alloc strided atom_act host stage");
          if (rc != SBP_GRAD_OK) return rc;
          TRY_CUDA(cudaMemcpyAsync(d_f32_stage, prev->atom_token_act, total_src * sizeof(float), cudaMemcpyHostToDevice,
                                   g::STREAM),
                   "copy strided atom_token_act");
          dev_src = d_f32_stage;
        }
        stridedF32ToRealK<<<g::blocks(atom_tok_elems), 256, 0, g::STREAM>>>(dev_src, stride, off, d_atom_uncached, n,
                                                                            SBP_GRAD_ATOM_ACT_WIDTH);
        TRY_CUDA(cudaPeekAtLastError(), "stridedF32ToRealK");
      }
      out_ptr = d_atom_uncached;
      reused_external = true;
      return SBP_GRAD_OK;
    }

    if (carrier.has_atom_key && atom_cache.capacity() > 0) {
      if (CachedAtomAct* hit = atom_cache.find(carrier.atom_key)) {
        out_ptr = hit->dev;
        cache_hit = true;
        return SBP_GRAD_OK;
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    g::real* dst = nullptr;
    if (carrier.has_atom_key && atom_cache.capacity() > 0) {
      TRY_CUDA(cudaMalloc(&dst, std::max<size_t>(atom_tok_elems, 1u) * sizeof(g::real)), "alloc cached atom_act");
    } else {
      int32_t rc = ensureBuf(d_atom_uncached, atom_uncached_cap, atom_tok_elems, "alloc uncached atom_act");
      if (rc != SBP_GRAD_OK) return rc;
      dst = d_atom_uncached;
    }
    {
      g::Scratch sc;
      const bool prev_bf = g::BF16;
      const bool prev_tf = g::TF32;
      g::setBf16(false);
      g::setTf32(false);
      const g::af3::AtomBatch ab = carrier.atomBatch();
      (void)g::af3::encForward(tfm.enc, ab, nullptr, nullptr, nullptr, nullptr, dst);
      g::setTf32(prev_tf);
      g::setBf16(prev_bf);
    }
    TRY_CUDA(cudaPeekAtLastError(), "grad::af3::encForward");
    if (carrier.has_atom_key && atom_cache.capacity() > 0) {
      atom_cache.put(carrier.atom_key, CachedAtomAct{dst, n}, [](CachedAtomAct& evicted) { freeDevPtr(evicted.dev); });
    }
    const auto t1 = std::chrono::steady_clock::now();
    atom_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_ptr = dst;
    return SBP_GRAD_OK;
  }

  void runPairformerStackForward(int32_t base_pair_slot,
                                 const g::real* pair_mask,
                                 const g::real* seq_mask,
                                 int32_t n,
                                 int32_t keep_tail,
                                 bool bf16_trunk) {
    saved_pf.assign(static_cast<size_t>(pairformer_blocks), g::af3::PairformerSave{});
    const bool prev_bf = g::BF16;
    g::setBf16(bf16_trunk);
    for (int32_t k = 0; k < pairformer_blocks; ++k) {
      const g::Arena::Mark mk = g::ARENA.mark();
      g::af3::PairformerSave sv =
          g::af3::pairformerForward(pf[static_cast<size_t>(k)], dl, pairAt(base_pair_slot + k), singleAt(k), pair_mask,
                                    pair_mask, seq_mask, nullptr, pairAt(base_pair_slot + k + 1), singleAt(k + 1), n);
      if (k >= pairformer_blocks - keep_tail) {
        saved_pf[static_cast<size_t>(k)] = sv;
      } else {
        g::ARENA.rewind(mk);
      }
    }
    g::setBf16(prev_bf);
  }

  void runPairformerStackBackward(int32_t base_pair_slot,
                                  const g::real* pair_mask,
                                  const g::real* seq_mask,
                                  int32_t n,
                                  int32_t keep_tail,
                                  bool bf16_trunk,
                                  g::real* dp,
                                  g::real* dsg) {
    const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t pair_elems = nn * static_cast<size_t>(pair_channels);
    const size_t single_elems = static_cast<size_t>(n) * static_cast<size_t>(single_channels);
    const bool prev_bf = g::BF16;
    g::setBf16(bf16_trunk);
    for (int32_t k = pairformer_blocks; k-- > 0;) {
      g::Scratch sc;
      g::af3::PairformerSave sv = saved_pf[static_cast<size_t>(k)];
      if (k < pairformer_blocks - keep_tail) {
        g::real* op = g::ARENA.get(pair_elems);
        g::real* os = g::ARENA.get(single_elems);
        sv = g::af3::pairformerForward(pf[static_cast<size_t>(k)], dl, pairAt(base_pair_slot + k), singleAt(k),
                                       pair_mask, pair_mask, seq_mask, nullptr, op, os, n);
      }
      g::real* dpi = g::ARENA.zeros(pair_elems);
      g::real* dsi = g::ARENA.zeros(single_elems);
      g::af3::pairformerBackward(pf[static_cast<size_t>(k)], dl, sv, pair_mask, pair_mask, seq_mask, dp, dsg, dpi, dsi,
                                 nullptr);
      cudaMemcpyAsync(dp, dpi, pair_elems * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM);
      cudaMemcpyAsync(dsg, dsi, single_elems * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM);
    }
    g::setBf16(prev_bf);
  }

  void runDistogramForward(const g::real* final_pair, int32_t n, bool strict_f32) {
    g::Scratch sc;
    const bool prev_bf = g::BF16;
    const bool prev_tf = g::TF32;
    g::setBf16(false);
    if (strict_f32) g::setTf32(false);
    (void)g::af3::distogramForward(dh, final_pair, n, d_logits);
    g::setTf32(prev_tf);
    g::setBf16(prev_bf);
  }

  void runDistogramBackward(const g::real* final_pair, int32_t n, const g::real* dlogits, g::real* dp,
                            bool strict_f32) {
    const bool prev_bf = g::BF16;
    const bool prev_tf = g::TF32;
    g::setBf16(false);
    if (strict_f32) g::setTf32(false);
    g::af3::distogramBackward(dh, final_pair, n, dlogits, dp);
    g::setTf32(prev_tf);
    g::setBf16(prev_bf);
  }

  void invalidateSaved() {
    saved_valid = false;
    saved_pf.clear();
    saved_em = {};
    saved_tm = {};
    saved_msa_mask = nullptr;
    saved_msa_soft_mask = nullptr;
    g::ARENA.reset();
  }

  void clearAtomCache() {
    atom_cache.clear([](CachedAtomAct& item) { freeDevPtr(item.dev); });
  }

  void releaseScratch() {
    if (own_stream) cudaStreamSynchronize(own_stream);
    invalidateSaved();
    g::ARENA.release();
    freeDevPtr(d_atom_uncached);
    atom_uncached_cap = 0;
    freeDevPtr(d_f32_stage);
    f32_stage_cap = 0;
    freeDevPtr(d_bf16_stage);
    bf16_stage_cap = 0;
    freeDevPtr(d_i32_stage);
    i32_stage_cap = 0;
    freeDevPtr(d_pairs_slab);
    pairs_slab_cap = 0;
    freeDevPtr(d_singles_slab);
    singles_slab_cap = 0;
    freeDevPtr(d_msas_slab);
    msas_slab_cap = 0;
    freeDevPtr(d_z_emb);
    z_emb_cap = 0;
    freeDevPtr(d_tf);
    tf_cap = 0;
    freeDevPtr(d_prev_pair);
    prev_pair_cap = 0;
    freeDevPtr(d_prev_single);
    prev_single_cap = 0;
    freeDevPtr(d_logits);
    logits_cap = 0;
    freeDevPtr(d_dlogits);
    dlogits_cap = 0;
    freeDevPtr(d_pseudo_buf);
    pseudo_buf_cap = 0;
    freeDevPtr(d_pseudo20_buf);
    pseudo20_buf_cap = 0;
    freeDevPtr(d_profile_buf);
    profile_buf_cap = 0;
    freeDevPtr(d_target_tok_buf);
    target_tok_buf_cap = 0;
    freeDevPtr(d_msa_feat_buf);
    msa_feat_buf_cap = 0;
    freeDevPtr(d_msa_mask_buf);
    msa_mask_buf_cap = 0;
    freeDevPtr(d_msa_soft_mask_buf);
    msa_soft_mask_buf_cap = 0;
    freeDevPtr(d_design_mask_buf);
    design_mask_buf_cap = 0;
    freeDevPtr(d_design_tokens_buf);
    design_tokens_buf_cap = 0;
    freeDevPtr(d_pf_seq_mask);
    pf_seq_mask_cap = 0;
    freeDevPtr(d_pf_pair_mask);
    pf_pair_mask_cap = 0;
    pair_slot_stride = single_slot_stride = msa_slot_stride = 0;
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess && pool) {
      cudaMemPoolTrimTo(pool, 0);
    }
  }

  void teardownAll() {
    releaseScratch();
    g::ARENA.destroy();
    clearAtomCache();
    hybrid.release();
    carrier.release();
    unloadAllModelSegments();
    freeDevPtr(weight_slab);
    weight_device_bytes = 0;
    params.all.clear();
    freeDevPtr(d_bad_flag);
    if (own_stream) {
      cudaStreamSynchronize(own_stream);
      cudaStreamDestroy(own_stream);
      own_stream = nullptr;
    }
    g::STREAM = 0;
    ::STREAM = 0;
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess && pool) {
      cudaMemPoolTrimTo(pool, 0);
    }
  }

  int32_t populateHostAux(const SbpGradCarrierAux* aux, int32_t n, int32_t dense, const float* seq_mask_src,
                          int32_t carrier_space) {
    carrier.h_seq_mask.resize(static_cast<size_t>(n));
    if (carrier_space == SBP_TRUNK_MEM_HOST) {
      std::memcpy(carrier.h_seq_mask.data(), seq_mask_src, static_cast<size_t>(n) * sizeof(float));
    } else {
      TRY_CUDA(cudaMemcpyAsync(carrier.h_seq_mask.data(), seq_mask_src, static_cast<size_t>(n) * sizeof(float),
                               cudaMemcpyDeviceToHost, g::STREAM),
               "read carrier seq_mask");
    }
    auto copyOptI32 = [&](const int32_t* src, int32_t space, std::vector<int32_t>& dst, const char* what) -> int32_t {
      dst.clear();
      if (!src) return SBP_GRAD_OK;
      dst.resize(static_cast<size_t>(n));
      if (space == SBP_TRUNK_MEM_HOST) {
        std::memcpy(dst.data(), src, static_cast<size_t>(n) * sizeof(int32_t));
        return SBP_GRAD_OK;
      }
      TRY_CUDA(cudaMemcpyAsync(dst.data(), src, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               g::STREAM),
               what);
      return SBP_GRAD_OK;
    };
    bool need_sync = (carrier_space == SBP_TRUNK_MEM_DEVICE);
    if (aux) {
      int32_t rc = SBP_GRAD_OK;
      if ((rc = copyOptI32(aux->is_ligand, aux->memory_space, carrier.h_is_ligand, "read aux.is_ligand")) !=
              SBP_GRAD_OK ||
          (rc = copyOptI32(aux->is_dna, aux->memory_space, carrier.h_is_dna, "read aux.is_dna")) != SBP_GRAD_OK ||
          (rc = copyOptI32(aux->is_rna, aux->memory_space, carrier.h_is_rna, "read aux.is_rna")) != SBP_GRAD_OK ||
          (rc = copyOptI32(aux->is_modified, aux->memory_space, carrier.h_is_modified, "read aux.is_modified")) !=
              SBP_GRAD_OK) {
        return rc;
      }
      if (aux->has_pseudo_beta != 0) {
        carrier.h_pb_indices.resize(static_cast<size_t>(n));
        carrier.h_pb_mask.resize(static_cast<size_t>(n));
        if (aux->memory_space == SBP_TRUNK_MEM_HOST) {
          std::memcpy(carrier.h_pb_indices.data(), aux->token_atoms_to_pseudo_beta.indices,
                      static_cast<size_t>(n) * sizeof(int32_t));
          std::memcpy(carrier.h_pb_mask.data(), aux->token_atoms_to_pseudo_beta.mask,
                      static_cast<size_t>(n) * sizeof(float));
        } else {
          TRY_CUDA(cudaMemcpyAsync(carrier.h_pb_indices.data(), aux->token_atoms_to_pseudo_beta.indices,
                                   static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, g::STREAM),
                   "read aux pseudo_beta indices");
          TRY_CUDA(cudaMemcpyAsync(carrier.h_pb_mask.data(), aux->token_atoms_to_pseudo_beta.mask,
                                   static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, g::STREAM),
                   "read aux pseudo_beta mask");
          need_sync = true;
        }
      }
      if (aux->memory_space == SBP_TRUNK_MEM_DEVICE) need_sync = true;
    }
    if (need_sync) TRY_CUDA(cudaStreamSynchronize(g::STREAM), "sync carrier aux metadata");
    if (aux && aux->has_pseudo_beta != 0) {
      std::string err;
      if (!sbp_grad::validatePseudoBetaHost(n, dense, carrier.h_pb_indices.data(), carrier.h_pb_mask.data(),
                                            aux->allow_cross_token_pseudo_beta != 0, carrier.h_pb_slots,
                                            carrier.pseudo_beta_valid_count, err)) {
        return fail(SBP_GRAD_ERR_INVALID_ARG, err);
      }
      carrier.has_pseudo_beta = true;
    }
    return SBP_GRAD_OK;
  }

  int32_t resolveAndStageSoft(const SbpGradSoftInput* soft_in,
                              const g::real* atom_act,
                              int32_t& out_design_count,
                              int32_t& out_profile_mode,
                              bool& out_tie_profile,
                              bool& out_template_grad,
                              bool& out_dense_msa,
                              const g::real*& out_msa_mask,
                              const g::real*& out_msa_soft_mask) {
    SbpGradSoftInput default_soft;
    const SbpGradSoftInput* soft = soft_in;
    if (!soft) {
      if (!hybrid.loaded) {
        return fail(SBP_GRAD_ERR_INVALID_ARG, "soft input is null and no hybrid.* overlay is loaded");
      }
      sbp_grad_soft_input_init(&default_soft);
      default_soft.kind = SBP_GRAD_SOFT_FROM_HYBRID_DIR;
      default_soft.template_gradient = -1;
      soft = &default_soft;
    }
    const int32_t n = carrier.tokens;
    const int32_t S = carrier.msa_rows;
    std::string err;
    if (!sbp_grad::validateSoftInputDescriptor(soft, n, S, hybrid.loaded, err)) {
      return fail(SBP_GRAD_ERR_INVALID_ARG, err);
    }

    auto readSmallI32 = [&](const int32_t* ptr, size_t count, std::vector<int32_t>& buf, const char* what) -> int32_t {
      buf.resize(count);
      if (count == 0) return SBP_GRAD_OK;
      if (soft->memory_space == SBP_TRUNK_MEM_HOST) {
        std::memcpy(buf.data(), ptr, count * sizeof(int32_t));
        return SBP_GRAD_OK;
      }
      TRY_CUDA(cudaMemcpyAsync(buf.data(), ptr, count * sizeof(int32_t), cudaMemcpyDeviceToHost, g::STREAM), what);
      TRY_CUDA(cudaStreamSynchronize(g::STREAM), what);
      return SBP_GRAD_OK;
    };
    auto readSmallU8 = [&](const uint8_t* ptr, size_t count, std::vector<uint8_t>& buf, const char* what) -> int32_t {
      buf.resize(count);
      if (count == 0) return SBP_GRAD_OK;
      if (soft->memory_space == SBP_TRUNK_MEM_HOST) {
        std::memcpy(buf.data(), ptr, count * sizeof(uint8_t));
        return SBP_GRAD_OK;
      }
      TRY_CUDA(cudaMemcpyAsync(buf.data(), ptr, count * sizeof(uint8_t), cudaMemcpyDeviceToHost, g::STREAM), what);
      TRY_CUDA(cudaStreamSynchronize(g::STREAM), what);
      return SBP_GRAD_OK;
    };

    std::vector<int32_t> h_mask, h_tokens;
    if (soft->kind == SBP_GRAD_SOFT_FROM_HYBRID_DIR) {
      if (soft->design_mask_i32 || soft->design_mask_u8 || soft->design_tokens) {
        std::vector<int32_t> tmp_i32, tmp_tok;
        std::vector<uint8_t> tmp_u8;
        int32_t rc = SBP_GRAD_OK;
        if (soft->design_mask_i32 &&
            (rc = readSmallI32(soft->design_mask_i32, static_cast<size_t>(n), tmp_i32, "read design_mask_i32")) !=
                SBP_GRAD_OK) {
          return rc;
        }
        if (soft->design_mask_u8 &&
            (rc = readSmallU8(soft->design_mask_u8, static_cast<size_t>(n), tmp_u8, "read design_mask_u8")) !=
                SBP_GRAD_OK) {
          return rc;
        }
        if (soft->design_tokens &&
            (rc = readSmallI32(soft->design_tokens, static_cast<size_t>(std::max(0, soft->design_count)), tmp_tok,
                               "read design_tokens")) != SBP_GRAD_OK) {
          return rc;
        }
        if (!sbp_grad::resolveDesignMaskHost(n, soft->design_mask_i32 ? tmp_i32.data() : nullptr,
                                             soft->design_mask_u8 ? tmp_u8.data() : nullptr,
                                             soft->design_tokens ? tmp_tok.data() : nullptr, soft->design_count,
                                             h_mask, h_tokens, err)) {
          return fail(SBP_GRAD_ERR_INVALID_ARG, err);
        }
        if (h_mask != hybrid.h_design_mask) {
          return fail(SBP_GRAD_ERR_INVALID_ARG, "caller design_mask/design_tokens disagree with loaded hybrid.designMask");
        }
      } else {
        h_mask = hybrid.h_design_mask;
        h_tokens = hybrid.h_design_tokens;
      }
      out_profile_mode = hybrid.profile_mode;
      out_tie_profile = (soft->tie_profile_to_pseudo != 0);
      if (out_tie_profile && out_profile_mode != SBP_TRUNK_PROFILE_REPLACE) {
        return fail(SBP_GRAD_ERR_INVALID_ARG, "tie_profile_to_pseudo requires hybrid.profileMode == replace");
      }
      out_template_grad = soft->template_gradient < 0 ? hybrid.template_gradient : (soft->template_gradient != 0);
      out_dense_msa = true;
      out_msa_mask = hybrid.d_msa_mask;
      out_msa_soft_mask = hybrid.d_msa_soft_mask;
    } else {
      std::vector<int32_t> tmp_i32, tmp_tok;
      std::vector<uint8_t> tmp_u8;
      int32_t rc = SBP_GRAD_OK;
      if (soft->design_mask_i32 &&
          (rc = readSmallI32(soft->design_mask_i32, static_cast<size_t>(n), tmp_i32, "read design_mask_i32")) !=
              SBP_GRAD_OK) {
        return rc;
      }
      if (soft->design_mask_u8 &&
          (rc = readSmallU8(soft->design_mask_u8, static_cast<size_t>(n), tmp_u8, "read design_mask_u8")) !=
              SBP_GRAD_OK) {
        return rc;
      }
      if (soft->design_tokens &&
          (rc = readSmallI32(soft->design_tokens, static_cast<size_t>(std::max(0, soft->design_count)), tmp_tok,
                             "read design_tokens")) != SBP_GRAD_OK) {
        return rc;
      }
      if (!sbp_grad::resolveDesignMaskHost(n, soft->design_mask_i32 ? tmp_i32.data() : nullptr,
                                           soft->design_mask_u8 ? tmp_u8.data() : nullptr,
                                           soft->design_tokens ? tmp_tok.data() : nullptr, soft->design_count, h_mask,
                                           h_tokens, err)) {
        return fail(SBP_GRAD_ERR_INVALID_ARG, err);
      }
      if (soft->pseudo20 && soft->design_count != static_cast<int32_t>(h_tokens.size())) {
        return fail(SBP_GRAD_ERR_INVALID_ARG, "soft.design_count does not match resolved design_tokens length");
      }
      out_profile_mode = soft->profile_mode;
      out_tie_profile = (soft->tie_profile_to_pseudo != 0);
      out_template_grad = (soft->template_gradient == 1);
      out_dense_msa = (soft->kind == SBP_GRAD_SOFT_DENSE_HYBRID);
    }

    if (!sbp_grad::checkDesignChemistryHost(h_mask, carrier.h_seq_mask.empty() ? nullptr : carrier.h_seq_mask.data(),
                                            carrier.h_is_ligand.empty() ? nullptr : carrier.h_is_ligand.data(),
                                            carrier.h_is_dna.empty() ? nullptr : carrier.h_is_dna.data(),
                                            carrier.h_is_rna.empty() ? nullptr : carrier.h_is_rna.data(),
                                            carrier.h_is_modified.empty() ? nullptr : carrier.h_is_modified.data(),
                                            err)) {
      return fail(SBP_GRAD_ERR_CHEMISTRY_GUARD, err);
    }

    out_design_count = static_cast<int32_t>(h_tokens.size());
    int32_t rc = SBP_GRAD_OK;
    if ((rc = ensureBuf(d_design_mask_buf, design_mask_buf_cap, static_cast<size_t>(n), "alloc design_mask")) !=
            SBP_GRAD_OK ||
        (rc = ensureBuf(d_design_tokens_buf, design_tokens_buf_cap, static_cast<size_t>(std::max(1, out_design_count)),
                        "alloc design_tokens")) != SBP_GRAD_OK) {
      return rc;
    }
    TRY_CUDA(cudaMemcpyAsync(d_design_mask_buf, h_mask.data(), static_cast<size_t>(n) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, g::STREAM),
             "upload design_mask");
    if (out_design_count > 0) {
      TRY_CUDA(cudaMemcpyAsync(d_design_tokens_buf, h_tokens.data(),
                               static_cast<size_t>(out_design_count) * sizeof(int32_t), cudaMemcpyHostToDevice,
                               g::STREAM),
               "upload design_tokens");
    }

    const size_t tf_elems = static_cast<size_t>(n) * SBP_GRAD_TARGET_FEAT_WIDTH;
    const size_t msa_cells = static_cast<size_t>(S) * static_cast<size_t>(n);
    if (soft->kind == SBP_GRAD_SOFT_FROM_HYBRID_DIR) {
      denseTargetFeatK<<<g::blocks(tf_elems), 256, 0, g::STREAM>>>(hybrid.d_target_tok63, atom_act, d_tf, n);
      TRY_CUDA(cudaPeekAtLastError(), "denseTargetFeatK");
      return SBP_GRAD_OK;
    }
    if (soft->kind == SBP_GRAD_SOFT_DENSE_HYBRID) {
      if ((rc = ensureBuf(d_target_tok_buf, target_tok_buf_cap, static_cast<size_t>(n) * SBP_GRAD_TARGET_TOKEN_WIDTH,
                          "alloc target_token_feat")) != SBP_GRAD_OK ||
          (rc = ensureBuf(d_msa_feat_buf, msa_feat_buf_cap, msa_cells * SBP_GRAD_MSA_FEAT_WIDTH, "alloc msa_feat")) !=
              SBP_GRAD_OK ||
          (rc = ensureBuf(d_msa_soft_mask_buf, msa_soft_mask_buf_cap, msa_cells, "alloc msa_soft_mask")) !=
              SBP_GRAD_OK) {
        return rc;
      }
      if ((rc = copyFloatToReal(soft->target_token_feat, soft->memory_space, d_target_tok_buf,
                                static_cast<size_t>(n) * SBP_GRAD_TARGET_TOKEN_WIDTH)) != SBP_GRAD_OK ||
          (rc = copyFloatToReal(soft->msa_feat, soft->memory_space, d_msa_feat_buf,
                                msa_cells * SBP_GRAD_MSA_FEAT_WIDTH)) != SBP_GRAD_OK ||
          (rc = copyFloatToReal(soft->msa_soft_mask, soft->memory_space, d_msa_soft_mask_buf, msa_cells)) !=
              SBP_GRAD_OK) {
        return rc;
      }
      if (soft->msa_mask) {
        if ((rc = ensureBuf(d_msa_mask_buf, msa_mask_buf_cap, msa_cells, "alloc msa_mask")) != SBP_GRAD_OK ||
            (rc = copyFloatToReal(soft->msa_mask, soft->memory_space, d_msa_mask_buf, msa_cells)) != SBP_GRAD_OK) {
          return rc;
        }
        out_msa_mask = d_msa_mask_buf;
      } else {
        out_msa_mask = carrier.d_msa_mask;
      }
      out_msa_soft_mask = d_msa_soft_mask_buf;
      denseTargetFeatK<<<g::blocks(tf_elems), 256, 0, g::STREAM>>>(d_target_tok_buf, atom_act, d_tf, n);
      TRY_CUDA(cudaPeekAtLastError(), "denseTargetFeatK");
      return SBP_GRAD_OK;
    }

    // SBP_GRAD_SOFT_RAW_SEQ
    const size_t pseudo_elems = static_cast<size_t>(n) * SBP_GRAD_RESTYPE_WIDTH;
    if ((rc = ensureBuf(d_pseudo_buf, pseudo_buf_cap, pseudo_elems, "alloc pseudo_full")) != SBP_GRAD_OK ||
        (rc = ensureBuf(d_msa_soft_mask_buf, msa_soft_mask_buf_cap, msa_cells, "alloc msa_soft_mask")) != SBP_GRAD_OK) {
      return rc;
    }
    if (soft->pseudo20) {
      TRY_CUDA(cudaMemsetAsync(d_pseudo_buf, 0, pseudo_elems * sizeof(g::real), g::STREAM), "zero pseudo_full");
      if (out_design_count > 0) {
        const size_t p20_elems = static_cast<size_t>(out_design_count) * SBP_GRAD_PSEUDO20_WIDTH;
        if ((rc = ensureBuf(d_pseudo20_buf, pseudo20_buf_cap, p20_elems, "alloc pseudo20")) != SBP_GRAD_OK ||
            (rc = copyFloatToReal(soft->pseudo20, soft->memory_space, d_pseudo20_buf, p20_elems)) != SBP_GRAD_OK) {
          return rc;
        }
        scatterPseudo20K<<<g::blocks(p20_elems), 256, 0, g::STREAM>>>(d_pseudo20_buf, d_design_tokens_buf, d_pseudo_buf,
                                                                      out_design_count);
        TRY_CUDA(cudaPeekAtLastError(), "scatterPseudo20K");
      }
    } else {
      if ((rc = copyFloatToReal(soft->pseudo_seq, soft->memory_space, d_pseudo_buf, pseudo_elems)) != SBP_GRAD_OK) {
        return rc;
      }
    }
    const g::real* prof_ptr = nullptr;
    if (soft->profile_seq) {
      if ((rc = ensureBuf(d_profile_buf, profile_buf_cap, pseudo_elems, "alloc profile_full")) != SBP_GRAD_OK ||
          (rc = copyFloatToReal(soft->profile_seq, soft->memory_space, d_profile_buf, pseudo_elems)) != SBP_GRAD_OK) {
        return rc;
      }
      prof_ptr = d_profile_buf;
    }
    const int32_t replace_prof = (out_profile_mode != SBP_TRUNK_PROFILE_NATIVE) ? 1 : 0;
    const int32_t qo_msa =
        soft->query_only_msa < 0 ? (out_profile_mode == SBP_TRUNK_PROFILE_QUERY_ONLY ? 1 : 0) : soft->query_only_msa;
    rawTargetFeatK<<<g::blocks(tf_elems), 256, 0, g::STREAM>>>(carrier.d_aatype, carrier.d_profile, carrier.d_del_mean,
                                                               atom_act, d_design_mask_buf, d_pseudo_buf, prof_ptr,
                                                               replace_prof, d_tf, n);
    buildMsaSoftMaskK<<<g::blocks(msa_cells), 256, 0, g::STREAM>>>(carrier.d_msa_mask, d_design_mask_buf, qo_msa,
                                                                   d_msa_soft_mask_buf, S, n);
    TRY_CUDA(cudaPeekAtLastError(), "rawTargetFeatK/buildMsaSoftMaskK");
    out_msa_mask = carrier.d_msa_mask;
    out_msa_soft_mask = d_msa_soft_mask_buf;
    return SBP_GRAD_OK;
  }

  int32_t forwardSaveLocked(const SbpGradPrevState* prev,
                            const SbpGradSoftInput* soft,
                            const SbpGradRunOptions& opts,
                            float* out_logits,
                            int32_t out_space,
                            SbpGradStats* stats,
                            bool sync_before_return) {
    const auto t_total0 = std::chrono::steady_clock::now();
    if (!carrier.loaded) return fail(SBP_GRAD_ERR_STATE, "no active carrier loaded");
    std::string err;
    if (!sbp_grad::validatePrevState(prev, carrier.tokens, err)) return fail(SBP_GRAD_ERR_INVALID_ARG, err);
    if (!sbp_trunk::validMemorySpace(out_space)) return fail(SBP_GRAD_ERR_INVALID_ARG, "invalid out_memory_space");

    const int32_t prec = opts.precision_override < 0 ? precision : opts.precision_override;
    const int32_t keep_pf = opts.keep_pf_saves_override < 0 ? keep_pf_saves : opts.keep_pf_saves_override;
    const bool bf16_trunk = (prec == SBP_GRAD_PREC_BF16);
    const bool tf32_on = (prec == SBP_GRAD_PREC_TF32);

    TRY_CUDA(cudaSetDevice(device_id), "cudaSetDevice");
    int32_t rc = bindStream(opts.stream);
    if (rc != SBP_GRAD_OK) return rc;

    const int32_t n = carrier.tokens;
    const int32_t S = carrier.msa_rows;
    const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t pair_elems = nn * static_cast<size_t>(pair_channels);
    const size_t single_elems = static_cast<size_t>(n) * static_cast<size_t>(single_channels);
    const size_t disto_elems = nn * static_cast<size_t>(distogram_bins);

    invalidateSaved();
    rc = ensureTrunkBuffers(n, S, msa_blocks + pairformer_blocks + 1, pairformer_blocks + 1, msa_blocks + 1);
    if (rc != SBP_GRAD_OK) return rc;

    GradModeGuard mode_guard(false, tf32_on, enable_flash, deterministic);
    g::ARENA.high = 0;

    const g::real* atom_act = nullptr;
    bool reused_ext = false;
    bool cache_hit = false;
    double atom_ms = 0.0;
    rc = resolveAtomTokenAct(prev, atom_act, reused_ext, cache_hit, atom_ms);
    if (rc != SBP_GRAD_OK) return rc;

    if (prev) {
      rc = copyPairToReal(prev->prev_pair, prev->prev_pair_dtype, prev->memory_space, d_prev_pair, pair_elems);
      if (rc != SBP_GRAD_OK) return rc;
      if (prev->prev_single) {
        rc = copyFloatToReal(prev->prev_single, prev->memory_space, d_prev_single, single_elems);
        if (rc != SBP_GRAD_OK) return rc;
      } else {
        TRY_CUDA(cudaMemsetAsync(d_prev_single, 0, single_elems * sizeof(g::real), g::STREAM), "zero prev_single");
      }
    } else {
      TRY_CUDA(cudaMemsetAsync(d_prev_pair, 0, pair_elems * sizeof(g::real), g::STREAM), "zero prev_pair");
      TRY_CUDA(cudaMemsetAsync(d_prev_single, 0, single_elems * sizeof(g::real), g::STREAM), "zero prev_single");
    }

    int32_t design_count = 0;
    int32_t profile_mode = SBP_TRUNK_PROFILE_QUERY_ONLY;
    bool tie_profile = false;
    bool template_grad = false;
    bool dense_msa = false;
    const g::real* msa_mask = nullptr;
    const g::real* msa_soft_mask = nullptr;
    rc = resolveAndStageSoft(soft, atom_act, design_count, profile_mode, tie_profile, template_grad, dense_msa,
                             msa_mask, msa_soft_mask);
    if (rc != SBP_GRAD_OK) return rc;

    const auto t_fwd0 = std::chrono::steady_clock::now();
    const g::af3::EmbedBatch eb = carrier.embedBatch();
    saved_em = g::af3::trunkEmbedForward(te, eb, d_tf, d_prev_pair, d_prev_single, d_z_emb, singleAt(0), msaAt(0));

    const size_t msa_cells = static_cast<size_t>(S) * static_cast<size_t>(n);
    if (dense_msa) {
      const g::real* msa_feat_ptr = (soft && soft->kind == SBP_GRAD_SOFT_DENSE_HYBRID) ? d_msa_feat_buf : hybrid.d_msa_feat;
      g::mm(msa_feat_ptr, te.msaW.w, msaAt(0), static_cast<int>(msa_cells), SBP_GRAD_MSA_FEAT_WIDTH, msa_channels,
            static_cast<g::real>(0));
      addTokenBroadcastK<<<g::blocks(msa_cells * static_cast<size_t>(msa_channels)), 256, 0, g::STREAM>>>(
          msaAt(0), saved_em.ft, msa_cells, n, msa_channels);
    } else {
      softMsaEmbedK<<<g::blocks(msa_cells * static_cast<size_t>(msa_channels)), 256, 0, g::STREAM>>>(
          carrier.d_msa_rows, carrier.d_deletion, msa_soft_mask, d_pseudo_buf, te.msaW.w, saved_em.ft, msaAt(0),
          msa_cells, n, msa_channels);
    }
    TRY_CUDA(cudaPeekAtLastError(), "soft MSA embed");

    TRY_CUDA(cudaMemcpyAsync(pairAt(0), d_z_emb, pair_elems * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM),
             "copy z_emb to pair[0]");
    if (template_grad) {
      saved_tm = g::af3::templateForward(tm, carrier.tmpl_slots, carrier.template_total_slots, d_z_emb,
                                         carrier.d_pair_mask, n, pairAt(0));
    } else {
      g::Scratch tm_sc;
      (void)g::af3::templateForward(tm, carrier.tmpl_slots, carrier.template_total_slots, d_z_emb, carrier.d_pair_mask,
                                    n, pairAt(0));
    }
    TRY_CUDA(cudaPeekAtLastError(), "templateForward");

    g::setBf16(bf16_trunk);
    for (int32_t k = 0; k < msa_blocks; ++k) {
      const g::Arena::Mark mk = g::ARENA.mark();
      (void)g::af3::msaForward(msa_b[static_cast<size_t>(k)], dl, msaAt(k), pairAt(k), msa_mask, carrier.d_pair_mask,
                               carrier.d_pair_mask, carrier.d_seq_mask, msaAt(k + 1), pairAt(k + 1), S, n);
      g::ARENA.rewind(mk);
    }
    g::setBf16(false);
    TRY_CUDA(cudaPeekAtLastError(), "msaForward stack");

    runPairformerStackForward(msa_blocks, carrier.d_pair_mask, carrier.d_seq_mask, n, keep_pf, bf16_trunk);
    TRY_CUDA(cudaPeekAtLastError(), "pairformerForward stack");

    runDistogramForward(pairAt(msa_blocks + pairformer_blocks), n, opts.strict_distogram_f32 != 0);
    TRY_CUDA(cudaPeekAtLastError(), "distogramForward");

    if (out_logits) {
      if (opts.check_finite != 0) {
        TRY_CUDA(cudaMemsetAsync(d_bad_flag, 0, sizeof(int32_t), g::STREAM), "clear finite flag");
      }
      rc = exportRealToFloat(d_logits, out_logits, out_space, disto_elems, opts.check_finite != 0,
                             "export distogram_logits");
      if (rc != SBP_GRAD_OK) return rc;
    }

    int32_t bad_host = 0;
    const bool need_sync = sync_before_return && (out_logits != nullptr) &&
                           (out_space == SBP_TRUNK_MEM_HOST || opts.check_finite != 0 || opts.sync_device_outputs != 0);
    if (out_logits && opts.check_finite != 0 && sync_before_return) {
      TRY_CUDA(cudaMemcpyAsync(&bad_host, d_bad_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, g::STREAM),
               "read finite flag");
    }
    if (need_sync) TRY_CUDA(cudaStreamSynchronize(g::STREAM), "sync forward_save");
    if (out_logits && opts.check_finite != 0 && sync_before_return && bad_host != 0) {
      return fail(SBP_GRAD_ERR_NONFINITE, "non-finite value detected in distogram_logits");
    }
    const auto t_total1 = std::chrono::steady_clock::now();

    saved_valid = true;
    ++saved_generation;
    saved_tokens = n;
    saved_msa_rows = S;
    saved_design_count = design_count;
    saved_profile_mode = profile_mode;
    saved_tie_profile = tie_profile;
    saved_template_grad = template_grad;
    saved_precision = prec;
    saved_keep_pf_saves = keep_pf;
    saved_msa_mask = msa_mask;
    saved_msa_soft_mask = msa_soft_mask;

    if (stats) {
      auto toMs = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      *stats = {};
      stats->tokens = n;
      stats->msa_rows_used = S;
      stats->design_count = design_count;
      stats->precision_used = prec;
      stats->keep_pf_saves_used = keep_pf;
      stats->distogram_bins = distogram_bins;
      stats->atom_act_reused_external = reused_ext ? 1u : 0u;
      stats->atom_encoder_cache_hit = cache_hit ? 1u : 0u;
      stats->bf16_trunk_active = bf16_trunk ? 1u : 0u;
      stats->strict_distogram_f32 = opts.strict_distogram_f32 != 0 ? 1u : 0u;
      stats->timing_synchronized = need_sync ? 1u : 0u;
      stats->arena_high_bytes = static_cast<uint64_t>(g::ARENA.high);
      stats->arena_held_bytes = static_cast<uint64_t>(g::ARENA.held());
      stats->atom_encoder_ms = atom_ms;
      stats->forward_ms = toMs(t_fwd0, t_total1);
      stats->total_ms = toMs(t_total0, t_total1);
    }
    return SBP_GRAD_OK;
  }

  int32_t backwardLocked(const float* d_logits_in,
                         int32_t d_logits_space,
                         const SbpGradRunOptions& opts,
                         SbpGradOutputs* outputs,
                         bool allow_distogram_flag,
                         SbpGradStats* stats) {
    const auto t_bwd0 = std::chrono::steady_clock::now();
    if (!saved_valid || !carrier.loaded) {
      return fail(SBP_GRAD_ERR_STATE, "no saved forward pass available; call sbp_grad_forward_save first");
    }
    if (!d_logits_in) return fail(SBP_GRAD_ERR_INVALID_ARG, "d_logits is null");
    if (!sbp_trunk::validMemorySpace(d_logits_space)) {
      return fail(SBP_GRAD_ERR_INVALID_ARG, "invalid d_logits_memory_space");
    }
    std::string err;
    if (!sbp_grad::validateOutputs(outputs, saved_design_count, allow_distogram_flag, err)) {
      return fail(SBP_GRAD_ERR_INVALID_ARG, err);
    }

    const int32_t prec = opts.precision_override < 0 ? saved_precision : opts.precision_override;
    const bool bf16_trunk = (prec == SBP_GRAD_PREC_BF16);
    const bool tf32_on = (prec == SBP_GRAD_PREC_TF32);
    if (saved_keep_pf_saves > 0 && bf16_trunk != (saved_precision == SBP_GRAD_PREC_BF16)) {
      return fail(SBP_GRAD_ERR_STATE,
                  "cannot switch BF16 precision between forward_save and backward while keep_pf_saves > 0");
    }

    TRY_CUDA(cudaSetDevice(device_id), "cudaSetDevice");
    int32_t rc = bindStream(opts.stream);
    if (rc != SBP_GRAD_OK) return rc;

    const int32_t n = saved_tokens;
    const int32_t S = saved_msa_rows;
    const int32_t K = saved_design_count;
    const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t pair_elems = nn * static_cast<size_t>(pair_channels);
    const size_t single_elems = static_cast<size_t>(n) * static_cast<size_t>(single_channels);
    const size_t msa_cells = static_cast<size_t>(S) * static_cast<size_t>(n);
    const size_t msa_elems = msa_cells * static_cast<size_t>(msa_channels);
    const size_t tf_elems = static_cast<size_t>(n) * static_cast<size_t>(target_feat_width);
    const size_t disto_elems = nn * static_cast<size_t>(distogram_bins);

    rc = copyFloatToReal(d_logits_in, d_logits_space, d_dlogits, disto_elems);
    if (rc != SBP_GRAD_OK) return rc;

    GradModeGuard mode_guard(false, tf32_on, enable_flash, deterministic);
    bool used_tmpl_geom_sink = false;
    {
      // Keep saved_em, saved_tm, and tail saved_pf allocations intact across repeated backward calls.
      g::Scratch bw_sc;
      g::real* dp = g::ARENA.zeros(pair_elems);
      g::real* dsg = g::ARENA.zeros(single_elems);
      runDistogramBackward(pairAt(msa_blocks + pairformer_blocks), n, d_dlogits, dp, opts.strict_distogram_f32 != 0);
      TRY_CUDA(cudaPeekAtLastError(), "distogramBackward");

      runPairformerStackBackward(msa_blocks, carrier.d_pair_mask, carrier.d_seq_mask, n, saved_keep_pf_saves,
                                 bf16_trunk, dp, dsg);
      TRY_CUDA(cudaPeekAtLastError(), "pairformerBackward stack");

      g::real* dm = g::ARENA.zeros(msa_elems);
      g::setBf16(bf16_trunk);
      for (int32_t k = msa_blocks; k-- > 0;) {
        g::Scratch sc;
        g::real* om = g::ARENA.get(msa_elems);
        g::real* op = g::ARENA.get(pair_elems);
        auto sv = g::af3::msaForward(msa_b[static_cast<size_t>(k)], dl, msaAt(k), pairAt(k), saved_msa_mask,
                                     carrier.d_pair_mask, carrier.d_pair_mask, carrier.d_seq_mask, om, op, S, n);
        g::real* dpi = g::ARENA.zeros(pair_elems);
        g::real* dmi = g::ARENA.zeros(msa_elems);
        g::af3::msaBackward(msa_b[static_cast<size_t>(k)], dl, sv, saved_msa_mask, carrier.d_pair_mask,
                            carrier.d_pair_mask, carrier.d_seq_mask, dm, dp, dmi, dpi);
        TRY_CUDA(cudaMemcpyAsync(dp, dpi, pair_elems * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM),
                 "copy msa dpair");
        TRY_CUDA(cudaMemcpyAsync(dm, dmi, msa_elems * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM),
                 "copy msa dmsa");
      }
      g::setBf16(false);
      TRY_CUDA(cudaPeekAtLastError(), "msaBackward stack");

      g::real* dz = g::cloneR(dp, pair_elems);
      if (saved_template_grad) {
        g::Scratch tm_bw_sc;
        TmplGeomSinkGuard sink;
        if (carrier.anyActiveTemplateGeometry()) {
          sink.bind(tm);
          used_tmpl_geom_sink = true;
        }
        g::af3::templateBackward(tm, carrier.tmpl_slots, saved_tm, carrier.d_pair_mask, dp, dz);
        TRY_CUDA(cudaPeekAtLastError(), "templateBackward");
      }

      g::real* dtf = g::ARENA.zeros(tf_elems);
      g::real* dpp = outputs->grad_prev_pair ? g::ARENA.zeros(pair_elems) : nullptr;
      g::real* dps = outputs->grad_prev_single ? g::ARENA.zeros(single_elems) : nullptr;
      const g::af3::EmbedBatch eb = carrier.embedBatch();
      // Pass dmsa = nullptr to skip discrete msaEmbedBwdK; continuous MSA branch follows below.
      // targetFeatBackward is intentionally never called (no carrier chemistry or weight gradients).
      g::af3::trunkEmbedBackward(te, eb, saved_em, d_tf, dz, dsg, nullptr, dtf, dpp, dps);
      TRY_CUDA(cudaPeekAtLastError(), "trunkEmbedBackward");

      g::real* dft = g::ARENA.get(static_cast<size_t>(n) * static_cast<size_t>(msa_channels));
      g::af3::rowsSumK<<<g::blocks(static_cast<size_t>(n) * static_cast<size_t>(msa_channels)), 256, 0, g::STREAM>>>(
          dm, dft, msa_cells, n, msa_channels);
      te.msaFromTarget.backward(d_tf, dft, dtf, n, true);

      g::real* d_msa_soft = g::ARENA.get(static_cast<size_t>(n) * static_cast<size_t>(msa_channels));
      weightedMsaSumK<<<g::blocks(static_cast<size_t>(n) * static_cast<size_t>(msa_channels)), 256, 0, g::STREAM>>>(
          dm, saved_msa_soft_mask, d_msa_soft, S, n, msa_channels);
      g::real* d_msa_pseudo = g::ARENA.get(static_cast<size_t>(n) * SBP_GRAD_RESTYPE_WIDTH);
      g::mmBT(d_msa_soft, te.msaW.w, d_msa_pseudo, n, SBP_GRAD_RESTYPE_WIDTH, msa_channels, static_cast<g::real>(0));

      const int32_t fold_prof =
          (saved_profile_mode == SBP_TRUNK_PROFILE_QUERY_ONLY ||
           (saved_profile_mode == SBP_TRUNK_PROFILE_REPLACE && saved_tie_profile))
              ? 1
              : 0;
      const int32_t emit_prof = (saved_profile_mode == SBP_TRUNK_PROFILE_REPLACE && !saved_tie_profile) ? 1 : 0;
      g::real* d_pseudo_full = g::ARENA.get(static_cast<size_t>(n) * SBP_GRAD_RESTYPE_WIDTH);
      g::real* d_profile_full =
          outputs->grad_profile_full ? g::ARENA.get(static_cast<size_t>(n) * SBP_GRAD_RESTYPE_WIDTH) : nullptr;
      reducePseudoGradK<<<g::blocks(static_cast<size_t>(n) * SBP_GRAD_RESTYPE_WIDTH), 256, 0, g::STREAM>>>(
          dtf, d_msa_pseudo, d_design_mask_buf, fold_prof, emit_prof, d_pseudo_full, d_profile_full, n);

      g::real* d_pseudo20 = nullptr;
      if (outputs->grad_pseudo20 && K > 0) {
        const size_t p20_elems = static_cast<size_t>(K) * SBP_GRAD_PSEUDO20_WIDTH;
        d_pseudo20 = g::ARENA.get(p20_elems);
        gatherPseudo20K<<<g::blocks(p20_elems), 256, 0, g::STREAM>>>(d_pseudo_full, d_design_tokens_buf, d_pseudo20, K);
      }
      TRY_CUDA(cudaPeekAtLastError(), "pseudo pullback reduction");

      const bool chk = opts.check_finite != 0;
      if (chk && !allow_distogram_flag) {
        TRY_CUDA(cudaMemsetAsync(d_bad_flag, 0, sizeof(int32_t), g::STREAM), "clear finite flag");
      }
      if ((rc = exportRealToFloat(d_pseudo20, outputs->grad_pseudo20, outputs->memory_space,
                                  static_cast<size_t>(K) * SBP_GRAD_PSEUDO20_WIDTH, chk, "export grad_pseudo20")) !=
              SBP_GRAD_OK ||
          (rc = exportRealToFloat(d_pseudo_full, outputs->grad_pseudo_full, outputs->memory_space,
                                  static_cast<size_t>(n) * SBP_GRAD_RESTYPE_WIDTH, chk, "export grad_pseudo_full")) !=
              SBP_GRAD_OK ||
          (rc = exportRealToFloat(d_profile_full, outputs->grad_profile_full, outputs->memory_space,
                                  static_cast<size_t>(n) * SBP_GRAD_RESTYPE_WIDTH, chk, "export grad_profile_full")) !=
              SBP_GRAD_OK ||
          (rc = exportRealToFloat(dtf, outputs->grad_target_feat, outputs->memory_space, tf_elems, chk,
                                  "export grad_target_feat")) != SBP_GRAD_OK ||
          (rc = exportRealToFloat(dpp, outputs->grad_prev_pair, outputs->memory_space, pair_elems, chk,
                                  "export grad_prev_pair")) != SBP_GRAD_OK ||
          (rc = exportRealToFloat(dps, outputs->grad_prev_single, outputs->memory_space, single_elems, chk,
                                  "export grad_prev_single")) != SBP_GRAD_OK) {
        return rc;
      }

      int32_t bad_host = 0;
      const bool need_sync = (outputs->memory_space == SBP_TRUNK_MEM_HOST) || chk || (opts.sync_device_outputs != 0);
      if (chk) {
        TRY_CUDA(cudaMemcpyAsync(&bad_host, d_bad_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, g::STREAM),
                 "read finite flag");
      }
      if (need_sync) TRY_CUDA(cudaStreamSynchronize(g::STREAM), "sync backward outputs");
      if (chk && bad_host != 0) {
        return fail(SBP_GRAD_ERR_NONFINITE, "non-finite value detected in VJP output tensor");
      }

      const auto t_bwd1 = std::chrono::steady_clock::now();
      if (stats) {
        const double bwd_ms = std::chrono::duration<double, std::milli>(t_bwd1 - t_bwd0).count();
        stats->tokens = n;
        stats->msa_rows_used = S;
        stats->design_count = K;
        stats->precision_used = prec;
        stats->keep_pf_saves_used = saved_keep_pf_saves;
        stats->distogram_bins = distogram_bins;
        stats->template_backward_ran = saved_template_grad ? 1u : 0u;
        stats->template_geom_scratch_sink = used_tmpl_geom_sink ? 1u : 0u;
        stats->bf16_trunk_active = bf16_trunk ? 1u : 0u;
        stats->strict_distogram_f32 = opts.strict_distogram_f32 != 0 ? 1u : 0u;
        stats->timing_synchronized = need_sync ? 1u : 0u;
        stats->arena_high_bytes = static_cast<uint64_t>(g::ARENA.high);
        stats->arena_held_bytes = static_cast<uint64_t>(g::ARENA.held());
        stats->backward_ms = bwd_ms;
        stats->total_ms = allow_distogram_flag ? (stats->total_ms + bwd_ms) : bwd_ms;
      }
    }
    return SBP_GRAD_OK;
  }
};

// ---------------------------------------------------------------- C ABI entry points

SBP_GRAD_API uint32_t sbp_grad_abi_version(void) { return SBP_GRAD_ABI_VERSION; }

SBP_GRAD_API uint32_t sbp_grad_compiled_real_bytes(void) { return static_cast<uint32_t>(sizeof(g::real)); }

SBP_GRAD_API const char* sbp_grad_last_error(void) { return g_last_error.c_str(); }

SBP_GRAD_API int32_t sbp_grad_probe_readiness(const SbpGradEngine* engine, SbpGradReadiness* out) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!out) return fail(SBP_GRAD_ERR_INVALID_ARG, "out_readiness is null");
  if (out->struct_size != 0 && out->struct_size != sizeof(SbpGradReadiness)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, "out_readiness.struct_size mismatch");
  }
  std::memset(out, 0, sizeof(*out));
  out->struct_size = static_cast<uint32_t>(sizeof(SbpGradReadiness));
  out->abi_version = SBP_GRAD_ABI_VERSION;
  out->compiled_real_bytes = static_cast<uint32_t>(sizeof(g::real));
  out->device_id = -1;
  out->precision = -1;
  out->hybrid_profile_mode = -1;

  int dev_count = 0;
  const cudaError_t derr = cudaGetDeviceCount(&dev_count);
  if (derr == cudaSuccess && dev_count > 0) {
    out->cuda_device_count = dev_count;
    out->ready_flags |= SBP_GRAD_READY_CUDA;
    if (!engine) {
      int cur = 0;
      if (cudaGetDevice(&cur) == cudaSuccess) {
        int maj = 0, min = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, cur);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, cur);
        out->device_id = cur;
        out->compute_capability = maj * 10 + min;
      }
    }
  } else {
    cudaGetLastError();
    out->cuda_device_count = 0;
  }

  if (!engine) return SBP_GRAD_OK;
  if (engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");

  uint32_t nonzero_g = 0;
  for (const g::Param* p : engine->params.all) {
    if (p && p->g != nullptr) ++nonzero_g;
  }
  const uint32_t loaded_n = static_cast<uint32_t>(engine->params.all.size());
  const bool frozen = (loaded_n > 0 && nonzero_g == 0);

  out->device_id = engine->device_id;
  out->compute_capability = engine->compute_capability;
  out->precision = engine->precision;
  out->flash_enabled = engine->enable_flash ? 1u : 0u;
  out->deterministic = engine->deterministic ? 1u : 0u;
  out->growable_arena = (g::ARENA.base != nullptr) ? 1u : 0u;
  out->weights_frozen = frozen ? 1u : 0u;
  out->carrier_loaded = engine->carrier.loaded ? 1u : 0u;
  out->pseudo_beta_loaded = engine->carrier.has_pseudo_beta ? 1u : 0u;
  out->hybrid_overlay_loaded = engine->hybrid.loaded ? 1u : 0u;
  out->saved_forward_valid = engine->saved_valid ? 1u : 0u;
  out->pair_channels = engine->pair_channels;
  out->single_channels = engine->single_channels;
  out->msa_channels = engine->msa_channels;
  out->target_feat_width = engine->target_feat_width;
  out->distogram_bins = engine->distogram_bins;
  out->msa_blocks = engine->msa_blocks;
  out->pairformer_blocks = engine->pairformer_blocks;
  out->template_blocks = engine->template_blocks;
  out->template_channels = engine->template_channels;
  out->template_bins = engine->template_bins;
  out->distogram_sym_scale = engine->distogram_sym_scale;
  out->tokens = engine->carrier.tokens;
  out->dense = engine->carrier.dense;
  out->msa_rows = engine->carrier.msa_rows;
  out->pseudo_beta_valid_count = engine->carrier.pseudo_beta_valid_count;
  out->hybrid_design_count = static_cast<int32_t>(engine->hybrid.h_design_tokens.size());
  out->hybrid_profile_mode = engine->hybrid.loaded ? engine->hybrid.profile_mode : -1;
  out->hybrid_template_gradient = engine->hybrid.template_gradient ? 1u : 0u;
  out->saved_template_gradient = engine->saved_template_grad ? 1u : 0u;
  out->saved_design_count = engine->saved_design_count;
  out->loaded_param_count = loaded_n;
  out->nonzero_weight_grad_ptrs = nonzero_g;
  out->weight_device_bytes = engine->weight_device_bytes;
  out->arena_held_bytes = static_cast<uint64_t>(g::ARENA.held());
  out->saved_generation = engine->saved_generation;

  if (loaded_n > 0) out->ready_flags |= SBP_GRAD_READY_WEIGHTS;
  if (frozen) out->ready_flags |= SBP_GRAD_READY_FROZEN;
  if (engine->carrier.loaded) out->ready_flags |= SBP_GRAD_READY_CARRIER;
  if (engine->carrier.has_pseudo_beta) out->ready_flags |= SBP_GRAD_READY_PSEUDO_BETA;
  if (engine->hybrid.loaded) out->ready_flags |= SBP_GRAD_READY_HYBRID;
  if ((out->ready_flags & (SBP_GRAD_READY_CUDA | SBP_GRAD_READY_WEIGHTS | SBP_GRAD_READY_FROZEN)) ==
      (SBP_GRAD_READY_CUDA | SBP_GRAD_READY_WEIGHTS | SBP_GRAD_READY_FROZEN)) {
    out->ready_flags |= SBP_GRAD_READY_PAIRFORMER;
    if (engine->carrier.loaded) out->ready_flags |= SBP_GRAD_READY_FULL_VJP;
  }
  if (engine->saved_valid) out->ready_flags |= SBP_GRAD_READY_BACKWARD;
  return SBP_GRAD_OK;
}

SBP_GRAD_API int32_t sbp_grad_create(const SbpGradConfig* config, SbpGradEngine** out_engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!out_engine) return fail(SBP_GRAD_ERR_INVALID_ARG, "out_engine is null");
  *out_engine = nullptr;
  std::string err;
  if (!sbp_grad::validateConfig(config, static_cast<uint32_t>(sizeof(g::real)), err)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  }
  if (g_active_engine != nullptr) {
    return fail(SBP_GRAD_ERR_STATE,
                "an SbpGradEngine instance is already active in this process; reuse or destroy it first");
  }

  const std::string bundle_dir(config->bundle_dir);
  const std::string manifest_path = bundle_dir + "/manifest.json";
  std::ifstream mf(manifest_path);
  if (!mf) {
    return fail(SBP_GRAD_ERR_BUNDLE,
                "cannot open " + manifest_path + " (export an FP32 AF3 bundle with cuda/export_weights.py)");
  }
  const std::string manifest_text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
  if (manifest_text.empty()) return fail(SBP_GRAD_ERR_BUNDLE, manifest_path + " is empty");
  try {
    Json manifest = Json::parse(manifest_text);
    const Json* model = manifest.get("model");
    const Json* name = model ? model->get("name") : nullptr;
    if (!name || name->t != Json::STR) {
      return fail(SBP_GRAD_ERR_BUNDLE, manifest_path + " missing string model.name");
    }
    const std::string canonical = lf::weights::dialectNamed(name->str).t->name;
    if (canonical != "alphafold3") {
      return fail(SBP_GRAD_ERR_BUNDLE, "bundle dialect resolved to '" + canonical + "', expected 'alphafold3'");
    }
  } catch (const std::exception& ex) {
    return fail(SBP_GRAD_ERR_BUNDLE, ex.what());
  }

  int device_id = config->device_id;
  if (device_id >= 0) {
    TRY_CUDA(cudaSetDevice(device_id), "cudaSetDevice");
  } else {
    TRY_CUDA(cudaGetDevice(&device_id), "cudaGetDevice");
  }
  int cc_maj = 0, cc_min = 0;
  TRY_CUDA(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device_id), "query cc major");
  TRY_CUDA(cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, device_id), "query cc minor");

  auto eng = std::make_unique<SbpGradEngine>();
  eng->device_id = device_id;
  eng->compute_capability = cc_maj * 10 + cc_min;
  eng->precision = config->precision;
  eng->msa_cap = config->msa_cap > 0 ? config->msa_cap : SBP_GRAD_DEFAULT_MSA_CAP;
  eng->keep_pf_saves = config->keep_pf_saves;
  eng->transition_chunk_elems = config->transition_chunk_elems;
  eng->enable_flash = (config->enable_flash != 0);
  eng->deterministic = (config->deterministic != 0);
  eng->growable_arena = (config->use_growable_arena != 0);
  const size_t cache_cap = config->atom_cache_capacity < 0
                               ? static_cast<size_t>(SBP_GRAD_DEFAULT_ATOM_CACHE)
                               : static_cast<size_t>(config->atom_cache_capacity);
  eng->atom_cache = sbp_trunk::LruCache<CachedAtomAct>(cache_cap);

  TRY_CUDA(cudaStreamCreateWithFlags(&eng->own_stream, cudaStreamNonBlocking), "create stream");
  g::STREAM = eng->own_stream;
  ::STREAM = eng->own_stream;
  g::init();
  TRY_CUBLAS(cublasSetStream(g::BLAS, eng->own_stream), "cublasSetStream");
  if (eng->growable_arena && !g::ARENA.base && g::ARENA.chunks.empty()) {
    g::ARENA.growable();
  }
  TRY_CUDA(cudaMalloc(&eng->d_bad_flag, sizeof(int32_t)), "alloc d_bad_flag");

  unloadAllModelSegments();
  try {
    ::M.loadBundle(bundle_dir, "", [](const std::map<std::string, std::vector<long long>>& shapes) {
      lf::weights::Shapes S;
      S.shape = shapes;
      lf::weights::Dialect d = lf::weights::dialectNamed("alphafold3");
      lf::weights::Walk w(S);
      bool dialect_written = false;
      lf::weights::trunkWeights(w, d, dialect_written);
      lf::weights::targetFeatureWeights(w, "targetFeat", d);
      return w.lines;
    });
  } catch (const std::exception& ex) {
    eng->teardownAll();
    return fail(SBP_GRAD_ERR_BUNDLE, ex.what());
  }
  if (::M.segs.size() != 1u) {
    eng->teardownAll();
    return fail(SBP_GRAD_ERR_BUNDLE, "expected single weight segment after Model::loadBundle");
  }

  if (::M.flag("trunk.dialect.recycleFromInit") || ::M.flag("trunk.dialect.pairInitFromSingle") ||
      ::M.flag("trunk.dialect.msaDoubleAddPair") || ::M.flag("trunk.dialect.chaiMsaFeatures") ||
      ::M.flag("trunk.dialect.chaiTokenEmbedding") || ::M.flag("trunk.dialect.targetFeatAtomOnly") ||
      ::M.flag("trunk.dialect.structuralTokens") || ::M.flag("trunk.dialect.pairMixer") ||
      ::M.flag("trunk.template.fused") || ::M.flag("trunk.dialect.groupedOuterProduct") ||
      ::M.flag("trunk.dialect.parallelPairformer")) {
    eng->teardownAll();
    return fail(SBP_GRAD_ERR_BUNDLE, "loaded bundle carries non-stock-AF3 dialect flags");
  }

  auto has = [](const std::string& k) { return ::M.has(k); };
  const std::string E = "targetFeat.encoder";
  g::af3::DiffEncoder& enc = eng->tfm.enc;
  enc.C = static_cast<int>(::M.meta(E + ".channels"));
  enc.Cp = static_cast<int>(::M.meta(E + ".pairChannels"));
  enc.H = static_cast<int>(::M.meta(E + ".heads"));
  enc.D = static_cast<int>(::M.meta(E + ".dimension"));
  enc.perToken = static_cast<int>(::M.meta(E + ".perTokenChannels"));
  enc.Cst = has(E + ".embedTrunkSingleCond") ? static_cast<int>(::M.len(E + ".embedTrunkSingleCond") / enc.C) : 0;
  enc.Cz = has(E + ".embedTrunkPairCond") ? static_cast<int>(::M.len(E + ".embedTrunkPairCond") / enc.Cp) : 0;
  enc.rawCharge = ::M.flag("trunk.dialect.rawRefCharge");
  enc.preTrunkQuery = ::M.flag("trunk.dialect.preTrunkQuery");
  enc.keysUidFromQueries = ::M.flag("trunk.dialect.keysUidFromQueriesLayout");
  enc.maskPaddedKeys = ::M.flag("trunk.dialect.maskPaddedKeys");
  int nb_enc = 0;
  while (has(E + ".blocks." + std::to_string(nb_enc) + ".qProjection")) ++nb_enc;

  const std::string TE = "trunk.embedder.";
  eng->te.C = static_cast<int>(::M.meta(TE + "pairChannels"));
  eng->te.Cs = static_cast<int>(::M.meta(TE + "singleChannels"));
  eng->te.Cm = static_cast<int>(::M.meta(TE + "msaChannels"));
  eng->te.F = static_cast<int>(::M.meta(TE + "targetFeatWidth"));
  eng->te.fromSingle = false;
  eng->te.msaWidth = static_cast<int>(::M.len(TE + "msaActivations") / static_cast<size_t>(eng->te.Cm));
  eng->te.pairedQuery = ::M.flag("trunk.dialect.msaPairedQueryRow");
  if (eng->te.F != SBP_GRAD_TARGET_FEAT_WIDTH || eng->te.msaWidth != SBP_GRAD_MSA_FEAT_WIDTH ||
      enc.perToken != SBP_GRAD_ATOM_ACT_WIDTH) {
    eng->teardownAll();
    return fail(SBP_GRAD_ERR_BUNDLE, "unexpected stock AF3 feature widths (expected F=447, msaWidth=34, perToken=384)");
  }

  eng->dh.C = eng->te.C;
  eng->dh.bins = static_cast<int>(::M.meta("trunk.distogram.bins"));
  eng->dh.scale = ::M.flag("trunk.dialect.mlpDistogram") ? static_cast<g::real>(0.5) : static_cast<g::real>(1.0);
  if (has("trunk.distogram.hidden")) eng->dh.Hd = static_cast<int>(::M.len("trunk.distogram.hiddenBias"));

  const std::string TP = "trunk.template.";
  eng->tm.fused = false;
  eng->tm.outer = false;
  eng->tm.chaiMask = false;
  eng->dl = g::af3::Dialect{::M.flag("trunk.dialect.swapTransposedBias"),
                            ::M.flag("trunk.dialect.triangleMulDivideByLength")};
  eng->tm.d = eng->dl;
  const int tm_ct = static_cast<int>(::M.meta(TP + "channels"));
  const int tm_cq = static_cast<int>(::M.len(TP + "queryEmbeddingNormScale"));
  const int tm_bins = static_cast<int>(::M.len(TP + "templatePairEmbedding0") / static_cast<size_t>(tm_ct));
  int nb_tm = 0;
  while (has(TP + "blocks." + std::to_string(nb_tm) + ".pairTransition.transition1")) ++nb_tm;
  if (nb_tm <= 0) {
    eng->teardownAll();
    return fail(SBP_GRAD_ERR_BUNDLE, "bundle has no trunk.template blocks");
  }
  const std::string tb0 = TP + "blocks.0";
  const int tm_hp = static_cast<int>(::M.len(tb0 + ".pairAttention1.pairBiasProjection") / static_cast<size_t>(tm_ct));
  const int tm_dp = static_cast<int>(::M.len(tb0 + ".pairAttention1.qProjection") /
                                     (static_cast<size_t>(tm_ct) * static_cast<size_t>(tm_hp)));
  const int tm_tf = static_cast<int>(::M.len(tb0 + ".pairTransition.transition1") /
                                     (2u * static_cast<size_t>(tm_ct) * static_cast<size_t>(tm_ct)));

  int n_msa = 0;
  while (has("trunk.msaBlocks." + std::to_string(n_msa) + ".pairChannels")) ++n_msa;
  int n_pf = 0;
  while (has("trunk.pairformerBlocks." + std::to_string(n_pf) + ".singleChannels")) ++n_pf;
  if (eng->keep_pf_saves > n_pf) {
    eng->teardownAll();
    return fail(SBP_GRAD_ERR_INVALID_ARG,
                "config.keep_pf_saves (" + std::to_string(eng->keep_pf_saves) + ") exceeds pairformer_blocks (" +
                    std::to_string(n_pf) + ")");
  }
  eng->msa_b.resize(static_cast<size_t>(n_msa));
  eng->pf.resize(static_cast<size_t>(n_pf));

  auto walkAll = [&](const std::function<void(const std::string&, g::Param&, size_t)>& visitor) {
    g::af3::forEachParam(enc, E, "targetFeat.reference", nb_enc, ::M.flag(E + ".pairNormPerBlock"),
                         has(E + ".blocks.0.ffwAToB"), has(E + ".blocks.0.queryLayerNormScale"),
                         !has(E + ".blocks.0.Transition2"), has, visitor);
    g::af3::forEachParam(eng->te, has, visitor);
    g::af3::forEachParam(eng->dh, has, visitor);
    g::af3::forEachParam(eng->tm, tm_cq, tm_ct, 0, tm_bins, nb_tm, tm_hp, tm_dp, tm_tf,
                         has(tb0 + ".pairAttention1.gatingQueryBias"), false, has, visitor);
    for (int k = 0; k < n_msa; ++k) {
      const std::string pre = "trunk.msaBlocks." + std::to_string(k);
      g::af3::MsaBlock& b = eng->msa_b[static_cast<size_t>(k)];
      b.updateFirst = ::M.flag("trunk.dialect.msaUpdateBeforeOuterProduct");
      b.chai = false;
      g::af3::forEachParam(b, pre, static_cast<int>(::M.meta(pre + ".pairChannels")),
                           static_cast<int>(::M.meta(pre + ".msaChannels")),
                           static_cast<int>(::M.meta(pre + ".pairAttention1.heads")),
                           static_cast<int>(::M.meta(pre + ".pairAttention1.dimension")),
                           static_cast<int>(::M.meta(pre + ".msaAttention1.heads")),
                           static_cast<int>(::M.meta(pre + ".msaAttention1.dimension")),
                           static_cast<int>(::M.meta(pre + ".outerProductMean.outerChannels")), 1,
                           has(pre + ".outerProductMean.leftProjectionBias"),
                           has(pre + ".pairAttention1.gatingQueryBias"), visitor);
      b.opm.biasAfterNorm = ::M.flag("trunk.dialect.opmBiasAfterNorm");
      b.att.chaiMask = false;
      b.dropRate = 0.0f;
      b.pairHalf.dropRate = 0.0f;
      b.trans.chunkElems = static_cast<size_t>(eng->transition_chunk_elems);
      b.pairHalf.pairTrans.chunkElems = static_cast<size_t>(eng->transition_chunk_elems);
    }
    for (int k = 0; k < n_pf; ++k) {
      const std::string pre = "trunk.pairformerBlocks." + std::to_string(k);
      const int cz = static_cast<int>(::M.meta(pre + ".pairChannels"));
      const int cs = static_cast<int>(::M.meta(pre + ".singleChannels"));
      g::af3::forEachParam(eng->pf[static_cast<size_t>(k)], pre, cz, cs,
                           static_cast<int>(::M.meta(pre + ".pairAttention1.heads")),
                           static_cast<int>(::M.meta(pre + ".pairAttention1.dimension")),
                           static_cast<int>(::M.meta(pre + ".singleAttention.heads")),
                           static_cast<int>(::M.meta(pre + ".singleAttention.dimension")),
                           static_cast<int>(::M.len(pre + ".pairTransition.transition1") /
                                            (2u * static_cast<size_t>(cz) * static_cast<size_t>(cz))),
                           static_cast<int>(::M.len(pre + ".singleTransition.transition1") /
                                            (2u * static_cast<size_t>(cs) * static_cast<size_t>(cs))),
                           has(pre + ".pairAttention1.gatingQueryBias"), true, visitor, true, false);
      eng->pf[static_cast<size_t>(k)].dropRate = 0.0f;
      eng->pf[static_cast<size_t>(k)].pairTrans.chunkElems = static_cast<size_t>(eng->transition_chunk_elems);
      eng->pf[static_cast<size_t>(k)].singleTrans.chunkElems = static_cast<size_t>(eng->transition_chunk_elems);
    }
    for (auto& b : eng->tm.blocks) {
      b.dropRate = 0.0f;
      b.pairTrans.chunkElems = static_cast<size_t>(eng->transition_chunk_elems);
    }
  };

  size_t slab_elems = 0;
  std::string walk_err;
  walkAll([&](const std::string& nm, g::Param&, size_t len) {
    if (!walk_err.empty()) return;
    if (!::M.has(nm)) {
      walk_err = "missing expected AF3 weight tensor: " + nm;
      return;
    }
    if (::M.len(nm) != len) {
      walk_err = nm + ": length " + std::to_string(::M.len(nm)) + " != expected " + std::to_string(len);
      return;
    }
    slab_elems += align64(len);
  });
  if (!walk_err.empty()) {
    eng->teardownAll();
    return fail(SBP_GRAD_ERR_BUNDLE, walk_err);
  }

  for (auto& b : enc.stack.blocks) {
    const std::string eb0 = E + ".blocks.0";
    b.keyMasked = ::M.flag(eb0 + ".keyMaskedAtomAttention");
    b.chained = ::M.flag(eb0 + ".chainedAtomLayerNorm");
    b.noResidual = ::M.flag(eb0 + ".diffusionNoResidual");
    b.maskActPerBlock = ::M.flag(eb0 + ".maskAtomActPerBlock");
  }

  // Materialize walked segment 0 once, pack frozen weights (p.g = nullptr) into one aligned slab, then drop segment 0.
  ::M.upload(0);
  eng->weight_device_bytes = static_cast<uint64_t>(std::max<size_t>(slab_elems, 1u) * sizeof(g::real));
  if (cudaMalloc(&eng->weight_slab, static_cast<size_t>(eng->weight_device_bytes)) != cudaSuccess) {
    eng->teardownAll();
    return fail(SBP_GRAD_ERR_OOM, "failed allocating frozen AF3 weight slab");
  }
  size_t cursor = 0;
  cudaError_t copy_err = cudaSuccess;
  eng->params.all.clear();
  walkAll([&](const std::string& nm, g::Param& p, size_t len) {
    if (copy_err != cudaSuccess) return;
    p.name = nm;
    p.n = len;
    p.w = eng->weight_slab + cursor;
    p.g = nullptr;  // Frozen weight contract: never allocate or write weight gradients.
    cursor += align64(len);
    eng->params.add(p);
    const float* src = ::W(nm);
#ifndef GRAD_F64
    copy_err = cudaMemcpyAsync(p.w, src, len * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM);
#else
    f32ToRealK<<<g::blocks(len), 256, 0, g::STREAM>>>(src, p.w, len);
    copy_err = cudaPeekAtLastError();
#endif
  });
  if (copy_err != cudaSuccess) {
    eng->teardownAll();
    return cudaFail(copy_err, "copy frozen AF3 weights");
  }
  TRY_CUDA(cudaStreamSynchronize(g::STREAM), "sync frozen weight pack");
  unloadAllModelSegments();

  eng->pair_channels = eng->te.C;
  eng->single_channels = eng->te.Cs;
  eng->msa_channels = eng->te.Cm;
  eng->target_feat_width = eng->te.F;
  eng->distogram_bins = eng->dh.bins;
  eng->msa_blocks = n_msa;
  eng->pairformer_blocks = n_pf;
  eng->template_blocks = nb_tm;
  eng->template_channels = tm_ct;
  eng->template_bins = tm_bins;
  eng->distogram_sym_scale = static_cast<float>(eng->dh.scale);

  g_active_engine = eng.release();
  *out_engine = g_active_engine;
  return SBP_GRAD_OK;
}

SBP_GRAD_API void sbp_grad_destroy(SbpGradEngine* engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  if (!engine || engine != g_active_engine) return;
  engine->teardownAll();
  delete engine;
  g_active_engine = nullptr;
}

SBP_GRAD_API int32_t sbp_grad_set_carrier(SbpGradEngine* engine,
                                          const SbpTrunkCarrier* carrier,
                                          const SbpGradCarrierAux* aux) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  std::string err;
  if (!sbp_trunk::validateCarrier(carrier, engine->msa_cap, err)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  }
  for (int32_t k = 0; k < carrier->template_pass_count; ++k) {
    if (carrier->template_passes[k].has_geometry != 0 &&
        carrier->template_passes[k].distogram_bins != engine->template_bins) {
      return fail(SBP_GRAD_ERR_INVALID_ARG, "template_passes[" + std::to_string(k) + "].distogram_bins mismatch");
    }
  }
  std::vector<int32_t> tmp_pb_slots;
  int32_t tmp_pb_valid = 0;
  if (!sbp_grad::validateCarrierAux(aux, carrier->tokens, carrier->dense, tmp_pb_slots, tmp_pb_valid, err)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  }

  TRY_CUDA(cudaSetDevice(engine->device_id), "cudaSetDevice");
  int32_t rc = engine->bindStream(carrier->stream);
  if (rc != SBP_GRAD_OK) return rc;

  engine->invalidateSaved();
  engine->hybrid.release();
  engine->carrier.release();

  const int32_t n = carrier->tokens;
  const int32_t d = carrier->dense;
  const int32_t S = carrier->msa_rows;
  const int32_t space = carrier->memory_space;
  const size_t atoms = static_cast<size_t>(n) * static_cast<size_t>(d);
  const size_t q_rows = static_cast<size_t>(carrier->subsets) * static_cast<size_t>(carrier->queries);
  const size_t k_rows = static_cast<size_t>(carrier->subsets) * static_cast<size_t>(carrier->keys);
  const size_t pairs = static_cast<size_t>(n) * static_cast<size_t>(n);
  const size_t msa_cells = static_cast<size_t>(S) * static_cast<size_t>(n);

  auto& dst = engine->carrier;
  dst.tokens = n;
  dst.dense = d;
  dst.subsets = carrier->subsets;
  dst.queries = carrier->queries;
  dst.keys = carrier->keys;
  dst.msa_rows = S;
  dst.template_total_slots = carrier->template_total_slots;
  dst.has_bonds = (carrier->bond_matrix != nullptr);
  if (carrier->has_atom_content_key != 0) {
    dst.has_atom_key = true;
    std::memcpy(dst.atom_key.digest.data(), carrier->atom_content_key, 32u);
  } else if (space == SBP_TRUNK_MEM_HOST) {
    dst.has_atom_key = true;
    dst.atom_key = sbp_trunk::computeHostAtomCacheKey(*carrier);
  }

  if ((rc = engine->copyAllocI32(carrier->aatype, space, static_cast<size_t>(n), dst.d_aatype, "carrier aatype")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(carrier->residue_index, space, static_cast<size_t>(n), dst.d_ri, "carrier ri")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(carrier->token_index, space, static_cast<size_t>(n), dst.d_ti, "carrier ti")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(carrier->asym_id, space, static_cast<size_t>(n), dst.d_asym, "carrier asym")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(carrier->entity_id, space, static_cast<size_t>(n), dst.d_ent, "carrier ent")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(carrier->sym_id, space, static_cast<size_t>(n), dst.d_sym, "carrier sym")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(carrier->msa_rows_data, space, msa_cells, dst.d_msa_rows, "carrier msa")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(carrier->ref_element, space, atoms, dst.d_ref_elem, "carrier ref_element")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(carrier->ref_atom_name_chars, space, atoms * 4u, dst.d_ref_name, "carrier ref_name")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(carrier->profile, space, static_cast<size_t>(n) * 31u, dst.d_profile,
                                  "carrier profile")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(carrier->deletion_mean, space, static_cast<size_t>(n), dst.d_del_mean,
                                  "carrier del_mean")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(carrier->seq_mask, space, static_cast<size_t>(n), dst.d_seq_mask,
                                  "carrier seq_mask")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(carrier->deletion_matrix, space, msa_cells, dst.d_deletion, "carrier deletion")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(carrier->msa_mask, space, msa_cells, dst.d_msa_mask, "carrier msa_mask")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(carrier->ref_pos, space, atoms * 3u, dst.d_ref_pos, "carrier ref_pos")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(carrier->ref_mask, space, atoms, dst.d_ref_mask, "carrier ref_mask")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(carrier->ref_charge, space, atoms, dst.d_ref_charge, "carrier ref_charge")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(carrier->token_atoms_to_queries, space, static_cast<int32_t>(q_rows), dst.t2q,
                                    "carrier t2q")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(carrier->queries_to_keys, space, static_cast<int32_t>(k_rows), dst.q2k,
                                    "carrier q2k")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(carrier->queries_to_token_atoms, space, static_cast<int32_t>(atoms), dst.q2t,
                                    "carrier q2t")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(carrier->tokens_to_queries, space, static_cast<int32_t>(q_rows), dst.tq,
                                    "carrier tq")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(carrier->tokens_to_keys, space, static_cast<int32_t>(k_rows), dst.tk,
                                    "carrier tk")) != SBP_GRAD_OK) {
    dst.release();
    return rc;
  }

  TRY_CUDA(cudaMalloc(&dst.d_uid, std::max<size_t>(atoms, 1u) * sizeof(g::real)), "alloc carrier uid");
  rc = engine->copyI32ToReal(carrier->ref_space_uid, space, dst.d_uid, atoms);
  if (rc != SBP_GRAD_OK) {
    dst.release();
    return rc;
  }
  if (dst.has_bonds) {
    rc = engine->copyAllocReal(carrier->bond_matrix, space, pairs, dst.d_bonds, "carrier bond_matrix");
    if (rc != SBP_GRAD_OK) {
      dst.release();
      return rc;
    }
  }
  TRY_CUDA(cudaMalloc(&dst.d_pair_mask, std::max<size_t>(pairs, 1u) * sizeof(g::real)), "alloc carrier pair_mask");
  makePairMaskK<<<g::blocks(pairs), 256, 0, g::STREAM>>>(dst.d_seq_mask, dst.d_pair_mask, n);
  TRY_CUDA(cudaPeekAtLastError(), "makePairMaskK");

  dst.tmpl_owned.resize(static_cast<size_t>(carrier->template_pass_count));
  dst.tmpl_slots.resize(static_cast<size_t>(carrier->template_pass_count));
  for (int32_t k = 0; k < carrier->template_pass_count; ++k) {
    const SbpTrunkTemplatePass& src_tp = carrier->template_passes[k];
    DevTmplSlot& dt = dst.tmpl_owned[static_cast<size_t>(k)];
    dt.repeat = static_cast<g::real>(src_tp.repeat);
    dt.has_geom = (src_tp.has_geometry != 0);
    rc = engine->copyAllocI32(src_tp.aatype, space, static_cast<size_t>(n), dt.aatype, "template aatype");
    if (rc == SBP_GRAD_OK && dt.has_geom) {
      if ((rc = engine->copyAllocI32(src_tp.distogram_bin, space, pairs, dt.bin, "template bin")) != SBP_GRAD_OK ||
          (rc = engine->copyAllocReal(src_tp.pseudo_beta_mask_2d, space, pairs, dt.pb, "template pb")) != SBP_GRAD_OK ||
          (rc = engine->copyAllocReal(src_tp.unit_vector, space, pairs * 3u, dt.uv, "template uv")) != SBP_GRAD_OK ||
          (rc = engine->copyAllocReal(src_tp.backbone_mask_2d, space, pairs, dt.bb, "template bb")) != SBP_GRAD_OK) {
        dst.release();
        return rc;
      }
    }
    if (rc != SBP_GRAD_OK) {
      dst.release();
      return rc;
    }
    dst.tmpl_slots[static_cast<size_t>(k)] = dt.view();
  }

  rc = engine->populateHostAux(aux, n, d, carrier->seq_mask, space);
  if (rc != SBP_GRAD_OK) {
    dst.release();
    return rc;
  }
  TRY_CUDA(cudaStreamSynchronize(g::STREAM), "sync set_carrier");
  dst.loaded = true;
  return SBP_GRAD_OK;
}

SBP_GRAD_API int32_t sbp_grad_load_carrier_dir(SbpGradEngine* engine,
                                               const char* carrier_dir,
                                               const char* hybrid_dir,
                                               int32_t msa_cap_override) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  if (!carrier_dir || !carrier_dir[0]) return fail(SBP_GRAD_ERR_INVALID_ARG, "carrier_dir must be nonempty");
  const std::string cdir(carrier_dir);
  if (!fileExists(cdir + "/model.idx") || !fileExists(cdir + "/model.bin")) {
    return fail(SBP_GRAD_ERR_IO, "missing model.idx or model.bin in " + cdir);
  }
  const bool has_hdir = (hybrid_dir != nullptr && hybrid_dir[0] != '\0');
  const std::string hdir = has_hdir ? std::string(hybrid_dir) : std::string();
  if (has_hdir && (!fileExists(hdir + "/model.idx") || !fileExists(hdir + "/model.bin"))) {
    return fail(SBP_GRAD_ERR_IO, "missing model.idx or model.bin in " + hdir);
  }

  struct ModelCleanup {
    ~ModelCleanup() { unloadAllModelSegments(); }
  } cleanup;
  unloadAllModelSegments();
  try {
    ::M.load(cdir);
    if (has_hdir) ::M.load(hdir);
  } catch (const std::exception& ex) {
    return fail(SBP_GRAD_ERR_IO, ex.what());
  }

  auto req = [](const char* k, std::string& e) -> bool {
    if (!::M.has(k)) {
      e = std::string("carrier dir missing entry: ") + k;
      return false;
    }
    return true;
  };
  std::string err;
  const char* required_keys[] = {
      "batch.tokens",
      "batch.dense",
      "batch.subsets",
      "batch.shape.queries",
      "batch.shape.keys",
      "batch.aatype",
      "batch.profile",
      "batch.deletionMean",
      "batch.seqMask",
      "batch.features.residueIndex",
      "batch.features.tokenIndex",
      "batch.features.asymId",
      "batch.features.entityId",
      "batch.features.symId",
      "batch.refPos",
      "batch.refMask",
      "batch.refElement",
      "batch.refCharge",
      "batch.refAtomNameChars",
      "batch.refSpaceUid",
      "batch.tokenAtomsToQueries.indices",
      "batch.tokenAtomsToQueries.mask",
      "batch.queriesToKeys.indices",
      "batch.queriesToKeys.mask",
      "batch.queriesToTokenAtoms.indices",
      "batch.queriesToTokenAtoms.mask",
      "batch.tokensToQueries.indices",
      "batch.tokensToQueries.mask",
      "batch.tokensToKeys.indices",
      "batch.tokensToKeys.mask",
      "template.passes",
      "template.templates",
  };
  for (const char* k : required_keys) {
    if (!req(k, err)) return fail(SBP_GRAD_ERR_IO, err);
  }

  const int32_t n = static_cast<int32_t>(::M.meta("batch.tokens"));
  const int32_t d = static_cast<int32_t>(::M.meta("batch.dense"));
  if (n <= 0 || d <= 0) return fail(SBP_GRAD_ERR_INVALID_ARG, "invalid batch.tokens or batch.dense");

  const bool bind_hybrid = has_hdir || ::M.has("hybrid.schemaVersion");
  sbp_packing::HybridView hv{};
  if (bind_hybrid) {
    try {
      hv = sbp_packing::HybridView::bind(
          [](const char* k) { return ::M.has(k); },
          [](const char* k) { return ::M.meta(k); },
          [](const char* k) { return ::M.f(k); },
          [](const char* k) { return ::M.i(k); },
          [](const char* k) { return ::M.len(k); });
    } catch (const std::exception& ex) {
      return fail(SBP_GRAD_ERR_IO, ex.what());
    }
    if (hv.tokens != n) {
      return fail(SBP_GRAD_ERR_INVALID_ARG,
                  "hybrid.tokens (" + std::to_string(hv.tokens) + ") != batch.tokens (" + std::to_string(n) + ")");
    }
  }

  lf::MsaPoolView pool{};
  int32_t pool_rows = 0;
  if (::M.has("batch.msaPacked")) {
    pool.packed = ::M.i("batch.msaPacked");
    pool_rows = static_cast<int32_t>(::M.len("batch.msaPacked") / static_cast<size_t>(n));
  } else if (::M.has("batch.msa") && ::M.has("batch.deletionMatrix") && ::M.has("batch.msaMask")) {
    pool.codes = ::M.i("batch.msa");
    pool.deletion = ::M.f("batch.deletionMatrix");
    pool.mask = ::M.f("batch.msaMask");
    pool_rows = static_cast<int32_t>(::M.len("batch.msa") / static_cast<size_t>(n));
  } else {
    return fail(SBP_GRAD_ERR_IO, "carrier dir missing batch.msaPacked and unpacked batch.{msa,deletionMatrix,msaMask}");
  }
  const int32_t cap = msa_cap_override > 0 ? msa_cap_override : engine->msa_cap;
  std::vector<int32_t> row_ids;
  if (bind_hybrid) {
    if (hv.msaRows <= 0 || hv.msaRows > cap) {
      return fail(SBP_GRAD_ERR_INVALID_ARG, "hybrid.msaRows out of range [1, msa_cap]");
    }
    row_ids.assign(hv.msaRowIndices, hv.msaRowIndices + hv.msaRows);
    for (int32_t r : row_ids) {
      if (r < 0 || r >= pool_rows) {
        return fail(SBP_GRAD_ERR_INVALID_ARG, "hybrid.msaRowIndices entry out of carrier MSA pool range");
      }
    }
  } else {
    const int32_t S = std::min(pool_rows, cap);
    if (S <= 0) return fail(SBP_GRAD_ERR_INVALID_ARG, "carrier MSA pool is empty");
    row_ids.resize(static_cast<size_t>(S));
    for (int32_t r = 0; r < S; ++r) row_ids[static_cast<size_t>(r)] = r;
  }
  const int32_t S = static_cast<int32_t>(row_ids.size());
  std::vector<int32_t> msa_codes(static_cast<size_t>(S) * static_cast<size_t>(n));
  std::vector<float> msa_del(static_cast<size_t>(S) * static_cast<size_t>(n));
  std::vector<float> msa_mask(static_cast<size_t>(S) * static_cast<size_t>(n));
  for (int32_t r = 0; r < S; ++r) {
    lf::unpackMsaRow(pool, static_cast<size_t>(row_ids[static_cast<size_t>(r)]), static_cast<size_t>(n),
                     msa_codes.data() + static_cast<size_t>(r) * static_cast<size_t>(n),
                     msa_del.data() + static_cast<size_t>(r) * static_cast<size_t>(n),
                     msa_mask.data() + static_cast<size_t>(r) * static_cast<size_t>(n));
  }

  const int32_t tmpl_passes = static_cast<int32_t>(::M.meta("template.passes"));
  if (tmpl_passes <= 0) return fail(SBP_GRAD_ERR_INVALID_ARG, "template.passes must be >= 1");
  std::vector<SbpTrunkTemplatePass> tps(static_cast<size_t>(tmpl_passes));
  for (int32_t k = 0; k < tmpl_passes; ++k) {
    const std::string pre = "template." + std::to_string(k) + ".";
    std::memset(&tps[static_cast<size_t>(k)], 0, sizeof(SbpTrunkTemplatePass));
    tps[static_cast<size_t>(k)].repeat = static_cast<int32_t>(::M.meta(pre + "repeat"));
    tps[static_cast<size_t>(k)].aatype = ::M.i(pre + "aatype");
    if (::M.has(pre + "distogramBin")) {
      tps[static_cast<size_t>(k)].has_geometry = 1;
      tps[static_cast<size_t>(k)].distogram_bins =
          ::M.has(pre + "distogramBins") ? static_cast<int32_t>(::M.meta(pre + "distogramBins")) : engine->template_bins;
      tps[static_cast<size_t>(k)].distogram_bin = ::M.i(pre + "distogramBin");
      tps[static_cast<size_t>(k)].pseudo_beta_mask_2d = ::M.f(pre + "pseudoBetaMask2d");
      tps[static_cast<size_t>(k)].unit_vector = ::M.f(pre + "unitVector");
      tps[static_cast<size_t>(k)].backbone_mask_2d = ::M.f(pre + "backboneMask2d");
    }
  }

  SbpTrunkCarrier c;
  sbp_trunk_carrier_init(&c);
  c.memory_space = SBP_TRUNK_MEM_HOST;
  c.tokens = n;
  c.dense = d;
  c.subsets = static_cast<int32_t>(::M.meta("batch.subsets"));
  c.queries = static_cast<int32_t>(::M.meta("batch.shape.queries"));
  c.keys = static_cast<int32_t>(::M.meta("batch.shape.keys"));
  c.msa_rows = S;
  c.template_total_slots = static_cast<int32_t>(::M.meta("template.templates"));
  c.template_pass_count = tmpl_passes;
  c.aatype = ::M.i("batch.aatype");
  c.profile = ::M.f("batch.profile");
  c.deletion_mean = ::M.f("batch.deletionMean");
  c.msa_rows_data = msa_codes.data();
  c.deletion_matrix = msa_del.data();
  c.msa_mask = msa_mask.data();
  c.residue_index = ::M.i("batch.features.residueIndex");
  c.token_index = ::M.i("batch.features.tokenIndex");
  c.asym_id = ::M.i("batch.features.asymId");
  c.entity_id = ::M.i("batch.features.entityId");
  c.sym_id = ::M.i("batch.features.symId");
  c.seq_mask = ::M.f("batch.seqMask");
  c.bond_matrix = ::M.has("batch.bondMatrix") ? ::M.f("batch.bondMatrix") : nullptr;
  c.ref_pos = ::M.f("batch.refPos");
  c.ref_mask = ::M.f("batch.refMask");
  c.ref_element = ::M.i("batch.refElement");
  c.ref_charge = ::M.f("batch.refCharge");
  c.ref_atom_name_chars = ::M.i("batch.refAtomNameChars");
  c.ref_space_uid = ::M.i("batch.refSpaceUid");
  c.token_atoms_to_queries = {::M.i("batch.tokenAtomsToQueries.indices"), ::M.f("batch.tokenAtomsToQueries.mask")};
  c.queries_to_keys = {::M.i("batch.queriesToKeys.indices"), ::M.f("batch.queriesToKeys.mask")};
  c.queries_to_token_atoms = {::M.i("batch.queriesToTokenAtoms.indices"), ::M.f("batch.queriesToTokenAtoms.mask")};
  c.tokens_to_queries = {::M.i("batch.tokensToQueries.indices"), ::M.f("batch.tokensToQueries.mask")};
  c.tokens_to_keys = {::M.i("batch.tokensToKeys.indices"), ::M.f("batch.tokensToKeys.mask")};
  c.template_passes = tps.data();

  SbpGradCarrierAux aux;
  sbp_grad_carrier_aux_init(&aux);
  aux.memory_space = SBP_TRUNK_MEM_HOST;
  if (::M.has("batch.tokenAtomsToPseudoBeta.indices") && ::M.has("batch.tokenAtomsToPseudoBeta.mask")) {
    aux.has_pseudo_beta = 1;
    aux.token_atoms_to_pseudo_beta = {::M.i("batch.tokenAtomsToPseudoBeta.indices"),
                                      ::M.f("batch.tokenAtomsToPseudoBeta.mask")};
  }
  aux.is_ligand = ::M.has("batch.isLigand") ? ::M.i("batch.isLigand") : nullptr;
  aux.is_dna = ::M.has("batch.isDna") ? ::M.i("batch.isDna") : nullptr;
  aux.is_rna = ::M.has("batch.isRna") ? ::M.i("batch.isRna") : nullptr;
  aux.is_modified = ::M.has("batch.isModified") ? ::M.i("batch.isModified") : nullptr;

  if (!sbp_trunk::validateCarrier(&c, cap, err)) return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  std::vector<int32_t> pb_slots;
  int32_t pb_valid = 0;
  if (!sbp_grad::validateCarrierAux(&aux, n, d, pb_slots, pb_valid, err)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  }

  TRY_CUDA(cudaSetDevice(engine->device_id), "cudaSetDevice");
  int32_t rc = engine->bindStream(nullptr);
  if (rc != SBP_GRAD_OK) return rc;

  engine->invalidateSaved();
  engine->hybrid.release();
  engine->carrier.release();

  const size_t atoms = static_cast<size_t>(n) * static_cast<size_t>(d);
  const size_t q_rows = static_cast<size_t>(c.subsets) * static_cast<size_t>(c.queries);
  const size_t k_rows = static_cast<size_t>(c.subsets) * static_cast<size_t>(c.keys);
  const size_t pairs = static_cast<size_t>(n) * static_cast<size_t>(n);
  const size_t msa_cells = static_cast<size_t>(S) * static_cast<size_t>(n);
  auto& dst = engine->carrier;
  dst.tokens = n;
  dst.dense = d;
  dst.subsets = c.subsets;
  dst.queries = c.queries;
  dst.keys = c.keys;
  dst.msa_rows = S;
  dst.template_total_slots = c.template_total_slots;
  dst.has_bonds = (c.bond_matrix != nullptr);
  dst.has_atom_key = true;
  dst.atom_key = sbp_trunk::computeHostAtomCacheKey(c);

  if ((rc = engine->copyAllocI32(c.aatype, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dst.d_aatype, "dir aatype")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(c.residue_index, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dst.d_ri, "dir ri")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(c.token_index, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dst.d_ti, "dir ti")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(c.asym_id, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dst.d_asym, "dir asym")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(c.entity_id, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dst.d_ent, "dir ent")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(c.sym_id, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dst.d_sym, "dir sym")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(c.msa_rows_data, SBP_TRUNK_MEM_HOST, msa_cells, dst.d_msa_rows, "dir msa")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(c.ref_element, SBP_TRUNK_MEM_HOST, atoms, dst.d_ref_elem, "dir ref_elem")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocI32(c.ref_atom_name_chars, SBP_TRUNK_MEM_HOST, atoms * 4u, dst.d_ref_name,
                                 "dir ref_name")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(c.profile, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n) * 31u, dst.d_profile,
                                  "dir profile")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(c.deletion_mean, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dst.d_del_mean,
                                  "dir del_mean")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(c.seq_mask, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dst.d_seq_mask,
                                  "dir seq_mask")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(c.deletion_matrix, SBP_TRUNK_MEM_HOST, msa_cells, dst.d_deletion, "dir deletion")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(c.msa_mask, SBP_TRUNK_MEM_HOST, msa_cells, dst.d_msa_mask, "dir msa_mask")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(c.ref_pos, SBP_TRUNK_MEM_HOST, atoms * 3u, dst.d_ref_pos, "dir ref_pos")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(c.ref_mask, SBP_TRUNK_MEM_HOST, atoms, dst.d_ref_mask, "dir ref_mask")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocReal(c.ref_charge, SBP_TRUNK_MEM_HOST, atoms, dst.d_ref_charge, "dir ref_charge")) !=
          SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(c.token_atoms_to_queries, SBP_TRUNK_MEM_HOST, static_cast<int32_t>(q_rows), dst.t2q,
                                    "dir t2q")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(c.queries_to_keys, SBP_TRUNK_MEM_HOST, static_cast<int32_t>(k_rows), dst.q2k,
                                    "dir q2k")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(c.queries_to_token_atoms, SBP_TRUNK_MEM_HOST, static_cast<int32_t>(atoms), dst.q2t,
                                    "dir q2t")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(c.tokens_to_queries, SBP_TRUNK_MEM_HOST, static_cast<int32_t>(q_rows), dst.tq,
                                    "dir tq")) != SBP_GRAD_OK ||
      (rc = engine->copyAllocGather(c.tokens_to_keys, SBP_TRUNK_MEM_HOST, static_cast<int32_t>(k_rows), dst.tk,
                                    "dir tk")) != SBP_GRAD_OK) {
    dst.release();
    return rc;
  }
  TRY_CUDA(cudaMalloc(&dst.d_uid, std::max<size_t>(atoms, 1u) * sizeof(g::real)), "alloc dir uid");
  if ((rc = engine->copyI32ToReal(c.ref_space_uid, SBP_TRUNK_MEM_HOST, dst.d_uid, atoms)) != SBP_GRAD_OK) {
    dst.release();
    return rc;
  }
  if (dst.has_bonds &&
      (rc = engine->copyAllocReal(c.bond_matrix, SBP_TRUNK_MEM_HOST, pairs, dst.d_bonds, "dir bonds")) != SBP_GRAD_OK) {
    dst.release();
    return rc;
  }
  TRY_CUDA(cudaMalloc(&dst.d_pair_mask, std::max<size_t>(pairs, 1u) * sizeof(g::real)), "alloc dir pair_mask");
  makePairMaskK<<<g::blocks(pairs), 256, 0, g::STREAM>>>(dst.d_seq_mask, dst.d_pair_mask, n);
  TRY_CUDA(cudaPeekAtLastError(), "makePairMaskK");

  dst.tmpl_owned.resize(static_cast<size_t>(tmpl_passes));
  dst.tmpl_slots.resize(static_cast<size_t>(tmpl_passes));
  for (int32_t k = 0; k < tmpl_passes; ++k) {
    const SbpTrunkTemplatePass& src_tp = tps[static_cast<size_t>(k)];
    DevTmplSlot& dt = dst.tmpl_owned[static_cast<size_t>(k)];
    dt.repeat = static_cast<g::real>(src_tp.repeat);
    dt.has_geom = (src_tp.has_geometry != 0);
    if ((rc = engine->copyAllocI32(src_tp.aatype, SBP_TRUNK_MEM_HOST, static_cast<size_t>(n), dt.aatype,
                                   "dir tmpl aatype")) != SBP_GRAD_OK ||
        (dt.has_geom &&
         ((rc = engine->copyAllocI32(src_tp.distogram_bin, SBP_TRUNK_MEM_HOST, pairs, dt.bin, "dir tmpl bin")) !=
              SBP_GRAD_OK ||
          (rc = engine->copyAllocReal(src_tp.pseudo_beta_mask_2d, SBP_TRUNK_MEM_HOST, pairs, dt.pb, "dir tmpl pb")) !=
              SBP_GRAD_OK ||
          (rc = engine->copyAllocReal(src_tp.unit_vector, SBP_TRUNK_MEM_HOST, pairs * 3u, dt.uv, "dir tmpl uv")) !=
              SBP_GRAD_OK ||
          (rc = engine->copyAllocReal(src_tp.backbone_mask_2d, SBP_TRUNK_MEM_HOST, pairs, dt.bb, "dir tmpl bb")) !=
              SBP_GRAD_OK))) {
      dst.release();
      return rc;
    }
    dst.tmpl_slots[static_cast<size_t>(k)] = dt.view();
  }
  if ((rc = engine->populateHostAux(&aux, n, d, c.seq_mask, SBP_TRUNK_MEM_HOST)) != SBP_GRAD_OK) {
    dst.release();
    return rc;
  }

  if (bind_hybrid) {
    std::vector<int32_t> h_mask, h_toks;
    if (!sbp_grad::resolveDesignMaskHost(n, hv.designMask, nullptr, hv.designTokens, hv.designCount, h_mask, h_toks,
                                         err)) {
      dst.release();
      return fail(SBP_GRAD_ERR_INVALID_ARG, err);
    }
    if (!sbp_grad::checkDesignChemistryHost(h_mask, dst.h_seq_mask.data(),
                                            dst.h_is_ligand.empty() ? nullptr : dst.h_is_ligand.data(),
                                            dst.h_is_dna.empty() ? nullptr : dst.h_is_dna.data(),
                                            dst.h_is_rna.empty() ? nullptr : dst.h_is_rna.data(),
                                            dst.h_is_modified.empty() ? nullptr : dst.h_is_modified.data(), err)) {
      dst.release();
      return fail(SBP_GRAD_ERR_CHEMISTRY_GUARD, err);
    }
    auto& ho = engine->hybrid;
    ho.tokens = hv.tokens;
    ho.msa_rows = hv.msaRows;
    ho.profile_mode = static_cast<int32_t>(hv.profileMode);
    ho.query_only_msa = hv.queryOnlyMsa;
    ho.template_gradient = hv.templateGradient;
    ho.h_design_mask = std::move(h_mask);
    ho.h_design_tokens = std::move(h_toks);
    if ((rc = engine->copyAllocReal(hv.targetTokenFeat, SBP_TRUNK_MEM_HOST,
                                    static_cast<size_t>(n) * SBP_GRAD_TARGET_TOKEN_WIDTH, ho.d_target_tok63,
                                    "hybrid targetTokenFeat")) != SBP_GRAD_OK ||
        (rc = engine->copyAllocReal(hv.msaFeat, SBP_TRUNK_MEM_HOST, msa_cells * SBP_GRAD_MSA_FEAT_WIDTH, ho.d_msa_feat,
                                    "hybrid msaFeat")) != SBP_GRAD_OK ||
        (rc = engine->copyAllocReal(hv.msaMask, SBP_TRUNK_MEM_HOST, msa_cells, ho.d_msa_mask, "hybrid msaMask")) !=
            SBP_GRAD_OK ||
        (rc = engine->copyAllocReal(hv.msaSoftMask, SBP_TRUNK_MEM_HOST, msa_cells, ho.d_msa_soft_mask,
                                    "hybrid msaSoftMask")) != SBP_GRAD_OK) {
      ho.release();
      dst.release();
      return rc;
    }
    ho.loaded = true;
  }

  TRY_CUDA(cudaStreamSynchronize(g::STREAM), "sync load_carrier_dir");
  dst.loaded = true;
  return SBP_GRAD_OK;
}

SBP_GRAD_API int32_t sbp_grad_get_pseudo_beta(const SbpGradEngine* engine,
                                              int32_t tokens,
                                              int32_t* out_atom_indices,
                                              int32_t* out_atom_slots,
                                              float* out_mask) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  if (!engine->carrier.loaded || !engine->carrier.has_pseudo_beta) {
    return fail(SBP_GRAD_ERR_STATE, "active carrier does not carry token_atoms_to_pseudo_beta");
  }
  if (tokens != engine->carrier.tokens) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, "tokens mismatch in sbp_grad_get_pseudo_beta");
  }
  const size_t n = static_cast<size_t>(tokens);
  if (out_atom_indices) std::memcpy(out_atom_indices, engine->carrier.h_pb_indices.data(), n * sizeof(int32_t));
  if (out_atom_slots) std::memcpy(out_atom_slots, engine->carrier.h_pb_slots.data(), n * sizeof(int32_t));
  if (out_mask) std::memcpy(out_mask, engine->carrier.h_pb_mask.data(), n * sizeof(float));
  return SBP_GRAD_OK;
}

SBP_GRAD_API int32_t sbp_grad_forward_save(SbpGradEngine* engine,
                                           const SbpGradPrevState* prev,
                                           const SbpGradSoftInput* soft,
                                           const SbpGradRunOptions* options,
                                           float* out_distogram_logits,
                                           int32_t out_memory_space,
                                           SbpGradStats* stats) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  SbpGradRunOptions opts;
  if (options) opts = *options;
  else sbp_grad_run_options_init(&opts);
  std::string err;
  if (!sbp_grad::validateRunOptions(opts, static_cast<uint32_t>(sizeof(g::real)), engine->pairformer_blocks, err)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  }
  return engine->forwardSaveLocked(prev, soft, opts, out_distogram_logits, out_memory_space, stats, true);
}

SBP_GRAD_API int32_t sbp_grad_backward(SbpGradEngine* engine,
                                       const float* d_logits,
                                       int32_t d_logits_memory_space,
                                       const SbpGradRunOptions* options,
                                       SbpGradOutputs* outputs,
                                       SbpGradStats* stats) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  SbpGradRunOptions opts;
  if (options) opts = *options;
  else sbp_grad_run_options_init(&opts);
  std::string err;
  if (!sbp_grad::validateRunOptions(opts, static_cast<uint32_t>(sizeof(g::real)), engine->pairformer_blocks, err)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  }
  return engine->backwardLocked(d_logits, d_logits_memory_space, opts, outputs, false, stats);
}

SBP_GRAD_API int32_t sbp_grad_vjp(SbpGradEngine* engine,
                                  const SbpGradPrevState* prev,
                                  const SbpGradSoftInput* soft,
                                  const float* d_logits,
                                  int32_t d_logits_memory_space,
                                  const SbpGradRunOptions* options,
                                  SbpGradOutputs* outputs,
                                  SbpGradStats* stats) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  if (!d_logits) return fail(SBP_GRAD_ERR_INVALID_ARG, "d_logits is null");
  if (!sbp_trunk::validMemorySpace(d_logits_memory_space)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, "invalid d_logits_memory_space");
  }
  if (!outputs) return fail(SBP_GRAD_ERR_INVALID_ARG, "outputs is null");
  SbpGradRunOptions opts;
  if (options) opts = *options;
  else sbp_grad_run_options_init(&opts);
  std::string err;
  if (!sbp_grad::validateRunOptions(opts, static_cast<uint32_t>(sizeof(g::real)), engine->pairformer_blocks, err)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  }
  if (!sbp_trunk::validMemorySpace(outputs->memory_space)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, "invalid outputs.memory_space");
  }
  if (opts.check_finite != 0) {
    TRY_CUDA(cudaSetDevice(engine->device_id), "cudaSetDevice");
    int32_t rc_s = engine->bindStream(opts.stream);
    if (rc_s != SBP_GRAD_OK) return rc_s;
    TRY_CUDA(cudaMemsetAsync(engine->d_bad_flag, 0, sizeof(int32_t), g::STREAM), "clear finite flag");
  }
  SbpGradStats local_stats{};
  int32_t rc = engine->forwardSaveLocked(prev, soft, opts, outputs->distogram_logits, outputs->memory_space,
                                         stats ? &local_stats : nullptr, false);
  if (rc != SBP_GRAD_OK) return rc;
  rc = engine->backwardLocked(d_logits, d_logits_memory_space, opts, outputs, true,
                              stats ? &local_stats : nullptr);
  if (rc != SBP_GRAD_OK) return rc;
  if (stats) *stats = local_stats;
  return SBP_GRAD_OK;
}

SBP_GRAD_API int32_t sbp_grad_pairformer_vjp(SbpGradEngine* engine,
                                             int32_t tokens,
                                             const void* pair_in,
                                             int32_t pair_in_dtype,
                                             const float* single_in,
                                             const float* seq_mask,
                                             const float* d_logits,
                                             int32_t in_memory_space,
                                             const SbpGradRunOptions* options,
                                             float* out_distogram_logits,
                                             float* out_grad_pair,
                                             float* out_grad_single,
                                             int32_t out_memory_space,
                                             SbpGradStats* stats) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  if (tokens <= 0 || !pair_in || !single_in || !seq_mask || !d_logits) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, "tokens, pair_in, single_in, seq_mask, and d_logits are required");
  }
  if (!sbp_grad::validPairDtype(pair_in_dtype, false) || !sbp_trunk::validMemorySpace(in_memory_space) ||
      !sbp_trunk::validMemorySpace(out_memory_space)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, "invalid dtype or memory space in sbp_grad_pairformer_vjp");
  }
  SbpGradRunOptions opts;
  if (options) opts = *options;
  else sbp_grad_run_options_init(&opts);
  std::string err;
  if (!sbp_grad::validateRunOptions(opts, static_cast<uint32_t>(sizeof(g::real)), engine->pairformer_blocks, err)) {
    return fail(SBP_GRAD_ERR_INVALID_ARG, err);
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int32_t prec = opts.precision_override < 0 ? engine->precision : opts.precision_override;
  const int32_t keep_pf = opts.keep_pf_saves_override < 0 ? engine->keep_pf_saves : opts.keep_pf_saves_override;
  const bool bf16_trunk = (prec == SBP_GRAD_PREC_BF16);
  const bool tf32_on = (prec == SBP_GRAD_PREC_TF32);

  TRY_CUDA(cudaSetDevice(engine->device_id), "cudaSetDevice");
  int32_t rc = engine->bindStream(opts.stream);
  if (rc != SBP_GRAD_OK) return rc;

  const size_t n = static_cast<size_t>(tokens);
  const size_t nn = n * n;
  const size_t pair_elems = nn * static_cast<size_t>(engine->pair_channels);
  const size_t single_elems = n * static_cast<size_t>(engine->single_channels);
  const size_t disto_elems = nn * static_cast<size_t>(engine->distogram_bins);

  engine->invalidateSaved();
  if ((rc = engine->ensureTrunkBuffers(tokens, 0, engine->pairformer_blocks + 1, engine->pairformer_blocks + 1, 0)) !=
          SBP_GRAD_OK ||
      (rc = ensureBuf(engine->d_pf_seq_mask, engine->pf_seq_mask_cap, n, "alloc pf seq_mask")) != SBP_GRAD_OK ||
      (rc = ensureBuf(engine->d_pf_pair_mask, engine->pf_pair_mask_cap, nn, "alloc pf pair_mask")) != SBP_GRAD_OK ||
      (rc = engine->copyPairToReal(pair_in, pair_in_dtype, in_memory_space, engine->pairAt(0), pair_elems)) !=
          SBP_GRAD_OK ||
      (rc = engine->copyFloatToReal(single_in, in_memory_space, engine->singleAt(0), single_elems)) != SBP_GRAD_OK ||
      (rc = engine->copyFloatToReal(seq_mask, in_memory_space, engine->d_pf_seq_mask, n)) != SBP_GRAD_OK ||
      (rc = engine->copyFloatToReal(d_logits, in_memory_space, engine->d_dlogits, disto_elems)) != SBP_GRAD_OK) {
    return rc;
  }
  makePairMaskK<<<g::blocks(nn), 256, 0, g::STREAM>>>(engine->d_pf_seq_mask, engine->d_pf_pair_mask, tokens);
  TRY_CUDA(cudaPeekAtLastError(), "makePairMaskK");

  GradModeGuard mode_guard(false, tf32_on, engine->enable_flash, engine->deterministic);
  g::ARENA.high = 0;

  const auto tf0 = std::chrono::steady_clock::now();
  engine->runPairformerStackForward(0, engine->d_pf_pair_mask, engine->d_pf_seq_mask, tokens, keep_pf, bf16_trunk);
  engine->runDistogramForward(engine->pairAt(engine->pairformer_blocks), tokens, opts.strict_distogram_f32 != 0);
  TRY_CUDA(cudaPeekAtLastError(), "pairformer_vjp forward");
  const auto tb0 = std::chrono::steady_clock::now();

  g::real* dp = g::ARENA.zeros(pair_elems);
  g::real* dsg = g::ARENA.zeros(single_elems);
  engine->runDistogramBackward(engine->pairAt(engine->pairformer_blocks), tokens, engine->d_dlogits, dp,
                               opts.strict_distogram_f32 != 0);
  engine->runPairformerStackBackward(0, engine->d_pf_pair_mask, engine->d_pf_seq_mask, tokens, keep_pf, bf16_trunk, dp,
                                     dsg);
  TRY_CUDA(cudaPeekAtLastError(), "pairformer_vjp backward");

  const bool chk = opts.check_finite != 0;
  if (chk) TRY_CUDA(cudaMemsetAsync(engine->d_bad_flag, 0, sizeof(int32_t), g::STREAM), "clear finite flag");
  if ((rc = engine->exportRealToFloat(engine->d_logits, out_distogram_logits, out_memory_space, disto_elems, chk,
                                      "export pf distogram_logits")) != SBP_GRAD_OK ||
      (rc = engine->exportRealToFloat(dp, out_grad_pair, out_memory_space, pair_elems, chk, "export pf grad_pair")) !=
          SBP_GRAD_OK ||
      (rc = engine->exportRealToFloat(dsg, out_grad_single, out_memory_space, single_elems, chk,
                                      "export pf grad_single")) != SBP_GRAD_OK) {
    engine->invalidateSaved();
    return rc;
  }

  int32_t bad_host = 0;
  const bool need_sync = (out_memory_space == SBP_TRUNK_MEM_HOST) || chk || (opts.sync_device_outputs != 0);
  if (chk) {
    TRY_CUDA(cudaMemcpyAsync(&bad_host, engine->d_bad_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, g::STREAM),
             "read finite flag");
  }
  if (need_sync) TRY_CUDA(cudaStreamSynchronize(g::STREAM), "sync pairformer_vjp");
  const uint64_t high_b = static_cast<uint64_t>(g::ARENA.high);
  const uint64_t held_b = static_cast<uint64_t>(g::ARENA.held());
  engine->invalidateSaved();
  if (chk && bad_host != 0) {
    return fail(SBP_GRAD_ERR_NONFINITE, "non-finite value detected in pairformer_vjp output");
  }
  const auto t1 = std::chrono::steady_clock::now();
  if (stats) {
    auto toMs = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    *stats = {};
    stats->tokens = tokens;
    stats->precision_used = prec;
    stats->keep_pf_saves_used = keep_pf;
    stats->distogram_bins = engine->distogram_bins;
    stats->bf16_trunk_active = bf16_trunk ? 1u : 0u;
    stats->strict_distogram_f32 = opts.strict_distogram_f32 != 0 ? 1u : 0u;
    stats->timing_synchronized = need_sync ? 1u : 0u;
    stats->arena_high_bytes = high_b;
    stats->arena_held_bytes = held_b;
    stats->forward_ms = toMs(tf0, tb0);
    stats->backward_ms = toMs(tb0, t1);
    stats->total_ms = toMs(t0, t1);
  }
  return SBP_GRAD_OK;
}

SBP_GRAD_API int32_t sbp_grad_invalidate_atom_cache(SbpGradEngine* engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  if (engine->own_stream) TRY_CUDA(cudaStreamSynchronize(engine->own_stream), "sync invalidate_atom_cache");
  engine->clearAtomCache();
  return SBP_GRAD_OK;
}

SBP_GRAD_API int32_t sbp_grad_release_saved(SbpGradEngine* engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  if (engine->own_stream) TRY_CUDA(cudaStreamSynchronize(engine->own_stream), "sync release_saved");
  engine->invalidateSaved();
  return SBP_GRAD_OK;
}

SBP_GRAD_API int32_t sbp_grad_release_scratch(SbpGradEngine* engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_GRAD_ERR_STATE, "invalid engine handle");
  engine->releaseScratch();
  return SBP_GRAD_OK;
}
