// Standalone native CUDA trunk-only AlphaFold 3 (R10) forward library and raw
// distogram-logits / pair / single seam.
//
// Builds directly against the frozen colabfold-cuda checkout at commit
// 11f29c46747a7c20627436b85bf5c46a70245545 (read-only; no upstream files edited).
// Compile together with $COLABFOLD_CUDA_SOURCE/af3/src/fp8pair.cu via build.sh.

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// Match af3/src/af3.cu line 15 so 100 KB SMs (including RTX 4090 / sm_89) keep
// LN_VEC_MIN_K = 8 and avoid global-load stalls in fused pair kernels.
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)
#include "trunk.cuh"
#include "atom.cuh"
#include "af3_weights.h"

#include "sbp_trunk_forward.h"
#include "sbp_trunk_host.h"

namespace {

thread_local std::string g_last_error;
std::mutex g_api_mu;
SbpTrunkEngine* g_active_engine = nullptr;
bool g_fp8_latched = false;
bool g_fp8_latched_no_fp8 = false;

int32_t fail(SbpTrunkStatus code, const std::string& msg) {
  g_last_error = msg;
  return static_cast<int32_t>(code);
}

int32_t cudaFail(cudaError_t err, const char* what) {
  return fail(err == cudaErrorMemoryAllocation ? SBP_TRUNK_ERR_OOM : SBP_TRUNK_ERR_CUDA,
              std::string(what) + ": " + cudaGetErrorString(err));
}

int32_t cublasFail(cublasStatus_t st, const char* what) {
  return fail(SBP_TRUNK_ERR_CUBLAS, std::string(what) + ": cuBLAS status " + std::to_string(static_cast<int>(st)));
}

#define TRY_CUDA(expr, what)                    \
  do {                                          \
    cudaError_t _e = (expr);                    \
    if (_e != cudaSuccess) return cudaFail(_e, what); \
  } while (0)

#define TRY_CUBLAS(expr, what)                      \
  do {                                              \
    cublasStatus_t _s = (expr);                     \
    if (_s != CUBLAS_STATUS_SUCCESS) return cublasFail(_s, what); \
  } while (0)

inline cudaMemcpyKind copyKindToDevice(int32_t space) {
  return space == SBP_TRUNK_MEM_DEVICE ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
}

inline cudaMemcpyKind copyKindFromDevice(int32_t space) {
  return space == SBP_TRUNK_MEM_DEVICE ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
}

// target_feat: [hybrid_aatype(31) | hybrid_profile(31) | deletion_mean(1) | atom_token_act(384)]
// Matches hallucination_lab/backends/_af3/features.py:inject_soft_sequence.
__global__ void sbpSoftTargetFeatK(const int32_t* __restrict__ aatype,
                                   const float* __restrict__ profile,
                                   const float* __restrict__ del_mean,
                                   const float* __restrict__ atom_act,
                                   const float* __restrict__ pseudo_seq,
                                   const float* __restrict__ profile_seq,
                                   const uint8_t* __restrict__ design_mask,
                                   int replace_profile,
                                   float* __restrict__ out,
                                   int tokens) {
  constexpr int kWidth = SBP_TRUNK_TARGET_FEAT_WIDTH;
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(tokens) * kWidth) return;
  const int tok = static_cast<int>(t / kWidth);
  const int c = static_cast<int>(t % kWidth);
  const bool designed = (pseudo_seq != nullptr) && (design_mask != nullptr) && (design_mask[tok] != 0);
  float v = 0.f;
  if (c < 31) {
    v = designed ? pseudo_seq[static_cast<size_t>(tok) * 31 + c] : (aatype[tok] == c ? 1.f : 0.f);
  } else if (c < 62) {
    const int k = c - 31;
    const float* src = (profile_seq != nullptr) ? profile_seq : pseudo_seq;
    v = (designed && replace_profile != 0) ? src[static_cast<size_t>(tok) * 31 + k]
                                           : profile[static_cast<size_t>(tok) * 31 + k];
  } else if (c == 62) {
    v = del_mean[tok];
  } else {
    v = atom_act[static_cast<size_t>(tok) * SBP_TRUNK_ATOM_ACT_WIDTH + (c - 63)];
  }
  out[t] = v;
}

// Soft-query MSA projection for stock AF3 (width 34, class 31 padded with zero on soft cells).
// Matches hallucination_lab/backends/_af3/features.py:create_msa_feat_with_soft_query.
__global__ void sbpSoftMsaEmbedK(const int32_t* __restrict__ rows,
                                 const float* __restrict__ deletion,
                                 const float* __restrict__ msa_mask,
                                 const float* __restrict__ pseudo_seq,
                                 const uint8_t* __restrict__ design_mask,
                                 const float* __restrict__ w_msa,
                                 const float* __restrict__ from_target,
                                 float* __restrict__ msa,
                                 size_t count,
                                 int n,
                                 int C,
                                 int query_only) {
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= count * static_cast<size_t>(C)) return;
  const int c = static_cast<int>(t % static_cast<size_t>(C));
  const size_t row = t / static_cast<size_t>(C);
  const int tok = static_cast<int>(row % static_cast<size_t>(n));
  const bool use_soft = (design_mask[tok] != 0) &&
                        (query_only != 0 ? (msa_mask[row] != 0.f) : (row < static_cast<size_t>(n)));
  float v = 0.f;
  if (use_soft) {
    const float* ps = pseudo_seq + static_cast<size_t>(tok) * 31;
    for (int k = 0; k < 31; ++k) {
      v += ps[k] * __ldg(w_msa + static_cast<size_t>(k) * C + c);
    }
  } else {
    const int code = rows[row];
    if (code >= 0 && code < 32) {
      v = __ldg(w_msa + static_cast<size_t>(code) * C + c);
    }
  }
  const float d = deletion[row];
  const float cd = fminf(fmaxf(d, 0.f), 1.f);
  const float ad = atanf(d / 3.f) * (2.f / 3.14159265358979323846f);
  v += cd * __ldg(w_msa + static_cast<size_t>(32) * C + c) +
       ad * __ldg(w_msa + static_cast<size_t>(33) * C + c) +
       __ldg(from_target + static_cast<size_t>(tok) * C + c);
  msa[t] = v;
}

__global__ void sbpCheckFiniteK(const float* __restrict__ x, size_t n, int32_t* __restrict__ bad_flag) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && !isfinite(x[i])) {
    *bad_flag = 1;
  }
}

struct SoftDeviceView {
  const float* pseudo_seq = nullptr;
  const uint8_t* design_mask = nullptr;
  bool active = false;
  bool query_only = false;
};

// Stock AF3 embedder pass reusing upstream kernels/templateEmbedding while
// supporting soft query MSA injection and non-zero initial pass-0 prev_pair.
template <class T>
void sbpEmbed(Trunk& t, const SoftDeviceView& soft, bool has_init_prev_pair) {
  const int n = t.n;
  const int C = t.C;
  const size_t pairs = static_cast<size_t>(n) * n;
  const std::string E = "trunk.embedder.";
  float* lr = scratch<float>("emb.lr", 2 * static_cast<size_t>(n) * C);
  float* left = lr;
  float* right = lr + static_cast<size_t>(n) * C;
  linear<float, float>(t.targetFeat, left, n, t.F, C, E + "leftSingle");
  linear<float, float>(t.targetFeat, right, n, t.F, C, E + "rightSingle");

  const bool tight = shortPair(pairs, C);
  if (t.inPlaceRecycle) {
    const size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
    T* ln = scratch<T>("emb.prevln", per * C);
    float* prev = scratch<float>("emb.prevproj", per * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      const size_t r = std::min(per, pairs - r0);
      layerNormPairRows<T>(t.pair, t.p16, r0, ln, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linear<T, float>(ln, prev, r, C, C, E + "prevEmbedding");
      WITH_PT(t.p16, outerSumRowsK<PT><<<blocks((C & 3) == 0 ? (r * (C >> 2)) : (r * C)), 256, 0, STREAM>>>(
                         left, right, prev, t.pair, r0, r, n, C));
    }
  } else {
    const size_t per = tight ? std::max<size_t>(1, std::min(pairs, CHUNK / C)) : pairs;
    T* ln = scratch<T>("emb.prevln", per * C);
    if (t.p16 && !tight) {
      scratch<float>("p16.tmp", std::max<size_t>(1, std::min(per, CHUNK / C)) * C);
    }
    if (t.pass == 0 && !has_init_prev_pair) {
      float* prev0 = scratch<float>("emb.prev0", C);
      layerNormPairRows<T>(t.prevPair, t.p16, 0, ln, 1, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linear<T, float>(ln, prev0, 1, C, C, E + "prevEmbedding");
      WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(
                         left, right, t.pair, n, C, prev0));
    } else {
      WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(
                         left, right, t.pair, n, C));
      for (size_t r0 = 0; r0 < pairs; r0 += per) {
        const size_t r = std::min(per, pairs - r0);
        layerNormPairRows<T>(t.prevPair, t.p16, r0, ln, r, C, E + "prevEmbeddingNormScale",
                             E + "prevEmbeddingNormOffset");
        linearIntoPair<T>(ln, t.pair, t.p16, r0, r, C, C, E + "prevEmbedding");
      }
      if (tight) releaseScratch({"p16."});
    }
  }

  WITH_PT(t.p16, relativeEncodingK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(
                     Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"),
                     Idev("batch.features.asymId"), Idev("batch.features.entityId"), Idev("batch.features.symId"),
                     W(E + "positionActivations"), t.pair, n, C, 32, 2, 0, pairs * C));
  if (M.has("batch.bondMatrix")) {
    WITH_PT(t.p16, bondEmbedK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(
                       t.pair, Fdev("batch.bondMatrix"), W(E + "bondEmbedding"), pairs, C, 0));
  }
  if (tight) releaseScratch({"emb.prevln", "emb.prevproj", "p16."});
  templateEmbedding<T>(t, t.pair);

  float* from_target = scratch<float>("emb.fromTarget", static_cast<size_t>(n) * t.Cm);
  linear<float, float>(t.targetFeat, from_target, n, t.F, t.Cm, E + "extraMsaTargetFeat");
  const size_t rows = static_cast<size_t>(t.S) * n;
  if (soft.active) {
    sbpSoftMsaEmbedK<<<blocks(rows * static_cast<size_t>(t.Cm)), 256, 0, STREAM>>>(
        t.msaRows, t.deletion, t.msaMask, soft.pseudo_seq, soft.design_mask, W(E + "msaActivations"), from_target,
        t.msa, rows, n, t.Cm, soft.query_only ? 1 : 0);
  } else {
    const size_t work = (t.Cm & 3) == 0 ? (rows * static_cast<size_t>(t.Cm >> 2)) : (rows * static_cast<size_t>(t.Cm));
    msaEmbedK<<<blocks(work), 256, 0, STREAM>>>(t.msaRows, t.deletion, W(E + "msaActivations"), from_target, t.msa,
                                                rows, n, t.Cm, 34, false, nullptr, nullptr, nullptr, nullptr);
  }

  linear<float, float>(t.targetFeat, t.single, n, t.F, t.Cs, E + "singleActivations");
  T* sln = scratch<T>("emb.prevsln", static_cast<size_t>(n) * t.Cs);
  layerNorm2<float, T>(t.prevSingle, sln, n, t.Cs, E + "prevSingleEmbeddingNormScale",
                       E + "prevSingleEmbeddingNormOffset");
  linear<T, float>(sln, t.single, n, t.Cs, t.Cs, E + "prevSingleEmbedding", false, 1.f);
  ++t.pass;
}

template <class T>
void sbpRunTrunkPass(Trunk& t, int msa_blocks, int pf_blocks, const SoftDeviceView& soft, bool has_init_prev_pair) {
  sbpEmbed<T>(t, soft, has_init_prev_pair);
  const bool tight = shortPair(static_cast<size_t>(t.n) * t.n, t.C);
  if (tight) {
    releaseScratch({"targetFeat.encoder.", "enc.", "apl.", "emb.", "tmpl.", "trib.", "grid.", "tri.a", "tri.b",
                    "tri.prod", "tri.norm", "tri.pg", "tri.centred", "tri.t1", "tri.t2"});
  }
  for (int k = 0; k < msa_blocks; ++k) {
    msaBlock<T>(t, k);
  }
  if (tight) {
    releaseScratch({"msaatt.", "opm.", "gopm.", "trunk.zBeforeMsa", "trib."});
  }
  PAIR16 = t.p16;
  for (int k = 0; k < pf_blocks; ++k) {
    pairformerBlock<T>(t, k);
  }
  PAIR16 = false;
  if (tight) {
    releaseScratch({"tri.", "trib.", "grid.", "tr.", "st."});
  }
}

void warmupCublas(int cc_major) {
  cublasHandle_t h = nullptr;
  cudaStream_t s = nullptr;
  if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return;
  if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
    cublasDestroy(h);
    return;
  }
  cublasSetStream(h, s);
  void* buf = nullptr;
  if (cudaMalloc(&buf, static_cast<size_t>(3) << 20) == cudaSuccess) {
    char* b = static_cast<char*>(buf);
    const float one = 1.f;
    const float zero = 0.f;
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 512, 512, 128, &one, b, CUDA_R_16F, 512, b + (1 << 20), CUDA_R_16F, 128,
                 &zero, b + (2 << 20), CUDA_R_16F, 512, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 512, 256, 128, &one, b, CUDA_R_32F, 512, b + (1 << 20), CUDA_R_32F, 128,
                 &zero, b + (2 << 20), CUDA_R_32F, 512, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cc_major >= 8) {
      cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 96, 96, 96, &one, b, CUDA_R_16BF, 96, 9216, b + (1 << 20),
                                 CUDA_R_16BF, 96, 9216, &zero, b + (2 << 20), CUDA_R_16BF, 96, 9216, 8,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    cudaStreamSynchronize(s);
    cudaFree(buf);
  }
  cublasDestroy(h);
  cudaStreamDestroy(s);
}

struct CachedAtomAct {
  float* dev = nullptr;
  int32_t tokens = 0;
};

}  // namespace

struct SbpTrunkEngine {
  SbpTrunkModelInfo info{};
  int32_t msa_cap = SBP_TRUNK_DEFAULT_MSA_CAP;
  bool fast = false;
  bool tf32 = false;
  int weight_seg_count = 0;

  cudaStream_t own_stream = nullptr;
  void* cublas_ws = nullptr;
  int32_t* d_bad_flag = nullptr;

  bool has_carrier = false;
  bool in_memory_carrier = false;
  int carrier_seg = -1;
  sbp_trunk::CarrierLayoutSig layout_sig;
  sbp_trunk::SlabPlan slab_plan;
  std::map<std::string, size_t> slot_offsets;
  bool carrier_mask_all_ones = false;
  int32_t carrier_template_total_slots = 0;
  std::vector<int32_t> carrier_template_repeats;
  std::vector<uint8_t> carrier_template_has_geom;
  uint64_t carrier_alloc_gen = 0;

  bool has_atom_key = false;
  sbp_trunk::AtomCacheKey atom_key{};
  sbp_trunk::LruCache<CachedAtomAct> atom_cache{SBP_TRUNK_DEFAULT_ATOM_CACHE};
  float* d_uncached_atom_act = nullptr;
  int32_t uncached_atom_cap = 0;

  Trunk trunk{};
  bool trunk_ready = false;
  bool trunk_is_dir = false;
  bool dir_msa_dirty = false;
  uint64_t trunk_alloc_gen = 0;

  float* d_pseudo = nullptr;
  float* d_profile = nullptr;
  uint8_t* d_design_mask = nullptr;
  int32_t soft_cap_tokens = 0;
  uint64_t soft_alloc_gen = 0;

  // Persistent optional device snapshots / staging buffers for outputs and device view.
  float* d_saved_prev_pair = nullptr;  // raw bytes: bf16 if saved_prev_pair_dtype == BF16 else f32
  size_t saved_prev_pair_bytes = 0;
  int32_t saved_prev_pair_dtype = SBP_TRUNK_DTYPE_NONE;
  float* d_saved_prev_single = nullptr;
  size_t saved_prev_single_elems = 0;

  float* d_disto_logits = nullptr;
  size_t disto_logits_elems = 0;
  bool disto_valid = false;

  float* d_f32_pair_stage = nullptr;
  size_t f32_pair_stage_elems = 0;

  cudaGraphExec_t trunk_graph = nullptr;
  bool graph_valid = false;
  uint64_t full_scratch_release_gen = 0;
  std::vector<std::pair<std::string, void*>> graph_scratch_ptrs;
  sbp_trunk::GraphKey graph_key{};

  uint64_t run_generation = 0;
  bool has_last_view = false;
  SbpTrunkDeviceView last_view{};

  void bindStream(void* user_stream) {
    STREAM = user_stream ? static_cast<cudaStream_t>(user_stream) : own_stream;
    CB(cublasSetStream(H, STREAM));
  }

  void destroyGraph() {
    if (trunk_graph) {
      cudaGraphExecDestroy(trunk_graph);
      trunk_graph = nullptr;
    }
    graph_valid = false;
    graph_scratch_ptrs.clear();
  }

  bool scratchMatchesGraph() const {
    for (const auto& kv : graph_scratch_ptrs) {
      auto it = SCRATCH.find(kv.first);
      if (it == SCRATCH.end() || it->second.first != kv.second) return false;
    }
    return true;
  }

  void snapshotGraphScratch() {
    graph_scratch_ptrs.clear();
    graph_scratch_ptrs.reserve(SCRATCH_ASKED.size());
    for (const auto& kv : SCRATCH_ASKED) {
      auto it = SCRATCH.find(kv.first);
      if (it != SCRATCH.end() && it->second.first != nullptr) {
        graph_scratch_ptrs.emplace_back(kv.first, it->second.first);
      }
    }
  }

  void clearAtomCache() {
    atom_cache.clear([](CachedAtomAct& item) {
      if (item.dev) {
        lfFree(item.dev);
        item.dev = nullptr;
        ++MEM_GEN;
      }
    });
  }

  void releaseTrunk() {
    if (trunk_ready) {
      if (!trunk_is_dir && trunk.prevPair) {
        lfFree(trunk.prevPair);
        trunk.prevPair = nullptr;
        ++MEM_GEN;
      }
      freeTrunk(trunk);
      trunk_ready = false;
      trunk_is_dir = false;
      dir_msa_dirty = false;
      ++trunk_alloc_gen;
    }
    has_last_view = false;
    disto_valid = false;
    saved_prev_pair_dtype = SBP_TRUNK_DTYPE_NONE;
  }

  void unloadCarrier() {
    destroyGraph();
    releaseTrunk();
    if (has_carrier && carrier_seg >= weight_seg_count && carrier_seg < static_cast<int>(M.segs.size())) {
      forgetEntries(M.unload(carrier_seg));
      M.segs.resize(static_cast<size_t>(weight_seg_count));
      ++carrier_alloc_gen;
    }
    has_carrier = false;
    in_memory_carrier = false;
    carrier_seg = -1;
    layout_sig = {};
    slab_plan = {};
    slot_offsets.clear();
    carrier_template_repeats.clear();
    carrier_template_has_geom.clear();
    has_atom_key = false;
    CHIRALITY = Chirality{};
  }

  int32_t ensureDeviceFloat(float*& ptr, size_t& cap, size_t need, const char* what) {
    if (need <= cap && ptr != nullptr) return SBP_TRUNK_OK;
    if (ptr) {
      TRY_CUDA(lfFree(ptr), what);
      ptr = nullptr;
      cap = 0;
      ++MEM_GEN;
    }
    size_t alloc_elems = std::max<size_t>(need, 1);
    TRY_CUDA(devMalloc(&ptr, alloc_elems * sizeof(float)), what);
    cap = alloc_elems;
    return SBP_TRUNK_OK;
  }

  int32_t ensureDeviceBytes(float*& ptr, size_t& cap_bytes, size_t need_bytes, const char* what) {
    if (need_bytes <= cap_bytes && ptr != nullptr) return SBP_TRUNK_OK;
    if (ptr) {
      TRY_CUDA(lfFree(ptr), what);
      ptr = nullptr;
      cap_bytes = 0;
      ++MEM_GEN;
    }
    size_t alloc_bytes = std::max<size_t>(need_bytes, 4);
    TRY_CUDA(devMalloc(&ptr, alloc_bytes), what);
    cap_bytes = alloc_bytes;
    return SBP_TRUNK_OK;
  }

  int32_t ensureSoftBuffers(int32_t tokens) {
    if (tokens <= soft_cap_tokens && d_pseudo && d_profile && d_design_mask) return SBP_TRUNK_OK;
    destroyGraph();
    if (d_pseudo) { lfFree(d_pseudo); d_pseudo = nullptr; }
    if (d_profile) { lfFree(d_profile); d_profile = nullptr; }
    if (d_design_mask) { lfFree(d_design_mask); d_design_mask = nullptr; }
    soft_cap_tokens = 0;
    const size_t n = static_cast<size_t>(tokens);
    TRY_CUDA(devMalloc(&d_pseudo, n * SBP_TRUNK_RESTYPE_WIDTH * sizeof(float)), "alloc soft pseudo_seq");
    TRY_CUDA(devMalloc(&d_profile, n * SBP_TRUNK_RESTYPE_WIDTH * sizeof(float)), "alloc soft profile_seq");
    TRY_CUDA(devMalloc(&d_design_mask, n * sizeof(uint8_t)), "alloc soft design_mask");
    soft_cap_tokens = tokens;
    ++soft_alloc_gen;
    return SBP_TRUNK_OK;
  }

  int32_t ensureInMemoryTrunk(int32_t tokens, int32_t msa_rows) {
    Trunk probe{};
    probe.n = tokens;
    probe.C = info.pair_channels;
    const bool want_p16 = fast && info.precision != SBP_TRUNK_PREC_FP16_PAIR32 && pair16Eligible(probe);
    const size_t pairs = static_cast<size_t>(tokens) * tokens;
    const bool want_in_place = shortPair(pairs, info.pair_channels);
    if (trunk_ready && !trunk_is_dir && trunk.n == tokens && trunk.S == msa_rows && trunk.p16 == want_p16 &&
        trunk.inPlaceRecycle == want_in_place) {
      trunk.seqMask = const_cast<float*>(Fdev("batch.seqMask"));
      outerMaskK<<<blocks(pairs), 256, 0, STREAM>>>(trunk.seqMask, trunk.pairMask, tokens);
      TRY_CUDA(cudaPeekAtLastError(), "outerMaskK");
      return SBP_TRUNK_OK;
    }
    destroyGraph();
    releaseTrunk();
    Trunk t{};
    t.n = tokens;
    t.P = msa_rows;
    t.S = msa_rows;
    t.Smax = msa_rows;
    t.C = info.pair_channels;
    t.Cs = info.single_channels;
    t.Cm = info.msa_channels;
    t.F = info.target_feat_width;
    t.drawMode = "prefix";
    t.drawn = false;
    t.slot = false;
    t.native = false;
    t.mcOn = false;
    t.swap = M.flag("trunk.dialect.swapTransposedBias");
    t.divide = M.flag("trunk.dialect.triangleMulDivideByLength");
    t.p16 = want_p16;
    t.inPlaceRecycle = want_in_place;
    const size_t pair_bytes = pairs * static_cast<size_t>(t.C) * (t.p16 ? 2u : 4u);
    const size_t single_bytes = static_cast<size_t>(t.n) * static_cast<size_t>(t.Cs) * sizeof(float);
    const size_t msa_cells = static_cast<size_t>(t.S) * static_cast<size_t>(t.n);
    TRY_CUDA(devMalloc(&t.pair, std::max<size_t>(pair_bytes, 4)), "alloc trunk.pair");
    if (!t.inPlaceRecycle) {
      TRY_CUDA(devMalloc(&t.prevPair, std::max<size_t>(pair_bytes, 4)), "alloc trunk.prevPair");
    }
    TRY_CUDA(devMalloc(&t.single, std::max<size_t>(single_bytes, 4)), "alloc trunk.single");
    TRY_CUDA(devMalloc(&t.prevSingle, std::max<size_t>(single_bytes, 4)), "alloc trunk.prevSingle");
    TRY_CUDA(devMalloc(&t.msa, std::max<size_t>(msa_cells * static_cast<size_t>(t.Cm) * sizeof(float), 4)),
             "alloc trunk.msa");
    TRY_CUDA(devMalloc(&t.targetFeat, std::max<size_t>(static_cast<size_t>(t.n) * t.F * sizeof(float), 4)),
             "alloc trunk.targetFeat");
    TRY_CUDA(devMalloc(&t.pairMask, std::max<size_t>(pairs * sizeof(float), 4)), "alloc trunk.pairMask");
    TRY_CUDA(devMalloc(&t.msaRows, std::max<size_t>(msa_cells * sizeof(int32_t), 4)), "alloc trunk.msaRows");
    TRY_CUDA(devMalloc(&t.deletion, std::max<size_t>(msa_cells * sizeof(float), 4)), "alloc trunk.deletion");
    TRY_CUDA(devMalloc(&t.msaMask, std::max<size_t>(msa_cells * sizeof(float), 4)), "alloc trunk.msaMask");
    TRY_CUDA(devMalloc(&t.queryDrawn, sizeof(int32_t)), "alloc trunk.queryDrawn");
    const int32_t qd = 1;
    TRY_CUDA(cudaMemcpyAsync(t.queryDrawn, &qd, sizeof(int32_t), cudaMemcpyHostToDevice, STREAM), "init queryDrawn");
    TRY_CUDA(cudaEventCreateWithFlags(&t.drawDone, cudaEventDisableTiming), "create drawDone event");
    t.seqMask = const_cast<float*>(Fdev("batch.seqMask"));
    outerMaskK<<<blocks(pairs), 256, 0, STREAM>>>(t.seqMask, t.pairMask, tokens);
    TRY_CUDA(cudaPeekAtLastError(), "outerMaskK");
    trunk = t;
    trunk_ready = true;
    trunk_is_dir = false;
    ++trunk_alloc_gen;
    return SBP_TRUNK_OK;
  }

  int32_t setMeta(const std::string& name, double value) {
    Entry e{};
    e.kind = 'm';
    e.value = value;
    e.seg = carrier_seg;
    M.index[name] = e;
    return SBP_TRUNK_OK;
  }

  int32_t resolveAtomTokenAct(const float*& out_dev, bool& cache_hit) {
    cache_hit = false;
    const int32_t n = trunk.n;
    const size_t elems = static_cast<size_t>(n) * SBP_TRUNK_ATOM_ACT_WIDTH;
    if (has_atom_key && atom_cache.capacity() > 0) {
      if (CachedAtomAct* hit = atom_cache.find(atom_key)) {
        out_dev = hit->dev;
        cache_hit = true;
        return SBP_TRUNK_OK;
      }
    }
    const bool prev_tf32 = F32_TF32;
    F32_TF32 = false;  // match af3/src/af3.cu:425 (atom encoder runs in full FP32)
    EncoderOut enc = atomEncoder("targetFeat.encoder", "targetFeat.reference", nullptr, nullptr, nullptr);
    F32_TF32 = prev_tf32;
    if (enc.perToken != SBP_TRUNK_ATOM_ACT_WIDTH) {
      return fail(SBP_TRUNK_ERR_BUNDLE, "unexpected targetFeat atom encoder width");
    }
    if (has_atom_key && atom_cache.capacity() > 0) {
      float* dst = nullptr;
      TRY_CUDA(devMalloc(&dst, elems * sizeof(float)), "alloc cached atom_token_act");
      TRY_CUDA(cudaMemcpyAsync(dst, enc.tokenAct, elems * sizeof(float), cudaMemcpyDeviceToDevice, STREAM),
               "copy cached atom_token_act");
      atom_cache.put(atom_key, CachedAtomAct{dst, n}, [](CachedAtomAct& evicted) {
        if (evicted.dev) {
          lfFree(evicted.dev);
          evicted.dev = nullptr;
          ++MEM_GEN;
        }
      });
      out_dev = dst;
    } else {
      size_t cap = static_cast<size_t>(uncached_atom_cap) * SBP_TRUNK_ATOM_ACT_WIDTH;
      if (n > uncached_atom_cap || !d_uncached_atom_act) {
        int32_t rc = ensureDeviceFloat(d_uncached_atom_act, cap, elems, "alloc atom_token_act");
        if (rc != SBP_TRUNK_OK) return rc;
        uncached_atom_cap = n;
      }
      TRY_CUDA(cudaMemcpyAsync(d_uncached_atom_act, enc.tokenAct, elems * sizeof(float), cudaMemcpyDeviceToDevice,
                               STREAM),
               "copy atom_token_act");
      out_dev = d_uncached_atom_act;
    }
    if (shortPair(static_cast<size_t>(n) * static_cast<size_t>(n), info.pair_channels)) {
      releaseScratch({"targetFeat.encoder.", "enc.", "apl."});
    }
    return SBP_TRUNK_OK;
  }

  int32_t exportPairTensor(const float* src_raw, bool src_is_bf16, float* dst, int32_t mem_space, size_t elems,
                           bool check_finite, int32_t* bad_flag) {
    if (!dst) return SBP_TRUNK_OK;
    float* f32_dev = nullptr;
    if (mem_space == SBP_TRUNK_MEM_DEVICE) {
      if (src_is_bf16) {
        const size_t work = (elems & 3u) == 0 ? (elems >> 2) : elems;
        fromBf16K<<<blocks(work), 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(src_raw), dst, elems);
        TRY_CUDA(cudaPeekAtLastError(), "fromBf16K(pair)");
      } else {
        TRY_CUDA(cudaMemcpyAsync(dst, src_raw, elems * sizeof(float), cudaMemcpyDeviceToDevice, STREAM), "copy pair");
      }
      f32_dev = dst;
    } else {
      if (src_is_bf16) {
        int32_t rc = ensureDeviceFloat(d_f32_pair_stage, f32_pair_stage_elems, elems, "alloc f32 pair stage");
        if (rc != SBP_TRUNK_OK) return rc;
        const size_t work = (elems & 3u) == 0 ? (elems >> 2) : elems;
        fromBf16K<<<blocks(work), 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(src_raw), d_f32_pair_stage,
                                                    elems);
        TRY_CUDA(cudaPeekAtLastError(), "fromBf16K(pair stage)");
        f32_dev = d_f32_pair_stage;
      } else {
        f32_dev = const_cast<float*>(src_raw);
      }
      if (check_finite) {
        sbpCheckFiniteK<<<blocks(elems), 256, 0, STREAM>>>(f32_dev, elems, bad_flag);
        TRY_CUDA(cudaPeekAtLastError(), "sbpCheckFiniteK(pair)");
      }
      TRY_CUDA(cudaMemcpyAsync(dst, f32_dev, elems * sizeof(float), cudaMemcpyDeviceToHost, STREAM), "download pair");
      return SBP_TRUNK_OK;
    }
    if (check_finite) {
      sbpCheckFiniteK<<<blocks(elems), 256, 0, STREAM>>>(f32_dev, elems, bad_flag);
      TRY_CUDA(cudaPeekAtLastError(), "sbpCheckFiniteK(pair)");
    }
    return SBP_TRUNK_OK;
  }

  int32_t exportFloatTensor(const float* src_dev, float* dst, int32_t mem_space, size_t elems, bool check_finite,
                            int32_t* bad_flag, const char* label) {
    if (!dst) return SBP_TRUNK_OK;
    if (check_finite) {
      sbpCheckFiniteK<<<blocks(elems), 256, 0, STREAM>>>(src_dev, elems, bad_flag);
      TRY_CUDA(cudaPeekAtLastError(), label);
    }
    if (mem_space == SBP_TRUNK_MEM_DEVICE) {
      if (dst != src_dev) {
        TRY_CUDA(cudaMemcpyAsync(dst, src_dev, elems * sizeof(float), cudaMemcpyDeviceToDevice, STREAM), label);
      }
    } else {
      TRY_CUDA(cudaMemcpyAsync(dst, src_dev, elems * sizeof(float), cudaMemcpyDeviceToHost, STREAM), label);
    }
    return SBP_TRUNK_OK;
  }

  void teardownAll() {
    cudaDeviceSynchronize();
    unloadCarrier();
    clearAtomCache();
    auto freePtr = [](auto*& p) {
      if (p) {
        lfFree(p);
        p = nullptr;
        ++MEM_GEN;
      }
    };
    freePtr(d_uncached_atom_act);
    uncached_atom_cap = 0;
    freePtr(d_pseudo);
    freePtr(d_profile);
    freePtr(d_design_mask);
    soft_cap_tokens = 0;
    freePtr(d_saved_prev_pair);
    saved_prev_pair_bytes = 0;
    freePtr(d_saved_prev_single);
    saved_prev_single_elems = 0;
    freePtr(d_disto_logits);
    disto_logits_elems = 0;
    freePtr(d_f32_pair_stage);
    f32_pair_stage_elems = 0;
    freePtr(d_bad_flag);

    forgetDerivedWeights();
    for (int s = static_cast<int>(M.segs.size()) - 1; s >= 0; --s) {
      forgetEntries(M.unload(s));
    }
    M.segs.clear();
    M.index.clear();
    WF.clear();
    WH.clear();
    WLEN.clear();
    IDEV.clear();
    WH_AT.clear();
    WH_MIRROR.clear();
    WH_POOL.clear();
    CONCAT.clear();
    CONCAT_FREE.clear();
    CONCAT_POOL.clear();
    releaseScratch();
    trimPool();
    pages::trim();
    ROOM_ANSWERED.clear();
    LEVERS.clear();
    SCRATCH_ASKED.clear();
    SHARED_SLOT.clear();
    SLOT_CAPTURED.clear();
    SLOT_FAMILIES.clear();
    SLOT_MOST.clear();

    if (H) {
      cublasDestroy(H);
      H = nullptr;
    }
    if (cublas_ws) {
      cudaFree(cublas_ws);
      cublas_ws = nullptr;
    }
    if (own_stream) {
      cudaStreamDestroy(own_stream);
      own_stream = nullptr;
    }
    STREAM = cudaStreamPerThread;
  }
};

extern "C" {

SBP_TRUNK_API uint32_t sbp_trunk_abi_version(void) { return SBP_TRUNK_ABI_VERSION; }

SBP_TRUNK_API const char* sbp_trunk_last_error(void) { return g_last_error.c_str(); }

SBP_TRUNK_API int32_t sbp_trunk_create(const SbpTrunkConfig* config, SbpTrunkEngine** out_engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!out_engine) return fail(SBP_TRUNK_ERR_INVALID_ARG, "out_engine is null");
  *out_engine = nullptr;
  std::string err;
  if (!sbp_trunk::validateConfig(config, err)) return fail(SBP_TRUNK_ERR_INVALID_ARG, err);
  if (g_active_engine != nullptr) {
    return fail(SBP_TRUNK_ERR_STATE,
                "an SbpTrunkEngine instance is already active in this process; share it across states or destroy it first");
  }

  const bool fast = (config->precision == SBP_TRUNK_PREC_FP16_BF16 || config->precision == SBP_TRUNK_PREC_FAST_FP8 ||
                     config->precision == SBP_TRUNK_PREC_FP16_PAIR32);
  const bool want_no_fp8 = (config->precision != SBP_TRUNK_PREC_FAST_FP8);
  if (fast && g_fp8_latched && g_fp8_latched_no_fp8 != want_no_fp8) {
    return fail(SBP_TRUNK_ERR_STATE,
                std::string("upstream colabfold-cuda latches fp8Tensor() once per process (currently ") +
                    (g_fp8_latched_no_fp8 ? "disabled" : "enabled") +
                    "); start a fresh process to switch between FP16_BF16 and FAST_FP8");
  }

  const std::string bundle_dir(config->bundle_dir);
  const std::string manifest_path = bundle_dir + "/manifest.json";
  std::ifstream mf(manifest_path);
  if (!mf) {
    return fail(SBP_TRUNK_ERR_BUNDLE,
                "cannot open " + manifest_path + " (export an FP32 AF3 bundle with cuda/export_weights.py)");
  }
  std::string manifest_text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
  if (manifest_text.empty()) {
    return fail(SBP_TRUNK_ERR_BUNDLE, manifest_path + " is empty");
  }

  try {
    Json manifest = Json::parse(manifest_text);
    const Json* model = manifest.get("model");
    const Json* name = model ? model->get("name") : nullptr;
    if (!name || name->t != Json::STR) {
      return fail(SBP_TRUNK_ERR_BUNDLE, manifest_path + " missing string model.name");
    }
    const std::string canonical = lf::weights::dialectNamed(name->str).t->name;
    if (canonical != "alphafold3") {
      return fail(SBP_TRUNK_ERR_BUNDLE,
                  "bundle dialect resolved to '" + canonical + "', expected 'alphafold3'");
    }
  } catch (const std::exception& ex) {
    return fail(SBP_TRUNK_ERR_BUNDLE, ex.what());
  }

  int device_id = config->device_id;
  if (device_id >= 0) {
    TRY_CUDA(cudaSetDevice(device_id), "cudaSetDevice");
  } else {
    TRY_CUDA(cudaGetDevice(&device_id), "cudaGetDevice");
  }
  if (!g_fp8_latched) {
    processSettingsHeld().noFp8 = want_no_fp8;
  }

  int cc_major = 0, cc_minor = 0;
  TRY_CUDA(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device_id), "query cc major");
  TRY_CUDA(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, device_id), "query cc minor");

  auto eng = std::make_unique<SbpTrunkEngine>();
  eng->fast = fast;
  eng->tf32 = (config->precision != SBP_TRUNK_PREC_FP32);
  eng->msa_cap = config->msa_cap > 0 ? config->msa_cap : SBP_TRUNK_DEFAULT_MSA_CAP;
  const size_t cache_cap = config->atom_cache_capacity < 0
                               ? static_cast<size_t>(SBP_TRUNK_DEFAULT_ATOM_CACHE)
                               : static_cast<size_t>(config->atom_cache_capacity);
  eng->atom_cache = sbp_trunk::LruCache<CachedAtomAct>(cache_cap);

  SHORT_PAIR_TIMES = 18;
  SHORT_PAIR_SHARE = 1;
  SHORT_PAIR_ROOM = 0;
  SHORT_PAIR_OWN = 0;
  MEM_RESERVE = static_cast<size_t>(1) << 30;
  SHARED_FAMILIES = {"tri.", "grid.", "tr.", "msaatt.", "opm.", "st.", "emb.", "p16.", "tmpl."};
  SHARED_NESTED = {{"tmpl.", "tri."}, {"tmpl.", "grid."}, {"tmpl.", "tr."},    {"tmpl.", "p16."},
                   {"emb.", "p16."},  {"msaatt.", "tr."}, {"msaatt.", "opm."}, {"st.", "tr."}};
  STAGES = false;
  ATOM_HALF = false;
  F32_TF32 = eng->tf32;
  TRUNK_PAIR16 = false;
  DIFF_PAIR16 = false;

  if (config->memory_budget_gb > 0.0 && MEM_BALLAST == 0) {
    memBudget(static_cast<size_t>(config->memory_budget_gb * 1e9));
  }

  TRY_CUDA(cudaStreamCreateWithFlags(&eng->own_stream, cudaStreamNonBlocking), "create engine stream");
  STREAM = eng->own_stream;
  TRY_CUBLAS(cublasCreate(&H), "cublasCreate");
  TRY_CUBLAS(cublasSetStream(H, STREAM), "cublasSetStream");
  if (cudaMalloc(&eng->cublas_ws, static_cast<size_t>(64) << 20) != cudaSuccess) {
    eng->teardownAll();
    return fail(SBP_TRUNK_ERR_OOM, "failed allocating 64 MiB cuBLAS workspace");
  }
  TRY_CUBLAS(cublasSetWorkspace(H, eng->cublas_ws, static_cast<size_t>(64) << 20), "cublasSetWorkspace");
  if (devMalloc(&eng->d_bad_flag, sizeof(int32_t)) != cudaSuccess) {
    eng->teardownAll();
    return fail(SBP_TRUNK_ERR_OOM, "failed allocating device finiteness flag");
  }

  // Load ONLY trunk + targetFeat (atom encoder) weights; skip diffusion/confidence/atomReference.
  try {
    M.loadBundle(bundle_dir, "", [](const std::map<std::string, std::vector<long long>>& shapes) {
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
    return fail(SBP_TRUNK_ERR_BUNDLE, ex.what());
  }

  eng->weight_seg_count = static_cast<int>(M.segs.size());
  if (eng->weight_seg_count != 1) {
    eng->teardownAll();
    return fail(SBP_TRUNK_ERR_BUNDLE, "expected single weight segment after loadBundle");
  }
  M.upload(0);
  if (eng->fast && config->warm_half_weights != 0) {
    warmSegmentHalf(0);
  }
  if (config->warm_cublas != 0) {
    warmupCublas(cc_major);
  }
  TRY_CUDA(cudaStreamSynchronize(STREAM), "synchronize weight init");

  // Confirm stock AF3 architectural invariants.
  if (M.flag("trunk.dialect.recycleFromInit") || M.flag("trunk.dialect.pairInitFromSingle") ||
      M.flag("trunk.dialect.msaDoubleAddPair") || M.flag("trunk.dialect.chaiMsaFeatures") ||
      M.flag("trunk.dialect.chaiTokenEmbedding") || M.flag("trunk.dialect.targetFeatAtomOnly") ||
      M.flag("trunk.dialect.structuralTokens") || M.flag("trunk.dialect.pairMixer") ||
      M.flag("trunk.template.fused")) {
    eng->teardownAll();
    return fail(SBP_TRUNK_ERR_BUNDLE, "loaded weights carry non-stock-AF3 dialect flags");
  }

  const int C = static_cast<int>(M.meta("trunk.embedder.pairChannels"));
  const int Cs = static_cast<int>(M.meta("trunk.embedder.singleChannels"));
  const int Cm = static_cast<int>(M.meta("trunk.embedder.msaChannels"));
  const int F = static_cast<int>(M.meta("trunk.embedder.targetFeatWidth"));
  const int bins = static_cast<int>(M.meta("trunk.distogram.bins"));
  const int Ct = static_cast<int>(M.meta("trunk.template.channels"));
  const int msa_width = static_cast<int>(M.len("trunk.embedder.msaActivations") / static_cast<size_t>(Cm));
  if (F != SBP_TRUNK_TARGET_FEAT_WIDTH || msa_width != 34) {
    eng->teardownAll();
    return fail(SBP_TRUNK_ERR_BUNDLE,
                "unexpected stock AF3 widths: targetFeatWidth=" + std::to_string(F) +
                    ", msaWidth=" + std::to_string(msa_width));
  }
  int msa_blocks = 0;
  while (M.has("trunk.msaBlocks." + std::to_string(msa_blocks) + ".pairChannels")) ++msa_blocks;
  int pf_blocks = 0;
  while (M.has("trunk.pairformerBlocks." + std::to_string(pf_blocks) + ".singleChannels")) ++pf_blocks;
  int tmpl_blocks = 0;
  while (M.has("trunk.template.blocks." + std::to_string(tmpl_blocks) + ".pairTransition.transition1")) ++tmpl_blocks;

  setAdaMode(false);
  FOLD_CACHE_BYTES = familyCacheBytes();

  bool fp8_on = false;
  if (eng->fast) {
    g_fp8_latched = true;
    g_fp8_latched_no_fp8 = want_no_fp8;
    fp8_on = fp8Tensor();
  }

  eng->info.pair_channels = C;
  eng->info.single_channels = Cs;
  eng->info.msa_channels = Cm;
  eng->info.target_feat_width = F;
  eng->info.distogram_bins = bins;
  eng->info.msa_blocks = msa_blocks;
  eng->info.pairformer_blocks = pf_blocks;
  eng->info.template_blocks = tmpl_blocks;
  eng->info.template_channels = Ct;
  eng->info.precision = config->precision;
  eng->info.device_id = device_id;
  eng->info.compute_capability = cc_major * 10 + cc_minor;
  eng->info.fp8_enabled = fp8_on ? 1u : 0u;
  eng->info.weight_device_bytes = static_cast<uint64_t>(M.segs[0].deviceBytes);

  g_active_engine = eng.release();
  *out_engine = g_active_engine;
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API void sbp_trunk_destroy(SbpTrunkEngine* engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  if (!engine) return;
  if (engine == g_active_engine) {
    engine->teardownAll();
    delete engine;
    g_active_engine = nullptr;
  }
}

SBP_TRUNK_API int32_t sbp_trunk_model_info(const SbpTrunkEngine* engine, SbpTrunkModelInfo* out_info) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  if (!out_info) return fail(SBP_TRUNK_ERR_INVALID_ARG, "out_info is null");
  *out_info = engine->info;
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API int32_t sbp_trunk_set_carrier(SbpTrunkEngine* engine, const SbpTrunkCarrier* carrier) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  std::string err;
  if (!sbp_trunk::validateCarrier(carrier, engine->msa_cap, err)) {
    return fail(SBP_TRUNK_ERR_INVALID_ARG, err);
  }
  const int32_t expected_tmpl_bins =
      static_cast<int32_t>(M.len("trunk.template.templatePairEmbedding0") / static_cast<size_t>(engine->info.template_channels));
  for (int32_t k = 0; k < carrier->template_pass_count; ++k) {
    if (carrier->template_passes[k].has_geometry != 0 &&
        carrier->template_passes[k].distogram_bins != expected_tmpl_bins) {
      return fail(SBP_TRUNK_ERR_INVALID_ARG,
                  "template_passes[" + std::to_string(k) + "].distogram_bins (" +
                      std::to_string(carrier->template_passes[k].distogram_bins) + ") does not match model (" +
                      std::to_string(expected_tmpl_bins) + ")");
    }
  }

  TRY_CUDA(cudaSetDevice(engine->info.device_id), "cudaSetDevice");
  engine->bindStream(carrier->stream);

  const sbp_trunk::CarrierLayoutSig sig = sbp_trunk::layoutSigOf(*carrier);
  const bool reuse_slab = engine->has_carrier && engine->in_memory_carrier && (engine->layout_sig == sig);
  if (!reuse_slab) {
    engine->unloadCarrier();
    sbp_trunk::SlabPlan plan = sbp_trunk::buildCarrierSlabPlan(sig);
    Segment sg{nullptr, 0, nullptr};
    sg.deviceBytes = std::max<size_t>(plan.totalBytes(), 16u);
    TRY_CUDA(devMalloc(&sg.device, sg.deviceBytes), "alloc carrier device slab");
    const int seg_id = static_cast<int>(M.segs.size());
    M.segs.push_back(std::move(sg));
    engine->carrier_seg = seg_id;
    engine->layout_sig = sig;
    engine->slab_plan = std::move(plan);
    engine->slot_offsets.clear();
    for (const auto& slot : engine->slab_plan.slots) {
      Entry e{};
      e.kind = 't';
      e.length = slot.words;
      e.seg = seg_id;
      e.devOffset = slot.word_offset;
      M.index[slot.name] = e;
      if (!slot.alias.empty()) M.index[slot.alias] = e;
      engine->slot_offsets[slot.name] = slot.word_offset;
    }
    engine->has_carrier = true;
    engine->in_memory_carrier = true;
    ++engine->carrier_alloc_gen;
  }

  // Update carrier scalar metadata entries.
  engine->setMeta("batch.tokens", carrier->tokens);
  engine->setMeta("batch.dense", carrier->dense);
  engine->setMeta("batch.subsets", carrier->subsets);
  engine->setMeta("batch.sequences", carrier->msa_rows);
  engine->setMeta("batch.shape.tokens", carrier->tokens);
  engine->setMeta("batch.shape.dense", carrier->dense);
  engine->setMeta("batch.shape.subsets", carrier->subsets);
  engine->setMeta("batch.shape.queries", carrier->queries);
  engine->setMeta("batch.shape.keys", carrier->keys);
  engine->setMeta("template.passes", carrier->template_pass_count);
  engine->setMeta("template.templates", carrier->template_total_slots);
  engine->setMeta("template.featureWidth", 0);
  engine->setMeta("template.outerResidual", 0);
  engine->carrier_template_total_slots = carrier->template_total_slots;
  engine->carrier_template_repeats.resize(static_cast<size_t>(carrier->template_pass_count));
  engine->carrier_template_has_geom.resize(static_cast<size_t>(carrier->template_pass_count));
  for (int32_t k = 0; k < carrier->template_pass_count; ++k) {
    const std::string pre = "template." + std::to_string(k) + ".";
    engine->setMeta(pre + "repeat", carrier->template_passes[k].repeat);
    engine->carrier_template_repeats[static_cast<size_t>(k)] = carrier->template_passes[k].repeat;
    engine->carrier_template_has_geom[static_cast<size_t>(k)] =
        carrier->template_passes[k].has_geometry != 0 ? 1u : 0u;
    if (carrier->template_passes[k].has_geometry != 0) {
      engine->setMeta(pre + "distogramBins", carrier->template_passes[k].distogram_bins);
    }
  }

  float* slab = M.segs[engine->carrier_seg].device;
  const cudaMemcpyKind kind = copyKindToDevice(carrier->memory_space);
  const size_t n = static_cast<size_t>(carrier->tokens);
  const size_t atoms = n * static_cast<size_t>(carrier->dense);
  const size_t q_rows = static_cast<size_t>(carrier->subsets) * static_cast<size_t>(carrier->queries);
  const size_t k_rows = static_cast<size_t>(carrier->subsets) * static_cast<size_t>(carrier->keys);
  const size_t pairs = n * n;
  auto copySlot = [&](const char* name, const void* src, size_t words) -> int32_t {
    const size_t off = engine->slot_offsets.at(name);
    TRY_CUDA(cudaMemcpyAsync(slab + off, src, words * 4u, kind, STREAM), name);
    return SBP_TRUNK_OK;
  };

  int32_t rc = SBP_TRUNK_OK;
  if ((rc = copySlot("batch.aatype", carrier->aatype, n)) != 0 ||
      (rc = copySlot("batch.profile", carrier->profile, n * SBP_TRUNK_RESTYPE_WIDTH)) != 0 ||
      (rc = copySlot("batch.deletionMean", carrier->deletion_mean, n)) != 0 ||
      (rc = copySlot("batch.features.residueIndex", carrier->residue_index, n)) != 0 ||
      (rc = copySlot("batch.features.tokenIndex", carrier->token_index, n)) != 0 ||
      (rc = copySlot("batch.features.asymId", carrier->asym_id, n)) != 0 ||
      (rc = copySlot("batch.features.entityId", carrier->entity_id, n)) != 0 ||
      (rc = copySlot("batch.features.symId", carrier->sym_id, n)) != 0 ||
      (rc = copySlot("batch.seqMask", carrier->seq_mask, n)) != 0 ||
      (carrier->bond_matrix && (rc = copySlot("batch.bondMatrix", carrier->bond_matrix, pairs)) != 0) ||
      (rc = copySlot("batch.refPos", carrier->ref_pos, atoms * 3u)) != 0 ||
      (rc = copySlot("batch.refMask", carrier->ref_mask, atoms)) != 0 ||
      (rc = copySlot("batch.refElement", carrier->ref_element, atoms)) != 0 ||
      (rc = copySlot("batch.refCharge", carrier->ref_charge, atoms)) != 0 ||
      (rc = copySlot("batch.refAtomNameChars", carrier->ref_atom_name_chars, atoms * 4u)) != 0 ||
      (rc = copySlot("batch.refSpaceUid", carrier->ref_space_uid, atoms)) != 0 ||
      (rc = copySlot("batch.tokenAtomsToQueries.indices", carrier->token_atoms_to_queries.indices, q_rows)) != 0 ||
      (rc = copySlot("batch.tokenAtomsToQueries.mask", carrier->token_atoms_to_queries.mask, q_rows)) != 0 ||
      (rc = copySlot("batch.queriesToKeys.indices", carrier->queries_to_keys.indices, k_rows)) != 0 ||
      (rc = copySlot("batch.queriesToKeys.mask", carrier->queries_to_keys.mask, k_rows)) != 0 ||
      (rc = copySlot("batch.queriesToTokenAtoms.indices", carrier->queries_to_token_atoms.indices, atoms)) != 0 ||
      (rc = copySlot("batch.queriesToTokenAtoms.mask", carrier->queries_to_token_atoms.mask, atoms)) != 0 ||
      (rc = copySlot("batch.tokensToQueries.indices", carrier->tokens_to_queries.indices, q_rows)) != 0 ||
      (rc = copySlot("batch.tokensToQueries.mask", carrier->tokens_to_queries.mask, q_rows)) != 0 ||
      (rc = copySlot("batch.tokensToKeys.indices", carrier->tokens_to_keys.indices, k_rows)) != 0 ||
      (rc = copySlot("batch.tokensToKeys.mask", carrier->tokens_to_keys.mask, k_rows)) != 0) {
    return rc;
  }
  for (int32_t k = 0; k < carrier->template_pass_count; ++k) {
    const SbpTrunkTemplatePass& tp = carrier->template_passes[k];
    const std::string pre = "template." + std::to_string(k) + ".";
    if ((rc = copySlot((pre + "aatype").c_str(), tp.aatype, n)) != 0) return rc;
    if (tp.has_geometry != 0) {
      if ((rc = copySlot((pre + "distogramBin").c_str(), tp.distogram_bin, pairs)) != 0 ||
          (rc = copySlot((pre + "pseudoBetaMask2d").c_str(), tp.pseudo_beta_mask_2d, pairs)) != 0 ||
          (rc = copySlot((pre + "unitVector").c_str(), tp.unit_vector, pairs * 3u)) != 0 ||
          (rc = copySlot((pre + "backboneMask2d").c_str(), tp.backbone_mask_2d, pairs)) != 0) {
        return rc;
      }
    }
  }

  SHORT_PAIR_OWN = 0;
  rc = engine->ensureInMemoryTrunk(carrier->tokens, carrier->msa_rows);
  if (rc != SBP_TRUNK_OK) return rc;

  const size_t msa_cells = static_cast<size_t>(carrier->msa_rows) * n;
  TRY_CUDA(cudaMemcpyAsync(engine->trunk.msaRows, carrier->msa_rows_data, msa_cells * sizeof(int32_t), kind, STREAM),
           "copy msa_rows_data");
  TRY_CUDA(cudaMemcpyAsync(engine->trunk.deletion, carrier->deletion_matrix, msa_cells * sizeof(float), kind, STREAM),
           "copy deletion_matrix");
  TRY_CUDA(cudaMemcpyAsync(engine->trunk.msaMask, carrier->msa_mask, msa_cells * sizeof(float), kind, STREAM),
           "copy msa_mask");

  // Recompute MASK_ALL_ONES from actual seq_mask contents (never assume unpadded).
  bool all_ones = true;
  if (carrier->memory_space == SBP_TRUNK_MEM_HOST) {
    for (size_t i = 0; i < n; ++i) {
      if (!(carrier->seq_mask[i] > 0.f)) {
        all_ones = false;
        break;
      }
    }
  } else {
    std::vector<float> seq_host(n);
    TRY_CUDA(cudaMemcpyAsync(seq_host.data(), carrier->seq_mask, n * sizeof(float), cudaMemcpyDeviceToHost, STREAM),
             "read device seq_mask");
    TRY_CUDA(cudaStreamSynchronize(STREAM), "sync device seq_mask");
    for (size_t i = 0; i < n; ++i) {
      if (!(seq_host[i] > 0.f)) {
        all_ones = false;
        break;
      }
    }
  }
  engine->carrier_mask_all_ones = all_ones;

  if (carrier->has_atom_content_key != 0) {
    engine->atom_key = {carrier->tokens, carrier->dense, carrier->subsets, carrier->queries, carrier->keys, {}};
    std::memcpy(engine->atom_key.digest.data(), carrier->atom_content_key, 32);
    engine->has_atom_key = true;
  } else if (carrier->memory_space == SBP_TRUNK_MEM_HOST && engine->atom_cache.capacity() > 0) {
    engine->atom_key = sbp_trunk::computeHostAtomCacheKey(*carrier);
    engine->has_atom_key = true;
  } else {
    engine->has_atom_key = false;
  }

  engine->has_last_view = false;
  engine->disto_valid = false;
  engine->saved_prev_pair_dtype = SBP_TRUNK_DTYPE_NONE;

  if (carrier->memory_space == SBP_TRUNK_MEM_HOST) {
    // Allow callers to overwrite or free even pinned host staging buffers on return.
    TRY_CUDA(cudaStreamSynchronize(STREAM), "sync host carrier upload");
  }
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API int32_t sbp_trunk_load_carrier_dir(SbpTrunkEngine* engine, const char* model_dir,
                                                 int32_t msa_cap_override) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  if (engine->info.precision == SBP_TRUNK_PREC_FP16_PAIR32) {
    return fail(SBP_TRUNK_ERR_INVALID_ARG, "FP16_PAIR32 requires the in-memory carrier API");
  }
  if (!model_dir || !model_dir[0]) return fail(SBP_TRUNK_ERR_INVALID_ARG, "model_dir must be nonempty");
  const std::string dir(model_dir);
  if (access((dir + "/model.idx").c_str(), R_OK) != 0 || access((dir + "/model.bin").c_str(), R_OK) != 0) {
    return fail(SBP_TRUNK_ERR_IO, "missing readable model.idx / model.bin in " + dir);
  }
  const int cap = msa_cap_override > 0 ? msa_cap_override : engine->msa_cap;
  if (cap <= 0 || cap > engine->msa_cap) {
    return fail(SBP_TRUNK_ERR_INVALID_ARG, "msa_cap_override must be in [1, engine msa_cap]");
  }

  TRY_CUDA(cudaSetDevice(engine->info.device_id), "cudaSetDevice");
  engine->bindStream(nullptr);
  engine->unloadCarrier();

  const int seg_id = static_cast<int>(M.segs.size());
  M.load(dir);
  engine->carrier_seg = seg_id;
  engine->has_carrier = true;
  engine->in_memory_carrier = false;
  ++engine->carrier_alloc_gen;

  const char* required_keys[] = {
      "batch.tokens", "batch.sequences", "batch.shape.tokens", "batch.shape.dense", "batch.shape.subsets",
      "batch.shape.queries", "batch.shape.keys", "batch.aatype", "batch.profile", "batch.deletionMean",
      "batch.seqMask", "batch.features.residueIndex", "batch.features.tokenIndex", "batch.features.asymId",
      "batch.features.entityId", "batch.features.symId", "batch.refPos", "batch.refMask", "batch.refElement",
      "batch.refCharge", "batch.refAtomNameChars", "batch.refSpaceUid", "batch.tokenAtomsToQueries.indices",
      "batch.tokenAtomsToQueries.mask", "batch.queriesToKeys.indices", "batch.queriesToKeys.mask",
      "batch.queriesToTokenAtoms.indices", "batch.queriesToTokenAtoms.mask", "batch.tokensToQueries.indices",
      "batch.tokensToQueries.mask", "batch.tokensToKeys.indices", "batch.tokensToKeys.mask", "template.passes",
      "template.templates"};
  for (const char* k : required_keys) {
    if (!M.has(k)) {
      engine->unloadCarrier();
      return fail(SBP_TRUNK_ERR_IO, "carrier dir missing required entry: " + std::string(k));
    }
  }
  if (!M.has("batch.msaPacked") &&
      !(M.has("batch.msa") && M.has("batch.deletionMatrix") && M.has("batch.msaMask"))) {
    engine->unloadCarrier();
    return fail(SBP_TRUNK_ERR_IO, "carrier dir missing MSA entries (batch.msaPacked or batch.msa/deletionMatrix/msaMask)");
  }

  const float* sm = M.f("batch.seqMask");
  const size_t n = M.len("batch.seqMask");
  bool all_ones = true;
  for (size_t i = 0; i < n; ++i) {
    if (!(sm[i] > 0.f)) {
      all_ones = false;
      break;
    }
  }
  engine->carrier_mask_all_ones = all_ones;

  const int tpasses = static_cast<int>(M.meta("template.passes"));
  engine->carrier_template_total_slots = static_cast<int>(M.meta("template.templates"));
  engine->carrier_template_repeats.resize(static_cast<size_t>(tpasses));
  engine->carrier_template_has_geom.resize(static_cast<size_t>(tpasses));
  for (int k = 0; k < tpasses; ++k) {
    const std::string pre = "template." + std::to_string(k) + ".";
    engine->carrier_template_repeats[static_cast<size_t>(k)] = static_cast<int>(M.meta(pre + "repeat"));
    engine->carrier_template_has_geom[static_cast<size_t>(k)] = M.has(pre + "distogramBin") ? 1u : 0u;
  }

  // Content-hash host atom tensors so directory reloads also benefit safely from atom_cache.
  if (engine->atom_cache.capacity() > 0) {
    SbpTrunkCarrier view{};
    view.tokens = static_cast<int32_t>(M.meta("batch.shape.tokens"));
    view.dense = static_cast<int32_t>(M.meta("batch.shape.dense"));
    view.subsets = static_cast<int32_t>(M.meta("batch.shape.subsets"));
    view.queries = static_cast<int32_t>(M.meta("batch.shape.queries"));
    view.keys = static_cast<int32_t>(M.meta("batch.shape.keys"));
    view.ref_pos = M.f("batch.refPos");
    view.ref_mask = M.f("batch.refMask");
    view.ref_element = M.i("batch.refElement");
    view.ref_charge = M.f("batch.refCharge");
    view.ref_atom_name_chars = M.i("batch.refAtomNameChars");
    view.ref_space_uid = M.i("batch.refSpaceUid");
    view.token_atoms_to_queries = {M.i("batch.tokenAtomsToQueries.indices"), M.f("batch.tokenAtomsToQueries.mask")};
    view.queries_to_keys = {M.i("batch.queriesToKeys.indices"), M.f("batch.queriesToKeys.mask")};
    view.queries_to_token_atoms = {M.i("batch.queriesToTokenAtoms.indices"), M.f("batch.queriesToTokenAtoms.mask")};
    view.tokens_to_queries = {M.i("batch.tokensToQueries.indices"), M.f("batch.tokensToQueries.mask")};
    view.tokens_to_keys = {M.i("batch.tokensToKeys.indices"), M.f("batch.tokensToKeys.mask")};
    engine->atom_key = sbp_trunk::computeHostAtomCacheKey(view);
    engine->has_atom_key = true;
  } else {
    engine->has_atom_key = false;
  }

  M.upload(seg_id);
  SHORT_PAIR_OWN = 0;
  MSA_DRAW = "prefix";
  std::vector<float> zero_tf(n * static_cast<size_t>(engine->info.target_feat_width), 0.f);
  engine->trunk = makeTrunk(zero_tf.data(), cap, engine->fast, nullptr);
  engine->trunk_ready = true;
  engine->trunk_is_dir = true;
  ++engine->trunk_alloc_gen;
  TRY_CUDA(cudaStreamSynchronize(STREAM), "sync directory carrier upload");
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API int32_t sbp_trunk_run(SbpTrunkEngine* engine,
                                    const SbpTrunkSoftSeq* soft_seq,
                                    const SbpTrunkRunOptions* options,
                                    SbpTrunkOutputs* outputs,
                                    SbpTrunkRunStats* stats) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  if (!engine->has_carrier || !engine->trunk_ready) {
    return fail(SBP_TRUNK_ERR_STATE, "no carrier loaded; call sbp_trunk_set_carrier or sbp_trunk_load_carrier_dir first");
  }
  SbpTrunkRunOptions opts{};
  if (options) opts = *options;
  else sbp_trunk_run_options_init(&opts);

  std::string err;
  if (!sbp_trunk::validateSoftSeq(soft_seq, engine->trunk.n, err) ||
      !sbp_trunk::validateRunOptions(opts, engine->in_memory_carrier, err) ||
      !sbp_trunk::validateOutputs(outputs, err)) {
    return fail(SBP_TRUNK_ERR_INVALID_ARG, err);
  }

  const auto t_total0 = std::chrono::steady_clock::now();
  TRY_CUDA(cudaSetDevice(engine->info.device_id), "cudaSetDevice");
  engine->bindStream(opts.stream);
  F32_TF32 = engine->tf32;
  MASK_ALL_ONES = engine->carrier_mask_all_ones;

  Trunk& t = engine->trunk;
  const int n = t.n;
  const int C = t.C;
  const int Cs = t.Cs;
  const int bins = engine->info.distogram_bins;
  const size_t pairs = static_cast<size_t>(n) * n;
  const size_t pair_elems = pairs * static_cast<size_t>(C);
  const size_t pair_bytes = pair_elems * (t.p16 ? 2u : 4u);
  const size_t single_elems = static_cast<size_t>(n) * static_cast<size_t>(Cs);
  const size_t tf_elems = static_cast<size_t>(n) * static_cast<size_t>(t.F);
  const size_t disto_elems = pairs * static_cast<size_t>(bins);

  // Configure per-pass MSA drawing for directory carriers with pool depth P > S.
  if (engine->trunk_is_dir) {
    const char* mode_str = opts.msa_draw_mode == SBP_TRUNK_MSA_SLOT ? "slot"
                         : opts.msa_draw_mode == SBP_TRUNK_MSA_PASS ? "pass"
                                                                    : "prefix";
    t.drawMode = mode_str;
    t.drawSeed = opts.msa_seed;
    const bool want_drawn = (t.P > t.S) && M.has("batch.numMsa") && (opts.msa_draw_mode != SBP_TRUNK_MSA_PREFIX);
    t.drawn = want_drawn;
    t.slot = want_drawn && (opts.msa_draw_mode == SBP_TRUNK_MSA_SLOT);
    if (t.slot && t.slotOcc.empty()) {
      lf::MsaPoolView pool{};
      if (M.has("batch.msaPacked")) {
        pool.packed = M.i("batch.msaPacked");
      } else {
        pool.codes = M.i("batch.msa");
        pool.deletion = M.f("batch.deletionMatrix");
        pool.mask = M.f("batch.msaMask");
      }
      t.slotChains = lf::msaChainIndex(M.i("batch.features.asymId"), static_cast<size_t>(n), t.slotChain);
      t.slotOcc = lf::msaChainOccupancy(pool, t.P, static_cast<size_t>(n), t.slotChain, t.slotChains);
      t.slotShuffle = true;
    }
    if (!want_drawn && engine->dir_msa_dirty) {
      std::vector<int> first(static_cast<size_t>(t.S));
      for (int k = 0; k < t.S; ++k) first[static_cast<size_t>(k)] = k;
      fillMsaRows(t, first);
      engine->dir_msa_dirty = false;
    }
  }

  // Stage optional soft sequence override into persistent fixed-address device buffers.
  SoftDeviceView soft_dev{};
  int replace_profile = 0;
  const float* profile_seq_dev = nullptr;
  if (soft_seq && soft_seq->pseudo_seq) {
    int32_t rc = engine->ensureSoftBuffers(n);
    if (rc != SBP_TRUNK_OK) return rc;
    const cudaMemcpyKind skind = copyKindToDevice(soft_seq->memory_space);
    TRY_CUDA(cudaMemcpyAsync(engine->d_pseudo, soft_seq->pseudo_seq,
                             static_cast<size_t>(n) * SBP_TRUNK_RESTYPE_WIDTH * sizeof(float), skind, STREAM),
             "copy soft pseudo_seq");
    TRY_CUDA(cudaMemcpyAsync(engine->d_design_mask, soft_seq->design_mask, static_cast<size_t>(n) * sizeof(uint8_t),
                             skind, STREAM),
             "copy soft design_mask");
    if (soft_seq->profile_seq) {
      TRY_CUDA(cudaMemcpyAsync(engine->d_profile, soft_seq->profile_seq,
                               static_cast<size_t>(n) * SBP_TRUNK_RESTYPE_WIDTH * sizeof(float), skind, STREAM),
               "copy soft profile_seq");
      profile_seq_dev = engine->d_profile;
    }
    soft_dev.pseudo_seq = engine->d_pseudo;
    soft_dev.design_mask = engine->d_design_mask;
    soft_dev.active = true;
    soft_dev.query_only = (soft_seq->profile_mode == SBP_TRUNK_PROFILE_QUERY_ONLY);
    replace_profile = (soft_seq->profile_mode != SBP_TRUNK_PROFILE_NATIVE) ? 1 : 0;
  }

  const bool want_sync_timing =
      (outputs->memory_space == SBP_TRUNK_MEM_HOST) || (opts.check_finite != 0) || (opts.sync_device_outputs != 0);

  // Build or hit cached hard-carrier atom encoder representation, then compose target_feat.
  const auto t_atom0 = std::chrono::steady_clock::now();
  const float* atom_act = nullptr;
  bool atom_cache_hit = false;
  {
    int32_t rc = engine->resolveAtomTokenAct(atom_act, atom_cache_hit);
    if (rc != SBP_TRUNK_OK) return rc;
  }
  sbpSoftTargetFeatK<<<blocks(tf_elems), 256, 0, STREAM>>>(
      Idev("batch.aatype"), Fdev("batch.profile"), Fdev("batch.deletionMean"), atom_act, soft_dev.pseudo_seq,
      profile_seq_dev, soft_dev.design_mask, replace_profile, t.targetFeat, n);
  TRY_CUDA(cudaPeekAtLastError(), "sbpSoftTargetFeatK");
  if (want_sync_timing && stats) TRY_CUDA(cudaStreamSynchronize(STREAM), "sync atom stage");
  const auto t_atom1 = std::chrono::steady_clock::now();

  // Initialize pass-0 recycled pair and single state.
  float* init_pair_dst = t.inPlaceRecycle ? t.pair : t.prevPair;
  const bool has_init_prev_pair = (opts.init_prev_pair != nullptr);
  if (has_init_prev_pair) {
    const cudaMemcpyKind ikind = copyKindToDevice(opts.init_memory_space);
    if (t.p16) {
      const float* src_f32 = opts.init_prev_pair;
      if (opts.init_memory_space == SBP_TRUNK_MEM_HOST) {
        int32_t rc = engine->ensureDeviceFloat(engine->d_f32_pair_stage, engine->f32_pair_stage_elems, pair_elems,
                                               "alloc init_prev_pair stage");
        if (rc != SBP_TRUNK_OK) return rc;
        TRY_CUDA(cudaMemcpyAsync(engine->d_f32_pair_stage, opts.init_prev_pair, pair_elems * sizeof(float), ikind,
                                 STREAM),
                 "upload init_prev_pair");
        src_f32 = engine->d_f32_pair_stage;
      }
      toBf16K<<<blocks(pair_elems), 256, 0, STREAM>>>(src_f32, reinterpret_cast<__nv_bfloat16*>(init_pair_dst),
                                                      pair_elems);
      TRY_CUDA(cudaPeekAtLastError(), "toBf16K(init_prev_pair)");
    } else {
      TRY_CUDA(cudaMemcpyAsync(init_pair_dst, opts.init_prev_pair, pair_elems * sizeof(float), ikind, STREAM),
               "copy init_prev_pair");
    }
  } else {
    TRY_CUDA(cudaMemsetAsync(init_pair_dst, 0, pair_bytes, STREAM), "zero init prev_pair");
  }
  if (opts.init_prev_single != nullptr) {
    TRY_CUDA(cudaMemcpyAsync(t.prevSingle, opts.init_prev_single, single_elems * sizeof(float),
                             copyKindToDevice(opts.init_memory_space), STREAM),
             "copy init_prev_single");
  } else {
    TRY_CUDA(cudaMemsetAsync(t.prevSingle, 0, single_elems * sizeof(float), STREAM), "zero init prev_single");
  }

  const bool need_saved_prev =
      (outputs->prev_pair != nullptr) || (outputs->prev_single != nullptr) || (opts.preserve_prev_in_device_view != 0);
  auto snapshotPrev = [&](const float* pair_src, const float* single_src) -> int32_t {
    if (outputs->prev_pair != nullptr || opts.preserve_prev_in_device_view != 0) {
      int32_t rc = engine->ensureDeviceBytes(engine->d_saved_prev_pair, engine->saved_prev_pair_bytes, pair_bytes,
                                             "alloc saved_prev_pair");
      if (rc != SBP_TRUNK_OK) return rc;
      TRY_CUDA(cudaMemcpyAsync(engine->d_saved_prev_pair, pair_src, pair_bytes, cudaMemcpyDeviceToDevice, STREAM),
               "snapshot prev_pair");
      engine->saved_prev_pair_dtype = t.p16 ? SBP_TRUNK_DTYPE_BF16 : SBP_TRUNK_DTYPE_F32;
    }
    if (outputs->prev_single != nullptr || opts.preserve_prev_in_device_view != 0) {
      int32_t rc = engine->ensureDeviceFloat(engine->d_saved_prev_single, engine->saved_prev_single_elems, single_elems,
                                             "alloc saved_prev_single");
      if (rc != SBP_TRUNK_OK) return rc;
      TRY_CUDA(cudaMemcpyAsync(engine->d_saved_prev_single, single_src, single_elems * sizeof(float),
                               cudaMemcpyDeviceToDevice, STREAM),
               "snapshot prev_single");
    }
    return SBP_TRUNK_OK;
  };

  sbp_trunk::GraphKey gkey{};
  gkey.carrier_alloc_gen = engine->carrier_alloc_gen;
  gkey.trunk_alloc_gen = engine->trunk_alloc_gen;
  gkey.soft_alloc_gen = engine->soft_alloc_gen;
  gkey.scratch_releases = engine->full_scratch_release_gen;
  gkey.stream_id = reinterpret_cast<uintptr_t>(STREAM);
  gkey.tokens = n;
  gkey.msa_rows = t.S;
  gkey.precision = engine->info.precision;
  gkey.fast = engine->fast;
  gkey.pair16 = t.p16;
  gkey.in_place_recycle = t.inPlaceRecycle;
  gkey.mask_all_ones = MASK_ALL_ONES;
  gkey.has_bond_matrix = M.has("batch.bondMatrix");
  gkey.soft_active = soft_dev.active;
  gkey.soft_query_only = soft_dev.query_only;
  gkey.template_total_slots = engine->carrier_template_total_slots;
  gkey.template_repeats = engine->carrier_template_repeats;
  gkey.template_has_geom = engine->carrier_template_has_geom;

  if (engine->graph_valid && (engine->graph_key != gkey || !engine->scratchMatchesGraph())) {
    engine->destroyGraph();
  }
  const bool tight = shortPair(pairs, C);
  SCRATCH_DIRECT = tight;
  LEVER_FLOOR = tight ? pairs * static_cast<size_t>(C) * 2u : 0u;
  if (!engine->graph_valid) {
    LEVERS.clear();
    ROOM_ANSWERED.clear();
  }

  const int msa_blocks = engine->info.msa_blocks;
  const int pf_blocks = engine->info.pairformer_blocks;
  auto runPassBody = [&](bool pass0_init) {
    if (engine->fast) {
      sbpRunTrunkPass<half>(t, msa_blocks, pf_blocks, soft_dev, pass0_init);
    } else {
      sbpRunTrunkPass<float>(t, msa_blocks, pf_blocks, soft_dev, pass0_init);
    }
  };
  auto recyclePass = [&]() {
    if (!t.inPlaceRecycle) {
      CK(cudaMemcpyAsync(t.prevPair, t.pair, pair_bytes, cudaMemcpyDeviceToDevice, STREAM));
    }
    CK(cudaMemcpyAsync(t.prevSingle, t.single, single_elems * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    runPassBody(false);
  };

  const int last_pass = opts.recycles;
  bool recycled_eagerly = false;
  bool graph_refused = false;
  bool graph_captured = false;
  bool graph_replayed = false;
  engine->saved_prev_pair_dtype = SBP_TRUNK_DTYPE_NONE;

  for (int pass = 0; pass <= last_pass; ++pass) {
    t.pass = pass;
    if (t.drawn) {
      drawMsa(t);
      engine->dir_msa_dirty = true;
    }
    if (pass == last_pass && need_saved_prev && t.inPlaceRecycle) {
      int32_t rc = snapshotPrev(pass == 0 ? init_pair_dst : t.pair, pass == 0 ? t.prevSingle : t.single);
      if (rc != SBP_TRUNK_OK) return rc;
    }
    if (pass == 0) {
      runPassBody(has_init_prev_pair);
      if (engine->graph_valid && !engine->scratchMatchesGraph()) {
        engine->destroyGraph();
      }
      continue;
    }
    const bool graph_eligible = (opts.allow_cuda_graph != 0) && !tight && !t.drawn && (last_pass >= 1);
    if (!graph_eligible) {
      SCRATCH_ASKED.clear();
      recyclePass();
      recycled_eagerly = true;
      continue;
    }
    if (!engine->graph_valid) {
      if (!recycled_eagerly || graph_refused || (graph_refused = !sizeScratchForCapture())) {
        SCRATCH_ASKED.clear();
        recyclePass();
        recycled_eagerly = true;
        continue;
      }
      cudaGraph_t graph = nullptr;
      SCRATCH_ASKED.clear();
      TRY_CUDA(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
      recyclePass();
      TRY_CUDA(cudaStreamEndCapture(STREAM, &graph), "cudaStreamEndCapture");
      cudaError_t inst_err = cudaGraphInstantiate(&engine->trunk_graph, graph, 0);
      cudaGraphDestroy(graph);
      if (inst_err != cudaSuccess) return cudaFail(inst_err, "cudaGraphInstantiate");
      engine->graph_key = gkey;
      engine->snapshotGraphScratch();
      engine->graph_valid = true;
      graph_captured = true;
    }
    TRY_CUDA(cudaGraphLaunch(engine->trunk_graph, STREAM), "cudaGraphLaunch");
    graph_replayed = true;
  }
  releaseConcatCopies();
  if (want_sync_timing && stats) TRY_CUDA(cudaStreamSynchronize(STREAM), "sync trunk passes");
  const auto t_trunk1 = std::chrono::steady_clock::now();

  if (opts.check_finite != 0) {
    TRY_CUDA(cudaMemsetAsync(engine->d_bad_flag, 0, sizeof(int32_t), STREAM), "clear finite flag");
  }

  const bool need_disto = (outputs->distogram_logits != nullptr) || (opts.compute_distogram_even_if_null != 0);
  engine->disto_valid = false;
  if (need_disto) {
    int32_t rc = engine->ensureDeviceFloat(engine->d_disto_logits, engine->disto_logits_elems, disto_elems,
                                           "alloc distogram_logits");
    if (rc != SBP_TRUNK_OK) return rc;
    const bool prev_tf32 = F32_TF32;
    if (opts.strict_distogram_f32 != 0) F32_TF32 = false;
    distogram(t, engine->d_disto_logits);
    F32_TF32 = prev_tf32;
    TRY_CUDA(cudaPeekAtLastError(), "distogram");
    engine->disto_valid = true;
    rc = engine->exportFloatTensor(engine->d_disto_logits, outputs->distogram_logits, outputs->memory_space,
                                   disto_elems, opts.check_finite != 0, engine->d_bad_flag, "export distogram_logits");
    if (rc != SBP_TRUNK_OK) return rc;
  }

  int32_t rc = SBP_TRUNK_OK;
  if ((rc = engine->exportPairTensor(t.pair, t.p16, outputs->pair, outputs->memory_space, pair_elems,
                                     opts.check_finite != 0, engine->d_bad_flag)) != 0 ||
      (rc = engine->exportFloatTensor(t.single, outputs->single, outputs->memory_space, single_elems,
                                      opts.check_finite != 0, engine->d_bad_flag, "export single")) != 0 ||
      (rc = engine->exportFloatTensor(t.targetFeat, outputs->target_feat, outputs->memory_space, tf_elems,
                                      opts.check_finite != 0, engine->d_bad_flag, "export target_feat")) != 0) {
    return rc;
  }

  const float* prev_pair_src = t.inPlaceRecycle
                                   ? (engine->saved_prev_pair_dtype != SBP_TRUNK_DTYPE_NONE ? engine->d_saved_prev_pair
                                                                                            : nullptr)
                                   : t.prevPair;
  const float* prev_single_src = t.inPlaceRecycle && need_saved_prev ? engine->d_saved_prev_single : t.prevSingle;
  const int32_t prev_pair_dtype =
      prev_pair_src ? (t.p16 ? SBP_TRUNK_DTYPE_BF16 : SBP_TRUNK_DTYPE_F32) : SBP_TRUNK_DTYPE_NONE;
  if (outputs->prev_pair != nullptr) {
    rc = engine->exportPairTensor(prev_pair_src, prev_pair_dtype == SBP_TRUNK_DTYPE_BF16, outputs->prev_pair,
                                  outputs->memory_space, pair_elems, opts.check_finite != 0, engine->d_bad_flag);
    if (rc != SBP_TRUNK_OK) return rc;
  }
  if (outputs->prev_single != nullptr) {
    rc = engine->exportFloatTensor(prev_single_src, outputs->prev_single, outputs->memory_space, single_elems,
                                   opts.check_finite != 0, engine->d_bad_flag, "export prev_single");
    if (rc != SBP_TRUNK_OK) return rc;
  }

  int32_t bad_host = 0;
  if (opts.check_finite != 0) {
    TRY_CUDA(cudaMemcpyAsync(&bad_host, engine->d_bad_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, STREAM),
             "read finite flag");
  }
  if (want_sync_timing) {
    TRY_CUDA(cudaStreamSynchronize(STREAM), "synchronize run outputs");
  }
  if (opts.check_finite != 0 && bad_host != 0) {
    return fail(SBP_TRUNK_ERR_NONFINITE, "non-finite value detected in requested AF3 trunk output tensor");
  }

  const auto t_total1 = std::chrono::steady_clock::now();
  ++engine->run_generation;
  engine->last_view = {};
  engine->last_view.tokens = n;
  engine->last_view.msa_rows_used = t.S;
  engine->last_view.pair_channels = C;
  engine->last_view.single_channels = Cs;
  engine->last_view.distogram_bins = bins;
  engine->last_view.target_feat_width = t.F;
  engine->last_view.pair_dtype = t.p16 ? SBP_TRUNK_DTYPE_BF16 : SBP_TRUNK_DTYPE_F32;
  engine->last_view.prev_pair_dtype = prev_pair_dtype;
  engine->last_view.run_generation = engine->run_generation;
  engine->last_view.pair = t.pair;
  engine->last_view.single = t.single;
  engine->last_view.prev_pair = prev_pair_src;
  engine->last_view.prev_single = prev_single_src;
  engine->last_view.target_feat = t.targetFeat;
  engine->last_view.distogram_logits = engine->disto_valid ? engine->d_disto_logits : nullptr;
  engine->has_last_view = true;

  if (stats) {
    auto toMs = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    *stats = {};
    stats->passes_run = last_pass + 1;
    stats->tokens = n;
    stats->msa_rows_used = t.S;
    stats->pair_channels = C;
    stats->single_channels = Cs;
    stats->distogram_bins = bins;
    stats->target_feat_width = t.F;
    stats->pair_is_bf16_internal = t.p16 ? 1u : 0u;
    stats->in_place_recycle = t.inPlaceRecycle ? 1u : 0u;
    stats->fp8_enabled = engine->info.fp8_enabled;
    stats->mask_all_ones = MASK_ALL_ONES ? 1u : 0u;
    stats->atom_encoder_cache_hit = atom_cache_hit ? 1u : 0u;
    stats->cuda_graph_captured = graph_captured ? 1u : 0u;
    stats->cuda_graph_replayed = graph_replayed ? 1u : 0u;
    stats->soft_seq_active = soft_dev.active ? 1u : 0u;
    stats->timing_synchronized = want_sync_timing ? 1u : 0u;
    stats->atom_encoder_ms = toMs(t_atom0, t_atom1);
    stats->trunk_ms = toMs(t_atom1, t_trunk1);
    stats->head_and_copy_ms = toMs(t_trunk1, t_total1);
    stats->total_ms = toMs(t_total0, t_total1);
  }
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API int32_t sbp_trunk_last_device_view(const SbpTrunkEngine* engine, SbpTrunkDeviceView* out_view) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  if (!out_view) return fail(SBP_TRUNK_ERR_INVALID_ARG, "out_view is null");
  if (!engine->has_last_view) return fail(SBP_TRUNK_ERR_STATE, "no completed trunk forward run on active carrier");
  *out_view = engine->last_view;
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API int32_t sbp_trunk_distogram_from_pair(SbpTrunkEngine* engine,
                                                    const float* pair_f32,
                                                    int32_t tokens,
                                                    int32_t memory_space,
                                                    uint8_t strict_f32,
                                                    void* stream,
                                                    float* out_logits_f32) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  g_last_error.clear();
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  if (!pair_f32 || !out_logits_f32 || tokens <= 0 || !sbp_trunk::validMemorySpace(memory_space)) {
    return fail(SBP_TRUNK_ERR_INVALID_ARG, "invalid arguments to sbp_trunk_distogram_from_pair");
  }
  TRY_CUDA(cudaSetDevice(engine->info.device_id), "cudaSetDevice");
  engine->bindStream(stream);
  const int C = engine->info.pair_channels;
  const int bins = engine->info.distogram_bins;
  const size_t pairs = static_cast<size_t>(tokens) * static_cast<size_t>(tokens);
  const size_t pair_elems = pairs * static_cast<size_t>(C);
  const size_t disto_elems = pairs * static_cast<size_t>(bins);

  const float* pair_dev = pair_f32;
  if (memory_space == SBP_TRUNK_MEM_HOST) {
    int32_t rc = engine->ensureDeviceFloat(engine->d_f32_pair_stage, engine->f32_pair_stage_elems, pair_elems,
                                           "alloc pair stage");
    if (rc != SBP_TRUNK_OK) return rc;
    TRY_CUDA(cudaMemcpyAsync(engine->d_f32_pair_stage, pair_f32, pair_elems * sizeof(float), cudaMemcpyHostToDevice,
                             STREAM),
             "upload pair");
    pair_dev = engine->d_f32_pair_stage;
  }
  float* logits_dev = out_logits_f32;
  if (memory_space == SBP_TRUNK_MEM_HOST) {
    int32_t rc = engine->ensureDeviceFloat(engine->d_disto_logits, engine->disto_logits_elems, disto_elems,
                                           "alloc distogram_logits");
    if (rc != SBP_TRUNK_OK) return rc;
    logits_dev = engine->d_disto_logits;
  }
  Trunk view{};
  view.n = tokens;
  view.C = C;
  view.p16 = false;
  view.pair = const_cast<float*>(pair_dev);
  const bool prev_tf32 = F32_TF32;
  F32_TF32 = strict_f32 != 0 ? false : engine->tf32;
  distogram(view, logits_dev);
  F32_TF32 = prev_tf32;
  TRY_CUDA(cudaPeekAtLastError(), "distogram");
  if (memory_space == SBP_TRUNK_MEM_HOST) {
    engine->disto_valid = false;
    TRY_CUDA(cudaMemcpyAsync(out_logits_f32, logits_dev, disto_elems * sizeof(float), cudaMemcpyDeviceToHost, STREAM),
             "download distogram_logits");
    TRY_CUDA(cudaStreamSynchronize(STREAM), "sync distogram_from_pair");
  }
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API int32_t sbp_trunk_invalidate_atom_cache(SbpTrunkEngine* engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  TRY_CUDA(cudaSetDevice(engine->info.device_id), "cudaSetDevice");
  TRY_CUDA(cudaStreamSynchronize(engine->own_stream), "sync before invalidate_atom_cache");
  engine->clearAtomCache();
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API int32_t sbp_trunk_invalidate_graph(SbpTrunkEngine* engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  TRY_CUDA(cudaSetDevice(engine->info.device_id), "cudaSetDevice");
  TRY_CUDA(cudaStreamSynchronize(engine->own_stream), "sync before invalidate_graph");
  engine->destroyGraph();
  return SBP_TRUNK_OK;
}

SBP_TRUNK_API int32_t sbp_trunk_release_scratch(SbpTrunkEngine* engine) {
  std::lock_guard<std::mutex> lock(g_api_mu);
  if (!engine || engine != g_active_engine) return fail(SBP_TRUNK_ERR_STATE, "invalid engine handle");
  TRY_CUDA(cudaSetDevice(engine->info.device_id), "cudaSetDevice");
  engine->destroyGraph();
  engine->has_last_view = false;
  ++engine->full_scratch_release_gen;
  releaseScratch();
  trimPool();
  pages::trim();
  return SBP_TRUNK_OK;
}

}  // extern "C"
