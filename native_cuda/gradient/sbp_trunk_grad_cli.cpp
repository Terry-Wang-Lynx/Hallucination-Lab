// Standalone pure C++17 CLI for libsbp_af3_grad_r10.so (and _f64.so).
// Supports readiness probing, full last-recycle VJP, isolated Pairformer stack
// VJP, and central finite-difference gradcheck over pseudo20 entries.
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "sbp_trunk_grad.h"
#include "sbp_trunk_grad_host.h"

namespace {

void usage(const char* prog) {
  std::fprintf(
      stderr,
      "Usage: %s [options]\n"
      "  --probe                       Print readiness JSON (works with or without --bundle/--carrier)\n"
      "  --pairformer-only             Run isolated Pairformer stack + distogram head VJP\n"
      "  --gradcheck-pseudo20          Check backward grad_pseudo20 via central finite differences\n"
      "  --bundle=DIR                  Exported FP32 stock AF3 weight bundle directory\n"
      "  --carrier=DIR                 Packed carrier model.idx/model.bin directory\n"
      "  --hybrid=DIR                  Optional hybrid.* overlay directory\n"
      "  --prev-pair=PATH.npy          [N, N, C] float32 (or omitted for zeros)\n"
      "  --prev-single=PATH.npy        [N, Cs] float32 (or omitted for zeros)\n"
      "  --atom-act=PATH.npy           Optional [N, 384] or [N, 447] float32 carrier atom columns\n"
      "  --pair-in=PATH.npy            [N, N, C] float32 (--pairformer-only)\n"
      "  --single-in=PATH.npy          [N, Cs] float32 (--pairformer-only)\n"
      "  --seq-mask=PATH.npy           [N] float32 (--pairformer-only)\n"
      "  --dlogits=PATH.npy            [N, N, 64] float32 raw logit cotangent\n"
      "  --pseudo20=PATH.npy           Optional [K, 20] float32 raw sequence override\n"
      "  --pseudo-full=PATH.npy        Optional [N, 31] float32 raw sequence override\n"
      "  --profile-full=PATH.npy       Optional [N, 31] float32 profile override (replace mode)\n"
      "  --design-tokens=PATH.npy      Optional [K] int32 token indices\n"
      "  --design-mask=PATH.npy        Optional [N] int32/uint8 mask\n"
      "  --profile-mode=MODE           native | replace | query_only (default: query_only)\n"
      "  --tie-profile                 In replace mode, fold d_profile into d_pseudo\n"
      "  --template-grad=MODE          auto | 0 | 1 (default: auto)\n"
      "  --precision=PREC              fp32 | tf32 | bf16 | fp64 (default: bf16, or fp64 for _f64)\n"
      "  --device=ID                   CUDA device id (default: -1)\n"
      "  --msa-cap=N                   MSA row cap (default: 1024)\n"
      "  --keep-pf-saves=K             Tail Pairformer block saves to retain (default: 0)\n"
      "  --transition-chunk=N          GatedTransition chunk elements (default: 0 = unchunked)\n"
      "  --deterministic               Enable fixed-point reductions / heuristic-0 cuBLASLt\n"
      "  --no-flash                    Disable grad::FLASH SDPA kernels\n"
      "  --no-strict-disto-f32         Allow TF32 inside distogram half_logits\n"
      "  --growable-arena              Use virtual-memory grad::ARENA.growable()\n"
      "  --save-prev-grads             Also export grad_prev_pair.npy and grad_prev_single.npy\n"
      "  --eps=VAL                     Finite-difference step for --gradcheck-pseudo20 (default: 1e-4)\n"
      "  --samples=K                   Random pseudo20 coords to probe (default: 4)\n"
      "  --seed=S                      RNG seed for --gradcheck-pseudo20 (default: 1)\n"
      "  --out-dir=DIR                 Output directory for .npy arrays and receipt.json\n",
      prog);
}

bool parsePrecision(const std::string& s, int32_t& out) {
  if (s == "fp32") { out = SBP_GRAD_PREC_FP32; return true; }
  if (s == "tf32") { out = SBP_GRAD_PREC_TF32; return true; }
  if (s == "bf16") { out = SBP_GRAD_PREC_BF16; return true; }
  if (s == "fp64") { out = SBP_GRAD_PREC_FP64; return true; }
  return false;
}

bool parseProfileMode(const std::string& s, int32_t& out) {
  if (s == "native") { out = SBP_TRUNK_PROFILE_NATIVE; return true; }
  if (s == "replace") { out = SBP_TRUNK_PROFILE_REPLACE; return true; }
  if (s == "query_only") { out = SBP_TRUNK_PROFILE_QUERY_ONLY; return true; }
  return false;
}

const char* precName(int32_t p) {
  switch (p) {
    case SBP_GRAD_PREC_FP32: return "fp32";
    case SBP_GRAD_PREC_TF32: return "tf32";
    case SBP_GRAD_PREC_BF16: return "bf16";
    case SBP_GRAD_PREC_FP64: return "fp64";
    default: return "none";
  }
}

void printReadinessJson(const SbpGradReadiness& r, FILE* fp) {
  std::fprintf(
      fp,
      "{\n"
      "  \"abi_version\": %u,\n"
      "  \"compiled_real_bytes\": %u,\n"
      "  \"ready_flags\": %u,\n"
      "  \"cuda_device_count\": %d,\n"
      "  \"device_id\": %d,\n"
      "  \"compute_capability\": %d,\n"
      "  \"precision\": \"%s\",\n"
      "  \"flash_enabled\": %s,\n"
      "  \"deterministic\": %s,\n"
      "  \"growable_arena\": %s,\n"
      "  \"weights_frozen\": %s,\n"
      "  \"carrier_loaded\": %s,\n"
      "  \"pseudo_beta_loaded\": %s,\n"
      "  \"pseudo_beta_valid_count\": %d,\n"
      "  \"hybrid_overlay_loaded\": %s,\n"
      "  \"hybrid_design_count\": %d,\n"
      "  \"hybrid_profile_mode\": %d,\n"
      "  \"hybrid_template_gradient\": %u,\n"
      "  \"saved_forward_valid\": %s,\n"
      "  \"saved_generation\": %llu,\n"
      "  \"pair_channels\": %d,\n"
      "  \"single_channels\": %d,\n"
      "  \"msa_channels\": %d,\n"
      "  \"target_feat_width\": %d,\n"
      "  \"distogram_bins\": %d,\n"
      "  \"distogram_sym_scale\": %.6g,\n"
      "  \"msa_blocks\": %d,\n"
      "  \"pairformer_blocks\": %d,\n"
      "  \"template_blocks\": %d,\n"
      "  \"template_channels\": %d,\n"
      "  \"template_bins\": %d,\n"
      "  \"tokens\": %d,\n"
      "  \"dense\": %d,\n"
      "  \"msa_rows\": %d,\n"
      "  \"loaded_param_count\": %u,\n"
      "  \"nonzero_weight_grad_ptrs\": %u,\n"
      "  \"weight_device_bytes\": %llu,\n"
      "  \"arena_held_bytes\": %llu\n"
      "}\n",
      r.abi_version, r.compiled_real_bytes, r.ready_flags, r.cuda_device_count, r.device_id, r.compute_capability,
      precName(r.precision), r.flash_enabled ? "true" : "false", r.deterministic ? "true" : "false",
      r.growable_arena ? "true" : "false", r.weights_frozen ? "true" : "false", r.carrier_loaded ? "true" : "false",
      r.pseudo_beta_loaded ? "true" : "false", r.pseudo_beta_valid_count, r.hybrid_overlay_loaded ? "true" : "false",
      r.hybrid_design_count, r.hybrid_profile_mode, static_cast<unsigned>(r.hybrid_template_gradient),
      r.saved_forward_valid ? "true" : "false", static_cast<unsigned long long>(r.saved_generation), r.pair_channels,
      r.single_channels, r.msa_channels, r.target_feat_width, r.distogram_bins,
      static_cast<double>(r.distogram_sym_scale), r.msa_blocks, r.pairformer_blocks, r.template_blocks,
      r.template_channels, r.template_bins, r.tokens, r.dense, r.msa_rows, r.loaded_param_count,
      r.nonzero_weight_grad_ptrs, static_cast<unsigned long long>(r.weight_device_bytes),
      static_cast<unsigned long long>(r.arena_held_bytes));
}

bool loadF32Npy(const std::string& path, const std::vector<size_t>& expected_shape, std::vector<float>& out,
                std::string& err) {
  sbp_trunk::NpyArray arr;
  if (!sbp_trunk::readNpyFile(path, arr, err)) return false;
  if (arr.descr != "<f4") { err = path + ": expected <f4, got " + arr.descr; return false; }
  if (!expected_shape.empty() && arr.shape != expected_shape) {
    err = path + ": unexpected tensor shape";
    return false;
  }
  out.resize(arr.elementCount());
  if (!arr.bytes.empty()) std::memcpy(out.data(), arr.bytes.data(), arr.bytes.size());
  return true;
}

bool ensureDir(const std::string& dir) {
  struct stat st{};
  if (stat(dir.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
  return mkdir(dir.c_str(), 0755) == 0;
}

struct EngineGuard {
  SbpGradEngine* ptr = nullptr;
  ~EngineGuard() { if (ptr) sbp_grad_destroy(ptr); }
};

}  // namespace

int main(int argc, char** argv) {
  bool mode_probe = false;
  bool mode_pf = false;
  bool mode_gc = false;
  std::string bundle, carrier, hybrid, out_dir;
  std::string prev_pair_p, prev_single_p, atom_act_p, pair_in_p, single_in_p, seq_mask_p, dlogits_p;
  std::string pseudo20_p, pseudo_full_p, profile_full_p, design_tokens_p, design_mask_p;
  int32_t profile_mode = SBP_TRUNK_PROFILE_QUERY_ONLY;
  bool tie_profile = false;
  int8_t template_grad = -1;
  int32_t precision = (sbp_grad_compiled_real_bytes() == 8u) ? SBP_GRAD_PREC_FP64 : SBP_GRAD_PREC_BF16;
  int32_t device_id = -1;
  int32_t msa_cap = SBP_GRAD_DEFAULT_MSA_CAP;
  int32_t keep_pf_saves = 0;
  uint64_t transition_chunk = 0;
  bool deterministic = false;
  bool enable_flash = true;
  bool strict_disto_f32 = true;
  bool growable_arena = false;
  bool save_prev_grads = false;
  double gc_eps = 1e-4;
  int gc_samples = 4;
  uint64_t gc_seed = 1;

  for (int i = 1; i < argc; ++i) {
    const std::string a(argv[i]);
    auto eq = [&](const char* key, std::string& dst) -> bool {
      const size_t klen = std::strlen(key);
      if (a.compare(0, klen, key) == 0) { dst = a.substr(klen); return true; }
      return false;
    };
    std::string val;
    if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else if (a == "--probe") mode_probe = true;
    else if (a == "--pairformer-only") mode_pf = true;
    else if (a == "--gradcheck-pseudo20") mode_gc = true;
    else if (eq("--bundle=", bundle)) {}
    else if (eq("--carrier=", carrier)) {}
    else if (eq("--hybrid=", hybrid)) {}
    else if (eq("--prev-pair=", prev_pair_p)) {}
    else if (eq("--prev-single=", prev_single_p)) {}
    else if (eq("--atom-act=", atom_act_p)) {}
    else if (eq("--pair-in=", pair_in_p)) {}
    else if (eq("--single-in=", single_in_p)) {}
    else if (eq("--seq-mask=", seq_mask_p)) {}
    else if (eq("--dlogits=", dlogits_p)) {}
    else if (eq("--pseudo20=", pseudo20_p)) {}
    else if (eq("--pseudo-full=", pseudo_full_p)) {}
    else if (eq("--profile-full=", profile_full_p)) {}
    else if (eq("--design-tokens=", design_tokens_p)) {}
    else if (eq("--design-mask=", design_mask_p)) {}
    else if (eq("--out-dir=", out_dir)) {}
    else if (eq("--profile-mode=", val)) {
      if (!parseProfileMode(val, profile_mode)) { std::fprintf(stderr, "invalid --profile-mode=%s\n", val.c_str()); return 2; }
    } else if (a == "--tie-profile") tie_profile = true;
    else if (eq("--template-grad=", val)) {
      if (val == "auto") template_grad = -1;
      else if (val == "0") template_grad = 0;
      else if (val == "1") template_grad = 1;
      else { std::fprintf(stderr, "invalid --template-grad=%s\n", val.c_str()); return 2; }
    } else if (eq("--precision=", val)) {
      if (!parsePrecision(val, precision)) { std::fprintf(stderr, "invalid --precision=%s\n", val.c_str()); return 2; }
    } else if (eq("--device=", val)) device_id = std::atoi(val.c_str());
    else if (eq("--msa-cap=", val)) msa_cap = std::atoi(val.c_str());
    else if (eq("--keep-pf-saves=", val)) keep_pf_saves = std::atoi(val.c_str());
    else if (eq("--transition-chunk=", val)) transition_chunk = std::strtoull(val.c_str(), nullptr, 10);
    else if (a == "--deterministic") deterministic = true;
    else if (a == "--no-flash") enable_flash = false;
    else if (a == "--no-strict-disto-f32") strict_disto_f32 = false;
    else if (a == "--growable-arena") growable_arena = true;
    else if (a == "--save-prev-grads") save_prev_grads = true;
    else if (eq("--eps=", val)) gc_eps = std::atof(val.c_str());
    else if (eq("--samples=", val)) gc_samples = std::atoi(val.c_str());
    else if (eq("--seed=", val)) gc_seed = std::strtoull(val.c_str(), nullptr, 10);
    else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(argv[0]); return 2; }
  }

  if (mode_probe && bundle.empty()) {
    SbpGradReadiness r{};
    if (sbp_grad_probe_readiness(nullptr, &r) != SBP_GRAD_OK) {
      std::fprintf(stderr, "probe failed: %s\n", sbp_grad_last_error());
      return 1;
    }
    printReadinessJson(r, stdout);
    return 0;
  }

  if (bundle.empty()) {
    std::fprintf(stderr, "--bundle=DIR is required\n");
    return 2;
  }
  SbpGradConfig cfg;
  sbp_grad_config_init(&cfg);
  cfg.bundle_dir = bundle.c_str();
  cfg.device_id = device_id;
  cfg.precision = precision;
  cfg.msa_cap = msa_cap;
  cfg.keep_pf_saves = keep_pf_saves;
  cfg.transition_chunk_elems = transition_chunk;
  cfg.enable_flash = enable_flash ? 1u : 0u;
  cfg.deterministic = deterministic ? 1u : 0u;
  cfg.use_growable_arena = growable_arena ? 1u : 0u;

  EngineGuard eng;
  if (sbp_grad_create(&cfg, &eng.ptr) != SBP_GRAD_OK) {
    std::fprintf(stderr, "sbp_grad_create failed: %s\n", sbp_grad_last_error());
    return 1;
  }
  if (!carrier.empty()) {
    if (sbp_grad_load_carrier_dir(eng.ptr, carrier.c_str(), hybrid.empty() ? nullptr : hybrid.c_str(), msa_cap) !=
        SBP_GRAD_OK) {
      std::fprintf(stderr, "sbp_grad_load_carrier_dir failed: %s\n", sbp_grad_last_error());
      return 1;
    }
  }
  SbpGradReadiness ready{};
  if (sbp_grad_probe_readiness(eng.ptr, &ready) != SBP_GRAD_OK) {
    std::fprintf(stderr, "sbp_grad_probe_readiness failed: %s\n", sbp_grad_last_error());
    return 1;
  }
  if (mode_probe) {
    printReadinessJson(ready, stdout);
    return 0;
  }

  SbpGradRunOptions opts;
  sbp_grad_run_options_init(&opts);
  opts.strict_distogram_f32 = strict_disto_f32 ? 1u : 0u;

  std::string err;
  if (mode_pf) {
    if (pair_in_p.empty() || single_in_p.empty() || seq_mask_p.empty() || dlogits_p.empty() || out_dir.empty()) {
      std::fprintf(stderr, "--pairformer-only requires --pair-in, --single-in, --seq-mask, --dlogits, --out-dir\n");
      return 2;
    }
    sbp_trunk::NpyArray sm_arr;
    if (!sbp_trunk::readNpyFile(seq_mask_p, sm_arr, err) || sm_arr.descr != "<f4" || sm_arr.shape.size() != 1u) {
      std::fprintf(stderr, "invalid --seq-mask: %s\n", err.c_str());
      return 1;
    }
    const size_t n = sm_arr.shape[0];
    const size_t cz = static_cast<size_t>(ready.pair_channels);
    const size_t cs = static_cast<size_t>(ready.single_channels);
    const size_t bins = static_cast<size_t>(ready.distogram_bins);
    std::vector<float> seq_mask(n), pair_in, single_in, dlogits;
    std::memcpy(seq_mask.data(), sm_arr.bytes.data(), sm_arr.bytes.size());
    if (!loadF32Npy(pair_in_p, {n, n, cz}, pair_in, err) ||
        !loadF32Npy(single_in_p, {n, cs}, single_in, err) ||
        !loadF32Npy(dlogits_p, {n, n, bins}, dlogits, err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    std::vector<float> logits(n * n * bins), gp(n * n * cz), gs(n * cs);
    SbpGradStats st{};
    if (sbp_grad_pairformer_vjp(eng.ptr, static_cast<int32_t>(n), pair_in.data(), SBP_TRUNK_DTYPE_F32, single_in.data(),
                                seq_mask.data(), dlogits.data(), SBP_TRUNK_MEM_HOST, &opts, logits.data(), gp.data(),
                                gs.data(), SBP_TRUNK_MEM_HOST, &st) != SBP_GRAD_OK) {
      std::fprintf(stderr, "sbp_grad_pairformer_vjp failed: %s\n", sbp_grad_last_error());
      return 1;
    }
    if (!ensureDir(out_dir) ||
        !sbp_trunk::writeNpyFloat32(out_dir + "/distogram_logits.npy", logits.data(), {n, n, bins}, err) ||
        !sbp_trunk::writeNpyFloat32(out_dir + "/grad_pair_in.npy", gp.data(), {n, n, cz}, err) ||
        !sbp_trunk::writeNpyFloat32(out_dir + "/grad_single_in.npy", gs.data(), {n, cs}, err)) {
      std::fprintf(stderr, "write failed: %s\n", err.c_str());
      return 1;
    }
    std::printf("pairformer_vjp ok: tokens=%zu precision=%s fwd_ms=%.2f bwd_ms=%.2f arena_high=%.2f GB\n", n,
                precName(st.precision_used), st.forward_ms, st.backward_ms, st.arena_high_bytes / 1e9);
    return 0;
  }

  if (!ready.carrier_loaded || dlogits_p.empty()) {
    std::fprintf(stderr, "full VJP requires --carrier=DIR and --dlogits=PATH.npy\n");
    return 2;
  }
  const size_t n = static_cast<size_t>(ready.tokens);
  const size_t cz = static_cast<size_t>(ready.pair_channels);
  const size_t cs = static_cast<size_t>(ready.single_channels);
  const size_t bins = static_cast<size_t>(ready.distogram_bins);
  std::vector<float> prev_pair, prev_single, atom_act, dlogits;
  SbpGradPrevState prev;
  sbp_grad_prev_state_init(&prev);
  prev.tokens = ready.tokens;
  if (!prev_pair_p.empty()) {
    if (!loadF32Npy(prev_pair_p, {n, n, cz}, prev_pair, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    prev.prev_pair_dtype = SBP_TRUNK_DTYPE_F32;
    prev.prev_pair = prev_pair.data();
  }
  if (!prev_single_p.empty()) {
    if (!loadF32Npy(prev_single_p, {n, cs}, prev_single, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    prev.prev_single = prev_single.data();
  }
  if (!atom_act_p.empty()) {
    sbp_trunk::NpyArray aa;
    if (!sbp_trunk::readNpyFile(atom_act_p, aa, err) || aa.descr != "<f4" || aa.shape.size() != 2u ||
        aa.shape[0] != n || (aa.shape[1] != 384u && aa.shape[1] != 447u)) {
      std::fprintf(stderr, "invalid --atom-act (expected [N, 384] or [N, 447] <f4): %s\n", err.c_str());
      return 1;
    }
    atom_act.resize(aa.elementCount());
    std::memcpy(atom_act.data(), aa.bytes.data(), aa.bytes.size());
    prev.atom_token_act = atom_act.data();
    prev.atom_act_stride = static_cast<int32_t>(aa.shape[1]);
    prev.atom_act_col_offset = aa.shape[1] == 447u ? 63 : 0;
  }
  if (!loadF32Npy(dlogits_p, {n, n, bins}, dlogits, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }

  std::vector<float> pseudo20, pseudo_full, profile_full;
  std::vector<int32_t> design_tokens, design_mask_i32;
  std::vector<uint8_t> design_mask_u8;
  SbpGradSoftInput soft;
  sbp_grad_soft_input_init(&soft);
  soft.tokens = ready.tokens;
  soft.profile_mode = profile_mode;
  soft.tie_profile_to_pseudo = tie_profile ? 1u : 0u;
  soft.template_gradient = template_grad;
  if (!design_tokens_p.empty()) {
    sbp_trunk::NpyArray dt;
    if (!sbp_trunk::readNpyFile(design_tokens_p, dt, err) || dt.descr != "<i4" || dt.shape.size() != 1u) {
      std::fprintf(stderr, "invalid --design-tokens: %s\n", err.c_str());
      return 1;
    }
    design_tokens.resize(dt.elementCount());
    if (!dt.bytes.empty()) std::memcpy(design_tokens.data(), dt.bytes.data(), dt.bytes.size());
    soft.design_tokens = design_tokens.data();
    soft.design_count = static_cast<int32_t>(design_tokens.size());
  }
  if (!design_mask_p.empty()) {
    sbp_trunk::NpyArray dm;
    if (!sbp_trunk::readNpyFile(design_mask_p, dm, err) || dm.shape != std::vector<size_t>{n}) {
      std::fprintf(stderr, "invalid --design-mask: %s\n", err.c_str());
      return 1;
    }
    if (dm.descr == "<i4") {
      design_mask_i32.resize(n);
      std::memcpy(design_mask_i32.data(), dm.bytes.data(), dm.bytes.size());
      soft.design_mask_i32 = design_mask_i32.data();
    } else if (dm.descr == "|u1" || dm.descr == "|b1") {
      design_mask_u8 = dm.bytes;
      soft.design_mask_u8 = design_mask_u8.data();
    } else {
      std::fprintf(stderr, "unsupported --design-mask dtype: %s\n", dm.descr.c_str());
      return 1;
    }
  }

  int32_t design_count = 0;
  if (!pseudo20_p.empty()) {
    sbp_trunk::NpyArray p20;
    if (!sbp_trunk::readNpyFile(pseudo20_p, p20, err) || p20.descr != "<f4" || p20.shape.size() != 2u ||
        p20.shape[1] != 20u) {
      std::fprintf(stderr, "invalid --pseudo20: %s\n", err.c_str());
      return 1;
    }
    pseudo20.resize(p20.elementCount());
    if (!p20.bytes.empty()) std::memcpy(pseudo20.data(), p20.bytes.data(), p20.bytes.size());
    soft.kind = SBP_GRAD_SOFT_RAW_SEQ;
    soft.pseudo20 = pseudo20.data();
    soft.design_count = static_cast<int32_t>(p20.shape[0]);
    design_count = soft.design_count;
  } else if (!pseudo_full_p.empty()) {
    if (!loadF32Npy(pseudo_full_p, {n, 31u}, pseudo_full, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    soft.kind = SBP_GRAD_SOFT_RAW_SEQ;
    soft.pseudo_seq = pseudo_full.data();
  } else {
    soft.kind = SBP_GRAD_SOFT_FROM_HYBRID_DIR;
    design_count = ready.hybrid_design_count;
  }
  if (!profile_full_p.empty()) {
    if (!loadF32Npy(profile_full_p, {n, 31u}, profile_full, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    soft.profile_seq = profile_full.data();
  }
  if (soft.kind == SBP_GRAD_SOFT_RAW_SEQ) {
    std::vector<int32_t> rm, rt;
    if (!sbp_grad::resolveDesignMaskHost(ready.tokens, soft.design_mask_i32, soft.design_mask_u8, soft.design_tokens,
                                         soft.design_count, rm, rt, err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    design_count = static_cast<int32_t>(rt.size());
  }

  std::vector<float> logits(n * n * bins);
  std::vector<float> g_p20(static_cast<size_t>(design_count) * 20u);
  std::vector<float> g_full(n * 31u);
  std::vector<float> g_prof(n * 31u);
  std::vector<float> g_pp, g_ps;
  SbpGradOutputs out;
  sbp_grad_outputs_init(&out);
  out.design_count = design_count;
  out.distogram_logits = logits.data();
  out.grad_pseudo20 = design_count > 0 ? g_p20.data() : nullptr;
  out.grad_pseudo_full = g_full.data();
  out.grad_profile_full = g_prof.data();
  if (save_prev_grads) {
    g_pp.resize(n * n * cz);
    g_ps.resize(n * cs);
    out.grad_prev_pair = g_pp.data();
    out.grad_prev_single = g_ps.data();
  }
  SbpGradStats st{};
  if (sbp_grad_vjp(eng.ptr, &prev, &soft, dlogits.data(), SBP_TRUNK_MEM_HOST, &opts, &out, &st) != SBP_GRAD_OK) {
    std::fprintf(stderr, "sbp_grad_vjp failed: %s\n", sbp_grad_last_error());
    return 1;
  }

  if (mode_gc) {
    if (soft.kind != SBP_GRAD_SOFT_RAW_SEQ || pseudo20.empty() || design_count <= 0) {
      std::fprintf(stderr, "--gradcheck-pseudo20 requires --pseudo20=PATH.npy with K >= 1\n");
      return 2;
    }
    std::mt19937_64 rng(gc_seed);
    std::vector<float> tmp_logits(n * n * bins);
    auto evalObj = [&](const std::vector<float>& p20_vec) -> double {
      SbpGradSoftInput s2 = soft;
      s2.pseudo20 = p20_vec.data();
      if (sbp_grad_forward_save(eng.ptr, &prev, &s2, &opts, tmp_logits.data(), SBP_TRUNK_MEM_HOST, nullptr) !=
          SBP_GRAD_OK) {
        std::fprintf(stderr, "gradcheck forward failed: %s\n", sbp_grad_last_error());
        std::exit(1);
      }
      double dot = 0.0;
      for (size_t i = 0; i < tmp_logits.size(); ++i) dot += static_cast<double>(tmp_logits[i]) * dlogits[i];
      return dot;
    };
    const size_t total = pseudo20.size();
    double worst_rel = 0.0;
    for (int s = 0; s < gc_samples; ++s) {
      const size_t idx = rng() % total;
      std::vector<float> plus = pseudo20;
      std::vector<float> minus = pseudo20;
      plus[idx] = static_cast<float>(static_cast<double>(plus[idx]) + gc_eps);
      minus[idx] = static_cast<float>(static_cast<double>(minus[idx]) - gc_eps);
      const double h = static_cast<double>(plus[idx]) - static_cast<double>(minus[idx]);
      const double fd = (evalObj(plus) - evalObj(minus)) / h;
      const double an = static_cast<double>(g_p20[idx]);
      const double rel = std::fabs(an - fd) / std::max({1e-12, std::fabs(an), std::fabs(fd)});
      worst_rel = std::max(worst_rel, rel);
      std::printf("  coord[%zu,%zu] analytic=%.7e fd=%.7e rel=%.3e\n", idx / 20u, idx % 20u, an, fd, rel);
    }
    std::printf("gradcheck_pseudo20 worst_rel=%.3e (note: pseudo20/logits cross C ABI as float32)\n", worst_rel);
  }

  if (!out_dir.empty()) {
    if (!ensureDir(out_dir) ||
        !sbp_trunk::writeNpyFloat32(out_dir + "/distogram_logits.npy", logits.data(), {n, n, bins}, err) ||
        !sbp_trunk::writeNpyFloat32(out_dir + "/grad_pseudo20.npy", g_p20.data(),
                                    {static_cast<size_t>(design_count), 20u}, err) ||
        !sbp_trunk::writeNpyFloat32(out_dir + "/grad_pseudo_full.npy", g_full.data(), {n, 31u}, err) ||
        !sbp_trunk::writeNpyFloat32(out_dir + "/grad_profile_full.npy", g_prof.data(), {n, 31u}, err)) {
      std::fprintf(stderr, "write failed: %s\n", err.c_str());
      return 1;
    }
    if (save_prev_grads &&
        (!sbp_trunk::writeNpyFloat32(out_dir + "/grad_prev_pair.npy", g_pp.data(), {n, n, cz}, err) ||
         !sbp_trunk::writeNpyFloat32(out_dir + "/grad_prev_single.npy", g_ps.data(), {n, cs}, err))) {
      std::fprintf(stderr, "write failed: %s\n", err.c_str());
      return 1;
    }
    std::ofstream rf(out_dir + "/receipt.json");
    rf << "{\n"
       << "  \"tokens\": " << st.tokens << ",\n"
       << "  \"msa_rows_used\": " << st.msa_rows_used << ",\n"
       << "  \"design_count\": " << st.design_count << ",\n"
       << "  \"precision\": \"" << precName(st.precision_used) << "\",\n"
       << "  \"keep_pf_saves\": " << st.keep_pf_saves_used << ",\n"
       << "  \"atom_act_reused_external\": " << (st.atom_act_reused_external ? "true" : "false") << ",\n"
       << "  \"atom_encoder_cache_hit\": " << (st.atom_encoder_cache_hit ? "true" : "false") << ",\n"
       << "  \"template_backward_ran\": " << (st.template_backward_ran ? "true" : "false") << ",\n"
       << "  \"template_geom_scratch_sink\": " << (st.template_geom_scratch_sink ? "true" : "false") << ",\n"
       << "  \"bf16_trunk_active\": " << (st.bf16_trunk_active ? "true" : "false") << ",\n"
       << "  \"strict_distogram_f32\": " << (st.strict_distogram_f32 ? "true" : "false") << ",\n"
       << "  \"arena_high_bytes\": " << st.arena_high_bytes << ",\n"
       << "  \"arena_held_bytes\": " << st.arena_held_bytes << ",\n"
       << "  \"atom_encoder_ms\": " << st.atom_encoder_ms << ",\n"
       << "  \"forward_ms\": " << st.forward_ms << ",\n"
       << "  \"backward_ms\": " << st.backward_ms << ",\n"
       << "  \"total_ms\": " << st.total_ms << "\n"
       << "}\n";
  }
  std::printf("vjp ok: tokens=%d msa=%d design=%d precision=%s atom_ms=%.2f fwd_ms=%.2f bwd_ms=%.2f arena_high=%.2f GB\n",
              st.tokens, st.msa_rows_used, st.design_count, precName(st.precision_used), st.atom_encoder_ms,
              st.forward_ms, st.backward_ms, st.arena_high_bytes / 1e9);
  return 0;
}
