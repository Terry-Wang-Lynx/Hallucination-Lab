// C11/C++17 interface for the final CUDA pass and its vector-Jacobian product.
// The forward pass saves activations. Backward consumes them for the same generation.
//
// Reuses frozen colabfold-cuda (commit 11f29c46747a7c20627436b85bf5c46a70245545)
// trunk/embedder/template reverse-mode headers with frozen weights (Param.g ==
// NULL) and no carrier-atom chemistry backward. Callers do not need CUDA
// toolkit headers to include this file.
#ifndef SBP_TRUNK_GRAD_H_
#define SBP_TRUNK_GRAD_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../forward/sbp_trunk_forward.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SBP_GRAD_API __attribute__((visibility("default")))
#else
#define SBP_GRAD_API
#endif

#define SBP_GRAD_ABI_VERSION 1u
#define SBP_GRAD_PSEUDO20_WIDTH 20
#define SBP_GRAD_RESTYPE_WIDTH SBP_TRUNK_RESTYPE_WIDTH
#define SBP_GRAD_MSA_FEAT_WIDTH 34
#define SBP_GRAD_TARGET_TOKEN_WIDTH 63
#define SBP_GRAD_ATOM_ACT_WIDTH SBP_TRUNK_ATOM_ACT_WIDTH
#define SBP_GRAD_TARGET_FEAT_WIDTH SBP_TRUNK_TARGET_FEAT_WIDTH
#define SBP_GRAD_DEFAULT_MSA_CAP SBP_TRUNK_DEFAULT_MSA_CAP
#define SBP_GRAD_DEFAULT_ATOM_CACHE SBP_TRUNK_DEFAULT_ATOM_CACHE

typedef struct SbpGradEngine SbpGradEngine;

typedef enum SbpGradStatus {
  SBP_GRAD_OK = 0,
  SBP_GRAD_ERR_INVALID_ARG = 1,
  SBP_GRAD_ERR_STATE = 2,
  SBP_GRAD_ERR_IO = 3,
  SBP_GRAD_ERR_BUNDLE = 4,
  SBP_GRAD_ERR_CUDA = 5,
  SBP_GRAD_ERR_CUBLAS = 6,
  SBP_GRAD_ERR_NONFINITE = 7,
  SBP_GRAD_ERR_OOM = 8,
  SBP_GRAD_ERR_UNSUPPORTED = 9,
  SBP_GRAD_ERR_CHEMISTRY_GUARD = 10
} SbpGradStatus;

// Compute precision for the last-recycle reverse-mode pass.
// Matches upstream grad/train_core.cuh: in BF16 mode, only the MSA stack and
// Pairformer stack run with grad::BF16 = true; embedder, template embedder,
// and distogram head remain in float32 (or float64 in a -DGRAD_F64 build).
typedef enum SbpGradPrecision {
  SBP_GRAD_PREC_FP32 = 0,  // real=float, TF32 off (CUBLAS_PEDANTIC_MATH), BF16 off
  SBP_GRAD_PREC_TF32 = 1,  // real=float, TF32 on, BF16 off
  SBP_GRAD_PREC_BF16 = 2,  // real=float, grad::BF16 on across MSA + Pairformer stacks
  SBP_GRAD_PREC_FP64 = 3   // requires library compiled with -DGRAD_F64 (real=double)
} SbpGradPrecision;

typedef enum SbpGradSoftKind {
  SBP_GRAD_SOFT_FROM_HYBRID_DIR = 0,  // use hybrid.* overlay loaded by sbp_grad_load_carrier_dir
  SBP_GRAD_SOFT_DENSE_HYBRID = 1,     // caller-supplied hybrid.{targetTokenFeat,msaFeat,msaMask,msaSoftMask}
  SBP_GRAD_SOFT_RAW_SEQ = 2           // pseudo_seq [N, 31] or compact pseudo20 [K, 20] (+ optional profile_seq)
} SbpGradSoftKind;

typedef enum SbpGradReadyBits {
  SBP_GRAD_READY_CUDA = 1u << 0,
  SBP_GRAD_READY_WEIGHTS = 1u << 1,
  SBP_GRAD_READY_FROZEN = 1u << 2,
  SBP_GRAD_READY_CARRIER = 1u << 3,
  SBP_GRAD_READY_PSEUDO_BETA = 1u << 4,
  SBP_GRAD_READY_HYBRID = 1u << 5,
  SBP_GRAD_READY_PAIRFORMER = 1u << 6,
  SBP_GRAD_READY_FULL_VJP = 1u << 7,
  SBP_GRAD_READY_BACKWARD = 1u << 8
} SbpGradReadyBits;

typedef struct SbpGradConfig {
  uint32_t struct_size;
  const char* bundle_dir;
  int32_t device_id;            // -1 keeps current CUDA device
  int32_t precision;            // SbpGradPrecision
  int32_t msa_cap;              // <= 0 selects SBP_GRAD_DEFAULT_MSA_CAP (1024)
  int32_t atom_cache_capacity;  // < 0 selects SBP_GRAD_DEFAULT_ATOM_CACHE (8); 0 disables cache
  int32_t keep_pf_saves;        // 0 = remat every Pairformer block; 1..nPf retains tail saves in grad::ARENA
  uint64_t transition_chunk_elems;  // 0 disables chunked GatedTransition recompute (see grad/af3.cuh)
  uint8_t enable_flash;         // 1 enables grad::FLASH (auto-checked against smemOptin for FP32/TF32)
  uint8_t deterministic;        // 1 enables grad::DETERMINISTIC fixed-point reductions / heuristic-0 cuBLASLt
  uint8_t use_growable_arena;   // 0 = releasable 256 MiB chunks; 1 = one-time virtual-memory grad::ARENA.growable()
  uint8_t allow_non_af3_family; // reserved; must be 0 (stock AF3 only)
  uint8_t reserved[4];
} SbpGradConfig;

// Optional official AF3 Cbeta/representative atom indexing and carrier protection
// flags omitted from SbpTrunkCarrier. When memory_space == DEVICE, host bounds
// checks are skipped; directory loads populate and validate all present fields.
typedef struct SbpGradCarrierAux {
  uint32_t struct_size;
  int32_t memory_space;  // SbpTrunkMemorySpace for optional arrays below
  uint8_t has_pseudo_beta;
  uint8_t allow_cross_token_pseudo_beta;  // 0 requires idx in [t * dense, (t + 1) * dense) when mask[t] > 0
  uint8_t reserved[6];
  SbpTrunkGather token_atoms_to_pseudo_beta;  // [N] flat atom index in [0, N * dense) + float mask
  const int32_t* is_ligand;                   // optional [N] (0/1); guards design_mask against chemistry mutation
  const int32_t* is_dna;                      // optional [N] (0/1)
  const int32_t* is_rna;                      // optional [N] (0/1)
  const int32_t* is_modified;                 // optional [N] (0/1)
} SbpGradCarrierAux;

// Previous-recycle pair/single entering the final (differentiated) trunk pass,
// plus optional precomputed atom-encoder token columns to skip re-running
// grad::af3::encForward when forward/sbp_trunk_forward.h already computed them.
typedef struct SbpGradPrevState {
  uint32_t struct_size;
  int32_t memory_space;       // SbpTrunkMemorySpace for all non-NULL pointers below
  int32_t tokens;             // must match active carrier tokens
  int32_t prev_pair_dtype;    // SBP_TRUNK_DTYPE_NONE (zeros), SBP_TRUNK_DTYPE_F32, or SBP_TRUNK_DTYPE_BF16
  const void* prev_pair;      // [N, N, C] in prev_pair_dtype; NULL allowed only when dtype == NONE (treated as zeros)
  const float* prev_single;   // [N, Cs] float32; optional (NULL = zeros)
  const float* atom_token_act;// optional float32 matrix supplying 384 carrier atom columns
  int32_t atom_act_stride;    // row stride in floats (0 -> 384; pass 447 when aliasing SbpTrunkDeviceView::target_feat)
  int32_t atom_act_col_offset;// starting column (pass 63 when aliasing SbpTrunkDeviceView::target_feat)
} SbpGradPrevState;

// Continuous soft sequence / profile / MSA overlay for the final trunk pass.
// All provided tensor buffers reside in memory_space.
typedef struct SbpGradSoftInput {
  uint32_t struct_size;
  int32_t memory_space;        // SbpTrunkMemorySpace (ignored for FROM_HYBRID_DIR when design_tokens is NULL)
  int32_t kind;                // SbpGradSoftKind
  int32_t tokens;              // must equal active carrier tokens (0 allowed for FROM_HYBRID_DIR)
  int32_t msa_rows;            // must equal active carrier msa_rows (0 allowed for RAW_SEQ / FROM_HYBRID_DIR)
  int32_t profile_mode;        // SbpTrunkProfileMode (0=native, 1=replace, 2=query_only)
  int32_t query_only_msa;      // -1 defaults to (profile_mode == QUERY_ONLY); 0 = row 0 only; 1 = msa_mask > 0
  int8_t template_gradient;    // -1 defaults to hybrid.templateGradient (FROM_HYBRID_DIR) else 0; 0 skips; 1 runs backward
  uint8_t tie_profile_to_pseudo; // REPLACE mode only: 0 matches hybrid_pack partials; 1 folds d_profile into d_pseudo
  uint8_t reserved[2];
  int32_t design_count;        // K >= 0; required when pseudo20 or design_tokens is non-NULL

  // One or both of design_mask_i32 [N] / design_mask_u8 [N] / design_tokens [K]:
  // - design_tokens defines the row order of pseudo20 [K, 20] and grad_pseudo20 [K, 20].
  // - When design_tokens is NULL, rows follow ascending indices where design_mask != 0.
  const int32_t* design_mask_i32;  // optional [N] (0/1, matching packing/hybrid_io.h)
  const uint8_t* design_mask_u8;   // optional [N] (0/1, matching SbpTrunkSoftSeq)
  const int32_t* design_tokens;    // optional [K] unique indices in [0, N)

  // Used when kind == SBP_GRAD_SOFT_RAW_SEQ (provide exactly one of pseudo_seq or pseudo20):
  const float* pseudo_seq;         // [N, 31] float32
  const float* pseudo20;           // [K, 20] float32 (zero-padded to width 31; row r writes design_tokens[r])
  const float* profile_seq;        // optional [N, 31] float32 (only valid when profile_mode == REPLACE)

  // Used when kind == SBP_GRAD_SOFT_DENSE_HYBRID (matches packing/hybrid_pack.py tensors):
  const float* target_token_feat;  // [N, 63] float32
  const float* msa_feat;           // [S, N, 34] float32
  const float* msa_mask;           // [S, N] float32 (optional: NULL reuses active carrier msa_mask)
  const float* msa_soft_mask;      // [S, N] float32 (weights reducing d_msa_embed[s, i] back to pseudo[i, :31])
} SbpGradSoftInput;

typedef struct SbpGradRunOptions {
  uint32_t struct_size;
  int32_t precision_override;   // -1 uses engine config precision; else SbpGradPrecision
  int32_t keep_pf_saves_override;  // -1 uses engine config keep_pf_saves
  uint8_t strict_distogram_f32; // 1 disables TF32 around distogramForward and distogramBackward
  uint8_t check_finite;         // 1 checks every emitted output tensor for NaN/Inf
  uint8_t sync_device_outputs;  // 1 synchronizes stream before returning when outputs reside on DEVICE
  uint8_t reserved[5];
  void* stream;                 // optional cudaStream_t (NULL uses engine-owned stream)
} SbpGradRunOptions;

typedef struct SbpGradOutputs {
  uint32_t struct_size;
  int32_t memory_space;      // SbpTrunkMemorySpace for all non-NULL outputs below
  int32_t design_count;      // expected K rows when grad_pseudo20 != NULL
  int32_t reserved;
  float* distogram_logits;   // optional [N, N, bins] raw symmetrized logits (written by sbp_grad_vjp)
  float* grad_pseudo20;      // optional [K, 20] primary input gradient at design_tokens[0..K-1], cols 0..19
  float* grad_pseudo_full;   // optional [N, 31] masked pseudo gradient (zero outside design_mask)
  float* grad_profile_full;  // optional [N, 31] REPLACE-mode profile partial (zero otherwise or when tied)
  float* grad_target_feat;   // optional [N, 447] diagnostic gradient entering target_feat (no atom backward)
  float* grad_prev_pair;     // optional [N, N, C] diagnostic recycled-pair gradient (NULL = detached)
  float* grad_prev_single;   // optional [N, Cs] diagnostic recycled-single gradient (NULL = detached)
} SbpGradOutputs;

typedef struct SbpGradReadiness {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t compiled_real_bytes;  // 4 (float) or 8 (double, -DGRAD_F64)
  uint32_t ready_flags;          // bitmask of SbpGradReadyBits
  int32_t cuda_device_count;
  int32_t device_id;
  int32_t compute_capability;    // major * 10 + minor
  int32_t precision;
  uint8_t flash_enabled;
  uint8_t deterministic;
  uint8_t growable_arena;
  uint8_t weights_frozen;        // 1 iff loaded_param_count > 0 && nonzero_weight_grad_ptrs == 0
  uint8_t carrier_loaded;
  uint8_t pseudo_beta_loaded;
  uint8_t hybrid_overlay_loaded;
  uint8_t saved_forward_valid;
  int32_t pair_channels;
  int32_t single_channels;
  int32_t msa_channels;
  int32_t target_feat_width;
  int32_t distogram_bins;
  int32_t msa_blocks;
  int32_t pairformer_blocks;
  int32_t template_blocks;
  int32_t template_channels;
  int32_t template_bins;
  float distogram_sym_scale;     // 1.0 for stock AF3: logits[i, j] = h[i, j] + h[j, i]
  int32_t tokens;
  int32_t dense;
  int32_t msa_rows;
  int32_t pseudo_beta_valid_count;
  int32_t hybrid_design_count;
  int32_t hybrid_profile_mode;
  uint8_t hybrid_template_gradient;
  uint8_t saved_template_gradient;
  uint8_t reserved[2];
  int32_t saved_design_count;
  uint32_t loaded_param_count;
  uint32_t nonzero_weight_grad_ptrs;
  uint64_t weight_device_bytes;
  uint64_t arena_held_bytes;
  uint64_t saved_generation;
} SbpGradReadiness;

typedef struct SbpGradStats {
  int32_t tokens;
  int32_t msa_rows_used;
  int32_t design_count;
  int32_t precision_used;
  int32_t keep_pf_saves_used;
  int32_t distogram_bins;
  uint8_t atom_act_reused_external;
  uint8_t atom_encoder_cache_hit;
  uint8_t template_backward_ran;
  uint8_t template_geom_scratch_sink;
  uint8_t bf16_trunk_active;
  uint8_t strict_distogram_f32;
  uint8_t timing_synchronized;
  uint8_t reserved;
  uint64_t arena_high_bytes;
  uint64_t arena_held_bytes;
  double atom_encoder_ms;
  double forward_ms;
  double backward_ms;
  double total_ms;
} SbpGradStats;

static inline void sbp_grad_config_init(SbpGradConfig* cfg) {
  memset(cfg, 0, sizeof(*cfg));
  cfg->struct_size = (uint32_t)sizeof(*cfg);
  cfg->device_id = -1;
  cfg->precision = SBP_GRAD_PREC_BF16;
  cfg->msa_cap = SBP_GRAD_DEFAULT_MSA_CAP;
  cfg->atom_cache_capacity = SBP_GRAD_DEFAULT_ATOM_CACHE;
  cfg->keep_pf_saves = 0;
  cfg->enable_flash = 1;
  cfg->deterministic = 0;
  cfg->use_growable_arena = 0;
}

static inline void sbp_grad_carrier_aux_init(SbpGradCarrierAux* aux) {
  memset(aux, 0, sizeof(*aux));
  aux->struct_size = (uint32_t)sizeof(*aux);
  aux->memory_space = SBP_TRUNK_MEM_HOST;
}

static inline void sbp_grad_prev_state_init(SbpGradPrevState* prev) {
  memset(prev, 0, sizeof(*prev));
  prev->struct_size = (uint32_t)sizeof(*prev);
  prev->memory_space = SBP_TRUNK_MEM_HOST;
  prev->prev_pair_dtype = SBP_TRUNK_DTYPE_NONE;
}

// Bind the previous-recycle state captured during an R10 forward run
// (preserve_prev_in_device_view = 1) directly on device without host copies.
static inline int32_t sbp_grad_prev_from_device_view(const SbpTrunkDeviceView* view,
                                                     uint8_t reuse_target_feat_atoms,
                                                     SbpGradPrevState* out_prev) {
  if (!view || !out_prev || view->tokens <= 0) return SBP_GRAD_ERR_INVALID_ARG;
  if (view->prev_pair_dtype == SBP_TRUNK_DTYPE_NONE || !view->prev_pair || !view->prev_single) {
    return SBP_GRAD_ERR_STATE;
  }
  sbp_grad_prev_state_init(out_prev);
  out_prev->memory_space = SBP_TRUNK_MEM_DEVICE;
  out_prev->tokens = view->tokens;
  out_prev->prev_pair_dtype = view->prev_pair_dtype;
  out_prev->prev_pair = view->prev_pair;
  out_prev->prev_single = view->prev_single;
  if (reuse_target_feat_atoms && view->target_feat &&
      view->target_feat_width == SBP_GRAD_TARGET_FEAT_WIDTH) {
    out_prev->atom_token_act = view->target_feat;
    out_prev->atom_act_stride = SBP_GRAD_TARGET_FEAT_WIDTH;
    out_prev->atom_act_col_offset = SBP_GRAD_TARGET_TOKEN_WIDTH;
  }
  return SBP_GRAD_OK;
}

// Bind the final pair/single emitted by a detached prefix run (e.g. recycles = 9
// -> 10 completed passes). The view borrows device buffers from the trunk engine.
static inline int32_t sbp_grad_prev_from_prefix_view(const SbpTrunkDeviceView* view,
                                                     uint8_t reuse_target_feat_atoms,
                                                     SbpGradPrevState* out_prev) {
  if (!view || !out_prev || view->tokens <= 0) return SBP_GRAD_ERR_INVALID_ARG;
  if (view->pair_dtype == SBP_TRUNK_DTYPE_NONE || !view->pair || !view->single) {
    return SBP_GRAD_ERR_STATE;
  }
  sbp_grad_prev_state_init(out_prev);
  out_prev->memory_space = SBP_TRUNK_MEM_DEVICE;
  out_prev->tokens = view->tokens;
  out_prev->prev_pair_dtype = view->pair_dtype;
  out_prev->prev_pair = view->pair;
  out_prev->prev_single = view->single;
  if (reuse_target_feat_atoms && view->target_feat &&
      view->target_feat_width == SBP_GRAD_TARGET_FEAT_WIDTH) {
    out_prev->atom_token_act = view->target_feat;
    out_prev->atom_act_stride = SBP_GRAD_TARGET_FEAT_WIDTH;
    out_prev->atom_act_col_offset = SBP_GRAD_TARGET_TOKEN_WIDTH;
  }
  return SBP_GRAD_OK;
}

static inline void sbp_grad_soft_input_init(SbpGradSoftInput* soft) {
  memset(soft, 0, sizeof(*soft));
  soft->struct_size = (uint32_t)sizeof(*soft);
  soft->memory_space = SBP_TRUNK_MEM_HOST;
  soft->kind = SBP_GRAD_SOFT_RAW_SEQ;
  soft->profile_mode = SBP_TRUNK_PROFILE_QUERY_ONLY;
  soft->query_only_msa = -1;
  soft->template_gradient = -1;
}

static inline void sbp_grad_run_options_init(SbpGradRunOptions* opts) {
  memset(opts, 0, sizeof(*opts));
  opts->struct_size = (uint32_t)sizeof(*opts);
  opts->precision_override = -1;
  opts->keep_pf_saves_override = -1;
  opts->strict_distogram_f32 = 1;
  opts->check_finite = 1;
}

static inline void sbp_grad_outputs_init(SbpGradOutputs* out) {
  memset(out, 0, sizeof(*out));
  out->struct_size = (uint32_t)sizeof(*out);
  out->memory_space = SBP_TRUNK_MEM_HOST;
}

SBP_GRAD_API uint32_t sbp_grad_abi_version(void);
SBP_GRAD_API uint32_t sbp_grad_compiled_real_bytes(void);
SBP_GRAD_API const char* sbp_grad_last_error(void);

// Safe with engine == NULL (reports ABI, compiled real width, and CUDA device query).
SBP_GRAD_API int32_t sbp_grad_probe_readiness(const SbpGradEngine* engine, SbpGradReadiness* out_readiness);

SBP_GRAD_API int32_t sbp_grad_create(const SbpGradConfig* config, SbpGradEngine** out_engine);
SBP_GRAD_API void sbp_grad_destroy(SbpGradEngine* engine);

SBP_GRAD_API int32_t sbp_grad_set_carrier(SbpGradEngine* engine,
                                          const SbpTrunkCarrier* carrier,
                                          const SbpGradCarrierAux* aux);

// hybrid_dir may be NULL. If carrier_dir itself is a combined directory containing
// `hybrid.schemaVersion`, that overlay is bound automatically when hybrid_dir is NULL.
SBP_GRAD_API int32_t sbp_grad_load_carrier_dir(SbpGradEngine* engine,
                                               const char* carrier_dir,
                                               const char* hybrid_dir,
                                               int32_t msa_cap_override);

// Copy the active carrier's official token_atoms_to_pseudo_beta Cbeta/atom mapping
// (any output pointer may be NULL; out_atom_slots receives idx[t] - t * dense or -1).
SBP_GRAD_API int32_t sbp_grad_get_pseudo_beta(const SbpGradEngine* engine,
                                              int32_t tokens,
                                              int32_t* out_atom_indices,
                                              int32_t* out_atom_slots,
                                              float* out_mask);

// Phase 1: execute final-recycle forward pass with checkpointed block inputs saved.
// soft may be NULL when a hybrid.* overlay was loaded by sbp_grad_load_carrier_dir.
SBP_GRAD_API int32_t sbp_grad_forward_save(SbpGradEngine* engine,
                                           const SbpGradPrevState* prev,
                                           const SbpGradSoftInput* soft,
                                           const SbpGradRunOptions* options,
                                           float* out_distogram_logits,
                                           int32_t out_memory_space,
                                           SbpGradStats* stats);

// Phase 2: pull raw logit cotangent d_logits [N, N, bins] (symmetrized or unsymmetrized)
// back to pseudo20 [K, 20] (and any optional outputs) from the last saved forward pass.
// Non-destructive with respect to saved block inputs.
SBP_GRAD_API int32_t sbp_grad_backward(SbpGradEngine* engine,
                                       const float* d_logits,
                                       int32_t d_logits_memory_space,
                                       const SbpGradRunOptions* options,
                                       SbpGradOutputs* outputs,
                                       SbpGradStats* stats);

// Single-call end-to-end last-recycle forward + backward (raw d_logits -> pseudo20 rows).
SBP_GRAD_API int32_t sbp_grad_vjp(SbpGradEngine* engine,
                                  const SbpGradPrevState* prev,
                                  const SbpGradSoftInput* soft,
                                  const float* d_logits,
                                  int32_t d_logits_memory_space,
                                  const SbpGradRunOptions* options,
                                  SbpGradOutputs* outputs,
                                  SbpGradStats* stats);

// Isolated frozen-input Pairformer stack + raw symmetrized distogram head last-pass VJP.
// Does not require an active carrier or soft overlay.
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
                                             SbpGradStats* stats);

SBP_GRAD_API int32_t sbp_grad_invalidate_atom_cache(SbpGradEngine* engine);
SBP_GRAD_API int32_t sbp_grad_release_saved(SbpGradEngine* engine);
SBP_GRAD_API int32_t sbp_grad_release_scratch(SbpGradEngine* engine);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // SBP_TRUNK_GRAD_H_
