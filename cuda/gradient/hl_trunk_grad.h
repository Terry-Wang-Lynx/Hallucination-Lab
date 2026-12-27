// C11/C++17 interface for the final CUDA pass and its vector-Jacobian product.
// The forward pass saves activations. Backward consumes them for the same generation.
//
// Reuses frozen colabfold-cuda (commit 11f29c46747a7c20627436b85bf5c46a70245545)
// trunk/embedder/template reverse-mode headers with frozen weights (Param.g ==
// NULL) and no carrier-atom chemistry backward. Callers do not need CUDA
// toolkit headers to include this file.
#ifndef HL_TRUNK_GRAD_H_
#define HL_TRUNK_GRAD_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../forward/hl_trunk_forward.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HL_GRAD_API __attribute__((visibility("default")))
#else
#define HL_GRAD_API
#endif

#define HL_GRAD_ABI_VERSION 1u
#define HL_GRAD_PSEUDO20_WIDTH 20
#define HL_GRAD_RESTYPE_WIDTH HL_TRUNK_RESTYPE_WIDTH
#define HL_GRAD_MSA_FEAT_WIDTH 34
#define HL_GRAD_TARGET_TOKEN_WIDTH 63
#define HL_GRAD_ATOM_ACT_WIDTH HL_TRUNK_ATOM_ACT_WIDTH
#define HL_GRAD_TARGET_FEAT_WIDTH HL_TRUNK_TARGET_FEAT_WIDTH
#define HL_GRAD_DEFAULT_MSA_CAP HL_TRUNK_DEFAULT_MSA_CAP
#define HL_GRAD_DEFAULT_ATOM_CACHE HL_TRUNK_DEFAULT_ATOM_CACHE

typedef struct HlGradEngine HlGradEngine;

typedef enum HlGradStatus {
  HL_GRAD_OK = 0,
  HL_GRAD_ERR_INVALID_ARG = 1,
  HL_GRAD_ERR_STATE = 2,
  HL_GRAD_ERR_IO = 3,
  HL_GRAD_ERR_BUNDLE = 4,
  HL_GRAD_ERR_CUDA = 5,
  HL_GRAD_ERR_CUBLAS = 6,
  HL_GRAD_ERR_NONFINITE = 7,
  HL_GRAD_ERR_OOM = 8,
  HL_GRAD_ERR_UNSUPPORTED = 9,
  HL_GRAD_ERR_CHEMISTRY_GUARD = 10
} HlGradStatus;

// Compute precision for the last-recycle reverse-mode pass.
// Matches upstream grad/train_core.cuh: in BF16 mode, only the MSA stack and
// Pairformer stack run with grad::BF16 = true; embedder, template embedder,
// and distogram head remain in float32 (or float64 in a -DGRAD_F64 build).
typedef enum HlGradPrecision {
  HL_GRAD_PREC_FP32 = 0,  // real=float, TF32 off (CUBLAS_PEDANTIC_MATH), BF16 off
  HL_GRAD_PREC_TF32 = 1,  // real=float, TF32 on, BF16 off
  HL_GRAD_PREC_BF16 = 2,  // real=float, grad::BF16 on across MSA + Pairformer stacks
  HL_GRAD_PREC_FP64 = 3   // requires library compiled with -DGRAD_F64 (real=double)
} HlGradPrecision;

typedef enum HlGradSoftKind {
  HL_GRAD_SOFT_DENSE_HYBRID = 1,     // caller-supplied target_token_feat / msa_feat / msa_mask / msa_soft_mask
  HL_GRAD_SOFT_RAW_SEQ = 2           // pseudo_seq [N, 31] or compact pseudo20 [K, 20] (+ optional profile_seq)
} HlGradSoftKind;

typedef enum HlGradReadyBits {
  HL_GRAD_READY_CUDA = 1u << 0,
  HL_GRAD_READY_WEIGHTS = 1u << 1,
  HL_GRAD_READY_FROZEN = 1u << 2,
  HL_GRAD_READY_CARRIER = 1u << 3,
  HL_GRAD_READY_PSEUDO_BETA = 1u << 4,
  // bit 5 reserved
  HL_GRAD_READY_PAIRFORMER = 1u << 6,
  HL_GRAD_READY_FULL_VJP = 1u << 7,
  HL_GRAD_READY_BACKWARD = 1u << 8
} HlGradReadyBits;

typedef struct HlGradConfig {
  uint32_t struct_size;
  const char* bundle_dir;
  int32_t device_id;            // -1 keeps current CUDA device
  int32_t precision;            // HlGradPrecision
  int32_t msa_cap;              // <= 0 selects HL_GRAD_DEFAULT_MSA_CAP (1024)
  int32_t atom_cache_capacity;  // < 0 selects HL_GRAD_DEFAULT_ATOM_CACHE (8); 0 disables cache
  int32_t keep_pf_saves;        // 0 = remat every Pairformer block; 1..nPf retains tail saves in grad::ARENA
  uint64_t transition_chunk_elems;  // 0 disables chunked GatedTransition recompute (see grad/af3.cuh)
  uint8_t enable_flash;         // 1 enables grad::FLASH (auto-checked against smemOptin for FP32/TF32)
  uint8_t deterministic;        // 1 enables grad::DETERMINISTIC fixed-point reductions / heuristic-0 cuBLASLt
  uint8_t use_growable_arena;   // 0 = releasable 256 MiB chunks; 1 = one-time virtual-memory grad::ARENA.growable()
  uint8_t allow_non_af3_family; // reserved; must be 0 (stock AF3 only)
  uint8_t reserved[4];
} HlGradConfig;

// Optional official AF3 Cbeta/representative atom indexing and carrier protection
// flags omitted from HlTrunkCarrier. When memory_space == DEVICE, host bounds
// checks are skipped.
typedef struct HlGradCarrierAux {
  uint32_t struct_size;
  int32_t memory_space;  // HlTrunkMemorySpace for optional arrays below
  uint8_t has_pseudo_beta;
  uint8_t allow_cross_token_pseudo_beta;  // 0 requires idx in [t * dense, (t + 1) * dense) when mask[t] > 0
  uint8_t reserved[6];
  HlTrunkGather token_atoms_to_pseudo_beta;  // [N] flat atom index in [0, N * dense) + float mask
  const int32_t* is_ligand;                   // optional [N] (0/1); guards design_mask against chemistry mutation
  const int32_t* is_dna;                      // optional [N] (0/1)
  const int32_t* is_rna;                      // optional [N] (0/1)
  const int32_t* is_modified;                 // optional [N] (0/1)
} HlGradCarrierAux;

// Previous-recycle pair/single entering the final (differentiated) trunk pass,
// plus optional precomputed atom-encoder token columns to skip re-running
// grad::af3::encForward when forward/hl_trunk_forward.h already computed them.
typedef struct HlGradPrevState {
  uint32_t struct_size;
  int32_t memory_space;       // HlTrunkMemorySpace for all non-NULL pointers below
  int32_t tokens;             // must match active carrier tokens
  int32_t prev_pair_dtype;    // HL_TRUNK_DTYPE_NONE (zeros), HL_TRUNK_DTYPE_F32, or HL_TRUNK_DTYPE_BF16
  const void* prev_pair;      // [N, N, C] in prev_pair_dtype; NULL allowed only when dtype == NONE (treated as zeros)
  const float* prev_single;   // [N, Cs] float32; optional (NULL = zeros)
  const float* atom_token_act;// optional float32 matrix supplying 384 carrier atom columns
  int32_t atom_act_stride;    // row stride in floats (0 -> 384; pass 447 when aliasing HlTrunkDeviceView::target_feat)
  int32_t atom_act_col_offset;// starting column (pass 63 when aliasing HlTrunkDeviceView::target_feat)
} HlGradPrevState;

// Continuous soft sequence / profile / MSA overlay for the final trunk pass.
// All provided tensor buffers reside in memory_space.
typedef struct HlGradSoftInput {
  uint32_t struct_size;
  int32_t memory_space;        // HlTrunkMemorySpace
  int32_t kind;                // HlGradSoftKind
  int32_t tokens;              // must equal active carrier tokens
  int32_t msa_rows;            // must equal active carrier msa_rows (0 allowed for RAW_SEQ)
  int32_t profile_mode;        // HlTrunkProfileMode (0=native, 1=replace, 2=query_only)
  int32_t query_only_msa;      // -1 defaults to (profile_mode == QUERY_ONLY); 0 = row 0 only; 1 = msa_mask > 0
  int8_t template_gradient;    // -1 or 0 skips template backward; 1 runs backward
  uint8_t tie_profile_to_pseudo; // REPLACE mode only: 0 emits separate d_profile; 1 folds d_profile into d_pseudo
  uint8_t reserved[2];
  int32_t design_count;        // K >= 0; required when pseudo20 or design_tokens is non-NULL

  // One or both of design_mask_i32 [N] / design_mask_u8 [N] / design_tokens [K]:
  // - design_tokens defines the row order of pseudo20 [K, 20] and grad_pseudo20 [K, 20].
  // - When design_tokens is NULL, rows follow ascending indices where design_mask != 0.
  const int32_t* design_mask_i32;  // optional [N] (0/1)
  const uint8_t* design_mask_u8;   // optional [N] (0/1, matching HlTrunkSoftSeq)
  const int32_t* design_tokens;    // optional [K] unique indices in [0, N)

  // Used when kind == HL_GRAD_SOFT_RAW_SEQ (provide exactly one of pseudo_seq or pseudo20):
  const float* pseudo_seq;         // [N, 31] float32
  const float* pseudo20;           // [K, 20] float32 (zero-padded to width 31; row r writes design_tokens[r])
  const float* profile_seq;        // optional [N, 31] float32 (only valid when profile_mode == REPLACE)

  // Used when kind == HL_GRAD_SOFT_DENSE_HYBRID:
  const float* target_token_feat;  // [N, 63] float32
  const float* msa_feat;           // [S, N, 34] float32
  const float* msa_mask;           // [S, N] float32 (optional: NULL reuses active carrier msa_mask)
  const float* msa_soft_mask;      // [S, N] float32 (weights reducing d_msa_embed[s, i] back to pseudo[i, :31])
} HlGradSoftInput;

typedef struct HlGradRunOptions {
  uint32_t struct_size;
  int32_t precision_override;   // -1 uses engine config precision; else HlGradPrecision
  int32_t keep_pf_saves_override;  // -1 uses engine config keep_pf_saves
  uint8_t strict_distogram_f32; // 1 disables TF32 around distogramForward and distogramBackward
  uint8_t check_finite;         // 1 checks every emitted output tensor for NaN/Inf
  uint8_t sync_device_outputs;  // 1 synchronizes stream before returning when outputs reside on DEVICE
  uint8_t reserved[5];
  void* stream;                 // optional cudaStream_t (NULL uses engine-owned stream)
} HlGradRunOptions;

typedef struct HlGradOutputs {
  uint32_t struct_size;
  int32_t memory_space;      // HlTrunkMemorySpace for all non-NULL outputs below
  int32_t design_count;      // expected K rows when grad_pseudo20 != NULL
  int32_t reserved;
  float* distogram_logits;   // optional [N, N, bins] raw symmetrized logits (written by hl_grad_vjp)
  float* grad_pseudo20;      // optional [K, 20] primary input gradient at design_tokens[0..K-1], cols 0..19
  float* grad_pseudo_full;   // optional [N, 31] masked pseudo gradient (zero outside design_mask)
  float* grad_profile_full;  // optional [N, 31] REPLACE-mode profile partial (zero otherwise or when tied)
  float* grad_target_feat;   // optional [N, 447] diagnostic gradient entering target_feat (no atom backward)
  float* grad_prev_pair;     // optional [N, N, C] diagnostic recycled-pair gradient (NULL = detached)
  float* grad_prev_single;   // optional [N, Cs] diagnostic recycled-single gradient (NULL = detached)
} HlGradOutputs;

typedef struct HlGradReadiness {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t compiled_real_bytes;  // 4 (float) or 8 (double, -DGRAD_F64)
  uint32_t ready_flags;          // bitmask of HlGradReadyBits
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
  uint8_t hybrid_overlay_loaded; // reserved (0)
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
  int32_t hybrid_design_count;   // reserved (0)
  int32_t hybrid_profile_mode;   // reserved (-1)
  uint8_t hybrid_template_gradient; // reserved (0)
  uint8_t saved_template_gradient;
  uint8_t reserved[2];
  int32_t saved_design_count;
  uint32_t loaded_param_count;
  uint32_t nonzero_weight_grad_ptrs;
  uint64_t weight_device_bytes;
  uint64_t arena_held_bytes;
  uint64_t saved_generation;
} HlGradReadiness;

typedef struct HlGradStats {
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
} HlGradStats;

static inline void hl_grad_config_init(HlGradConfig* cfg) {
  memset(cfg, 0, sizeof(*cfg));
  cfg->struct_size = (uint32_t)sizeof(*cfg);
  cfg->device_id = -1;
  cfg->precision = HL_GRAD_PREC_BF16;
  cfg->msa_cap = HL_GRAD_DEFAULT_MSA_CAP;
  cfg->atom_cache_capacity = HL_GRAD_DEFAULT_ATOM_CACHE;
  cfg->keep_pf_saves = 0;
  cfg->enable_flash = 1;
  cfg->deterministic = 0;
  cfg->use_growable_arena = 0;
}

static inline void hl_grad_carrier_aux_init(HlGradCarrierAux* aux) {
  memset(aux, 0, sizeof(*aux));
  aux->struct_size = (uint32_t)sizeof(*aux);
  aux->memory_space = HL_TRUNK_MEM_HOST;
}

static inline void hl_grad_prev_state_init(HlGradPrevState* prev) {
  memset(prev, 0, sizeof(*prev));
  prev->struct_size = (uint32_t)sizeof(*prev);
  prev->memory_space = HL_TRUNK_MEM_HOST;
  prev->prev_pair_dtype = HL_TRUNK_DTYPE_NONE;
}

// Bind the previous-recycle state captured during an R10 forward run
// (preserve_prev_in_device_view = 1) directly on device without host copies.
static inline int32_t hl_grad_prev_from_device_view(const HlTrunkDeviceView* view,
                                                     uint8_t reuse_target_feat_atoms,
                                                     HlGradPrevState* out_prev) {
  if (!view || !out_prev || view->tokens <= 0) return HL_GRAD_ERR_INVALID_ARG;
  if (view->prev_pair_dtype == HL_TRUNK_DTYPE_NONE || !view->prev_pair || !view->prev_single) {
    return HL_GRAD_ERR_STATE;
  }
  hl_grad_prev_state_init(out_prev);
  out_prev->memory_space = HL_TRUNK_MEM_DEVICE;
  out_prev->tokens = view->tokens;
  out_prev->prev_pair_dtype = view->prev_pair_dtype;
  out_prev->prev_pair = view->prev_pair;
  out_prev->prev_single = view->prev_single;
  if (reuse_target_feat_atoms && view->target_feat &&
      view->target_feat_width == HL_GRAD_TARGET_FEAT_WIDTH) {
    out_prev->atom_token_act = view->target_feat;
    out_prev->atom_act_stride = HL_GRAD_TARGET_FEAT_WIDTH;
    out_prev->atom_act_col_offset = HL_GRAD_TARGET_TOKEN_WIDTH;
  }
  return HL_GRAD_OK;
}

// The optional pair-only prefix omits single. A null prev_single already
// means zero in the grad API, and the AF3 pair track is independent of it.
// Bind the final pair/single emitted by a detached prefix run (e.g. recycles = 9
// -> 10 completed passes). The view borrows device buffers from the trunk engine.
static inline int32_t hl_grad_prev_from_prefix_view(const HlTrunkDeviceView* view,
                                                     uint8_t reuse_target_feat_atoms,
                                                     HlGradPrevState* out_prev) {
  if (!view || !out_prev || view->tokens <= 0) return HL_GRAD_ERR_INVALID_ARG;
  if (view->pair_dtype == HL_TRUNK_DTYPE_NONE || !view->pair) {
    return HL_GRAD_ERR_STATE;
  }
  hl_grad_prev_state_init(out_prev);
  out_prev->memory_space = HL_TRUNK_MEM_DEVICE;
  out_prev->tokens = view->tokens;
  out_prev->prev_pair_dtype = view->pair_dtype;
  out_prev->prev_pair = view->pair;
  out_prev->prev_single = view->single;
  if (reuse_target_feat_atoms && view->target_feat &&
      view->target_feat_width == HL_GRAD_TARGET_FEAT_WIDTH) {
    out_prev->atom_token_act = view->target_feat;
    out_prev->atom_act_stride = HL_GRAD_TARGET_FEAT_WIDTH;
    out_prev->atom_act_col_offset = HL_GRAD_TARGET_TOKEN_WIDTH;
  }
  return HL_GRAD_OK;
}

static inline void hl_grad_soft_input_init(HlGradSoftInput* soft) {
  memset(soft, 0, sizeof(*soft));
  soft->struct_size = (uint32_t)sizeof(*soft);
  soft->memory_space = HL_TRUNK_MEM_HOST;
  soft->kind = HL_GRAD_SOFT_RAW_SEQ;
  soft->profile_mode = HL_TRUNK_PROFILE_QUERY_ONLY;
  soft->query_only_msa = -1;
  soft->template_gradient = -1;
}

static inline void hl_grad_run_options_init(HlGradRunOptions* opts) {
  memset(opts, 0, sizeof(*opts));
  opts->struct_size = (uint32_t)sizeof(*opts);
  opts->precision_override = -1;
  opts->keep_pf_saves_override = -1;
  opts->strict_distogram_f32 = 1;
  opts->check_finite = 1;
}

static inline void hl_grad_outputs_init(HlGradOutputs* out) {
  memset(out, 0, sizeof(*out));
  out->struct_size = (uint32_t)sizeof(*out);
  out->memory_space = HL_TRUNK_MEM_HOST;
}

HL_GRAD_API uint32_t hl_grad_abi_version(void);
HL_GRAD_API uint32_t hl_grad_compiled_real_bytes(void);
HL_GRAD_API const char* hl_grad_last_error(void);

// Safe with engine == NULL (reports ABI, compiled real width, and CUDA device query).
HL_GRAD_API int32_t hl_grad_probe_readiness(const HlGradEngine* engine, HlGradReadiness* out_readiness);

HL_GRAD_API int32_t hl_grad_create(const HlGradConfig* config, HlGradEngine** out_engine);
HL_GRAD_API void hl_grad_destroy(HlGradEngine* engine);

HL_GRAD_API int32_t hl_grad_set_carrier(HlGradEngine* engine,
                                          const HlTrunkCarrier* carrier,
                                          const HlGradCarrierAux* aux);

// Copy the active carrier's official token_atoms_to_pseudo_beta Cbeta/atom mapping
// (any output pointer may be NULL; out_atom_slots receives idx[t] - t * dense or -1).
HL_GRAD_API int32_t hl_grad_get_pseudo_beta(const HlGradEngine* engine,
                                              int32_t tokens,
                                              int32_t* out_atom_indices,
                                              int32_t* out_atom_slots,
                                              float* out_mask);

// Phase 1: execute final-recycle forward pass with checkpointed block inputs saved.
HL_GRAD_API int32_t hl_grad_forward_save(HlGradEngine* engine,
                                           const HlGradPrevState* prev,
                                           const HlGradSoftInput* soft,
                                           const HlGradRunOptions* options,
                                           float* out_distogram_logits,
                                           int32_t out_memory_space,
                                           HlGradStats* stats);

// Phase 2: pull raw logit cotangent d_logits [N, N, bins] (symmetrized or unsymmetrized)
// back to pseudo20 [K, 20] (and any optional outputs) from the last saved forward pass.
// Non-destructive with respect to saved block inputs.
HL_GRAD_API int32_t hl_grad_backward(HlGradEngine* engine,
                                       const float* d_logits,
                                       int32_t d_logits_memory_space,
                                       const HlGradRunOptions* options,
                                       HlGradOutputs* outputs,
                                       HlGradStats* stats);

// Single-call end-to-end last-recycle forward + backward (raw d_logits -> pseudo20 rows).
HL_GRAD_API int32_t hl_grad_vjp(HlGradEngine* engine,
                                  const HlGradPrevState* prev,
                                  const HlGradSoftInput* soft,
                                  const float* d_logits,
                                  int32_t d_logits_memory_space,
                                  const HlGradRunOptions* options,
                                  HlGradOutputs* outputs,
                                  HlGradStats* stats);

// Optional memory-for-compute tradeoff for serialized joint VJPs. Call
// between a completed host forward and the next state. A nonzero generation
// is single-use. Rebind the original, immutable inputs before consuming it.
// A successful save replaces the one slot and sets stored=1. A miss sets
// stored=0 and leaves the slot alone. Resizing, an isolated Pairformer VJP,
// atom-cache invalidation and releasing saved state or scratch clear it.
// A substituted pair input or mask returns HL_GRAD_ERR_STATE. The ticket is
// consumed on comparison, including mismatch. Use the engine-owned stream.
HL_GRAD_API int32_t hl_grad_park_pairs(HlGradEngine* engine, uint64_t generation, int32_t* stored);
HL_GRAD_API int32_t hl_grad_vjp_parked(HlGradEngine* engine,
                                       const HlGradPrevState* prev,
                                       const HlGradSoftInput* soft,
                                       const float* d_logits,
                                       int32_t d_logits_memory_space,
                                       const HlGradRunOptions* options,
                                       HlGradOutputs* outputs,
                                       HlGradStats* stats, uint64_t generation);

// Isolated frozen-input Pairformer stack + raw symmetrized distogram head last-pass VJP.
// Does not require an active carrier or soft overlay.
HL_GRAD_API int32_t hl_grad_pairformer_vjp(HlGradEngine* engine,
                                             int32_t tokens,
                                             const void* pair_in,
                                             int32_t pair_in_dtype,
                                             const float* single_in,
                                             const float* seq_mask,
                                             const float* d_logits,
                                             int32_t in_memory_space,
                                             const HlGradRunOptions* options,
                                             float* out_distogram_logits,
                                             float* out_grad_pair,
                                             float* out_grad_single,
                                             int32_t out_memory_space,
                                             HlGradStats* stats);

HL_GRAD_API int32_t hl_grad_invalidate_atom_cache(HlGradEngine* engine);
HL_GRAD_API int32_t hl_grad_release_saved(HlGradEngine* engine);
HL_GRAD_API int32_t hl_grad_release_scratch(HlGradEngine* engine);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // HL_TRUNK_GRAD_H_
