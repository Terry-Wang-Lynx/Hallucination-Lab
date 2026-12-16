// Pure C11/C++17 ABI for the standalone native CUDA AF3 trunk-only R10 forward
// engine and raw distogram-logits / pair / single seam.
//
// Adapts frozen colabfold-cuda (commit 11f29c46747a7c20627436b85bf5c46a70245545)
// without loading diffusion/confidence weights or running diffusion passes.
// Callers do not need CUDA toolkit headers to include this file.
#ifndef SBP_TRUNK_FORWARD_H_
#define SBP_TRUNK_FORWARD_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SBP_TRUNK_API __attribute__((visibility("default")))
#else
#define SBP_TRUNK_API
#endif

#define SBP_TRUNK_ABI_VERSION 1u
#define SBP_TRUNK_DEFAULT_RECYCLES 10
#define SBP_TRUNK_DEFAULT_MSA_CAP 1024
#define SBP_TRUNK_DEFAULT_ATOM_CACHE 8
#define SBP_TRUNK_RESTYPE_WIDTH 31
#define SBP_TRUNK_ATOM_ACT_WIDTH 384
#define SBP_TRUNK_TARGET_FEAT_WIDTH 447

typedef struct SbpTrunkEngine SbpTrunkEngine;

typedef enum SbpTrunkStatus {
  SBP_TRUNK_OK = 0,
  SBP_TRUNK_ERR_INVALID_ARG = 1,
  SBP_TRUNK_ERR_STATE = 2,
  SBP_TRUNK_ERR_IO = 3,
  SBP_TRUNK_ERR_BUNDLE = 4,
  SBP_TRUNK_ERR_CUDA = 5,
  SBP_TRUNK_ERR_CUBLAS = 6,
  SBP_TRUNK_ERR_NONFINITE = 7,
  SBP_TRUNK_ERR_OOM = 8
} SbpTrunkStatus;

typedef enum SbpTrunkPrecision {
  SBP_TRUNK_PREC_FP32 = 0,       // float32 activations/pair, F32_TF32 = false
  SBP_TRUNK_PREC_TF32 = 1,       // float32 activations/pair, F32_TF32 = true
  SBP_TRUNK_PREC_FP16_BF16 = 2,  // float16 stage GEMMs, bf16 pair (when eligible), FP8 disabled
  SBP_TRUNK_PREC_FAST_FP8 = 3,   // float16/fp8-e4m3 (sm_89) stage kernels, bf16 pair (when eligible)
  SBP_TRUNK_PREC_FP16_PAIR32 = 4 // float16 stage GEMMs, float32 pair residuals, FP8 disabled
} SbpTrunkPrecision;

typedef enum SbpTrunkProfileMode {
  SBP_TRUNK_PROFILE_NATIVE = 0,      // soft aatype + row-0 MSA; carrier profile unchanged
  SBP_TRUNK_PROFILE_REPLACE = 1,     // soft aatype + soft/explicit profile + row-0 MSA
  SBP_TRUNK_PROFILE_QUERY_ONLY = 2   // soft aatype + soft profile + every active (msa_mask != 0) MSA cell
} SbpTrunkProfileMode;

typedef enum SbpTrunkMemorySpace {
  SBP_TRUNK_MEM_HOST = 0,
  SBP_TRUNK_MEM_DEVICE = 1
} SbpTrunkMemorySpace;

typedef enum SbpTrunkDtype {
  SBP_TRUNK_DTYPE_NONE = 0,
  SBP_TRUNK_DTYPE_F32 = 1,
  SBP_TRUNK_DTYPE_BF16 = 2
} SbpTrunkDtype;

typedef enum SbpTrunkMsaDrawMode {
  SBP_TRUNK_MSA_PREFIX = 0,  // first S rows in order (required for in-memory carriers)
  SBP_TRUNK_MSA_PASS = 1,    // AF3 per-pass draw (directory carriers with pool P > S)
  SBP_TRUNK_MSA_SLOT = 2     // colabfold slot-filled per-pass draw (directory carriers with pool P > S)
} SbpTrunkMsaDrawMode;

typedef struct SbpTrunkConfig {
  uint32_t struct_size;
  const char* bundle_dir;
  int32_t device_id;            // -1 keeps current CUDA device
  int32_t precision;            // SbpTrunkPrecision
  int32_t msa_cap;              // <= 0 selects SBP_TRUNK_DEFAULT_MSA_CAP (1024)
  int32_t atom_cache_capacity;  // < 0 selects SBP_TRUNK_DEFAULT_ATOM_CACHE (8); 0 disables cache
  uint8_t warm_half_weights;    // prebuild FP16 mirror of weight segment for FP16_BF16/FAST_FP8
  uint8_t warm_cublas;          // run lightweight cuBLAS tensor-op warmup during init
  uint8_t allow_non_af3_family; // reserved; must be 0 (stock AF3 only)
  uint8_t reserved[5];
  double memory_budget_gb;      // <= 0 disables upstream memBudget reservation
} SbpTrunkConfig;

typedef struct SbpTrunkModelInfo {
  int32_t pair_channels;
  int32_t single_channels;
  int32_t msa_channels;
  int32_t target_feat_width;
  int32_t distogram_bins;
  int32_t msa_blocks;
  int32_t pairformer_blocks;
  int32_t template_blocks;
  int32_t template_channels;
  int32_t precision;
  int32_t device_id;
  int32_t compute_capability;
  uint8_t fp8_enabled;
  uint8_t reserved[3];
  uint64_t weight_device_bytes;
} SbpTrunkModelInfo;

typedef struct SbpTrunkGather {
  const int32_t* indices;
  const float* mask;
} SbpTrunkGather;

typedef struct SbpTrunkTemplatePass {
  int32_t repeat;
  int32_t distogram_bins;           // required (> 0, typically 39) when has_geometry != 0
  uint8_t has_geometry;             // 0 for blank slot(s), 1 for template with pairwise geometry
  uint8_t reserved[7];
  const int32_t* aatype;            // [tokens]
  const int32_t* distogram_bin;     // [tokens * tokens], -1 for absent (when has_geometry != 0)
  const float* pseudo_beta_mask_2d; // [tokens * tokens] (when has_geometry != 0)
  const float* unit_vector;         // [tokens * tokens * 3] (when has_geometry != 0)
  const float* backbone_mask_2d;    // [tokens * tokens] (when has_geometry != 0)
} SbpTrunkTemplatePass;

typedef struct SbpTrunkCarrier {
  uint32_t struct_size;
  int32_t memory_space;          // SbpTrunkMemorySpace for tensor arrays below
  int32_t tokens;                // N >= 1 (including bucket padding, if any)
  int32_t dense;                 // D >= 1 (24 for stock AF3)
  int32_t subsets;               // >= 1
  int32_t queries;               // >= 1 (32 for stock AF3)
  int32_t keys;                  // >= 1 (<= 128 for stock AF3)
  int32_t msa_rows;              // S >= 1 (e.g. 2 compact query-only, or 1024 full AF3)
  int32_t template_total_slots;  // >= 1 (4 for stock AF3)
  int32_t template_pass_count;   // >= 1 (e.g. 1 collapsed pass with repeat = 4)

  const int32_t* aatype;               // [N]
  const float* profile;                // [N * 31]
  const float* deletion_mean;          // [N]
  const int32_t* msa_rows_data;        // [S * N]
  const float* deletion_matrix;        // [S * N]
  const float* msa_mask;               // [S * N]
  const int32_t* residue_index;        // [N]
  const int32_t* token_index;          // [N]
  const int32_t* asym_id;              // [N]
  const int32_t* entity_id;            // [N]
  const int32_t* sym_id;               // [N]
  const float* seq_mask;               // [N]
  const float* bond_matrix;            // [N * N], optional (NULL omits bond embedding)

  const float* ref_pos;                // [N * D * 3]
  const float* ref_mask;               // [N * D]
  const int32_t* ref_element;          // [N * D]
  const float* ref_charge;             // [N * D]
  const int32_t* ref_atom_name_chars;  // [N * D * 4]
  const int32_t* ref_space_uid;        // [N * D]

  SbpTrunkGather token_atoms_to_queries;  // [subsets * queries]
  SbpTrunkGather queries_to_keys;         // [subsets * keys]
  SbpTrunkGather queries_to_token_atoms;  // [N * D]
  SbpTrunkGather tokens_to_queries;       // [subsets * queries]
  SbpTrunkGather tokens_to_keys;          // [subsets * keys]

  // Host array of template_pass_count descriptors; tensor pointers inside each
  // descriptor reside in memory_space.
  const SbpTrunkTemplatePass* template_passes;

  uint8_t has_atom_content_key;    // optional 32-byte digest for atom_token_act cache lookup
  uint8_t validate_gather_bounds;  // host memory only: verify active gather indices are in bounds
  uint8_t reserved[6];
  uint8_t atom_content_key[32];
  void* stream;                    // optional cudaStream_t (NULL uses engine stream)
} SbpTrunkCarrier;

typedef struct SbpTrunkSoftSeq {
  uint32_t struct_size;
  int32_t memory_space;        // SbpTrunkMemorySpace
  int32_t tokens;              // must equal active carrier tokens
  int32_t profile_mode;        // SbpTrunkProfileMode
  const float* pseudo_seq;     // [N * 31]; NULL disables soft override
  const float* profile_seq;    // [N * 31]; only allowed in REPLACE mode (NULL reuses pseudo_seq)
  const uint8_t* design_mask;  // [N]; required when pseudo_seq != NULL
} SbpTrunkSoftSeq;

typedef struct SbpTrunkRunOptions {
  uint32_t struct_size;
  int32_t recycles;                     // >= 0; executes recycles + 1 passes (default 10 -> 11 passes)
  int32_t msa_draw_mode;                // SbpTrunkMsaDrawMode
  int32_t init_memory_space;            // SbpTrunkMemorySpace for init_prev_{pair,single}
  uint64_t msa_seed;                    // RNG seed for directory carriers with pool P > S
  const float* init_prev_pair;          // [N * N * C] float32, optional (NULL = zeros)
  const float* init_prev_single;        // [N * Cs] float32, optional (NULL = zeros)
  uint8_t allow_cuda_graph;             // capture/replay recycle passes (pass >= 1) when eligible
  uint8_t check_finite;                 // check every requested output tensor for NaN/Inf
  uint8_t compute_distogram_even_if_null;
  uint8_t preserve_prev_in_device_view; // keep pass-recycles input in device view even if in-place
  uint8_t sync_device_outputs;          // synchronize stream before returning for DEVICE outputs
  uint8_t strict_distogram_f32;         // disable TF32 for distogram half_logits linear layer
  uint8_t reserved[2];
  void* stream;                         // optional cudaStream_t (NULL uses engine stream)
} SbpTrunkRunOptions;

typedef struct SbpTrunkOutputs {
  uint32_t struct_size;
  int32_t memory_space;     // SbpTrunkMemorySpace for all non-NULL outputs
  float* distogram_logits;  // [N * N * 64] raw symmetrized logits (optional)
  float* pair;              // [N * N * 128] directed final pair embedding (optional)
  float* single;            // [N * 384] final single embedding (optional)
  float* prev_pair;         // [N * N * 128] recycled pair entering final pass (optional)
  float* prev_single;       // [N * 384] recycled single entering final pass (optional)
  float* target_feat;       // [N * 447] post-injection target features (optional)
} SbpTrunkOutputs;

typedef struct SbpTrunkRunStats {
  int32_t passes_run;
  int32_t tokens;
  int32_t msa_rows_used;
  int32_t pair_channels;
  int32_t single_channels;
  int32_t distogram_bins;
  int32_t target_feat_width;
  uint8_t pair_is_bf16_internal;
  uint8_t in_place_recycle;
  uint8_t fp8_enabled;
  uint8_t mask_all_ones;
  uint8_t atom_encoder_cache_hit;
  uint8_t cuda_graph_captured;
  uint8_t cuda_graph_replayed;
  uint8_t soft_seq_active;
  uint8_t timing_synchronized;
  uint8_t reserved[7];
  double atom_encoder_ms;
  double trunk_ms;
  double head_and_copy_ms;
  double total_ms;
} SbpTrunkRunStats;

// These pointers borrow engine memory. Consume or copy the arrays before
// another forward pass can overwrite them. run_generation identifies the pass.
typedef struct SbpTrunkDeviceView {
  int32_t tokens;
  int32_t msa_rows_used;
  int32_t pair_channels;
  int32_t single_channels;
  int32_t distogram_bins;
  int32_t target_feat_width;
  int32_t pair_dtype;           // SbpTrunkDtype (F32 or BF16)
  int32_t prev_pair_dtype;      // SbpTrunkDtype (NONE, F32, or BF16)
  uint64_t run_generation;
  const void* pair;             // [N, N, C] in pair_dtype
  const float* single;          // [N, Cs] in F32
  const void* prev_pair;        // [N, N, C] in prev_pair_dtype (NULL if NONE)
  const float* prev_single;     // [N, Cs] in F32 (NULL if unavailable)
  const float* target_feat;     // [N, F] in F32
  const float* distogram_logits;// [N, N, bins] in F32 (NULL if not computed)
} SbpTrunkDeviceView;

static inline void sbp_trunk_config_init(SbpTrunkConfig* cfg) {
  memset(cfg, 0, sizeof(*cfg));
  cfg->struct_size = (uint32_t)sizeof(*cfg);
  cfg->device_id = -1;
  cfg->precision = SBP_TRUNK_PREC_FP16_BF16;
  cfg->msa_cap = SBP_TRUNK_DEFAULT_MSA_CAP;
  cfg->atom_cache_capacity = SBP_TRUNK_DEFAULT_ATOM_CACHE;
  cfg->warm_half_weights = 1;
  cfg->warm_cublas = 1;
}

static inline void sbp_trunk_carrier_init(SbpTrunkCarrier* carrier) {
  memset(carrier, 0, sizeof(*carrier));
  carrier->struct_size = (uint32_t)sizeof(*carrier);
  carrier->memory_space = SBP_TRUNK_MEM_HOST;
  carrier->validate_gather_bounds = 1;
}

static inline void sbp_trunk_soft_seq_init(SbpTrunkSoftSeq* soft) {
  memset(soft, 0, sizeof(*soft));
  soft->struct_size = (uint32_t)sizeof(*soft);
  soft->memory_space = SBP_TRUNK_MEM_HOST;
  soft->profile_mode = SBP_TRUNK_PROFILE_QUERY_ONLY;
}

static inline void sbp_trunk_run_options_init(SbpTrunkRunOptions* opts) {
  memset(opts, 0, sizeof(*opts));
  opts->struct_size = (uint32_t)sizeof(*opts);
  opts->recycles = SBP_TRUNK_DEFAULT_RECYCLES;
  opts->msa_draw_mode = SBP_TRUNK_MSA_PREFIX;
  opts->init_memory_space = SBP_TRUNK_MEM_HOST;
  opts->allow_cuda_graph = 1;
  opts->check_finite = 1;
  opts->strict_distogram_f32 = 1;
}

static inline void sbp_trunk_outputs_init(SbpTrunkOutputs* out) {
  memset(out, 0, sizeof(*out));
  out->struct_size = (uint32_t)sizeof(*out);
  out->memory_space = SBP_TRUNK_MEM_HOST;
}

SBP_TRUNK_API uint32_t sbp_trunk_abi_version(void);
SBP_TRUNK_API const char* sbp_trunk_last_error(void);

SBP_TRUNK_API int32_t sbp_trunk_create(const SbpTrunkConfig* config, SbpTrunkEngine** out_engine);
SBP_TRUNK_API void sbp_trunk_destroy(SbpTrunkEngine* engine);
SBP_TRUNK_API int32_t sbp_trunk_model_info(const SbpTrunkEngine* engine, SbpTrunkModelInfo* out_info);

SBP_TRUNK_API int32_t sbp_trunk_set_carrier(SbpTrunkEngine* engine, const SbpTrunkCarrier* carrier);
SBP_TRUNK_API int32_t sbp_trunk_load_carrier_dir(SbpTrunkEngine* engine, const char* model_dir,
                                                 int32_t msa_cap_override);

// soft_seq may be NULL (pure hard carrier). options may be NULL (defaults: R10,
// prefix MSA, CUDA graph enabled, finite check enabled, strict distogram f32).
SBP_TRUNK_API int32_t sbp_trunk_run(SbpTrunkEngine* engine,
                                    const SbpTrunkSoftSeq* soft_seq,
                                    const SbpTrunkRunOptions* options,
                                    SbpTrunkOutputs* outputs,
                                    SbpTrunkRunStats* stats);

SBP_TRUNK_API int32_t sbp_trunk_last_device_view(const SbpTrunkEngine* engine,
                                                 SbpTrunkDeviceView* out_view);

SBP_TRUNK_API int32_t sbp_trunk_distogram_from_pair(SbpTrunkEngine* engine,
                                                    const float* pair_f32,
                                                    int32_t tokens,
                                                    int32_t memory_space,
                                                    uint8_t strict_f32,
                                                    void* stream,
                                                    float* out_logits_f32);

SBP_TRUNK_API int32_t sbp_trunk_invalidate_atom_cache(SbpTrunkEngine* engine);
SBP_TRUNK_API int32_t sbp_trunk_invalidate_graph(SbpTrunkEngine* engine);
SBP_TRUNK_API int32_t sbp_trunk_release_scratch(SbpTrunkEngine* engine);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // SBP_TRUNK_FORWARD_H_
