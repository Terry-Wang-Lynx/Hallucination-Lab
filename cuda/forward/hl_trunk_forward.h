// Pure C11/C++17 ABI for the standalone native CUDA AF3 trunk-only R10 forward
// engine and raw distogram-logits / pair / single seam.
//
// Adapts frozen colabfold-cuda (commit 11f29c46747a7c20627436b85bf5c46a70245545)
// without loading diffusion/confidence weights or running diffusion passes.
// Callers do not need CUDA toolkit headers to include this file.
#ifndef HL_TRUNK_FORWARD_H_
#define HL_TRUNK_FORWARD_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HL_TRUNK_API __attribute__((visibility("default")))
#else
#define HL_TRUNK_API
#endif

#define HL_TRUNK_ABI_VERSION 1u
#define HL_TRUNK_DEFAULT_RECYCLES 10
#define HL_TRUNK_DEFAULT_MSA_CAP 1024
#define HL_TRUNK_DEFAULT_ATOM_CACHE 8
#define HL_TRUNK_RESTYPE_WIDTH 31
#define HL_TRUNK_ATOM_ACT_WIDTH 384
#define HL_TRUNK_TARGET_FEAT_WIDTH 447

typedef struct HlTrunkEngine HlTrunkEngine;

typedef enum HlTrunkStatus {
  HL_TRUNK_OK = 0,
  HL_TRUNK_ERR_INVALID_ARG = 1,
  HL_TRUNK_ERR_STATE = 2,
  HL_TRUNK_ERR_IO = 3,
  HL_TRUNK_ERR_BUNDLE = 4,
  HL_TRUNK_ERR_CUDA = 5,
  HL_TRUNK_ERR_CUBLAS = 6,
  HL_TRUNK_ERR_NONFINITE = 7,
  HL_TRUNK_ERR_OOM = 8
} HlTrunkStatus;

typedef enum HlTrunkPrecision {
  HL_TRUNK_PREC_FP32 = 0,       // float32 activations/pair, F32_TF32 = false
  HL_TRUNK_PREC_TF32 = 1,       // float32 activations/pair, F32_TF32 = true
  HL_TRUNK_PREC_FP16_BF16 = 2,  // float16 stage GEMMs, bf16 pair (when eligible), FP8 disabled
  HL_TRUNK_PREC_FAST_FP8 = 3,   // float16/fp8-e4m3 (sm_89) stage kernels, bf16 pair (when eligible)
  HL_TRUNK_PREC_FP16_PAIR32 = 4 // float16 stage GEMMs, float32 pair residuals, FP8 disabled
} HlTrunkPrecision;

typedef enum HlTrunkProfileMode {
  HL_TRUNK_PROFILE_NATIVE = 0,      // soft aatype + row-0 MSA; carrier profile unchanged
  HL_TRUNK_PROFILE_REPLACE = 1,     // soft aatype + soft/explicit profile + row-0 MSA
  HL_TRUNK_PROFILE_QUERY_ONLY = 2   // soft aatype + soft profile + every active (msa_mask != 0) MSA cell
} HlTrunkProfileMode;

typedef enum HlTrunkMemorySpace {
  HL_TRUNK_MEM_HOST = 0,
  HL_TRUNK_MEM_DEVICE = 1
} HlTrunkMemorySpace;

typedef enum HlTrunkDtype {
  HL_TRUNK_DTYPE_NONE = 0,
  HL_TRUNK_DTYPE_F32 = 1,
  HL_TRUNK_DTYPE_BF16 = 2
} HlTrunkDtype;

typedef enum HlTrunkMsaDrawMode {
  HL_TRUNK_MSA_PREFIX = 0,  // first S rows in order (required for in-memory carriers)
  HL_TRUNK_MSA_PASS = 1,    // reserved (unsupported for in-memory carriers)
  HL_TRUNK_MSA_SLOT = 2     // reserved (unsupported for in-memory carriers)
} HlTrunkMsaDrawMode;

typedef struct HlTrunkConfig {
  uint32_t struct_size;
  const char* bundle_dir;
  int32_t device_id;            // -1 keeps current CUDA device
  int32_t precision;            // HlTrunkPrecision
  int32_t msa_cap;              // <= 0 selects HL_TRUNK_DEFAULT_MSA_CAP (1024)
  int32_t atom_cache_capacity;  // < 0 selects HL_TRUNK_DEFAULT_ATOM_CACHE (8); 0 disables cache
  uint8_t warm_half_weights;    // prebuild FP16 mirror of weight segment for FP16_BF16/FAST_FP8
  uint8_t warm_cublas;          // run lightweight cuBLAS tensor-op warmup during init
  uint8_t allow_non_af3_family; // reserved; must be 0 (stock AF3 only)
  uint8_t reserved[5];
  double memory_budget_gb;      // <= 0 disables upstream memBudget reservation
} HlTrunkConfig;

typedef struct HlTrunkModelInfo {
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
} HlTrunkModelInfo;

typedef struct HlTrunkGather {
  const int32_t* indices;
  const float* mask;
} HlTrunkGather;

typedef struct HlTrunkTemplatePass {
  int32_t repeat;
  int32_t distogram_bins;           // required (> 0, typically 39) when has_geometry != 0
  uint8_t has_geometry;             // 0 for blank slot(s), 1 for template with pairwise geometry
  uint8_t reserved[7];
  const int32_t* aatype;            // [tokens]
  const int32_t* distogram_bin;     // [tokens * tokens], -1 for absent (when has_geometry != 0)
  const float* pseudo_beta_mask_2d; // [tokens * tokens] (when has_geometry != 0)
  const float* unit_vector;         // [tokens * tokens * 3] (when has_geometry != 0)
  const float* backbone_mask_2d;    // [tokens * tokens] (when has_geometry != 0)
} HlTrunkTemplatePass;

typedef struct HlTrunkCarrier {
  uint32_t struct_size;
  int32_t memory_space;          // HlTrunkMemorySpace for tensor arrays below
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

  HlTrunkGather token_atoms_to_queries;  // [subsets * queries]
  HlTrunkGather queries_to_keys;         // [subsets * keys]
  HlTrunkGather queries_to_token_atoms;  // [N * D]
  HlTrunkGather tokens_to_queries;       // [subsets * queries]
  HlTrunkGather tokens_to_keys;          // [subsets * keys]

  // Host array of template_pass_count descriptors; tensor pointers inside each
  // descriptor reside in memory_space.
  const HlTrunkTemplatePass* template_passes;

  uint8_t has_atom_content_key;    // optional 32-byte digest for atom_token_act cache lookup
  uint8_t validate_gather_bounds;  // host memory only: verify active gather indices are in bounds
  uint8_t reserved[6];
  uint8_t atom_content_key[32];
  void* stream;                    // optional cudaStream_t (NULL uses engine stream)
} HlTrunkCarrier;

typedef struct HlTrunkSoftSeq {
  uint32_t struct_size;
  int32_t memory_space;        // HlTrunkMemorySpace
  int32_t tokens;              // must equal active carrier tokens
  int32_t profile_mode;        // HlTrunkProfileMode
  const float* pseudo_seq;     // [N * 31]; NULL disables soft override
  const float* profile_seq;    // [N * 31]; only allowed in REPLACE mode (NULL reuses pseudo_seq)
  const uint8_t* design_mask;  // [N]; required when pseudo_seq != NULL
} HlTrunkSoftSeq;

typedef struct HlTrunkRunOptions {
  uint32_t struct_size;
  int32_t recycles;                     // >= 0; executes recycles + 1 passes (default 10 -> 11 passes)
  int32_t msa_draw_mode;                // HlTrunkMsaDrawMode
  int32_t init_memory_space;            // HlTrunkMemorySpace for init_prev_{pair,single}
  uint64_t msa_seed;                    // reserved (unused for in-memory carriers)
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
} HlTrunkRunOptions;

typedef struct HlTrunkOutputs {
  uint32_t struct_size;
  int32_t memory_space;     // HlTrunkMemorySpace for all non-NULL outputs
  float* distogram_logits;  // [N * N * 64] raw symmetrized logits (optional)
  float* pair;              // [N * N * 128] directed final pair embedding (optional)
  float* single;            // [N * 384] final single embedding (optional)
  float* prev_pair;         // [N * N * 128] recycled pair entering final pass (optional)
  float* prev_single;       // [N * 384] recycled single entering final pass (optional)
  float* target_feat;       // [N * 447] post-injection target features (optional)
} HlTrunkOutputs;

typedef struct HlTrunkRunStats {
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
} HlTrunkRunStats;

// These pointers borrow engine memory. Consume or copy the arrays before
// another forward pass can overwrite them. run_generation identifies the pass.
typedef struct HlTrunkDeviceView {
  int32_t tokens;
  int32_t msa_rows_used;
  int32_t pair_channels;
  int32_t single_channels;
  int32_t distogram_bins;
  int32_t target_feat_width;
  int32_t pair_dtype;           // HlTrunkDtype (F32 or BF16)
  int32_t prev_pair_dtype;      // HlTrunkDtype (NONE, F32, or BF16)
  uint64_t run_generation;
  const void* pair;             // [N, N, C] in pair_dtype
  const float* single;          // [N, Cs] in F32
  const void* prev_pair;        // [N, N, C] in prev_pair_dtype (NULL if NONE)
  const float* prev_single;     // [N, Cs] in F32 (NULL if unavailable)
  const float* target_feat;     // [N, F] in F32
  const float* distogram_logits;// [N, N, bins] in F32 (NULL if not computed)
} HlTrunkDeviceView;

static inline void hl_trunk_config_init(HlTrunkConfig* cfg) {
  memset(cfg, 0, sizeof(*cfg));
  cfg->struct_size = (uint32_t)sizeof(*cfg);
  cfg->device_id = -1;
  cfg->precision = HL_TRUNK_PREC_FP16_BF16;
  cfg->msa_cap = HL_TRUNK_DEFAULT_MSA_CAP;
  cfg->atom_cache_capacity = HL_TRUNK_DEFAULT_ATOM_CACHE;
  cfg->warm_half_weights = 1;
  cfg->warm_cublas = 1;
}

static inline void hl_trunk_carrier_init(HlTrunkCarrier* carrier) {
  memset(carrier, 0, sizeof(*carrier));
  carrier->struct_size = (uint32_t)sizeof(*carrier);
  carrier->memory_space = HL_TRUNK_MEM_HOST;
  carrier->validate_gather_bounds = 1;
}

static inline void hl_trunk_soft_seq_init(HlTrunkSoftSeq* soft) {
  memset(soft, 0, sizeof(*soft));
  soft->struct_size = (uint32_t)sizeof(*soft);
  soft->memory_space = HL_TRUNK_MEM_HOST;
  soft->profile_mode = HL_TRUNK_PROFILE_QUERY_ONLY;
}

static inline void hl_trunk_run_options_init(HlTrunkRunOptions* opts) {
  memset(opts, 0, sizeof(*opts));
  opts->struct_size = (uint32_t)sizeof(*opts);
  opts->recycles = HL_TRUNK_DEFAULT_RECYCLES;
  opts->msa_draw_mode = HL_TRUNK_MSA_PREFIX;
  opts->init_memory_space = HL_TRUNK_MEM_HOST;
  opts->allow_cuda_graph = 1;
  opts->check_finite = 1;
  opts->strict_distogram_f32 = 1;
}

static inline void hl_trunk_outputs_init(HlTrunkOutputs* out) {
  memset(out, 0, sizeof(*out));
  out->struct_size = (uint32_t)sizeof(*out);
  out->memory_space = HL_TRUNK_MEM_HOST;
}

HL_TRUNK_API uint32_t hl_trunk_abi_version(void);
HL_TRUNK_API const char* hl_trunk_last_error(void);

HL_TRUNK_API int32_t hl_trunk_create(const HlTrunkConfig* config, HlTrunkEngine** out_engine);
HL_TRUNK_API void hl_trunk_destroy(HlTrunkEngine* engine);
HL_TRUNK_API int32_t hl_trunk_model_info(const HlTrunkEngine* engine, HlTrunkModelInfo* out_info);

HL_TRUNK_API int32_t hl_trunk_set_carrier(HlTrunkEngine* engine, const HlTrunkCarrier* carrier);

// soft_seq may be NULL (pure hard carrier). options may be NULL (defaults: R10,
// prefix MSA, CUDA graph enabled, finite check enabled, strict distogram f32).
HL_TRUNK_API int32_t hl_trunk_run(HlTrunkEngine* engine,
                                    const HlTrunkSoftSeq* soft_seq,
                                    const HlTrunkRunOptions* options,
                                    HlTrunkOutputs* outputs,
                                    HlTrunkRunStats* stats);

// For distogram-only recycle prefixes. Single outputs and both single
// device-view pointers are unavailable. The regular entry point is unchanged.
HL_TRUNK_API int32_t hl_trunk_run_pair_only(HlTrunkEngine* engine,
                                            const HlTrunkSoftSeq* soft_seq,
                                            const HlTrunkRunOptions* options,
                                            HlTrunkOutputs* outputs,
                                            HlTrunkRunStats* stats);

HL_TRUNK_API int32_t hl_trunk_last_device_view(const HlTrunkEngine* engine,
                                                 HlTrunkDeviceView* out_view);

HL_TRUNK_API int32_t hl_trunk_distogram_from_pair(HlTrunkEngine* engine,
                                                    const float* pair_f32,
                                                    int32_t tokens,
                                                    int32_t memory_space,
                                                    uint8_t strict_f32,
                                                    void* stream,
                                                    float* out_logits_f32);

HL_TRUNK_API int32_t hl_trunk_invalidate_atom_cache(HlTrunkEngine* engine);
HL_TRUNK_API int32_t hl_trunk_invalidate_graph(HlTrunkEngine* engine);
HL_TRUNK_API int32_t hl_trunk_release_scratch(HlTrunkEngine* engine);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // HL_TRUNK_FORWARD_H_
