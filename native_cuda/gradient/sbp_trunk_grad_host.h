// Pure CPU C++17 validation and reference pullback helpers for
// native_cuda_r10/gradient/. Kept free of CUDA headers so contract tests
// compile and run on CPU-only hosts without nvcc.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../forward/sbp_trunk_host.h"
#include "sbp_trunk_grad.h"

namespace sbp_grad {

inline bool validPrecision(int32_t prec, uint32_t real_bytes) {
  if (real_bytes == 8u) return prec == SBP_GRAD_PREC_FP64;
  return prec == SBP_GRAD_PREC_FP32 || prec == SBP_GRAD_PREC_TF32 || prec == SBP_GRAD_PREC_BF16;
}

inline bool validSoftKind(int32_t kind) {
  return kind == SBP_GRAD_SOFT_FROM_HYBRID_DIR || kind == SBP_GRAD_SOFT_DENSE_HYBRID ||
         kind == SBP_GRAD_SOFT_RAW_SEQ;
}

inline bool validPairDtype(int32_t dtype, bool allow_none) {
  if (allow_none && dtype == SBP_TRUNK_DTYPE_NONE) return true;
  return dtype == SBP_TRUNK_DTYPE_F32 || dtype == SBP_TRUNK_DTYPE_BF16;
}

inline bool validateConfig(const SbpGradConfig* cfg, uint32_t real_bytes, std::string& err) {
  if (!cfg) { err = "config is null"; return false; }
  if (cfg->struct_size != sizeof(SbpGradConfig)) { err = "config.struct_size mismatch"; return false; }
  if (!cfg->bundle_dir || !cfg->bundle_dir[0]) { err = "config.bundle_dir must be nonempty"; return false; }
  if (!validPrecision(cfg->precision, real_bytes)) {
    err = real_bytes == 8u
              ? "FP64 (-DGRAD_F64) build only accepts SBP_GRAD_PREC_FP64"
              : "FP32 build accepts only SBP_GRAD_PREC_FP32, SBP_GRAD_PREC_TF32, or SBP_GRAD_PREC_BF16";
    return false;
  }
  if (cfg->allow_non_af3_family != 0) { err = "config.allow_non_af3_family must be 0 (stock AF3 only)"; return false; }
  if (cfg->device_id < -1) { err = "config.device_id must be >= -1"; return false; }
  if (cfg->keep_pf_saves < 0) { err = "config.keep_pf_saves must be >= 0"; return false; }
  return true;
}

inline bool validatePseudoBetaHost(int32_t tokens,
                                   int32_t dense,
                                   const int32_t* indices,
                                   const float* mask,
                                   bool allow_cross_token,
                                   std::vector<int32_t>& out_slots,
                                   int32_t& out_valid_count,
                                   std::string& err) {
  if (tokens <= 0 || dense <= 0) { err = "tokens and dense must be positive"; return false; }
  if (!indices || !mask) { err = "token_atoms_to_pseudo_beta indices and mask are required"; return false; }
  const int64_t atoms = static_cast<int64_t>(tokens) * static_cast<int64_t>(dense);
  out_slots.assign(static_cast<size_t>(tokens), -1);
  out_valid_count = 0;
  for (int32_t t = 0; t < tokens; ++t) {
    const float m = mask[t];
    if (!std::isfinite(m) || m < 0.0f) {
      err = "token_atoms_to_pseudo_beta.mask invalid at token " + std::to_string(t);
      return false;
    }
    if (m > 0.0f) {
      const int32_t idx = indices[t];
      if (idx < 0 || static_cast<int64_t>(idx) >= atoms) {
        err = "token_atoms_to_pseudo_beta.indices out of range at token " + std::to_string(t) + ": " +
              std::to_string(idx);
        return false;
      }
      const int32_t slot = idx - t * dense;
      if (!allow_cross_token && (slot < 0 || slot >= dense)) {
        err = "token_atoms_to_pseudo_beta.indices[" + std::to_string(t) + "]=" + std::to_string(idx) +
              " crosses token boundary (expected [" + std::to_string(t * dense) + ", " +
              std::to_string((t + 1) * dense) + "))";
        return false;
      }
      out_slots[static_cast<size_t>(t)] = slot;
      ++out_valid_count;
    }
  }
  return true;
}

inline bool validateCarrierAux(const SbpGradCarrierAux* aux,
                               int32_t tokens,
                               int32_t dense,
                               std::vector<int32_t>& out_slots,
                               int32_t& out_valid_count,
                               std::string& err) {
  out_slots.clear();
  out_valid_count = 0;
  if (!aux) return true;
  if (aux->struct_size != sizeof(SbpGradCarrierAux)) { err = "aux.struct_size mismatch"; return false; }
  if (!sbp_trunk::validMemorySpace(aux->memory_space)) { err = "invalid aux.memory_space"; return false; }
  if (aux->has_pseudo_beta != 0) {
    if (!aux->token_atoms_to_pseudo_beta.indices || !aux->token_atoms_to_pseudo_beta.mask) {
      err = "aux.has_pseudo_beta set but indices or mask is null";
      return false;
    }
    if (aux->memory_space == SBP_TRUNK_MEM_HOST) {
      return validatePseudoBetaHost(tokens, dense, aux->token_atoms_to_pseudo_beta.indices,
                                    aux->token_atoms_to_pseudo_beta.mask,
                                    aux->allow_cross_token_pseudo_beta != 0, out_slots, out_valid_count, err);
    }
  }
  return true;
}

inline bool validatePrevState(const SbpGradPrevState* prev, int32_t active_tokens, std::string& err) {
  if (!prev) return true;
  if (prev->struct_size != sizeof(SbpGradPrevState)) { err = "prev.struct_size mismatch"; return false; }
  if (!sbp_trunk::validMemorySpace(prev->memory_space)) { err = "invalid prev.memory_space"; return false; }
  if (prev->tokens != active_tokens) {
    err = "prev.tokens (" + std::to_string(prev->tokens) + ") != carrier tokens (" +
          std::to_string(active_tokens) + ")";
    return false;
  }
  if (!validPairDtype(prev->prev_pair_dtype, true)) { err = "invalid prev.prev_pair_dtype"; return false; }
  if (prev->prev_pair_dtype == SBP_TRUNK_DTYPE_NONE && prev->prev_pair != nullptr) {
    err = "prev.prev_pair is non-null while prev_pair_dtype is NONE";
    return false;
  }
  if (prev->prev_pair_dtype != SBP_TRUNK_DTYPE_NONE && prev->prev_pair == nullptr) {
    err = "prev.prev_pair is null for non-NONE prev_pair_dtype";
    return false;
  }
  if (prev->atom_token_act != nullptr) {
    const int32_t stride = prev->atom_act_stride == 0 ? SBP_GRAD_ATOM_ACT_WIDTH : prev->atom_act_stride;
    if (prev->atom_act_col_offset < 0 || stride < prev->atom_act_col_offset + SBP_GRAD_ATOM_ACT_WIDTH) {
      err = "invalid prev atom_act_stride / atom_act_col_offset (need stride >= offset + 384)";
      return false;
    }
  }
  return true;
}

inline bool resolveDesignMaskHost(int32_t tokens,
                                  const int32_t* mask_i32,
                                  const uint8_t* mask_u8,
                                  const int32_t* design_tokens,
                                  int32_t design_count,
                                  std::vector<int32_t>& out_mask,
                                  std::vector<int32_t>& out_tokens,
                                  std::string& err) {
  if (tokens <= 0) { err = "tokens must be positive"; return false; }
  if (mask_i32 && mask_u8) { err = "specify at most one of design_mask_i32 and design_mask_u8"; return false; }
  if (!mask_i32 && !mask_u8 && !design_tokens) {
    err = "specify design_mask_i32, design_mask_u8, or design_tokens";
    return false;
  }
  out_mask.assign(static_cast<size_t>(tokens), 0);
  if (mask_i32) {
    for (int32_t i = 0; i < tokens; ++i) out_mask[static_cast<size_t>(i)] = mask_i32[i] != 0 ? 1 : 0;
  } else if (mask_u8) {
    for (int32_t i = 0; i < tokens; ++i) out_mask[static_cast<size_t>(i)] = mask_u8[i] != 0 ? 1 : 0;
  }
  if (design_tokens) {
    if (design_count < 0 || design_count > tokens) {
      err = "design_count out of range [0, tokens]";
      return false;
    }
    std::vector<int32_t> from_toks(static_cast<size_t>(tokens), 0);
    out_tokens.assign(design_tokens, design_tokens + design_count);
    for (int32_t r = 0; r < design_count; ++r) {
      const int32_t t = out_tokens[static_cast<size_t>(r)];
      if (t < 0 || t >= tokens) {
        err = "design_tokens[" + std::to_string(r) + "]=" + std::to_string(t) + " out of range";
        return false;
      }
      if (from_toks[static_cast<size_t>(t)] != 0) {
        err = "duplicate entry in design_tokens: " + std::to_string(t);
        return false;
      }
      from_toks[static_cast<size_t>(t)] = 1;
    }
    if ((mask_i32 || mask_u8) && from_toks != out_mask) {
      err = "design_mask and design_tokens disagree";
      return false;
    }
    out_mask.swap(from_toks);
  } else {
    out_tokens.clear();
    for (int32_t i = 0; i < tokens; ++i) {
      if (out_mask[static_cast<size_t>(i)] != 0) out_tokens.push_back(i);
    }
    if (design_count != 0 && design_count != static_cast<int32_t>(out_tokens.size())) {
      err = "design_count (" + std::to_string(design_count) + ") != active design_mask popcount (" +
            std::to_string(out_tokens.size()) + ")";
      return false;
    }
  }
  return true;
}

inline bool checkDesignChemistryHost(const std::vector<int32_t>& design_mask,
                                     const float* seq_mask,
                                     const int32_t* is_ligand,
                                     const int32_t* is_dna,
                                     const int32_t* is_rna,
                                     const int32_t* is_modified,
                                     std::string& err) {
  const size_t n = design_mask.size();
  for (size_t i = 0; i < n; ++i) {
    if (design_mask[i] == 0) continue;
    if (seq_mask && !(seq_mask[i] > 0.0f)) {
      err = "design_mask touches padding token (seq_mask <= 0) at index " + std::to_string(i);
      return false;
    }
    if (is_ligand && is_ligand[i] != 0) {
      err = "design_mask touches ligand token at index " + std::to_string(i);
      return false;
    }
    if (is_dna && is_dna[i] != 0) {
      err = "design_mask touches DNA token at index " + std::to_string(i);
      return false;
    }
    if (is_rna && is_rna[i] != 0) {
      err = "design_mask touches RNA token at index " + std::to_string(i);
      return false;
    }
    if (is_modified && is_modified[i] != 0) {
      err = "design_mask touches modified/nonstandard token at index " + std::to_string(i);
      return false;
    }
  }
  return true;
}

inline bool validateSoftInputDescriptor(const SbpGradSoftInput* soft,
                                        int32_t active_tokens,
                                        int32_t active_msa_rows,
                                        bool has_hybrid_overlay,
                                        std::string& err) {
  if (!soft) { err = "soft input descriptor is null"; return false; }
  if (soft->struct_size != sizeof(SbpGradSoftInput)) { err = "soft.struct_size mismatch"; return false; }
  if (!sbp_trunk::validMemorySpace(soft->memory_space)) { err = "invalid soft.memory_space"; return false; }
  if (!validSoftKind(soft->kind)) { err = "invalid soft.kind"; return false; }
  if (soft->template_gradient < -1 || soft->template_gradient > 1) {
    err = "soft.template_gradient must be -1, 0, or 1";
    return false;
  }
  if (soft->kind == SBP_GRAD_SOFT_FROM_HYBRID_DIR) {
    if (!has_hybrid_overlay) {
      err = "SBP_GRAD_SOFT_FROM_HYBRID_DIR requested without a loaded hybrid.* overlay";
      return false;
    }
    if (soft->tokens != 0 && soft->tokens != active_tokens) { err = "soft.tokens mismatch"; return false; }
    if (soft->msa_rows != 0 && soft->msa_rows != active_msa_rows) { err = "soft.msa_rows mismatch"; return false; }
    if (soft->pseudo_seq || soft->pseudo20 || soft->profile_seq || soft->target_token_feat || soft->msa_feat ||
        soft->msa_mask || soft->msa_soft_mask) {
      err = "SBP_GRAD_SOFT_FROM_HYBRID_DIR does not accept override tensor pointers";
      return false;
    }
    return true;
  }
  if (soft->tokens != active_tokens) {
    err = "soft.tokens (" + std::to_string(soft->tokens) + ") != carrier tokens (" +
          std::to_string(active_tokens) + ")";
    return false;
  }
  if (soft->msa_rows != 0 && soft->msa_rows != active_msa_rows) {
    err = "soft.msa_rows (" + std::to_string(soft->msa_rows) + ") != carrier msa_rows (" +
          std::to_string(active_msa_rows) + ")";
    return false;
  }
  if (!sbp_trunk::validProfileMode(soft->profile_mode)) { err = "invalid soft.profile_mode"; return false; }
  if (soft->query_only_msa < -1 || soft->query_only_msa > 1) { err = "soft.query_only_msa must be -1, 0, or 1"; return false; }
  if (soft->tie_profile_to_pseudo != 0 && soft->profile_mode != SBP_TRUNK_PROFILE_REPLACE) {
    err = "soft.tie_profile_to_pseudo is only valid in SBP_TRUNK_PROFILE_REPLACE mode";
    return false;
  }
  if (soft->kind == SBP_GRAD_SOFT_RAW_SEQ) {
    const bool has_full = soft->pseudo_seq != nullptr;
    const bool has_20 = soft->pseudo20 != nullptr;
    if (has_full == has_20) {
      err = "SBP_GRAD_SOFT_RAW_SEQ requires exactly one of pseudo_seq [N,31] or pseudo20 [K,20]";
      return false;
    }
    if (has_20 && soft->design_count < 0) { err = "soft.design_count must be >= 0"; return false; }
    if (soft->profile_seq && soft->profile_mode != SBP_TRUNK_PROFILE_REPLACE) {
      err = "soft.profile_seq is only valid when soft.profile_mode == SBP_TRUNK_PROFILE_REPLACE";
      return false;
    }
    if (soft->target_token_feat || soft->msa_feat || soft->msa_soft_mask) {
      err = "SBP_GRAD_SOFT_RAW_SEQ does not accept dense hybrid buffers";
      return false;
    }
    return true;
  }
  // SBP_GRAD_SOFT_DENSE_HYBRID
  if (soft->msa_rows != active_msa_rows) {
    err = "SBP_GRAD_SOFT_DENSE_HYBRID requires explicit soft.msa_rows == carrier msa_rows";
    return false;
  }
  if (!soft->target_token_feat || !soft->msa_feat || !soft->msa_soft_mask) {
    err = "SBP_GRAD_SOFT_DENSE_HYBRID requires target_token_feat, msa_feat, and msa_soft_mask";
    return false;
  }
  if (soft->pseudo_seq || soft->pseudo20 || soft->profile_seq) {
    err = "SBP_GRAD_SOFT_DENSE_HYBRID does not accept raw pseudo_seq / pseudo20 / profile_seq pointers";
    return false;
  }
  return true;
}

inline bool validateRunOptions(const SbpGradRunOptions& opts,
                               uint32_t real_bytes,
                               int32_t max_pf_blocks,
                               std::string& err) {
  if (opts.struct_size != sizeof(SbpGradRunOptions)) { err = "options.struct_size mismatch"; return false; }
  if (opts.precision_override != -1 && !validPrecision(opts.precision_override, real_bytes)) {
    err = "invalid options.precision_override for compiled real width";
    return false;
  }
  if (opts.keep_pf_saves_override < -1 ||
      (max_pf_blocks >= 0 && opts.keep_pf_saves_override > max_pf_blocks)) {
    err = "options.keep_pf_saves_override out of range";
    return false;
  }
  return true;
}

inline bool validateOutputs(const SbpGradOutputs* out,
                            int32_t expected_design_count,
                            bool allow_distogram,
                            std::string& err) {
  if (!out) { err = "outputs descriptor is null"; return false; }
  if (out->struct_size != sizeof(SbpGradOutputs)) { err = "outputs.struct_size mismatch"; return false; }
  if (!sbp_trunk::validMemorySpace(out->memory_space)) { err = "invalid outputs.memory_space"; return false; }
  if (!allow_distogram && out->distogram_logits != nullptr) {
    err = "outputs.distogram_logits must be null in sbp_grad_backward (read it from sbp_grad_forward_save)";
    return false;
  }
  if (out->grad_pseudo20 != nullptr && out->design_count != expected_design_count) {
    err = "outputs.design_count (" + std::to_string(out->design_count) + ") != resolved design_count (" +
          std::to_string(expected_design_count) + ")";
    return false;
  }
  return true;
}

// Bit-exact BF16 -> FP32 widening via zero-extended low 16 bits.
inline float bf16BitsToFloat(uint16_t bits) {
  const uint32_t word = static_cast<uint32_t>(bits) << 16;
  float out = 0.0f;
  std::memcpy(&out, &word, sizeof(out));
  return out;
}

// Exact CPU reference for grad/af3embed.cuh symScaleK (both forward and adjoint).
template <class T>
inline void refSymmetrizeScale(const T* in, T* out, int32_t n, int32_t bins, T scale) {
  const size_t N = static_cast<size_t>(n);
  const size_t B = static_cast<size_t>(bins);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      const size_t ij = (i * N + j) * B;
      const size_t ji = (j * N + i) * B;
      for (size_t b = 0; b < B; ++b) {
        out[ij + b] = scale * (in[ij + b] + in[ji + b]);
      }
    }
  }
}

// Exact CPU reference for soft target_token_feat [N, 63] and msa_soft_mask [S, N].
inline void refBuildSoftTargetTokenFeat(int32_t n,
                                        const int32_t* carrier_aatype,
                                        const float* carrier_profile,
                                        const float* del_mean,
                                        const int32_t* design_mask,
                                        const float* pseudo_full,
                                        const float* profile_full,
                                        int32_t profile_mode,
                                        float* out_target_tok63) {
  for (int32_t i = 0; i < n; ++i) {
    const bool active = design_mask[i] != 0;
    float* dst = out_target_tok63 + static_cast<size_t>(i) * SBP_GRAD_TARGET_TOKEN_WIDTH;
    for (int c = 0; c < SBP_GRAD_RESTYPE_WIDTH; ++c) {
      dst[c] = active ? pseudo_full[static_cast<size_t>(i) * 31 + c] : (carrier_aatype[i] == c ? 1.0f : 0.0f);
    }
    const float* prof_src = (profile_mode == SBP_TRUNK_PROFILE_REPLACE && profile_full != nullptr)
                                ? profile_full
                                : pseudo_full;
    const bool replace_prof = active && (profile_mode != SBP_TRUNK_PROFILE_NATIVE);
    for (int c = 0; c < SBP_GRAD_RESTYPE_WIDTH; ++c) {
      dst[31 + c] = replace_prof ? prof_src[static_cast<size_t>(i) * 31 + c]
                                 : carrier_profile[static_cast<size_t>(i) * 31 + c];
    }
    dst[62] = del_mean[i];
  }
}

inline void refBuildMsaSoftMask(int32_t s,
                                int32_t n,
                                const float* msa_mask,
                                const int32_t* design_mask,
                                bool query_only_msa,
                                float* out_soft_mask) {
  for (int32_t r = 0; r < s; ++r) {
    for (int32_t i = 0; i < n; ++i) {
      const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(i);
      const bool row_on = query_only_msa ? (msa_mask[idx] > 0.0f) : (r == 0);
      out_soft_mask[idx] = (design_mask[i] != 0 && row_on) ? 1.0f : 0.0f;
    }
  }
}

// Exact CPU reference matching the CUDA pullback kernels in sbp_trunk_grad.cu:
//   d_msa_soft[i, c] = sum_s msa_soft_mask[s, i] * d_msa_embed[s, i, c]
//   d_msa_pseudo[i, k] = sum_c d_msa_soft[i, c] * msa_w[k, c]   (k in 0..30)
//   d_pseudo_full[i, k] = I(design_mask[i]) * (d_tf[i, k] + d_msa_pseudo[i, k]
//                          + I(fold_profile) * d_tf[i, 31 + k])
//   d_profile_full[i, k] = I(design_mask[i] && replace && !tie_profile) * d_tf[i, 31 + k]
//   d_pseudo20[r, k] = d_pseudo_full[design_tokens[r], k]       (k in 0..19)
inline void refPullbackToPseudo(int32_t s,
                                int32_t n,
                                int32_t cm,
                                const float* d_target_feat,
                                int32_t target_stride,
                                const float* d_msa_embed,
                                const float* msa_soft_mask,
                                const float* msa_w,
                                const int32_t* design_mask,
                                const std::vector<int32_t>& design_tokens,
                                int32_t profile_mode,
                                bool tie_profile_to_pseudo,
                                float* d_pseudo_full_out,
                                float* d_profile_full_out,
                                float* d_pseudo20_out) {
  const bool fold_prof = (profile_mode == SBP_TRUNK_PROFILE_QUERY_ONLY) ||
                         (profile_mode == SBP_TRUNK_PROFILE_REPLACE && tie_profile_to_pseudo);
  const bool emit_prof = (profile_mode == SBP_TRUNK_PROFILE_REPLACE && !tie_profile_to_pseudo);
  std::vector<double> d_msa_tok(static_cast<size_t>(cm), 0.0);
  std::vector<float> full(static_cast<size_t>(n) * 31u, 0.0f);
  for (int32_t i = 0; i < n; ++i) {
    const bool active = design_mask[i] != 0;
    const float* dtf_row = d_target_feat + static_cast<size_t>(i) * static_cast<size_t>(target_stride);
    if (active) {
      std::fill(d_msa_tok.begin(), d_msa_tok.end(), 0.0);
      for (int32_t r = 0; r < s; ++r) {
        const float w = msa_soft_mask[static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(i)];
        if (w == 0.0f) continue;
        const float* dm_row = d_msa_embed + (static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(i)) *
                                                static_cast<size_t>(cm);
        for (int32_t c = 0; c < cm; ++c) d_msa_tok[static_cast<size_t>(c)] += static_cast<double>(w) * dm_row[c];
      }
      for (int k = 0; k < 31; ++k) {
        double g = static_cast<double>(dtf_row[k]);
        if (fold_prof) g += static_cast<double>(dtf_row[31 + k]);
        const float* w_row = msa_w + static_cast<size_t>(k) * static_cast<size_t>(cm);
        for (int32_t c = 0; c < cm; ++c) g += d_msa_tok[static_cast<size_t>(c)] * w_row[c];
        full[static_cast<size_t>(i) * 31u + static_cast<size_t>(k)] = static_cast<float>(g);
      }
    }
    if (d_profile_full_out) {
      for (int k = 0; k < 31; ++k) {
        d_profile_full_out[static_cast<size_t>(i) * 31u + static_cast<size_t>(k)] =
            (active && emit_prof) ? dtf_row[31 + k] : 0.0f;
      }
    }
  }
  if (d_pseudo_full_out) {
    std::memcpy(d_pseudo_full_out, full.data(), full.size() * sizeof(float));
  }
  if (d_pseudo20_out) {
    for (size_t r = 0; r < design_tokens.size(); ++r) {
      const size_t tok = static_cast<size_t>(design_tokens[r]);
      std::memcpy(d_pseudo20_out + r * SBP_GRAD_PSEUDO20_WIDTH, full.data() + tok * 31u,
                  SBP_GRAD_PSEUDO20_WIDTH * sizeof(float));
    }
  }
}

}  // namespace sbp_grad
