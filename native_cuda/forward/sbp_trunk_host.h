// Pure host C++17 helpers for native_cuda_r10/forward.
// Kept free of CUDA headers so contract tests compile and execute on CPU-only hosts.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "sbp_trunk_forward.h"

namespace sbp_trunk {

using Digest32 = std::array<uint8_t, 32>;

// Compact FIPS 180-4 SHA-256 used to key cached hard-carrier atom encodings by
// actual tensor content rather than caller memory addresses.
class Sha256 {
 public:
  Sha256() { reset(); }

  void reset() {
    h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    total_bits_ = 0;
    buf_len_ = 0;
  }

  void update(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    total_bits_ += static_cast<uint64_t>(len) * 8u;
    if (buf_len_ > 0) {
      size_t take = std::min(len, size_t(64) - buf_len_);
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 64) {
        compress(buf_);
        buf_len_ = 0;
      }
    }
    while (len >= 64) {
      compress(p);
      p += 64;
      len -= 64;
    }
    if (len > 0) {
      std::memcpy(buf_, p, len);
      buf_len_ = len;
    }
  }

  template <class T>
  void updateScalar(const T& v) {
    update(&v, sizeof(T));
  }

  Digest32 finish() {
    uint64_t bits = total_bits_;
    uint8_t pad = 0x80u;
    update(&pad, 1);
    uint8_t zero = 0u;
    while (buf_len_ != 56) update(&zero, 1);
    uint8_t be[8];
    for (int i = 0; i < 8; ++i) be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xffu);
    update(be, 8);
    Digest32 out{};
    for (int i = 0; i < 8; ++i) {
      out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xffu);
      out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xffu);
      out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xffu);
      out[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xffu);
    }
    return out;
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void compress(const uint8_t block[64]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  std::array<uint32_t, 8> h_{};
  uint64_t total_bits_ = 0;
  uint8_t buf_[64]{};
  size_t buf_len_ = 0;
};

inline bool validMemorySpace(int32_t space) {
  return space == SBP_TRUNK_MEM_HOST || space == SBP_TRUNK_MEM_DEVICE;
}

inline bool validPrecision(int32_t prec) {
  return prec == SBP_TRUNK_PREC_FP32 || prec == SBP_TRUNK_PREC_TF32 ||
         prec == SBP_TRUNK_PREC_FP16_BF16 || prec == SBP_TRUNK_PREC_FAST_FP8 ||
         prec == SBP_TRUNK_PREC_FP16_PAIR32;
}

inline bool validProfileMode(int32_t mode) {
  return mode == SBP_TRUNK_PROFILE_NATIVE || mode == SBP_TRUNK_PROFILE_REPLACE ||
         mode == SBP_TRUNK_PROFILE_QUERY_ONLY;
}

inline bool validMsaDrawMode(int32_t mode) {
  return mode == SBP_TRUNK_MSA_PREFIX || mode == SBP_TRUNK_MSA_PASS || mode == SBP_TRUNK_MSA_SLOT;
}

inline bool checkedMul(size_t a, size_t b, size_t& out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline bool validateConfig(const SbpTrunkConfig* cfg, std::string& err) {
  if (!cfg) { err = "config is null"; return false; }
  if (cfg->struct_size != sizeof(SbpTrunkConfig)) { err = "config.struct_size mismatch"; return false; }
  if (!cfg->bundle_dir || !cfg->bundle_dir[0]) { err = "config.bundle_dir must be nonempty"; return false; }
  if (!validPrecision(cfg->precision)) { err = "unsupported config.precision"; return false; }
  if (cfg->allow_non_af3_family != 0) { err = "config.allow_non_af3_family must be 0 (stock AF3 only)"; return false; }
  if (cfg->device_id < -1) { err = "config.device_id must be >= -1"; return false; }
  if (cfg->memory_budget_gb < 0.0 || cfg->memory_budget_gb != cfg->memory_budget_gb) {
    err = "config.memory_budget_gb must be finite and >= 0";
    return false;
  }
  return true;
}

inline bool checkGatherHost(const char* name, const SbpTrunkGather& g, size_t count, size_t src_limit,
                            std::string& err) {
  for (size_t i = 0; i < count; ++i) {
    if (g.mask[i] != 0.0f) {
      int32_t idx = g.indices[i];
      if (idx < 0 || static_cast<size_t>(idx) >= src_limit) {
        err = std::string(name) + " index out of bounds at slot " + std::to_string(i) + ": " +
              std::to_string(idx) + " (limit " + std::to_string(src_limit) + ")";
        return false;
      }
    }
  }
  return true;
}

inline bool validateCarrier(const SbpTrunkCarrier* c, int32_t msa_cap, std::string& err) {
  if (!c) { err = "carrier is null"; return false; }
  if (c->struct_size != sizeof(SbpTrunkCarrier)) { err = "carrier.struct_size mismatch"; return false; }
  if (!validMemorySpace(c->memory_space)) { err = "invalid carrier.memory_space"; return false; }
  if (c->tokens <= 0 || c->dense <= 0 || c->subsets <= 0 || c->queries <= 0 || c->keys <= 0) {
    err = "carrier shape dimensions (tokens, dense, subsets, queries, keys) must be positive";
    return false;
  }
  if (c->msa_rows <= 0 || c->msa_rows > msa_cap) {
    err = "carrier.msa_rows must be in [1, msa_cap]";
    return false;
  }
  if (c->template_total_slots <= 0 || c->template_pass_count <= 0) {
    err = "carrier requires explicit template_total_slots >= 1 and template_pass_count >= 1";
    return false;
  }
  size_t n = static_cast<size_t>(c->tokens);
  size_t d = static_cast<size_t>(c->dense);
  size_t atoms = 0, q_rows = 0, k_rows = 0, pairs = 0, msa_cells = 0, tmp = 0;
  if (!checkedMul(n, d, atoms) || !checkedMul(atoms, 4, tmp) ||
      !checkedMul(static_cast<size_t>(c->subsets), static_cast<size_t>(c->queries), q_rows) ||
      !checkedMul(static_cast<size_t>(c->subsets), static_cast<size_t>(c->keys), k_rows) ||
      !checkedMul(n, n, pairs) || !checkedMul(pairs, 3, tmp) ||
      !checkedMul(static_cast<size_t>(c->msa_rows), n, msa_cells)) {
    err = "carrier element count overflow";
    return false;
  }
  auto req = [&](const void* p, const char* name) {
    if (!p) { err = std::string("carrier.") + name + " is null"; return false; }
    return true;
  };
  if (!req(c->aatype, "aatype") || !req(c->profile, "profile") || !req(c->deletion_mean, "deletion_mean") ||
      !req(c->msa_rows_data, "msa_rows_data") || !req(c->deletion_matrix, "deletion_matrix") ||
      !req(c->msa_mask, "msa_mask") || !req(c->residue_index, "residue_index") ||
      !req(c->token_index, "token_index") || !req(c->asym_id, "asym_id") ||
      !req(c->entity_id, "entity_id") || !req(c->sym_id, "sym_id") || !req(c->seq_mask, "seq_mask") ||
      !req(c->ref_pos, "ref_pos") || !req(c->ref_mask, "ref_mask") || !req(c->ref_element, "ref_element") ||
      !req(c->ref_charge, "ref_charge") || !req(c->ref_atom_name_chars, "ref_atom_name_chars") ||
      !req(c->ref_space_uid, "ref_space_uid") ||
      !req(c->token_atoms_to_queries.indices, "token_atoms_to_queries.indices") ||
      !req(c->token_atoms_to_queries.mask, "token_atoms_to_queries.mask") ||
      !req(c->queries_to_keys.indices, "queries_to_keys.indices") ||
      !req(c->queries_to_keys.mask, "queries_to_keys.mask") ||
      !req(c->queries_to_token_atoms.indices, "queries_to_token_atoms.indices") ||
      !req(c->queries_to_token_atoms.mask, "queries_to_token_atoms.mask") ||
      !req(c->tokens_to_queries.indices, "tokens_to_queries.indices") ||
      !req(c->tokens_to_queries.mask, "tokens_to_queries.mask") ||
      !req(c->tokens_to_keys.indices, "tokens_to_keys.indices") ||
      !req(c->tokens_to_keys.mask, "tokens_to_keys.mask") ||
      !req(c->template_passes, "template_passes")) {
    return false;
  }
  for (int32_t k = 0; k < c->template_pass_count; ++k) {
    const SbpTrunkTemplatePass& tp = c->template_passes[k];
    if (tp.repeat < 0) {
      err = "template_passes[" + std::to_string(k) + "].repeat must be >= 0";
      return false;
    }
    if (!tp.aatype) {
      err = "template_passes[" + std::to_string(k) + "].aatype is null";
      return false;
    }
    if (tp.has_geometry != 0) {
      if (tp.distogram_bins <= 0) {
        err = "template_passes[" + std::to_string(k) + "].distogram_bins must be > 0";
        return false;
      }
      if (!tp.distogram_bin || !tp.pseudo_beta_mask_2d || !tp.unit_vector || !tp.backbone_mask_2d) {
        err = "template_passes[" + std::to_string(k) + "] missing geometry buffer";
        return false;
      }
    }
  }
  if (c->memory_space == SBP_TRUNK_MEM_HOST && c->validate_gather_bounds != 0) {
    if (!checkGatherHost("token_atoms_to_queries", c->token_atoms_to_queries, q_rows, atoms, err) ||
        !checkGatherHost("queries_to_keys", c->queries_to_keys, k_rows, q_rows, err) ||
        !checkGatherHost("queries_to_token_atoms", c->queries_to_token_atoms, atoms, q_rows, err) ||
        !checkGatherHost("tokens_to_queries", c->tokens_to_queries, q_rows, n, err) ||
        !checkGatherHost("tokens_to_keys", c->tokens_to_keys, k_rows, n, err)) {
      return false;
    }
  }
  return true;
}

inline bool validateSoftSeq(const SbpTrunkSoftSeq* s, int32_t active_tokens, std::string& err) {
  if (!s) return true;
  if (s->struct_size != sizeof(SbpTrunkSoftSeq)) { err = "soft_seq.struct_size mismatch"; return false; }
  if (!validMemorySpace(s->memory_space)) { err = "invalid soft_seq.memory_space"; return false; }
  if (!validProfileMode(s->profile_mode)) { err = "invalid soft_seq.profile_mode"; return false; }
  if (s->tokens != active_tokens) {
    err = "soft_seq.tokens (" + std::to_string(s->tokens) + ") does not match active carrier tokens (" +
          std::to_string(active_tokens) + ")";
    return false;
  }
  if (s->pseudo_seq) {
    if (!s->design_mask) { err = "soft_seq.design_mask is required when pseudo_seq is set"; return false; }
    if (s->profile_seq && s->profile_mode != SBP_TRUNK_PROFILE_REPLACE) {
      err = "soft_seq.profile_seq is only allowed when profile_mode is SBP_TRUNK_PROFILE_REPLACE";
      return false;
    }
  } else if (s->profile_seq) {
    err = "soft_seq.profile_seq requires soft_seq.pseudo_seq";
    return false;
  }
  return true;
}

inline bool validateRunOptions(const SbpTrunkRunOptions& opts, bool in_memory_carrier, std::string& err) {
  if (opts.struct_size != sizeof(SbpTrunkRunOptions)) { err = "options.struct_size mismatch"; return false; }
  if (opts.recycles < 0) { err = "options.recycles must be >= 0"; return false; }
  if (!validMsaDrawMode(opts.msa_draw_mode)) { err = "invalid options.msa_draw_mode"; return false; }
  if (in_memory_carrier && opts.msa_draw_mode != SBP_TRUNK_MSA_PREFIX) {
    err = "in-memory carriers only support SBP_TRUNK_MSA_PREFIX draw mode";
    return false;
  }
  if (!validMemorySpace(opts.init_memory_space)) { err = "invalid options.init_memory_space"; return false; }
  return true;
}

inline bool validateOutputs(const SbpTrunkOutputs* out, std::string& err) {
  if (!out) { err = "outputs is null"; return false; }
  if (out->struct_size != sizeof(SbpTrunkOutputs)) { err = "outputs.struct_size mismatch"; return false; }
  if (!validMemorySpace(out->memory_space)) { err = "invalid outputs.memory_space"; return false; }
  return true;
}

struct CarrierLayoutSig {
  int32_t tokens = 0;
  int32_t dense = 0;
  int32_t subsets = 0;
  int32_t queries = 0;
  int32_t keys = 0;
  int32_t msa_rows = 0;
  bool has_bond_matrix = false;
  std::vector<uint8_t> template_has_geom;

  bool operator==(const CarrierLayoutSig& o) const {
    return tokens == o.tokens && dense == o.dense && subsets == o.subsets && queries == o.queries &&
           keys == o.keys && msa_rows == o.msa_rows && has_bond_matrix == o.has_bond_matrix &&
           template_has_geom == o.template_has_geom;
  }
  bool operator!=(const CarrierLayoutSig& o) const { return !(*this == o); }
};

inline CarrierLayoutSig layoutSigOf(const SbpTrunkCarrier& c) {
  CarrierLayoutSig sig;
  sig.tokens = c.tokens;
  sig.dense = c.dense;
  sig.subsets = c.subsets;
  sig.queries = c.queries;
  sig.keys = c.keys;
  sig.msa_rows = c.msa_rows;
  sig.has_bond_matrix = c.bond_matrix != nullptr;
  sig.template_has_geom.resize(static_cast<size_t>(c.template_pass_count));
  for (int32_t k = 0; k < c.template_pass_count; ++k) {
    sig.template_has_geom[static_cast<size_t>(k)] = c.template_passes[k].has_geometry != 0 ? 1u : 0u;
  }
  return sig;
}

// 16-byte-aligned slot layout (offsets and lengths in 32-bit words, matching
// upstream af3/src/common.cuh Entry::devOffset and Entry::length).
struct SlabSlot {
  std::string name;
  std::string alias;
  size_t word_offset = 0;
  size_t words = 0;
};

struct SlabPlan {
  std::vector<SlabSlot> slots;
  size_t total_words = 0;

  size_t totalBytes() const { return total_words * 4u; }

  void add(std::string name, size_t words, std::string alias = "") {
    total_words = (total_words + 3u) & ~size_t(3u);  // 4 words = 16 bytes
    slots.push_back(SlabSlot{std::move(name), std::move(alias), total_words, words});
    total_words += words;
  }
};

inline SlabPlan buildCarrierSlabPlan(const CarrierLayoutSig& sig) {
  SlabPlan p;
  const size_t n = static_cast<size_t>(sig.tokens);
  const size_t atoms = n * static_cast<size_t>(sig.dense);
  const size_t q_rows = static_cast<size_t>(sig.subsets) * static_cast<size_t>(sig.queries);
  const size_t k_rows = static_cast<size_t>(sig.subsets) * static_cast<size_t>(sig.keys);
  const size_t pairs = n * n;

  p.add("batch.aatype", n);
  p.add("batch.profile", n * SBP_TRUNK_RESTYPE_WIDTH);
  p.add("batch.deletionMean", n);
  p.add("batch.features.residueIndex", n, "batch.residueIndex");
  p.add("batch.features.tokenIndex", n, "batch.tokenIndex");
  p.add("batch.features.asymId", n, "batch.asymId");
  p.add("batch.features.entityId", n, "batch.entityId");
  p.add("batch.features.symId", n, "batch.symId");
  p.add("batch.seqMask", n);
  if (sig.has_bond_matrix) p.add("batch.bondMatrix", pairs);

  p.add("batch.refPos", atoms * 3u);
  p.add("batch.refMask", atoms);
  p.add("batch.refElement", atoms);
  p.add("batch.refCharge", atoms);
  p.add("batch.refAtomNameChars", atoms * 4u);
  p.add("batch.refSpaceUid", atoms);

  p.add("batch.tokenAtomsToQueries.indices", q_rows);
  p.add("batch.tokenAtomsToQueries.mask", q_rows);
  p.add("batch.queriesToKeys.indices", k_rows);
  p.add("batch.queriesToKeys.mask", k_rows);
  p.add("batch.queriesToTokenAtoms.indices", atoms);
  p.add("batch.queriesToTokenAtoms.mask", atoms);
  p.add("batch.tokensToQueries.indices", q_rows);
  p.add("batch.tokensToQueries.mask", q_rows);
  p.add("batch.tokensToKeys.indices", k_rows);
  p.add("batch.tokensToKeys.mask", k_rows);

  for (size_t k = 0; k < sig.template_has_geom.size(); ++k) {
    std::string pre = "template." + std::to_string(k) + ".";
    p.add(pre + "aatype", n);
    if (sig.template_has_geom[k]) {
      p.add(pre + "distogramBin", pairs);
      p.add(pre + "pseudoBetaMask2d", pairs);
      p.add(pre + "unitVector", pairs * 3u);
      p.add(pre + "backboneMask2d", pairs);
    }
  }
  return p;
}

struct AtomCacheKey {
  int32_t tokens = 0;
  int32_t dense = 0;
  int32_t subsets = 0;
  int32_t queries = 0;
  int32_t keys = 0;
  Digest32 digest{};

  bool operator==(const AtomCacheKey& o) const {
    return tokens == o.tokens && dense == o.dense && subsets == o.subsets &&
           queries == o.queries && keys == o.keys && digest == o.digest;
  }
};

inline AtomCacheKey computeHostAtomCacheKey(const SbpTrunkCarrier& c) {
  AtomCacheKey key{c.tokens, c.dense, c.subsets, c.queries, c.keys, {}};
  const size_t n = static_cast<size_t>(c.tokens);
  const size_t atoms = n * static_cast<size_t>(c.dense);
  const size_t q_rows = static_cast<size_t>(c.subsets) * static_cast<size_t>(c.queries);
  const size_t k_rows = static_cast<size_t>(c.subsets) * static_cast<size_t>(c.keys);
  Sha256 h;
  h.updateScalar(c.tokens);
  h.updateScalar(c.dense);
  h.updateScalar(c.subsets);
  h.updateScalar(c.queries);
  h.updateScalar(c.keys);
  h.update(c.ref_pos, atoms * 3u * sizeof(float));
  h.update(c.ref_mask, atoms * sizeof(float));
  h.update(c.ref_element, atoms * sizeof(int32_t));
  h.update(c.ref_charge, atoms * sizeof(float));
  h.update(c.ref_atom_name_chars, atoms * 4u * sizeof(int32_t));
  h.update(c.ref_space_uid, atoms * sizeof(int32_t));
  h.update(c.token_atoms_to_queries.indices, q_rows * sizeof(int32_t));
  h.update(c.token_atoms_to_queries.mask, q_rows * sizeof(float));
  h.update(c.queries_to_keys.indices, k_rows * sizeof(int32_t));
  h.update(c.queries_to_keys.mask, k_rows * sizeof(float));
  h.update(c.queries_to_token_atoms.indices, atoms * sizeof(int32_t));
  h.update(c.queries_to_token_atoms.mask, atoms * sizeof(float));
  h.update(c.tokens_to_queries.indices, q_rows * sizeof(int32_t));
  h.update(c.tokens_to_queries.mask, q_rows * sizeof(float));
  h.update(c.tokens_to_keys.indices, k_rows * sizeof(int32_t));
  h.update(c.tokens_to_keys.mask, k_rows * sizeof(float));
  key.digest = h.finish();
  return key;
}

template <class Value>
class LruCache {
 public:
  explicit LruCache(size_t capacity = 8) : capacity_(capacity) {}

  size_t capacity() const { return capacity_; }
  size_t size() const { return items_.size(); }

  Value* find(const AtomCacheKey& key) {
    for (auto it = items_.begin(); it != items_.end(); ++it) {
      if (it->first == key) {
        if (it != items_.begin()) {
          auto entry = std::move(*it);
          items_.erase(it);
          items_.insert(items_.begin(), std::move(entry));
        }
        return &items_.front().second;
      }
    }
    return nullptr;
  }

  template <class EvictFn>
  void put(const AtomCacheKey& key, Value val, EvictFn&& on_evict) {
    if (capacity_ == 0) {
      on_evict(val);
      return;
    }
    for (auto it = items_.begin(); it != items_.end(); ++it) {
      if (it->first == key) {
        on_evict(it->second);
        it->second = std::move(val);
        if (it != items_.begin()) {
          auto entry = std::move(*it);
          items_.erase(it);
          items_.insert(items_.begin(), std::move(entry));
        }
        return;
      }
    }
    while (items_.size() >= capacity_) {
      on_evict(items_.back().second);
      items_.pop_back();
    }
    items_.insert(items_.begin(), {key, std::move(val)});
  }

  template <class EvictFn>
  void clear(EvictFn&& on_evict) {
    for (auto& kv : items_) on_evict(kv.second);
    items_.clear();
  }

 private:
  size_t capacity_ = 8;
  std::vector<std::pair<AtomCacheKey, Value>> items_;
};

// Every host-side branch that shapes kernel selection or device pointer binding
// inside a captured recycle pass (pass >= 1).
struct GraphKey {
  uint64_t carrier_alloc_gen = 0;
  uint64_t trunk_alloc_gen = 0;
  uint64_t soft_alloc_gen = 0;
  uint64_t scratch_releases = 0;
  uintptr_t stream_id = 0;
  int32_t tokens = 0;
  int32_t msa_rows = 0;
  int32_t precision = 0;
  bool fast = false;
  bool pair16 = false;
  bool in_place_recycle = false;
  bool mask_all_ones = false;
  bool has_bond_matrix = false;
  bool soft_active = false;
  bool soft_query_only = false;
  int32_t template_total_slots = 0;
  std::vector<int32_t> template_repeats;
  std::vector<uint8_t> template_has_geom;

  bool operator==(const GraphKey& o) const {
    return carrier_alloc_gen == o.carrier_alloc_gen && trunk_alloc_gen == o.trunk_alloc_gen &&
           soft_alloc_gen == o.soft_alloc_gen && scratch_releases == o.scratch_releases &&
           stream_id == o.stream_id && tokens == o.tokens && msa_rows == o.msa_rows &&
           precision == o.precision && fast == o.fast && pair16 == o.pair16 &&
           in_place_recycle == o.in_place_recycle && mask_all_ones == o.mask_all_ones &&
           has_bond_matrix == o.has_bond_matrix && soft_active == o.soft_active &&
           soft_query_only == o.soft_query_only && template_total_slots == o.template_total_slots &&
           template_repeats == o.template_repeats && template_has_geom == o.template_has_geom;
  }
  bool operator!=(const GraphKey& o) const { return !(*this == o); }
};

struct NpyArray {
  std::string descr;  // e.g. "<f4", "<i4", "|u1", "|b1"
  std::vector<size_t> shape;
  std::vector<uint8_t> bytes;

  size_t elementCount() const {
    size_t n = 1;
    for (size_t d : shape) n *= d;
    return n;
  }
};

inline bool readNpyFile(const std::string& path, NpyArray& out, std::string& err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { err = "cannot open npy file: " + path; return false; }
  char prefix[8];
  if (!in.read(prefix, 8) || std::memcmp(prefix, "\x93NUMPY", 6) != 0) {
    err = "invalid npy magic: " + path;
    return false;
  }
  uint8_t major = static_cast<uint8_t>(prefix[6]);
  uint32_t hlen = 0;
  if (major == 1) {
    uint8_t lb[2];
    if (!in.read(reinterpret_cast<char*>(lb), 2)) { err = "truncated npy v1 header: " + path; return false; }
    hlen = static_cast<uint32_t>(lb[0]) | (static_cast<uint32_t>(lb[1]) << 8);
  } else if (major == 2) {
    uint8_t lb[4];
    if (!in.read(reinterpret_cast<char*>(lb), 4)) { err = "truncated npy v2 header: " + path; return false; }
    hlen = static_cast<uint32_t>(lb[0]) | (static_cast<uint32_t>(lb[1]) << 8) |
           (static_cast<uint32_t>(lb[2]) << 16) | (static_cast<uint32_t>(lb[3]) << 24);
  } else {
    err = "unsupported npy version in: " + path;
    return false;
  }
  std::string hdr(hlen, '\0');
  if (!in.read(hdr.data(), hlen)) { err = "truncated npy header body: " + path; return false; }
  if (hdr.find("'fortran_order': False") == std::string::npos) {
    err = "npy file must be C-contiguous (fortran_order=False): " + path;
    return false;
  }
  auto dpos = hdr.find("'descr'");
  if (dpos == std::string::npos) { err = "npy header missing descr: " + path; return false; }
  auto q0 = hdr.find('\'', hdr.find(':', dpos));
  auto q1 = q0 == std::string::npos ? std::string::npos : hdr.find('\'', q0 + 1);
  if (q1 == std::string::npos) { err = "malformed npy descr: " + path; return false; }
  out.descr = hdr.substr(q0 + 1, q1 - q0 - 1);
  size_t itemsize = 0;
  if (out.descr == "<f4" || out.descr == "<i4" || out.descr == "<u4") itemsize = 4;
  else if (out.descr == "|u1" || out.descr == "|b1" || out.descr == "|i1") itemsize = 1;
  else { err = "unsupported npy dtype " + out.descr + " in " + path; return false; }

  auto spos = hdr.find("'shape'");
  if (spos == std::string::npos) { err = "npy header missing shape: " + path; return false; }
  auto p0 = hdr.find('(', spos);
  auto p1 = p0 == std::string::npos ? std::string::npos : hdr.find(')', p0 + 1);
  if (p1 == std::string::npos) { err = "malformed npy shape: " + path; return false; }
  out.shape.clear();
  std::stringstream ss(hdr.substr(p0 + 1, p1 - p0 - 1));
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t a = 0;
    while (a < tok.size() && std::isspace(static_cast<unsigned char>(tok[a]))) ++a;
    size_t b = tok.size();
    while (b > a && std::isspace(static_cast<unsigned char>(tok[b - 1]))) --b;
    if (a == b) continue;
    for (size_t i = a; i < b; ++i) {
      if (!std::isdigit(static_cast<unsigned char>(tok[i]))) {
        err = "invalid npy dimension in: " + path;
        return false;
      }
    }
    out.shape.push_back(static_cast<size_t>(std::stoull(tok.substr(a, b - a))));
  }
  size_t elems = 1;
  for (size_t d : out.shape) {
    if (!checkedMul(elems, d, elems)) { err = "npy element count overflow: " + path; return false; }
  }
  size_t nbytes = 0;
  if (!checkedMul(elems, itemsize, nbytes)) { err = "npy byte count overflow: " + path; return false; }
  out.bytes.resize(nbytes);
  if (nbytes > 0 && !in.read(reinterpret_cast<char*>(out.bytes.data()), static_cast<std::streamsize>(nbytes))) {
    err = "truncated npy payload: " + path;
    return false;
  }
  return true;
}

inline bool writeNpyFloat32(const std::string& path, const float* data, const std::vector<size_t>& shape,
                            std::string& err) {
  std::string dims;
  size_t elems = 1;
  for (size_t k = 0; k < shape.size(); ++k) {
    if (!checkedMul(elems, shape[k], elems)) { err = "npy write overflow: " + path; return false; }
    dims += std::to_string(shape[k]);
    if (shape.size() == 1 || k + 1 < shape.size()) dims += ",";
  }
  std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
  size_t unpadded = 10u + hdr.size() + 1u;
  hdr += std::string((64u - (unpadded % 64u)) % 64u, ' ') + "\n";
  if (hdr.size() > 65535u) { err = "npy header too large: " + path; return false; }
  std::string tmp = path + ".pending";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) { err = "cannot open npy output: " + tmp; return false; }
  uint16_t hlen = static_cast<uint16_t>(hdr.size());
  uint8_t lb[2] = {static_cast<uint8_t>(hlen & 0xffu), static_cast<uint8_t>((hlen >> 8) & 0xffu)};
  bool ok = std::fwrite("\x93NUMPY\x01\x00", 1, 8, f) == 8 &&
            std::fwrite(lb, 1, 2, f) == 2 &&
            std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size() &&
            (elems == 0 || std::fwrite(data, sizeof(float), elems, f) == elems);
  if (std::fclose(f) != 0) ok = false;
  if (!ok) {
    std::remove(tmp.c_str());
    err = "failed writing npy output: " + path;
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    err = "failed renaming npy output: " + path;
    return false;
  }
  return true;
}

}  // namespace sbp_trunk
