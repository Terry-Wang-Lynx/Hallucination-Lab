// Host-side C++17 helpers for the forward trunk.
// Kept free of CUDA headers so contract tests compile and execute on CPU-only hosts.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "hl_trunk_forward.h"

namespace hl_trunk {

using Digest32 = std::array<uint8_t, 32>;

inline bool validMemorySpace(int32_t space) {
  return space == HL_TRUNK_MEM_HOST || space == HL_TRUNK_MEM_DEVICE;
}

inline bool validPrecision(int32_t prec) {
  return prec == HL_TRUNK_PREC_FP32 || prec == HL_TRUNK_PREC_TF32 ||
         prec == HL_TRUNK_PREC_FP16_BF16 || prec == HL_TRUNK_PREC_FAST_FP8 ||
         prec == HL_TRUNK_PREC_FP16_PAIR32;
}

inline bool validProfileMode(int32_t mode) {
  return mode == HL_TRUNK_PROFILE_NATIVE || mode == HL_TRUNK_PROFILE_REPLACE ||
         mode == HL_TRUNK_PROFILE_QUERY_ONLY;
}

inline bool validMsaDrawMode(int32_t mode) {
  return mode == HL_TRUNK_MSA_PREFIX || mode == HL_TRUNK_MSA_PASS || mode == HL_TRUNK_MSA_SLOT;
}

inline bool checkedMul(size_t a, size_t b, size_t& out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline bool validateConfig(const HlTrunkConfig* cfg, std::string& err) {
  if (!cfg) { err = "config is null"; return false; }
  if (cfg->struct_size != sizeof(HlTrunkConfig)) { err = "config.struct_size mismatch"; return false; }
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

inline bool checkGatherHost(const char* name, const HlTrunkGather& g, size_t count, size_t src_limit,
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

inline bool validateCarrier(const HlTrunkCarrier* c, int32_t msa_cap, std::string& err) {
  if (!c) { err = "carrier is null"; return false; }
  if (c->struct_size != sizeof(HlTrunkCarrier)) { err = "carrier.struct_size mismatch"; return false; }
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
    const HlTrunkTemplatePass& tp = c->template_passes[k];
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
  if (c->memory_space == HL_TRUNK_MEM_HOST && c->validate_gather_bounds != 0) {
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

inline bool validateSoftSeq(const HlTrunkSoftSeq* s, int32_t active_tokens, std::string& err) {
  if (!s) return true;
  if (s->struct_size != sizeof(HlTrunkSoftSeq)) { err = "soft_seq.struct_size mismatch"; return false; }
  if (!validMemorySpace(s->memory_space)) { err = "invalid soft_seq.memory_space"; return false; }
  if (!validProfileMode(s->profile_mode)) { err = "invalid soft_seq.profile_mode"; return false; }
  if (s->tokens != active_tokens) {
    err = "soft_seq.tokens (" + std::to_string(s->tokens) + ") does not match active carrier tokens (" +
          std::to_string(active_tokens) + ")";
    return false;
  }
  if (s->pseudo_seq) {
    if (!s->design_mask) { err = "soft_seq.design_mask is required when pseudo_seq is set"; return false; }
    if (s->profile_seq && s->profile_mode != HL_TRUNK_PROFILE_REPLACE) {
      err = "soft_seq.profile_seq is only allowed when profile_mode is HL_TRUNK_PROFILE_REPLACE";
      return false;
    }
  } else if (s->profile_seq) {
    err = "soft_seq.profile_seq requires soft_seq.pseudo_seq";
    return false;
  }
  return true;
}

inline bool validateRunOptions(const HlTrunkRunOptions& opts, std::string& err) {
  if (opts.struct_size != sizeof(HlTrunkRunOptions)) { err = "options.struct_size mismatch"; return false; }
  if (opts.recycles < 0) { err = "options.recycles must be >= 0"; return false; }
  if (!validMsaDrawMode(opts.msa_draw_mode)) { err = "invalid options.msa_draw_mode"; return false; }
  if (opts.msa_draw_mode != HL_TRUNK_MSA_PREFIX) {
    err = "in-memory carriers only support HL_TRUNK_MSA_PREFIX draw mode";
    return false;
  }
  if (!validMemorySpace(opts.init_memory_space)) { err = "invalid options.init_memory_space"; return false; }
  return true;
}

inline bool validateOutputs(const HlTrunkOutputs* out, std::string& err) {
  if (!out) { err = "outputs is null"; return false; }
  if (out->struct_size != sizeof(HlTrunkOutputs)) { err = "outputs.struct_size mismatch"; return false; }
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

inline CarrierLayoutSig layoutSigOf(const HlTrunkCarrier& c) {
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
  p.add("batch.profile", n * HL_TRUNK_RESTYPE_WIDTH);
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
  bool pair_only = false;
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
           soft_query_only == o.soft_query_only && pair_only == o.pair_only &&
           template_total_slots == o.template_total_slots &&
           template_repeats == o.template_repeats && template_has_geom == o.template_has_geom;
  }
  bool operator!=(const GraphKey& o) const { return !(*this == o); }
};

}  // namespace hl_trunk
