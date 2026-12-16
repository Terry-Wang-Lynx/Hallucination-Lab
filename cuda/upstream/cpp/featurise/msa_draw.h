// Which alignment rows a trunk pass reads: AlphaFold 3's per-pass MSA draw, and the slot draw filled per chain over it. The C++ twin of shared/af3/msa-draw.js,
// integer for integer - read its header for why (AF3 shuffles and truncates to num_msa inside every trunk pass, and
// this port drew once for the whole fold) and for the three modes. test/msa-draw.test.js pins the values; af3
// (trunk.cuh drawMsa) and metal/af3 (trunk.mm drawMsa) gather these rows before each pass's MSA embedding.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace lf {

inline uint32_t msaMix32(uint32_t x) {      // lowbias32
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}

// a pass's rows: `count` distinct indices of `rows`, ascending (every index when rows <= count)
inline std::vector<int> msaDraw(uint64_t seed, int pass, int rows, int count) {
  std::vector<int> order(rows);
  for (int r = 0; r < rows; ++r) order[r] = r;
  if (rows <= count) return order;
  uint32_t state = msaMix32(msaMix32((uint32_t)seed ^ msaMix32((uint32_t)(seed >> 32))) + (uint32_t)(pass + 1) * 0x9e3779b9u);
  for (int at = 0; at < count; ++at) {
    state += 0x9e3779b9u;
    uint32_t span = (uint32_t)(rows - at);
    int swap = at + (int)(((uint64_t)msaMix32(state) * span) >> 32);
    std::swap(order[at], order[swap]);
  }
  order.resize(count);
  std::sort(order.begin(), order.end());
  return order;
}

inline uint32_t msaSeedKey(uint64_t seed) { return msaMix32((uint32_t)seed ^ msaMix32((uint32_t)(seed >> 32))); }

// protenix's rows for a pass (msa-draw.js msaNativeRows): a count uniform in [1, rows], then that many rows, ascending
inline std::vector<int> msaNativeRows(uint64_t seed, int pass, int rows) {
  uint32_t state = msaMix32(msaSeedKey(seed) + (uint32_t)(pass + 1) * 0x9e3779b9u + 0x632be5abu);
  auto next = [&]() { state += 0x9e3779b9u; return msaMix32(state); };
  const int count = 1 + (int)(((uint64_t)next() * (uint32_t)rows) >> 32);
  std::vector<int> order(rows);
  for (int r = 0; r < rows; ++r) order[r] = r;
  for (int at = 0; at < count; ++at) {
    int swap = at + (int)(((uint64_t)next() * (uint32_t)(rows - at)) >> 32);
    std::swap(order[at], order[swap]);
  }
  order.resize(count);
  std::sort(order.begin(), order.end());
  return order;
}

// protenix's MC dropout on the recycled pair's projection (msa-draw.js): whether a seed applies it, a pass's key, the
// keep threshold at a rate, and the element hash a kernel compares with it - (pair row, channel), so nothing overflows
inline bool mcDropoutApplies(uint64_t seed, double odds) {
  return odds > 0 && msaMix32(msaSeedKey(seed) ^ 0x2545f491u) < (uint32_t)std::floor(odds * 4294967296.0);
}
inline uint32_t mcDropoutKey(uint64_t seed, int pass) {
  return msaMix32(msaSeedKey(seed) + (uint32_t)(pass + 1) * 0x9e3779b9u + 0x6d2b79f5u);
}
inline uint32_t mcDropoutThreshold(double rate) { return (uint32_t)std::floor(rate * 4294967296.0); }

// mode: "pass" (a fresh draw every pass, AF3's), "once" (pass 0's for every pass), "prefix" (the first rows: chai-1),
// "native" (protenix's: msaNativeRows); "slot" draws as "pass" here and is then filled per chain (msaSlotSources)
inline std::vector<int> msaDrawRows(const std::string& mode, uint64_t seed, int pass, int rows, int count) {
  if (mode == "native") return msaNativeRows(seed, pass, rows);
  if (mode == "prefix" || rows <= count) {
    std::vector<int> v(std::min(rows, count));
    for (int r = 0; r < (int)v.size(); ++r) v[r] = r;
    return v;
  }
  if (mode != "pass" && mode != "once" && mode != "slot")
    throw std::runtime_error("--msa-draw=" + mode + ": not slot, pass, once, prefix or native");
  return msaDraw(seed, mode == "once" ? 0 : pass, rows, count);
}

// The pool as an input carries it: `batch.msaPacked`, an int32 a cell (code | deletion << 8 | mask << 16 -
// shared/af3/msa-draw.js packMsa - and, where the input says batch.msaPairedBits, paired << 17: Boltz-2's per-cell
// msa_paired, boltz_pool.h), or an older input's three entries. A trunk widens only the rows a pass reads.
struct MsaPoolView {
  const int32_t* packed = nullptr;                             // batch.msaPacked, or
  const int32_t* codes = nullptr; const float* deletion = nullptr; const float* mask = nullptr;   // the three entries
};
inline void unpackMsaRow(const MsaPoolView& pool, size_t row, size_t n, int* codes, float* deletion, float* mask,
                         int* paired = nullptr) {
  const size_t at = row * n;
  if (pool.packed) {
    for (size_t k = 0; k < n; ++k) {
      const int32_t v = pool.packed[at + k];
      codes[k] = (int8_t)(v & 0xff); deletion[k] = (float)((v >> 8) & 0xff); mask[k] = (float)((v >> 16) & 1);
      if (paired) paired[k] = (v >> 17) & 1;
    }
    return;
  }
  for (size_t k = 0; k < n; ++k) { codes[k] = pool.codes[at + k]; deletion[k] = pool.deletion[at + k]; mask[k] = pool.mask[at + k]; }
  if (paired) std::fill(paired, paired + n, 0);
}


// 🔴 THE SLOT DRAW, EVERY FOLD'S DEFAULT (msa-draw.js msaSlotSources is the twin): the alignment merged per chain AT
// DRAW TIME, not before it. A pass draws its rows as above (chai-1: its prefix), then every chain whose part of a
// drawn row holds no residue - a gap row for that chain, as an unpaired row of another chain is - takes that part
// from one of the chain's OWN rows that has residues there and that the pass did not draw, in a fresh order every
// pass (chai-1, which never shuffles: file order). A paired row stays whole; only gaps are filled, the query row
// never. Why: AF3's featuriser stacks every chain's unpaired rows into one pool before any draw, so a chain with 13
// homologs beside chains with 10-14k (CASP17's 9oef/9oeg antigen) is in ~1 of a pass's 1,024 rows, and every model
// of the lineage - AlphaFold 3 itself included - docks it at DockQ ~0.03; drawn per chain it is in every pass, and
// the antigen interface goes to 0.5-0.7. Boltz-2's own featuriser fills a paired row's missing chain the same way,
// once (construct_paired_msa). Protenix keeps its own draw (msaNativeRows).
//
// chainOf: each token's chain, 0..chains-1 (msaChainIndex). A cell holds a residue where its mask is on and its code
// is neither the gap (21) nor 31 (the no-residue code).
inline int msaChainIndex(const int* asymId, size_t n, std::vector<int>& chainOf) {
  std::vector<int> seen;
  chainOf.resize(n);
  for (size_t k = 0; k < n; ++k) {
    int at = (int)(std::find(seen.begin(), seen.end(), asymId[k]) - seen.begin());
    if (at == (int)seen.size()) seen.push_back(asymId[k]);
    chainOf[k] = at;
  }
  return (int)seen.size();
}
// which pool rows hold a residue in which chain: rows x chains, once a fold
inline std::vector<uint8_t> msaChainOccupancy(const MsaPoolView& pool, int rows, size_t n, const std::vector<int>& chainOf,
                                              int chains) {
  std::vector<uint8_t> occ((size_t)rows * chains, 0);
  std::vector<int> codes(n); std::vector<float> del(n), mask(n);
  for (int r = 0; r < rows; ++r) {
    unpackMsaRow(pool, (size_t)r, n, codes.data(), del.data(), mask.data());
    for (size_t k = 0; k < n; ++k)
      if (mask[k] > 0 && codes[k] != 21 && codes[k] != 31) occ[(size_t)r * chains + chainOf[k]] = 1;
  }
  return occ;
}
// for each drawn row k and chain c, the pool row chain c's part of row k is read from (chosen[k] where it already
// holds the chain, or no donor is left); shuffle: a fresh donor order each pass (false for chai-1)
inline std::vector<int> msaSlotSources(const std::vector<int>& chosen, const std::vector<uint8_t>& occ, int rows, int chains,
                                       uint64_t seed, int pass, bool shuffle) {
  const int S = (int)chosen.size();
  std::vector<int> src((size_t)S * chains);
  for (int k = 0; k < S; ++k) for (int c = 0; c < chains; ++c) src[(size_t)k * chains + c] = chosen[k];
  std::vector<char> picked(rows, 0);
  for (int r : chosen) picked[r] = 1;
  for (int c = 0; c < chains; ++c) {
    std::vector<int> donors;
    for (int r = 1; r < rows; ++r) if (!picked[r] && occ[(size_t)r * chains + c]) donors.push_back(r);
    if (shuffle) {
      uint32_t state = msaMix32(msaSeedKey(seed) + (uint32_t)(pass + 1) * 0x9e3779b9u + (uint32_t)(c + 1) * 0x85ebca6bu);
      for (int a = 0; a + 1 < (int)donors.size(); ++a) {
        state += 0x9e3779b9u;
        int b = a + (int)(((uint64_t)msaMix32(state) * (uint32_t)(donors.size() - a)) >> 32);
        std::swap(donors[a], donors[b]);
      }
    }
    size_t d = 0;
    for (int k = 0; k < S && d < donors.size(); ++k)
      if (chosen[k] != 0 && !occ[(size_t)chosen[k] * chains + c]) src[(size_t)k * chains + c] = donors[d++];
  }
  return src;
}
// drawn row k widened: chosen[k], with each chain's cells from that chain's source (msaSlotSources)
// (paired: a filled chain's cells are filler, never a pairing - 0, as Boltz-2 marks a paired row's filled chain)
inline void unpackSlotRow(const MsaPoolView& pool, int row, const int* src, const std::vector<int>& chainOf, int chains,
                          size_t n, int* codes, float* deletion, float* mask, int* tc, float* td, float* tm,
                          int* paired = nullptr) {
  unpackMsaRow(pool, (size_t)row, n, codes, deletion, mask, paired);
  for (int c = 0; c < chains; ++c) {
    if (src[c] == row) continue;
    unpackMsaRow(pool, (size_t)src[c], n, tc, td, tm);
    for (size_t k = 0; k < n; ++k)
      if (chainOf[k] == c) { codes[k] = tc[k]; deletion[k] = td[k]; mask[k] = tm[k]; if (paired) paired[k] = 0; }
  }
}

}  // namespace lf
