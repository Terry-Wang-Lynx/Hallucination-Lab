// Read the hybrid.* overlay from a directory or bind it to resident model arrays.
// The view borrows its data, so the underlying arrays must outlive the view.
//
// Zero CUDA dependency. Forward/gradient code using af3/src/common.cuh's Model
// can call HybridView::bind() directly via lambdas forwarding to M.has(),
// M.meta(), M.f(), M.i(), and M.len(); standalone callers can use loadHybridDir().
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sbp_packing {

inline constexpr int kHybridSchemaVersion = 1;
inline constexpr int kRestypeWidth = 31;
inline constexpr int kMsaFeatureWidth = 34;
inline constexpr int kTargetTokenWidth = 63;

enum class ProfileMode : int {
  kNative = 0,
  kReplace = 1,
  kQueryOnly = 2,
};

struct HybridView {
  int schemaVersion = 0;
  int tokens = 0;
  int msaRows = 0;
  ProfileMode profileMode = ProfileMode::kQueryOnly;
  bool queryOnlyMsa = true;
  bool templateGradient = false;
  int recycles = 10;
  int designCount = 0;
  bool isHardOneHot = false;
  bool matchesCarrierAatype = false;

  const int32_t* designMask = nullptr;      // [tokens]
  const int32_t* designTokens = nullptr;    // [designCount]
  const int32_t* carrierAatype = nullptr;   // [tokens]
  const float* pseudoFull = nullptr;        // [tokens, 31]
  const float* profileFull = nullptr;       // [tokens, 31]
  const float* aatype = nullptr;            // [tokens, 31]
  const float* profile = nullptr;           // [tokens, 31]
  const float* targetTokenFeat = nullptr;   // [tokens, 63]
  const int32_t* msaRowIndices = nullptr;   // [msaRows]
  const float* msaMask = nullptr;           // [msaRows, tokens]
  const float* msaSoftMask = nullptr;       // [msaRows, tokens]
  const float* msaFeat = nullptr;           // [msaRows, tokens, 34]

  template <class HasFn, class MetaFn, class FloatFn, class IntFn, class LenFn>
  static HybridView bind(HasFn&& has, MetaFn&& meta, FloatFn&& fptr, IntFn&& iptr, LenFn&& len) {
    auto reqMeta = [&](const char* key) -> double {
      if (!has(key)) throw std::runtime_error(std::string("missing hybrid metadata: ") + key);
      return static_cast<double>(meta(key));
    };
    auto reqFloat = [&](const char* key, size_t expected) -> const float* {
      if (!has(key)) throw std::runtime_error(std::string("missing hybrid float tensor: ") + key);
      size_t got = static_cast<size_t>(len(key));
      if (got != expected) {
        throw std::runtime_error(std::string(key) + ": length " + std::to_string(got) +
                                 " != expected " + std::to_string(expected));
      }
      return expected == 0 ? nullptr : fptr(key);
    };
    auto reqInt = [&](const char* key, size_t expected) -> const int32_t* {
      if (!has(key)) throw std::runtime_error(std::string("missing hybrid int tensor: ") + key);
      size_t got = static_cast<size_t>(len(key));
      if (got != expected) {
        throw std::runtime_error(std::string(key) + ": length " + std::to_string(got) +
                                 " != expected " + std::to_string(expected));
      }
      return expected == 0 ? nullptr : iptr(key);
    };

    HybridView v;
    v.schemaVersion = static_cast<int>(reqMeta("hybrid.schemaVersion"));
    if (v.schemaVersion != kHybridSchemaVersion) {
      throw std::runtime_error("unsupported hybrid.schemaVersion: " + std::to_string(v.schemaVersion));
    }
    v.tokens = static_cast<int>(reqMeta("hybrid.tokens"));
    v.msaRows = static_cast<int>(reqMeta("hybrid.msaRows"));
    if (static_cast<int>(reqMeta("hybrid.restypeWidth")) != kRestypeWidth ||
        static_cast<int>(reqMeta("hybrid.msaFeatureWidth")) != kMsaFeatureWidth ||
        static_cast<int>(reqMeta("hybrid.targetTokenWidth")) != kTargetTokenWidth) {
      throw std::runtime_error("unexpected hybrid feature widths");
    }
    int pm = static_cast<int>(reqMeta("hybrid.profileMode"));
    if (pm < 0 || pm > 2) throw std::runtime_error("invalid hybrid.profileMode: " + std::to_string(pm));
    v.profileMode = static_cast<ProfileMode>(pm);
    v.queryOnlyMsa = reqMeta("hybrid.queryOnlyMsa") != 0.0;
    v.templateGradient = reqMeta("hybrid.templateGradient") != 0.0;
    v.recycles = static_cast<int>(reqMeta("hybrid.recycles"));
    v.designCount = static_cast<int>(reqMeta("hybrid.designCount"));
    v.isHardOneHot = reqMeta("hybrid.isHardOneHot") != 0.0;
    v.matchesCarrierAatype = reqMeta("hybrid.matchesCarrierAatype") != 0.0;

    if (v.tokens < 1 || v.msaRows < 1 || v.designCount < 0 || v.designCount > v.tokens) {
      throw std::runtime_error("invalid hybrid tensor dimensions");
    }
    const size_t n = static_cast<size_t>(v.tokens);
    const size_t s = static_cast<size_t>(v.msaRows);
    v.designMask = reqInt("hybrid.designMask", n);
    v.designTokens = reqInt("hybrid.designTokens", static_cast<size_t>(v.designCount));
    v.carrierAatype = reqInt("hybrid.carrierAatype", n);
    v.pseudoFull = reqFloat("hybrid.pseudoFull", n * kRestypeWidth);
    v.profileFull = reqFloat("hybrid.profileFull", n * kRestypeWidth);
    v.aatype = reqFloat("hybrid.aatype", n * kRestypeWidth);
    v.profile = reqFloat("hybrid.profile", n * kRestypeWidth);
    v.targetTokenFeat = reqFloat("hybrid.targetTokenFeat", n * kTargetTokenWidth);
    v.msaRowIndices = reqInt("hybrid.msaRowIndices", s);
    v.msaMask = reqFloat("hybrid.msaMask", s * n);
    v.msaSoftMask = reqFloat("hybrid.msaSoftMask", s * n);
    v.msaFeat = reqFloat("hybrid.msaFeat", s * n * kMsaFeatureWidth);
    return v;
  }

  // Exact CPU reference reduction matching hybrid_pack.pullback_pseudo_grad().
  // dTargetTokenFeat: [tokens, targetStride] where targetStride >= 63.
  // dMsaFeat: [msaRows, tokens, 34].
  void pullbackPseudoGradFromMsaFeat(const float* dTargetTokenFeat,
                                     int targetStride,
                                     const float* dMsaFeat,
                                     float* dPseudoOut,
                                     float* dProfileOut = nullptr) const {
    if (targetStride < kTargetTokenWidth) {
      throw std::runtime_error("targetStride must be >= 63");
    }
    const size_t n = static_cast<size_t>(tokens);
    const size_t s = static_cast<size_t>(msaRows);
    for (size_t i = 0; i < n; ++i) {
      const bool active = designMask[i] != 0;
      const float* dtRow = dTargetTokenFeat + i * static_cast<size_t>(targetStride);
      for (int c = 0; c < kRestypeWidth; ++c) {
        double grad = 0.0;
        if (active) {
          grad += static_cast<double>(dtRow[c]);
          if (profileMode == ProfileMode::kQueryOnly) {
            grad += static_cast<double>(dtRow[kRestypeWidth + c]);
          }
          for (size_t r = 0; r < s; ++r) {
            const float w = msaSoftMask[r * n + i];
            if (w != 0.0f) {
              grad += static_cast<double>(w) *
                      static_cast<double>(dMsaFeat[(r * n + i) * kMsaFeatureWidth + c]);
            }
          }
        }
        dPseudoOut[i * kRestypeWidth + c] = static_cast<float>(grad);
        if (dProfileOut != nullptr) {
          dProfileOut[i * kRestypeWidth + c] =
              (active && profileMode == ProfileMode::kReplace) ? dtRow[kRestypeWidth + c] : 0.0f;
        }
      }
    }
  }
};

struct HybridSegment {
  struct Span {
    char kind = 0;
    size_t wordOffset = 0;
    size_t length = 0;
  };
  std::map<std::string, double> meta;
  std::map<std::string, Span> spans;
  std::vector<uint32_t> words;
  HybridView view;
};

inline HybridSegment loadHybridDir(const std::string& dir) {
  HybridSegment seg;
  std::ifstream idx(dir + "/model.idx");
  if (!idx) throw std::runtime_error("cannot open " + dir + "/model.idx");
  std::ifstream bin(dir + "/model.bin", std::ios::binary | std::ios::ate);
  if (!bin) throw std::runtime_error("cannot open " + dir + "/model.bin");
  std::streamsize nbytes = bin.tellg();
  if (nbytes < 0 || (nbytes % 4) != 0) throw std::runtime_error("model.bin size must be a multiple of 4 bytes");
  seg.words.resize(static_cast<size_t>(nbytes) / 4);
  bin.seekg(0, std::ios::beg);
  if (!seg.words.empty() && !bin.read(reinterpret_cast<char*>(seg.words.data()), nbytes)) {
    throw std::runtime_error("short read from " + dir + "/model.bin");
  }

  std::string line;
  while (std::getline(idx, line)) {
    if (line.empty()) continue;
    std::istringstream ls(line);
    char kind = 0;
    std::string name;
    if (!(ls >> kind >> name)) throw std::runtime_error("malformed model.idx line: " + line);
    if (seg.meta.count(name) || seg.spans.count(name)) {
      throw std::runtime_error("duplicate entry in model.idx: " + name);
    }
    if (kind == 'm') {
      double v = 0.0;
      if (!(ls >> v)) throw std::runtime_error("malformed metadata value: " + line);
      seg.meta.emplace(name, v);
    } else if (kind == 't' || kind == 'i') {
      size_t off = 0, len = 0;
      if (!(ls >> off >> len) || off + len > seg.words.size()) {
        throw std::runtime_error("invalid tensor span: " + line);
      }
      seg.spans.emplace(name, HybridSegment::Span{kind, off, len});
    } else {
      throw std::runtime_error("unknown entry kind in model.idx: " + line);
    }
  }

  seg.view = HybridView::bind(
      [&](const char* k) { return seg.meta.count(k) > 0 || seg.spans.count(k) > 0; },
      [&](const char* k) { return seg.meta.at(k); },
      [&](const char* k) -> const float* {
        const auto& sp = seg.spans.at(k);
        if (sp.kind != 't') throw std::runtime_error(std::string(k) + " is not float32 ('t')");
        return reinterpret_cast<const float*>(seg.words.data() + sp.wordOffset);
      },
      [&](const char* k) -> const int32_t* {
        const auto& sp = seg.spans.at(k);
        if (sp.kind != 'i') throw std::runtime_error(std::string(k) + " is not int32 ('i')");
        return reinterpret_cast<const int32_t*>(seg.words.data() + sp.wordOffset);
      },
      [&](const char* k) { return seg.spans.at(k).length; });
  return seg;
}

}  // namespace sbp_packing
