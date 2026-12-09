// Standalone C++17 CLI driver for libsbp_af3_trunk_r10.so (no CUDA headers required).
// Supports one-shot execution over an af3-featurise model directory and persistent-weight
// tab-separated key=value --serve mode on stdin/stdout.
#include <sys/stat.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "sbp_trunk_forward.h"
#include "sbp_trunk_host.h"

namespace {

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
      out += buf;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

bool ensureDir(const std::string& dir, std::string& err) {
  if (dir.empty()) { err = "out_dir is empty"; return false; }
  std::string cur;
  size_t i = 0;
  if (dir[0] == '/') { cur = "/"; i = 1; }
  while (i <= dir.size()) {
    size_t slash = dir.find('/', i);
    std::string part = slash == std::string::npos ? dir.substr(i) : dir.substr(i, slash - i);
    if (!part.empty()) {
      if (!cur.empty() && cur.back() != '/') cur += '/';
      cur += part;
      if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
        err = "mkdir failed for " + cur + ": " + std::strerror(errno);
        return false;
      }
    }
    if (slash == std::string::npos) break;
    i = slash + 1;
  }
  return true;
}

bool parsePrecision(const std::string& s, int32_t& out) {
  if (s == "fp32" || s == "exact") { out = SBP_TRUNK_PREC_FP32; return true; }
  if (s == "tf32") { out = SBP_TRUNK_PREC_TF32; return true; }
  if (s == "fp16" || s == "bf16" || s == "fp16_bf16") { out = SBP_TRUNK_PREC_FP16_BF16; return true; }
  if (s == "fast" || s == "fp8" || s == "fast_fp8") { out = SBP_TRUNK_PREC_FAST_FP8; return true; }
  return false;
}

bool parseProfileMode(const std::string& s, int32_t& out) {
  if (s == "native") { out = SBP_TRUNK_PROFILE_NATIVE; return true; }
  if (s == "replace") { out = SBP_TRUNK_PROFILE_REPLACE; return true; }
  if (s == "query_only") { out = SBP_TRUNK_PROFILE_QUERY_ONLY; return true; }
  return false;
}

bool parseMsaDraw(const std::string& s, int32_t& out) {
  if (s == "prefix") { out = SBP_TRUNK_MSA_PREFIX; return true; }
  if (s == "pass") { out = SBP_TRUNK_MSA_PASS; return true; }
  if (s == "slot") { out = SBP_TRUNK_MSA_SLOT; return true; }
  return false;
}

bool readDirTokens(const std::string& dir, int32_t& tokens, std::string& err) {
  std::ifstream in(dir + "/model.idx");
  if (!in) { err = "cannot open " + dir + "/model.idx"; return false; }
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    char kind = 0;
    std::string name;
    ss >> kind >> name;
    if (kind == 'm' && name == "batch.tokens") {
      double val = 0.0;
      ss >> val;
      if (val < 1.0) { err = "invalid batch.tokens in " + dir; return false; }
      tokens = static_cast<int32_t>(val);
      return true;
    }
  }
  err = "batch.tokens missing in " + dir + "/model.idx";
  return false;
}

struct Request {
  std::string input;
  std::string out_dir;
  std::string pseudo_seq;
  std::string profile_seq;
  std::string design_mask;
  std::string init_prev_pair;
  std::string init_prev_single;
  int32_t msa_cap_override = 0;
  int32_t recycles = SBP_TRUNK_DEFAULT_RECYCLES;
  int32_t msa_draw = SBP_TRUNK_MSA_PREFIX;
  int32_t profile_mode = SBP_TRUNK_PROFILE_QUERY_ONLY;
  uint64_t msa_seed = 42;
  int repeats = 1;
  bool allow_graph = true;
  bool check_finite = true;
  bool strict_disto = true;
  bool save_distogram = true;
  bool save_pair = false;
  bool save_single = false;
  bool save_prev = false;
  bool save_target_feat = false;
};

bool loadFloatArray(const std::string& path, const std::vector<size_t>& expected, std::vector<float>& out,
                    std::string& err) {
  sbp_trunk::NpyArray arr;
  if (!sbp_trunk::readNpyFile(path, arr, err)) return false;
  if (arr.descr != "<f4" || arr.shape != expected) {
    err = path + ": unexpected dtype (" + arr.descr + ") or shape";
    return false;
  }
  out.resize(arr.elementCount());
  if (!arr.bytes.empty()) std::memcpy(out.data(), arr.bytes.data(), arr.bytes.size());
  return true;
}

bool loadMaskArray(const std::string& path, size_t n, std::vector<uint8_t>& out, std::string& err) {
  sbp_trunk::NpyArray arr;
  if (!sbp_trunk::readNpyFile(path, arr, err)) return false;
  if ((arr.descr != "|u1" && arr.descr != "|b1") || arr.shape != std::vector<size_t>{n}) {
    err = path + ": expected uint8 or bool array of shape (" + std::to_string(n) + ",)";
    return false;
  }
  out = std::move(arr.bytes);
  return true;
}

int executeRequest(SbpTrunkEngine* engine, const SbpTrunkModelInfo& info, const Request& req, int32_t& active_tokens,
                   std::string& json_line) {
  std::string err;
  if (!req.input.empty()) {
    int32_t tok = 0;
    if (!readDirTokens(req.input, tok, err)) {
      json_line = "{\"ok\":false,\"code\":3,\"error\":\"" + jsonEscape(err) + "\"}";
      return SBP_TRUNK_ERR_IO;
    }
    int32_t rc = sbp_trunk_load_carrier_dir(engine, req.input.c_str(), req.msa_cap_override);
    if (rc != SBP_TRUNK_OK) {
      json_line = "{\"ok\":false,\"code\":" + std::to_string(rc) + ",\"error\":\"" +
                  jsonEscape(sbp_trunk_last_error()) + "\"}";
      return rc;
    }
    active_tokens = tok;
  }
  if (active_tokens <= 0) {
    json_line = "{\"ok\":false,\"code\":2,\"error\":\"no carrier loaded; provide input=<dir>\"}";
    return SBP_TRUNK_ERR_STATE;
  }
  const size_t n = static_cast<size_t>(active_tokens);
  const size_t C = static_cast<size_t>(info.pair_channels);
  const size_t Cs = static_cast<size_t>(info.single_channels);
  const size_t F = static_cast<size_t>(info.target_feat_width);
  const size_t bins = static_cast<size_t>(info.distogram_bins);

  std::vector<float> pseudo, prof, init_pair, init_single;
  std::vector<uint8_t> dmask;
  SbpTrunkSoftSeq soft{};
  sbp_trunk_soft_seq_init(&soft);
  soft.tokens = active_tokens;
  soft.profile_mode = req.profile_mode;
  const SbpTrunkSoftSeq* soft_ptr = nullptr;
  if (!req.pseudo_seq.empty()) {
    if (!loadFloatArray(req.pseudo_seq, {n, SBP_TRUNK_RESTYPE_WIDTH}, pseudo, err) ||
        !loadMaskArray(req.design_mask, n, dmask, err)) {
      json_line = "{\"ok\":false,\"code\":1,\"error\":\"" + jsonEscape(err) + "\"}";
      return SBP_TRUNK_ERR_INVALID_ARG;
    }
    soft.pseudo_seq = pseudo.data();
    soft.design_mask = dmask.data();
    if (!req.profile_seq.empty()) {
      if (!loadFloatArray(req.profile_seq, {n, SBP_TRUNK_RESTYPE_WIDTH}, prof, err)) {
        json_line = "{\"ok\":false,\"code\":1,\"error\":\"" + jsonEscape(err) + "\"}";
        return SBP_TRUNK_ERR_INVALID_ARG;
      }
      soft.profile_seq = prof.data();
    }
    soft_ptr = &soft;
  }

  SbpTrunkRunOptions opts{};
  sbp_trunk_run_options_init(&opts);
  opts.recycles = req.recycles;
  opts.msa_draw_mode = req.msa_draw;
  opts.msa_seed = req.msa_seed;
  opts.allow_cuda_graph = req.allow_graph ? 1u : 0u;
  opts.check_finite = req.check_finite ? 1u : 0u;
  opts.strict_distogram_f32 = req.strict_disto ? 1u : 0u;
  if (!req.init_prev_pair.empty()) {
    if (!loadFloatArray(req.init_prev_pair, {n, n, C}, init_pair, err)) {
      json_line = "{\"ok\":false,\"code\":1,\"error\":\"" + jsonEscape(err) + "\"}";
      return SBP_TRUNK_ERR_INVALID_ARG;
    }
    opts.init_prev_pair = init_pair.data();
  }
  if (!req.init_prev_single.empty()) {
    if (!loadFloatArray(req.init_prev_single, {n, Cs}, init_single, err)) {
      json_line = "{\"ok\":false,\"code\":1,\"error\":\"" + jsonEscape(err) + "\"}";
      return SBP_TRUNK_ERR_INVALID_ARG;
    }
    opts.init_prev_single = init_single.data();
  }

  std::vector<float> disto, pair, single, prev_pair, prev_single, tf;
  SbpTrunkOutputs out{};
  sbp_trunk_outputs_init(&out);
  if (req.save_distogram) { disto.resize(n * n * bins); out.distogram_logits = disto.data(); }
  if (req.save_pair) { pair.resize(n * n * C); out.pair = pair.data(); }
  if (req.save_single) { single.resize(n * Cs); out.single = single.data(); }
  if (req.save_prev) {
    prev_pair.resize(n * n * C);
    prev_single.resize(n * Cs);
    out.prev_pair = prev_pair.data();
    out.prev_single = prev_single.data();
  }
  if (req.save_target_feat) { tf.resize(n * F); out.target_feat = tf.data(); }

  SbpTrunkRunStats stats{};
  const int reps = req.repeats > 0 ? req.repeats : 1;
  for (int r = 0; r < reps; ++r) {
    int32_t rc = sbp_trunk_run(engine, soft_ptr, &opts, &out, &stats);
    if (rc != SBP_TRUNK_OK) {
      json_line = "{\"ok\":false,\"code\":" + std::to_string(rc) + ",\"error\":\"" +
                  jsonEscape(sbp_trunk_last_error()) + "\"}";
      return rc;
    }
  }

  if (!req.out_dir.empty()) {
    if (!ensureDir(req.out_dir, err) ||
        (req.save_distogram && !sbp_trunk::writeNpyFloat32(req.out_dir + "/distogram_logits.npy", disto.data(), {n, n, bins}, err)) ||
        (req.save_pair && !sbp_trunk::writeNpyFloat32(req.out_dir + "/pair.npy", pair.data(), {n, n, C}, err)) ||
        (req.save_single && !sbp_trunk::writeNpyFloat32(req.out_dir + "/single.npy", single.data(), {n, Cs}, err)) ||
        (req.save_prev && !sbp_trunk::writeNpyFloat32(req.out_dir + "/prev_pair.npy", prev_pair.data(), {n, n, C}, err)) ||
        (req.save_prev && !sbp_trunk::writeNpyFloat32(req.out_dir + "/prev_single.npy", prev_single.data(), {n, Cs}, err)) ||
        (req.save_target_feat && !sbp_trunk::writeNpyFloat32(req.out_dir + "/target_feat.npy", tf.data(), {n, F}, err))) {
      json_line = "{\"ok\":false,\"code\":3,\"error\":\"" + jsonEscape(err) + "\"}";
      return SBP_TRUNK_ERR_IO;
    }
  }

  std::ostringstream js;
  js << "{\"ok\":true,\"abi\":" << sbp_trunk_abi_version()
     << ",\"tokens\":" << stats.tokens
     << ",\"msa_rows_used\":" << stats.msa_rows_used
     << ",\"passes_run\":" << stats.passes_run
     << ",\"precision\":" << info.precision
     << ",\"cc\":" << info.compute_capability
     << ",\"fp8_enabled\":" << (stats.fp8_enabled ? "true" : "false")
     << ",\"pair_bf16\":" << (stats.pair_is_bf16_internal ? "true" : "false")
     << ",\"in_place_recycle\":" << (stats.in_place_recycle ? "true" : "false")
     << ",\"mask_all_ones\":" << (stats.mask_all_ones ? "true" : "false")
     << ",\"atom_cache_hit\":" << (stats.atom_encoder_cache_hit ? "true" : "false")
     << ",\"graph_captured\":" << (stats.cuda_graph_captured ? "true" : "false")
     << ",\"graph_replayed\":" << (stats.cuda_graph_replayed ? "true" : "false")
     << ",\"soft_seq_active\":" << (stats.soft_seq_active ? "true" : "false")
     << ",\"atom_encoder_ms\":" << stats.atom_encoder_ms
     << ",\"trunk_ms\":" << stats.trunk_ms
     << ",\"head_and_copy_ms\":" << stats.head_and_copy_ms
     << ",\"total_ms\":" << stats.total_ms
     << ",\"weight_device_bytes\":" << info.weight_device_bytes
     << ",\"out_dir\":\"" << jsonEscape(req.out_dir) << "\"}";
  json_line = js.str();
  return SBP_TRUNK_OK;
}

void printUsage() {
  std::fprintf(stderr,
               "Usage: sbp_af3_trunk_r10 --bundle=<dir> [--input=<dir> | --serve] [options]\n"
               "Init options:\n"
               "  --device=<id>                  CUDA device index (default: current)\n"
               "  --precision=fp32|tf32|fp16|fast  Trunk precision (default: fp16)\n"
               "  --msa-cap=<n>                  Maximum MSA rows per pass (default: 1024)\n"
               "  --atom-cache=<n>               Atom-encoder LRU entries (default: 8; 0 disables)\n"
               "  --memory=<gb>                  Optional GPU memory budget in GB\n"
               "  --no-warm-half                 Skip FP16 weight-mirror warmup\n"
               "  --no-warm-cublas               Skip cuBLAS warmup\n"
               "Run options (one-shot or defaults for --serve):\n"
               "  --input=<dir>                  af3-featurise model directory\n"
               "  --out-dir=<dir>                Output directory for raw float32 .npy tensors\n"
               "  --recycles=<n>                 Recycle count (default: 10 -> 11 trunk passes)\n"
               "  --msa-draw=prefix|pass|slot    MSA row draw mode (default: prefix)\n"
               "  --msa-seed=<u64>               Seed for pass/slot draw (default: 42)\n"
               "  --profile-mode=native|replace|query_only  (default: query_only)\n"
               "  --pseudo-seq=<file.npy>        Optional float32 [N, 31] soft sequence\n"
               "  --profile-seq=<file.npy>       Optional float32 [N, 31] profile (replace mode)\n"
               "  --design-mask=<file.npy>       uint8/bool [N] mask (required with --pseudo-seq)\n"
               "  --init-prev-pair=<file.npy>    Optional float32 [N, N, 128]\n"
               "  --init-prev-single=<file.npy>  Optional float32 [N, 384]\n"
               "  --repeats=<n>                  Execute N sequential calls (default: 1)\n"
               "  --no-graph                     Disable recycle-pass CUDA graph capture/replay\n"
               "  --no-finite-check              Skip NaN/Inf scan on requested outputs\n"
               "  --no-strict-disto              Allow TF32 in distogram half_logits projection\n"
               "  --no-distogram                 Omit distogram_logits.npy\n"
               "  --save-pair --save-single --save-prev --save-target-feat\n"
               "Serve protocol (--serve): one tab-separated key=value line per request on stdin.\n"
               "  Keys: input, out_dir, pseudo_seq, profile_seq, design_mask, init_prev_pair,\n"
               "        init_prev_single, msa_cap, recycles, msa_draw, msa_seed, profile_mode,\n"
               "        repeats, graph=0|1, check_finite=0|1, strict_disto=0|1,\n"
               "        save_distogram=0|1, save_pair=0|1, save_single=0|1, save_prev=0|1,\n"
               "        save_target_feat=0|1, cmd=invalidate_cache|invalidate_graph|release_scratch|quit\n");
}

}  // namespace

int main(int argc, char** argv) {
  SbpTrunkConfig cfg{};
  sbp_trunk_config_init(&cfg);
  std::string bundle;
  Request base{};
  bool serve = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a(argv[i]);
    if (a == "-h" || a == "--help") { printUsage(); return 0; }
    else if (a.rfind("--bundle=", 0) == 0) bundle = a.substr(9);
    else if (a.rfind("--device=", 0) == 0) cfg.device_id = std::atoi(a.c_str() + 9);
    else if (a.rfind("--precision=", 0) == 0) {
      if (!parsePrecision(a.substr(12), cfg.precision)) { printUsage(); return 2; }
    }
    else if (a.rfind("--msa-cap=", 0) == 0) cfg.msa_cap = std::atoi(a.c_str() + 10);
    else if (a.rfind("--atom-cache=", 0) == 0) cfg.atom_cache_capacity = std::atoi(a.c_str() + 13);
    else if (a.rfind("--memory=", 0) == 0) cfg.memory_budget_gb = std::atof(a.c_str() + 9);
    else if (a == "--no-warm-half") cfg.warm_half_weights = 0;
    else if (a == "--no-warm-cublas") cfg.warm_cublas = 0;
    else if (a == "--serve") serve = true;
    else if (a.rfind("--input=", 0) == 0) base.input = a.substr(8);
    else if (a.rfind("--out-dir=", 0) == 0) base.out_dir = a.substr(10);
    else if (a.rfind("--recycles=", 0) == 0) base.recycles = std::atoi(a.c_str() + 11);
    else if (a.rfind("--msa-draw=", 0) == 0) {
      if (!parseMsaDraw(a.substr(11), base.msa_draw)) { printUsage(); return 2; }
    }
    else if (a.rfind("--msa-seed=", 0) == 0) base.msa_seed = std::strtoull(a.c_str() + 11, nullptr, 10);
    else if (a.rfind("--profile-mode=", 0) == 0) {
      if (!parseProfileMode(a.substr(15), base.profile_mode)) { printUsage(); return 2; }
    }
    else if (a.rfind("--pseudo-seq=", 0) == 0) base.pseudo_seq = a.substr(13);
    else if (a.rfind("--profile-seq=", 0) == 0) base.profile_seq = a.substr(14);
    else if (a.rfind("--design-mask=", 0) == 0) base.design_mask = a.substr(14);
    else if (a.rfind("--init-prev-pair=", 0) == 0) base.init_prev_pair = a.substr(17);
    else if (a.rfind("--init-prev-single=", 0) == 0) base.init_prev_single = a.substr(19);
    else if (a.rfind("--repeats=", 0) == 0) base.repeats = std::atoi(a.c_str() + 10);
    else if (a == "--no-graph") base.allow_graph = false;
    else if (a == "--no-finite-check") base.check_finite = false;
    else if (a == "--no-strict-disto") base.strict_disto = false;
    else if (a == "--no-distogram") base.save_distogram = false;
    else if (a == "--save-pair") base.save_pair = true;
    else if (a == "--save-single") base.save_single = true;
    else if (a == "--save-prev") base.save_prev = true;
    else if (a == "--save-target-feat") base.save_target_feat = true;
    else {
      std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
      return 2;
    }
  }
  if (bundle.empty() || (!serve && base.input.empty())) {
    printUsage();
    return 2;
  }
  cfg.bundle_dir = bundle.c_str();

  SbpTrunkEngine* engine = nullptr;
  int32_t rc = sbp_trunk_create(&cfg, &engine);
  if (rc != SBP_TRUNK_OK) {
    std::fprintf(stderr, "Init error (%d): %s\n", rc, sbp_trunk_last_error());
    return 1;
  }
  SbpTrunkModelInfo info{};
  sbp_trunk_model_info(engine, &info);
  int32_t active_tokens = 0;

  if (!serve) {
    std::string js;
    rc = executeRequest(engine, info, base, active_tokens, js);
    std::cout << js << std::endl;
    sbp_trunk_destroy(engine);
    return rc == SBP_TRUNK_OK ? 0 : 1;
  }

  if (!base.input.empty()) {
    std::string err;
    if (!readDirTokens(base.input, active_tokens, err) ||
        sbp_trunk_load_carrier_dir(engine, base.input.c_str(), base.msa_cap_override) != SBP_TRUNK_OK) {
      std::fprintf(stderr, "Initial carrier error: %s\n", err.empty() ? sbp_trunk_last_error() : err.c_str());
      sbp_trunk_destroy(engine);
      return 1;
    }
  }
  std::cout << "{\"ready\":true,\"abi\":" << sbp_trunk_abi_version()
            << ",\"pair_channels\":" << info.pair_channels
            << ",\"single_channels\":" << info.single_channels
            << ",\"distogram_bins\":" << info.distogram_bins
            << ",\"fp8_enabled\":" << (info.fp8_enabled ? "true" : "false")
            << ",\"weight_device_bytes\":" << info.weight_device_bytes << "}" << std::endl;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    Request req = base;
    req.input.clear();
    std::string cmd;
    bool parse_ok = true;
    std::string parse_err;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, '\t')) {
      if (field.empty()) continue;
      size_t eq = field.find('=');
      if (eq == std::string::npos) { parse_ok = false; parse_err = "missing '=' in token: " + field; break; }
      std::string k = field.substr(0, eq);
      std::string v = field.substr(eq + 1);
      if (k == "cmd") cmd = v;
      else if (k == "input") req.input = v;
      else if (k == "out_dir") req.out_dir = v;
      else if (k == "pseudo_seq") req.pseudo_seq = v;
      else if (k == "profile_seq") req.profile_seq = v;
      else if (k == "design_mask") req.design_mask = v;
      else if (k == "init_prev_pair") req.init_prev_pair = v;
      else if (k == "init_prev_single") req.init_prev_single = v;
      else if (k == "msa_cap") req.msa_cap_override = std::atoi(v.c_str());
      else if (k == "recycles") req.recycles = std::atoi(v.c_str());
      else if (k == "msa_seed") req.msa_seed = std::strtoull(v.c_str(), nullptr, 10);
      else if (k == "repeats") req.repeats = std::atoi(v.c_str());
      else if (k == "msa_draw") { if (!parseMsaDraw(v, req.msa_draw)) { parse_ok = false; parse_err = "bad msa_draw"; break; } }
      else if (k == "profile_mode") { if (!parseProfileMode(v, req.profile_mode)) { parse_ok = false; parse_err = "bad profile_mode"; break; } }
      else if (k == "graph") req.allow_graph = (v != "0");
      else if (k == "check_finite") req.check_finite = (v != "0");
      else if (k == "strict_disto") req.strict_disto = (v != "0");
      else if (k == "save_distogram") req.save_distogram = (v != "0");
      else if (k == "save_pair") req.save_pair = (v != "0");
      else if (k == "save_single") req.save_single = (v != "0");
      else if (k == "save_prev") req.save_prev = (v != "0");
      else if (k == "save_target_feat") req.save_target_feat = (v != "0");
      else { parse_ok = false; parse_err = "unknown key: " + k; break; }
    }
    if (!parse_ok) {
      std::cout << "{\"ok\":false,\"code\":1,\"error\":\"" << jsonEscape(parse_err) << "\"}" << std::endl;
      continue;
    }
    if (!cmd.empty()) {
      if (cmd == "quit") {
        std::cout << "{\"ok\":true,\"cmd\":\"quit\"}" << std::endl;
        break;
      } else if (cmd == "invalidate_cache") {
        rc = sbp_trunk_invalidate_atom_cache(engine);
      } else if (cmd == "invalidate_graph") {
        rc = sbp_trunk_invalidate_graph(engine);
      } else if (cmd == "release_scratch") {
        rc = sbp_trunk_release_scratch(engine);
      } else {
        std::cout << "{\"ok\":false,\"code\":1,\"error\":\"unknown cmd: " << jsonEscape(cmd) << "\"}" << std::endl;
        continue;
      }
      if (rc == SBP_TRUNK_OK) std::cout << "{\"ok\":true,\"cmd\":\"" << jsonEscape(cmd) << "\"}" << std::endl;
      else std::cout << "{\"ok\":false,\"code\":" << rc << ",\"error\":\"" << jsonEscape(sbp_trunk_last_error()) << "\"}" << std::endl;
      continue;
    }
    std::string js;
    executeRequest(engine, info, req, active_tokens, js);
    std::cout << js << std::endl;
  }

  sbp_trunk_destroy(engine);
  return 0;
}
