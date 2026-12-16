// Each family's conventions, from ONE table (dialects.inc: a convention a row, a family a column) and its variants
// (variants.h). Everything else is derived here, by name:
//   dialectRows()     each family's and variant's stated conventions, in the table's order
//   familyFor(name)   the featuriser's FamilyFlags, every field converted strictly (an unknown value is refused)
//   dialectWalk(row)  the weight walk's `trunk.dialect.*` metadata lines (af3_weights.h)
// (included by tables.h inside namespace lf, after FamilyFlags)

struct DialectKey { const char* key; std::vector<const char*> cells; };   // a cell per dialectFamilies() column
#include "dialects.inc"

struct DialectRow {
  std::string name, base;                                    // base: a variant's family, else empty
  std::vector<std::pair<std::string, std::string>> values;   // the stated conventions (an undefined one is absent)
  std::string value(const std::string& key) const {
    for (auto& [k, v] : values) if (k == key) return v;
    return "";                                               // undefined
  }
};

#include "variants.h"

inline const std::vector<DialectRow>& dialectRows() {
  static const std::vector<DialectRow> rows = [] {
    std::vector<DialectRow> t;
    const auto& fams = dialectFamilies();
    for (size_t c = 0; c < fams.size(); ++c) {
      DialectRow r{fams[c], "", {}};
      for (const auto& k : dialectKeys()) {
        if (k.cells.size() != fams.size()) throw std::runtime_error(std::string("dialects.inc: ") + k.key + " has " +
            std::to_string(k.cells.size()) + " cells for " + std::to_string(fams.size()) + " families");
        if (*k.cells[c]) r.values.push_back({k.key, k.cells[c]});
      }
      t.push_back(r);
    }
    for (const auto& v : familyVariants()) {
      const DialectRow* b = nullptr;
      for (const auto& r : t) if (r.name == v.base) b = &r;
      if (!b) throw std::runtime_error(std::string("variant ") + v.name + ": no family " + v.base);
      DialectRow r = *b;
      r.name = v.name;
      r.base = v.base;
      for (const auto& [key, value] : v.set) {
        bool found = false;
        for (auto& kv : r.values) if (kv.first == key) { kv.second = value; found = true; }
        if (!found) throw std::runtime_error(std::string("variant ") + v.name + " overrides " + key +
                                             ", which dialects.inc does not have: add the row first");
      }
      t.push_back(r);
    }
    return t;
  }();
  return rows;
}

inline const DialectRow& dialectRow(std::string model) {
  for (auto& [alias, name] : familyAliases()) if (alias == model) { model = name; break; }
  for (auto& r : dialectRows()) if (r.name == model) return r;
  std::string known;
  for (auto& r : dialectRows()) known += (known.empty() ? "" : ", ") + r.name;
  throw std::runtime_error("no AF3 dialect for model \"" + model + "\"; known: " + known);
}

// the name a family-keyed choice goes by: a variant's family, else the name itself
inline std::string familyBase(const std::string& name) {
  const DialectRow& r = dialectRow(name);
  return r.base.empty() ? r.name : r.base;
}

// ---------------------------------------------------------------- the featuriser's view
namespace dialect_detail {
inline std::string cell(const DialectRow& r, const std::string& key) { return r.value(key); }
[[noreturn]] inline void refuse(const DialectRow& r, const std::string& key, const std::string& v) {
  throw std::runtime_error("dialects.inc: " + r.name + "." + key + " is " + (v.empty() ? "undefined" : v) +
                           ", which the featuriser does not read");
}
inline bool flag(const DialectRow& r, const std::string& key) {
  std::string v = cell(r, key);
  if (v == "true") return true;
  if (v == "false") return false;
  refuse(r, key, v);
}
inline int code(const DialectRow& r, const std::string& key, std::initializer_list<std::pair<const char*, int>> codes) {
  std::string v = cell(r, key);
  for (auto& [text, n] : codes) if (v == text) return n;
  refuse(r, key, v);
}
inline int number(const DialectRow& r, const std::string& key, int ifNull) {   // a number, or null
  std::string v = cell(r, key);
  if (v == "null") return ifNull;
  if (!v.empty() && (std::isdigit((unsigned char)v[0]) || v[0] == '-')) return std::stoi(v);
  refuse(r, key, v);
}
inline std::vector<int> list(const std::string& v) {   // "[71, 103]"
  std::vector<int> out;
  std::string body = v.substr(1, v.size() - 2);
  size_t at = 0;
  while (at < body.size()) {
    size_t end = body.find(',', at);
    std::string one = body.substr(at, end == std::string::npos ? std::string::npos : end - at);
    if (one.find_first_not_of(' ') != std::string::npos) out.push_back(std::stoi(one));
    if (end == std::string::npos) break;
    at = end + 1;
  }
  return out;
}
}  // namespace dialect_detail

inline FamilyFlags familyFlagsOf(const DialectRow& r) {
  using namespace dialect_detail;
  FamilyFlags f;
  f.name = r.name;
  f.base = r.base;
  f.symmetriseBonds = flag(r, "symmetriseBonds");
  f.centreRefConformers = flag(r, "centreRefConformers");
  f.paddedAtomKeys = flag(r, "paddedAtomKeys");
  f.qblockAtomKeys = flag(r, "qblockAtomKeys");
  f.dropTerminalAtoms = code(r, "dropTerminalAtoms", {{"false", 0}, {"true", 1}, {"s:nucleic", 2}});
  f.dedupeSelfMsa = code(r, "dedupeSelfMsa", {{"", -1}, {"false", 0}, {"true", 1}});
  f.atomizedElementNames = flag(r, "atomizedElementNames");
  f.atomizedUnknownRestype = code(r, "atomizedUnknownRestype",
                                  {{"false", 0}, {"true", 1}, {"s:nucleic", 2}, {"s:chai", 3}, {"s:aatype", 4}});
  f.atomizedUnknownMsa = flag(r, "atomizedUnknownMsa");
  f.atomizedBackboneBonds = code(r, "atomizedBackboneBonds", {{"false", 0}, {"true", 1}, {"s:both", 2}});
  f.modifiedAsOneToken = flag(r, "modifiedAsOneToken");
  f.chaiMsaFeatures = flag(r, "chaiMsaFeatures");
  const bool fused = cell(r, "fusedTemplateLayout") != "null";
  f.fusedDistogramBins = fused ? number(r, "fusedTemplateLayout.distogramBins", 0) : 0;
  f.fusedRestypes = fused ? number(r, "fusedTemplateLayout.restypes", 0) : 0;
  f.boltz2TemplateFeatures = flag(r, "boltz2TemplateFeatures");
  f.rosettafold3TemplateFeatures = flag(r, "rosettafold3TemplateFeatures");
  f.templateFeatureMeanOnePass = flag(r, "templateFeatureMeanOnePass");
  f.emptyTemplateAatype = number(r, "emptyTemplateAatype", -1);
  f.templateVisibilityByCoverage = flag(r, "templateVisibilityByCoverage");
  f.chaiTemplates = flag(r, "chaiTemplates");
  f.templateStackOuterResidual = flag(r, "templateStackOuterResidual");
  f.chaiTokenEmbedding = flag(r, "chaiTokenEmbedding");
  f.structuralTokens = flag(r, "structuralTokens");
  f.chiralCentres = flag(r, "chiralCentres");
  {
    std::string v = cell(r, "emptyTemplateRestypeColumns");
    if (v.empty()) f.emptyColumnsState = 0;
    else if (v == "null") f.emptyColumnsState = 1;
    else if (v.front() == '[' && v.back() == ']') { f.emptyColumnsState = 2; f.emptyColumns = list(v); }
    else refuse(r, "emptyTemplateRestypeColumns", v);
  }
  f.rawLastConformer = flag(r, "rawLastConformer");
  f.declaredPolymerBonds = code(r, "declaredPolymerBonds", {{"null", 0}, {"s:all", 1}, {"s:discontinuous", 2}, {"s:ligand", 3}});
  f.templateGapWhereNoAtoms = flag(r, "templateGapWhereNoAtoms");
  f.ccdUnknownResidue = flag(r, "ccdUnknownResidue");
  f.mainMsaCap = number(r, "mainMsaCap", 0);
  f.declaredBondFeature = flag(r, "declaredBondFeature");
  f.chaiConformers = flag(r, "chaiConformers");
  f.nativeNonproteinMsa = flag(r, "nativeNonproteinMsa");
  f.translateConformers = code(r, "translateConformers", {{"false", 0}, {"true", 1}, {"s:normal", 2}, {"s:global", 3}});
  f.declaredBondLeavingAtoms = flag(r, "declaredBondLeavingAtoms");
  f.keepLigandLeavingAtoms = flag(r, "keepLigandLeavingAtoms");
  f.dnaGapMsa = flag(r, "dnaGapMsa");
  f.modifiedLeavingAtEnds = flag(r, "modifiedLeavingAtEnds");
  f.modifiedNucleotideKeepsOp3 = flag(r, "modifiedNucleotideKeepsOp3");
  f.modifiedProteinLetter = flag(r, "modifiedProteinLetter");
  f.unresolvedLeavingAtoms = flag(r, "unresolvedLeavingAtoms");
  f.ligandMsaUnk = flag(r, "ligandMsaUnk");
  f.proteinOnlyMsa = flag(r, "proteinOnlyMsa");
  f.zeroDeletions = flag(r, "zeroDeletions");
  f.profileOverAllRows = flag(r, "profileOverAllRows");
  f.protenixUnpairedMsa = flag(r, "protenixUnpairedMsa");
  f.atomizeLigandBonded = flag(r, "atomizeLigandBonded");
  f.declaredBondCharge = flag(r, "declaredBondCharge");
  f.rf3ProfileMsa = flag(r, "rf3ProfileMsa");
  f.if2ProfileMsa = flag(r, "if2ProfileMsa");
  f.templateModified = code(r, "templateModified", {{"null", 0}, {"s:parent", 0}, {"s:unk_n", 1}, {"s:drop_hit", 2}, {"s:unk_restype", 3}});
  f.templateAltlocFirst = flag(r, "templateAltlocFirst");
  {
    std::string v = cell(r, "constraintFamily");
    if (v == "null") f.constraintFamily = "";
    else if (v.rfind("s:", 0) == 0) f.constraintFamily = v.substr(2);
    else refuse(r, "constraintFamily", v);
  }
  f.protenixConformers = flag(r, "protenixConformers");
  f.boltz2ConformerSets = flag(r, "boltz2ConformerSets");
  f.intellifold2Conformers = flag(r, "intellifold2Conformers");
  f.canonicalSmilesNames = flag(r, "canonicalSmilesNames");
  f.emptyTemplateGapAll = flag(r, "emptyTemplateGapAll");
  f.unknownMasked = flag(r, "unknownMasked");
  return f;
}

inline const std::vector<FamilyFlags>& familyFlags() {
  static const std::vector<FamilyFlags> t = [] {
    std::vector<FamilyFlags> out;
    for (const auto& r : dialectRows()) out.push_back(familyFlagsOf(r));
    return out;
  }();
  return t;
}

// shared/af3/dialect.js dialectFor: an unknown name raises
inline const FamilyFlags& familyFor(const std::string& model) {
  const std::string name = dialectRow(model).name;
  for (auto& f : familyFlags()) if (f.name == name) return f;
  throw std::runtime_error("no AF3 dialect for model \"" + model + "\"");
}

// ---------------------------------------------------------------- the weight walk's view
// The conventions the featuriser alone reads: not `trunk.dialect.*` lines.
inline bool featuriserOnlyKey(const std::string& key) {
  static const char* const only[] = {"protenixConformers", "boltz2ConformerSets", "intellifold2Conformers",
                                     "canonicalSmilesNames", "emptyTemplateGapAll", "unknownMasked"};
  for (const char* k : only) if (key == k) return true;
  return false;
}
// `m trunk.dialect.<key> <value>`: a boolean as 1 or 0, a number as written; a null, a list or a string is not a
// line - but for translateConformers, whose strings the port reads as codes
inline std::vector<std::pair<std::string, std::string>> dialectWalk(const DialectRow& r) {
  std::vector<std::pair<std::string, std::string>> out;
  for (const auto& [k, v] : r.values) {
    if (featuriserOnlyKey(k) || v == "null" || v.front() == '[') continue;
    if (v == "true") out.push_back({k, "1"});
    else if (v == "false") out.push_back({k, "0"});
    else if (v.rfind("s:", 0) == 0) {
      if (k != "translateConformers") continue;
      if (v == "s:normal") out.push_back({k, "2"});
      else if (v == "s:global") out.push_back({k, "3"});
      else dialect_detail::refuse(r, k, v);
    } else out.push_back({k, v});
  }
  return out;
}
