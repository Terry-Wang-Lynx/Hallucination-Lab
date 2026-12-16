// A VARIANT: a family's dialects.inc column under its own name, with named overrides - its own weights and widths
// (read off the blob's shapes, as every family's are) and in every other respect its family's network and
// featuriser. dialect.h derives its row; a family-keyed choice (an MSA builder, the run defaults' family) goes by
// familyBase(). An override names a row dialects.inc already has, written as its cells are.
//
//   opendde_v2  OpenDDE-v2 (OpenDDE 2.0.0, 2026-12): OpenDDE's network at c_s = c_z = 512. 2.0.0's featuriser
//               fills every empty template slot with the GAP restype when there is no template at all
//               (data/utils.py's dummy features, "aatype 31"); 1.1.0, which opendde's column is held to, gaps the
//               first and zero-pads the rest. With a real template both pad the rest with 0. And an unknown
//               polymer residue (UNK, N, DN) is a masked design position (data/design/model_view.py): every MSA row
//               GAP there but the query's, its profile from that, no deletions, no template atoms, a template's
//               restype UNK at a protein one (af3_export.h unknownMaskedTokens).
// (included by dialect.h inside namespace lf)

struct FamilyVariant {
  const char* name;
  const char* base;
  std::vector<std::pair<const char*, const char*>> set;   // dialects.inc row -> cell
};

inline const std::vector<FamilyVariant>& familyVariants() {
  static const std::vector<FamilyVariant> v = {
      {"opendde_v2", "opendde", {{"emptyTemplateGapAll", "true"}, {"unknownMasked", "true"}}},
  };
  return v;
}
