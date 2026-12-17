# SBP Design

[README](../README.md) · [User Guide](sbp-guide.md) · [Core Math](core-math.md) · [Public Structural Dataset](data/sbp-atlas/README.md) · [简体中文](sbp-design.zh-CN.md)

SBP Design uses solute-binding proteins (SBPs) as scaffolds to design proteins that change conformation upon small-molecule binding. Our example pairs *Escherichia coli* D-ribose-binding protein (RbsB) with cortisol (CCD `HCY`) and considers both the ligand-free (`apo`) and ligand-bound (`holo`) states.

Hallucination Lab implements only the dual-state Hallucination step (`hallucination-lab-sbp`), which outputs sequences and distograms rather than 3D coordinates. Region selection, full AlphaFold 3 structure prediction, LASErMPNN inverse folding, and structure-based filtering run externally. See the [SBP Design User Guide](sbp-guide.md) for CLI and Python usage.

<p align="center"><img src="assets/sbp-pipeline.svg" width="100%" alt="Six-step SBP Design workflow: Choose regions, Hallucination in Hallucination Lab, then external AF3 structures, LASErMPNN inverse folding, AF3 query-only screening, and AF3 with-MSA verification."></p>

## 1. Design rationale

Many solute binding proteins adopt a two-lobe (Venus-flytrap) fold in which an N-terminal lobe and a C-terminal lobe are connected by interdomain hinge strands. In RbsB-type scaffolds, crystal structures show an open ligand-free (`apo`) conformation ([1URP](https://www.rcsb.org/structure/1URP)) and a closed ligand-bound (`holo`) conformation ([2DRI](https://www.rcsb.org/structure/2DRI), bound to β-D-ribopyranose), making hinge-coupled conformational switching the target behavior for biosensor design (though not every SBP exhibits the same transition amplitude or mechanism).

Repurposing an RbsB-type scaffold for a new small molecule requires balancing pocket volume, pocket shape, and open–closed conformational contrast together:

- **Volume and shape.** Replacing a small native sugar such as D-ribose (10 heavy atoms) with a larger, rigid steroid such as cortisol ([HCY](https://www.rcsb.org/ligand/HCY), 26 heavy atoms) requires accommodating steric volume and distributing contacts across both lobes without disrupting either domain core.
- **Conformational contrast.** Optimizing only closed-state ligand contacts risks stabilizing a constitutively closed cleft even without ligand, whereas favoring only apo opening can leave the ligand poorly placed or detached from one lobe.

To balance both goals, the workflow separates coarse geometry shaping from all-atom sequence redesign: dual-state distogram hallucination proposes sequences whose externally predicted `apo` and `holo` backbones open and close around the target ligand; inverse folding with [LASErMPNN](https://github.com/polizzilab/LASErMPNN) redesigns pocket sequences on those paired 3D structures; and two-tier [AlphaFold 3](https://github.com/google-deepmind/alphafold3) prediction screens and verifies candidate sequences before experimental testing.

## 2. Variable regions, contact windows, and structural equivalence

<p align="center"><img src="assets/sbp-rbsb-structure.png" width="100%" alt="Public crystal structures of E. coli RbsB chain A: Panel A aligns open 1URP and closed 2DRI on the N-lobe to show C-lobe hinge motion around native ribose; Panel B highlights fixed core, peripheral mutable wall, contact windows, hinge prior, and overlapping sites N105 and Q235 on closed 2DRI."></p>

*Figure 1: Public crystal structures of E. coli RbsB (chain A). Panel A aligns open [1URP](https://www.rcsb.org/structure/1URP) and closed [2DRI](https://www.rcsb.org/structure/2DRI) on the N-lobe, showing C-lobe hinge motion with native β-D-ribopyranose marking the natural cleft. Panel B shows the overall RbsB–cortisol region layout on closed 2DRI, explicitly highlighting the hinge/contact overlap at `N105` and `Q235` (native ribose is shown solely as a cleft reference, not a cortisol complex).*

### Cross-scaffold equivalence and generic numbering concept

SBPs cluster into structural families with conserved lobe topology and interdomain hinge connectivity (Berntsson et al., 2010; Scheepers et al., 2016; Johnson & Church, 2000). Inspired by structure-anchored schemes such as GPCRdb generic numbering (Isberg et al., 2015), a generic numbering concept for closely related SBPs anchors conserved lobe-internal secondary-structure segments, indexes short cleft-facing loops relative to their flanking segments, and records ligand contact frequency strictly as a downstream annotation rather than a numbering rule. Hallucination Lab does not ship an automatic numbering or mask tool.

### Public structural evidence

We audited contact-position consensus and per-site ligand distances across **124 public native transport SBP main-pocket complexes from 117 PDB entries** (62 70%-identity clusters, 53 ligands; split into 62 close homologs [35 clusters, mainly sugars/polyols] and 62 more distant homologs [28 clusters, including nucleosides, amino acids, and aromatic acids; 1 cluster spans both]). Residue mappings use Cα coordinates only with all residues masked to `ALA` under reciprocal whole-chain plus independent per-lobe alignment (`≤ 3.0 Å`); amino-acid identity, ligand coordinates, and contact status never enter alignment. Full raw observations, weighting sensitivity, leave-one-cluster-out checks, and `python3 docs/data/sbp-atlas/recompute.py --check` live in [docs/data/sbp-atlas/](data/sbp-atlas/README.md).

<p align="center"><img src="assets/sbp-public-atlas-evidence.svg" width="100%" alt="Public structural statistics across 124 native transport SBP complexes: Panel A compares 70%-cluster-equal contact rates and mapped denominators between 62 close and 62 distant homologs across 13 close-consensus pairs, 3 weak RbsB-cortisol window sites, and distant counterexample P237; Panel B separates unconditioned all-mapped C-beta/C-alpha ligand distances from contact-conditioned distances and per-site AF3 distance caps."></p>

*Figure 2: Structural-equivalence contact frequency and per-site ligand distance distributions across 124 native transport SBP complexes. Panel A shows pure-geometry 70%-cluster-equal contact rates (`≤ 4.5 Å`) and `contact/mapped` denominators (red `!` flags `<50%` distant mapping coverage). Panel B separates unconditioned `Cβ/Cα` distances across all reliably mapped complexes (close blue circles, distant ochre diamonds) from the direct-contact subset (thick navy bars) alongside RbsB–cortisol AF3 caps `D_i` (crimson ticks).*

- **Close sugar-binding homologs share a robust 13-pair contact consensus, without generalizing to all SBPs.** Across the 62 close complexes, the same 13 equivalent pairs emerge under unweighted and 70%-cluster-equal rules across RbsB ([2DRI](https://www.rcsb.org/structure/2DRI)) and *E. cloacae* AlsB ([8WL7](https://www.rcsb.org/structure/8WL7)); paired against the additional ligand-free open structures (`1URP` and [8WL5](https://www.rcsb.org/structure/8WL5)), independent per-lobe alignment transfers `13/13` across all four open/closed combinations (whereas whole-chain agreement drops local pairs). Backbone-position equivalence does not imply conserved side-chain chemistry or transferable binding affinity.
- **Distant homologs and non-sugar ligands show clear coverage drops and counterexamples.** High-frequency counts vary with weighting across all 124 complexes (`11–13`) and shrink in the 62 distant complexes (`4–11`): `F164` fails reliable mapping in `54/62` distant structures, `N190` and `R141` nearly vanish in amino- and aromatic-acid complexes, whereas `P237/P272` flips from `0/62` in close sugars (C70 heavy-atom median `7.53 Å`) to `31/47` in distant complexes (`4.36 Å`; `16/16` amino acids, `14/14` aromatic acids).
- **Per-site ligand distances are structured but non-universal, requiring separation of unconditioned and contact-only data.** Narrow heavy-atom distances after `≤ 4.5 Å` filtering are a cutoff artifact rather than independent distance conservation. Over all reliably mapped sites within the included main-pocket cohort (without per-site contact pre-filtering), close-homolog core sites occupy distinct `Cβ/Cα` bands (C70 medians from `3.54 Å` at `N190` and `4.77 Å` at `D89` to `8.08 Å` at `R141`), while distant structures and sparse windows (`N41`, `N64`, `N105`) broaden or sit farther away; under direct contact, `rep_nearest_A` also shifts with side chain (`141` C70 medians: close Arg `8.08 Å` vs. distant Phe `7.01 Å`, with `rep_real_A` `8.08 Å` vs. `7.11 Å`). Per-site AF3 caps thus serve as coarse reachability constraints rather than all-atom contact proof (inclusion criteria, sensitivity matrix, and 62-cluster leave-one-cluster-out checks in [docs/data/sbp-atlas/](data/sbp-atlas/README.md)).

### Mutable region, contact windows, and partition in RbsB–cortisol

The built-in RbsB–cortisol preset uses 1-based numbering on mature RbsB chain A (`2DRI`, 271 residues) and groups the mutable pocket by role into contact evaluation, hinge prior, and peripheral mutable shell (Figures 3–4 and table below).

<p align="center"><img src="assets/sbp-rbsb-mutable-contact.png" width="100%" alt="Dual-color structure of closed RbsB (2DRI chain A) comparing the 100-site mutable region (67 mutable-only sites in steel blue plus 33 holo contact sites across 14 windows—18 on the N-lobe and 15 on the C-lobe—in deep ink-blue) against the 171-site fixed core in soft gray and native ribose in crimson."></p>

*Figure 3: Among the 100 mutable sites on closed RbsB ([2DRI](https://www.rcsb.org/structure/2DRI), chain A), the 33 dark-blue sites belong to 14 contact evaluation windows. Panel A shows the front view (18 on the N-lobe, 15 on the C-lobe), and Panel B looks into the pocket cleft.*

<p align="center"><img src="assets/sbp-rbsb-region-partition.png" width="100%" alt="Mutable-region partition on closed RbsB (2DRI chain A) showing 171 fixed core sites in gray, 60 peripheral mutable shell sites in steel blue, 31 central contact-only sites in deep ink-blue, 7 hinge-only sites in ochre, and the 2 hinge-contact overlap sites N105 and Q235 highlighted in emerald-teal with close-up callouts."></p>

*Figure 4: Full mutable-region view (A) and hinge close-up (B) on [2DRI](https://www.rcsb.org/structure/2DRI) chain A. N105 and Q235 belong to both the hinge prior and contact evaluation. This partition is separate from the three apo opening pair layers.*

| Role | Sites | RbsB chain A (1-based) | Purpose and overlap |
|---|---:|---|---|
| Fixed scaffold core | 171 | All residues outside mutable set | Locked to wild type; preserves N- and C-lobe folds and outer support |
| Mutable pocket region (total) | 100 | `6–17`, `38–47`, `62–72`, `86–94`, `102–108`, `128–141`, `160–172`, `187–194`, `214–221`, `233–240` | Continuous cleft-facing mutable wall across both lobes; union of the three roles below |
| ↳ Peripheral mutable shell | 60 | `6–8`, `14`, `17`, `38–39`, `43–47`, `62–63`, `69–72`, `86–88`, `91–94`, `106–108`, `128–130`, `136`, `138–140`, `160–162`, `166–172`, `187–188`, `191–194`, `216–221`, `238–240` | Mutable shell surrounding the central windows and hinge inside the 100-site mutable set for steric volume and packing (not the whole-protein complement) |
| ↳ Central contact evaluation (14 windows) | 33 (2 overlap) | N-lobe: `9–13`, `15`, `16`, `40–42`, `64–68`, `89–90`, `235`; C-lobe: `105`, `131–135`, `137`, `141`, `163–165`, `189–190`, `214–215` | 31 contact-only sites + **2 overlapping hinge sites (`N105`, `Q235`)**; strictly inside mutable set to evaluate two-lobe ligand reachability |
| ↳ Hinge retention prior | 9 (2 overlap) | `102–105`, `233–237` | 7 hinge-only sites (`102–104`, `233–234`, `236–237`) + **2 overlapping contact-window sites (`N105`, `Q235`)**; gently discourages unnecessary hinge drift |
| Apo opening layers (independent) | 86 endpoint sites | `inner` (861 pairs), `middle` (553 pairs), `outer` (399 pairs) cross-lobe pairs | Discourages premature apo cleft closure (73 mutable + 13 fixed endpoints); separate from the mutable-region partition above |

Pocket windows are chosen from cleft-facing loop segments and helix/strand anchors while excluding buried supporting elements behind the pocket, intentionally retaining sparse natural-sugar windows (`40–42`, `64–68`, `105`, `131–135`) to cover the larger 26-heavy-atom cortisol cavity. Allowing each window to be satisfied by at least one residue–ligand contact distributes recognition across both lobes without forcing every pocket residue to contact the ligand at once. Each window site uses a fixed `Cβ`/`Cα`-to-ligand-heavy-atom distance cap aligned to AF3 distogram bin edges. These residue sets and caps are specific to RbsB–cortisol; other SBPs or ligands require custom definitions.

## 3. Dual-state Hallucination

### Role in the method

Hallucination adjusts **local pocket geometry and open–closed conformational contrast** by backpropagating sequence gradients through the AlphaFold 3 trunk and distogram head (Diffusion and Confidence heads are disabled). Because distograms encode coarse inter-token distance distributions rather than full-atom side-chain packing or hydrogen-bond geometry, Hallucination outputs candidate sequences and distograms—used to obtain candidate 3D backbones via external AF3 prediction—rather than final sequences or coordinates.

### Mathematical objective (`SbpDesignLoss`)

Given shared editable sequence logits bound to the `apo` (protein-only) and `holo` (protein + ligand) states, the built-in loss combines three differentiable terms over AF3 distogram predictions (64 bins defined by 63 edges spanning `2.3125–21.6875 Å` in `0.3125 Å` steps):

1. **Apo multi-layer opening loss (`apo_loss`).** For each cross-lobe layer `l` with cutoff `width_A`, linear interpolation over the 63 bin edges builds cumulative weights `cdf_l(b)` for distance `≤ width_A`. For every pair `(i, j)` in layer `l`, `q_ij = ∑_b softmax(z_ij)_b · cdf_l(b)` estimates the close-contact probability. Two-sided smooth pooling aggregates per-site `logmeanexp` over N-side and C-side endpoints (`apo_tau = 0.02`):

```text
obs_l    = 0.5 · mean_i( lme_tau({q_ij}_j) ) + 0.5 · mean_j( lme_tau({q_ij}_i) )
gap_l    = max(0, (obs_l - ceiling_l) / coverage_scale_l)
apo_loss = ∑_l weight_l · gap_l²
```

Default layer weights are `0.10` (`inner`), `0.45` (`middle`), and `0.45` (`outer`).

2. **Holo pocket contact loss (`holo_loss`).** For each pocket window `W_r` (`r = 1..14`) and each site `i ∈ W_r` with fixed distance cap `D_i`, probabilities are summed over bins `1 ≤ k ≤ last_bin(D_i)` after a full 64-bin `softmax` (retaining bin `0`, `≤ 2.3125 Å`, in the denominator while excluding it from the contact sum to avoid rewarding steric overlap):

```text
q_ia          = ∑_{1 ≤ k ≤ last_bin(D_i)} softmax(z_ia)_k
s_r           = max_{i ∈ W_r, a ∈ ligand} q_ia
deficit_r     = max(0, holo_tau - s_r)
holo_unscaled = mean_r( deficit_r² )
holo_loss     = holo_weight · holo_unscaled
```

Defaults are `holo_tau = 0.50` and `holo_weight ≈ 2.7346`.

3. **Hinge retention prior (`hinge_prior`).** Over the mutable hinge set `H`, the prior penalizes departure from wild-type amino-acid probability (`hinge_coefficient = 0.0075`):

```text
hinge_prior = hinge_coefficient · mean_{h ∈ H} (1 - p_{h, wt})
```

During optimization, `p_{h, wt}` blends soft sequence probabilities with straight-through hard one-hot vectors according to the stage parameter `hard ∈ {0, 1}`; during pure-hard evaluation it uses the discrete sequence.

The total objective is `total_loss = apo_loss + holo_loss + hinge_prior`. Alongside these terms, the loss reports normalized worst-case violations: `apo_max_violation = max_l gap_l`, `holo_max_violation = max_r(deficit_r) / holo_tau`, and `maximum_violation = max(apo_max_violation, holo_max_violation)`.

### Schedule, software outputs, and bridge to 3D structures

The default schedule runs 100 steps in three stages (`40` linear `raw_to_soft` → `40` quadratic `anneal` from temperature `1.0` to `0.2` → `20` `hard_ste`), using 10 recycles with gradients on the final recycle only (`last_only`), `dynamic_argmax` atomic features, and normalized `SGD`. By default, Hallucination Lab runs its `balanced_cuda` backend (earlier recycles without gradients in `FP16/BF16`; final gradient recycle in `TF32`, with `bf16`/`tf32`/`fp32` overrides available).

At completion, the software saves `final` (last step) and `best` (lowest pure-hard `eval_score` across commits `0..N`, earliest commit on ties), together with per-step histories and distograms. Because Hallucination Lab does not run the Diffusion head, **candidate sequences must be folded with an external full AlphaFold 3 installation** (typically without extra MSA or templates across multiple seeds) to generate 3D `apo` and `holo` backbones and bound ligand coordinates. Backbones that show intact lobes, open–closed contrast, and reasonable ligand placement in the cleft are selected as structural inputs for inverse folding.

## 4. Inverse folding (`LASErMPNN`)

Sequence redesign is the core stage of the SBP Design pipeline. While distogram hallucination adjusts coarse pocket shape and inter-lobe geometry, it does not explicitly model all-atom side-chain rotamers or detailed protein–ligand interactions. [LASErMPNN](https://github.com/polizzilab/LASErMPNN) (Fry, Slaw & Polizzi, *Nature* 2026) aims to design chemically complementary, well-packed pocket sequences by conditioning autoregressive amino-acid and side-chain prediction on both protein backbone coordinates and small-molecule atomic context.

In the dual-state SBP workflow, LASErMPNN is run externally in tied multi-state mode (`run_inference_tied.py`):

- **Dual-state inputs and protonation.** Each selected Hallucination candidate supplies two externally predicted 3D PDB files: an `apo` backbone (protein only) and a `holo` complex (protein + ligand). Because LASErMPNN is trained on protonated complexes, explicit hydrogens (in the expected protonation state) and ligand connectivity must be prepared before inference.
- **Tied decoding.** `run_inference_tied.py` accepts two PDB inputs and `--fix_beta` for per-residue masks, linearly interpolating amino-acid probabilities across the `apo` and `holo` states to sample one shared sequence while adapting side chains per state. Because the upstream script defaults `--tied_probability_interpolation_lambda` to `0.0`, equal dual-state weighting requires explicitly passing `--tied_probability_interpolation_lambda 0.5` (for example with low sampling temperature such as `0.15` and zero added backbone noise).
- **Complementary design masks.** Two mask strategies are commonly paired:
  - *Core-protected redesign* fixes residues forming tight core ligand contacts or reproducible side-chain interactions in the parent `holo` structure and redesigns the remaining mutable sites, aiming to preserve verified interaction anchors while improving surrounding packing.
  - *Full-mutable redesign* opens the entire mutable pocket region for broader sequence exploration when initial parent contacts should not be locked in.

**Interpreting inverse-folding outputs.** Redesigned sequences are deduplicated (excluding wild-type and parent sequences) and tracked by mutation count and origin backbone. Because inverse-folding scores condition on fixed input backbones, chemical complementarity and switching are **design goals rather than guarantees**; redesigned sequences must be evaluated by independent structure prediction.

## 5. Structure-prediction filtering and verification

Redesigned sequences are evaluated externally with full AlphaFold 3 in two complementary stages.

### Stage A: AF3 query-only (no extra MSA) screening

Running AF3 with empty paired and unpaired MSAs (and no templates) evaluates model predictions under reduced external homologous sequence input. Note that query-only predictions still reflect priors learned during AF3 training rather than pure physical sequence properties. In practice, a fast single-seed initial screen prunes clear misfolds or non-switching candidates before multi-seed replication checks stochastic reproducibility across independent random seeds.

Evaluation separates five independent checks (thresholds must be calibrated per scaffold and ligand rather than treated as universal cutoffs):

1. **Per-lobe fold integrity.** Independent N- and C-lobe Cα RMSD to reference crystal lobes and secondary-structure retention (DSSP), checking whether mutations disrupt local folds.
2. **Open–closed projection (`q`) and off-axis residual.** After aligning the N-lobe to the reference open (`q = 0`) and closed (`q = 1`) crystal pair, projecting C-lobe displacement onto the native opening axis measures conformational state (`q` near `0` in `apo`, near `1` in `holo`), while the perpendicular off-axis RMSD flags twisted or non-native domain motions.
3. **Pocket occupancy.** Simultaneous contacts from both N- and C-lobe walls, heavy-atom coverage of the ligand by pocket residues, and ligand centroid proximity to the target cleft.
4. **Chemical validity.** Absence of severe steric clashes, valid covalent bond lengths, and preserved ligand stereochemistry/chirality.
5. **Optional physical diagnostics.** Downstream pose resampling, energy-minimized relaxation, buried unsatisfied polar-atom checks, or orthogonal co-folding predictors provide complementary diagnostic signals that aid manual review rather than serving as standalone experimental proofs.

### Stage B: AF3 with-MSA verification and manual review

Supplying homologous MSA context (with query sequence matching the candidate and templates disabled) checks how predicted switching and ligand placement change when evolutionary alignments are provided. Comparing query-only and with-MSA predictions is useful because the two settings probe different modeling regimes:

- **Query-only** reduces external homolog input so predictions depend more directly on the candidate sequence together with AF3's learned priors.
- **With-MSA** adds coevolutionary information from natural SBP homologs. Depending on the homolog set and mutation load, MSA input can stabilize fold confidence or shift conformational predictions toward natural wild-type preferences (affecting either `apo` opening or `holo` closure relative to query-only runs).

With-MSA predictions undergo the same five checks as Stage A, followed by **manual review**:

1. **Per-lobe fold integrity.** Re-evaluate independent N- and C-lobe Cα RMSD to reference crystal lobes and DSSP secondary-structure retention to confirm evolutionary context does not reveal local fold instability.
2. **Open–closed projection (`q`) and off-axis residual.** Re-compute N-lobe-aligned `q` and off-axis RMSD on `apo` and `holo`, comparing directly against Stage A to flag MSA-induced apo closure, holo opening, or twisted domain motion.
3. **Pocket occupancy.** Re-verify two-lobe wall contact, ligand heavy-atom coverage, and centroid placement to catch ligand ejection or one-sided cleft binding under MSA input.
4. **Chemical validity.** Re-check steric clashes, covalent bond geometry, and ligand stereochemistry/chirality.
5. **Optional physical diagnostics.** Incorporate pose resampling, energy-minimized relaxation, buried unsatisfied polar-atom checks, or orthogonal co-folding predictors as supplementary structural evidence.
6. **Manual review.** Jointly inspect multi-seed 3D structures and all five metric groups across Stage A and Stage B—reviewing pocket contact patterns, polar/hydrogen-bond satisfaction, pose consistency, and switching direction—to weigh agreement between the two regimes against potential MSA shifts and prioritize candidates for wet-lab validation.

All filtering metrics remain computational hypotheses; binding affinity, ligand selectivity, switching amplitude, and expression require experimental measurement.

## References

- Abramson, J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* **630**, 493–500 (2024). [doi:10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w) · [GitHub](https://github.com/google-deepmind/alphafold3)
- Fry, B., Slaw, K. & Polizzi, N. F. Zero-shot design of drug-binding proteins via neural iterative selection–expansion. *Nature* **656**, 237–249 (2026). [doi:10.1038/s41586-026-10670-w](https://doi.org/10.1038/s41586-026-10670-w) · [GitHub](https://github.com/polizzilab/LASErMPNN)
- Bjorkman, A. J. & Mowbray, S. L. Multiple open forms of ribose-binding protein trace the path of its conformational change. *J. Mol. Biol.* **279**, 651–664 (1998). [RCSB 1URP](https://www.rcsb.org/structure/1URP) · [doi:10.1006/jmbi.1998.1785](https://doi.org/10.1006/jmbi.1998.1785)
- Bjorkman, A. J. et al. Probing protein-protein interactions: the ribose-binding protein in bacterial transport and chemotaxis. *J. Biol. Chem.* **269**, 30206–30211 (1994). [RCSB 2DRI](https://www.rcsb.org/structure/2DRI) · [PubMed 7982928](https://pubmed.ncbi.nlm.nih.gov/7982928/)
- Berntsson, R. P.-A., Smits, S. H. J., Schmitt, L., Slotboom, D.-J. & Poolman, B. A structural classification of substrate-binding proteins. *FEBS Lett.* **584**, 2606–2617 (2010). [doi:10.1016/j.febslet.2010.04.043](https://doi.org/10.1016/j.febslet.2010.04.043)
- Scheepers, G. H., Lycklama a Nijeholt, J. A. & Poolman, B. An updated structural classification of substrate-binding proteins. *FEBS Lett.* **590**, 4393–4401 (2016). [PubMed 27714801](https://pubmed.ncbi.nlm.nih.gov/27714801/)
- Johnson, J. M. & Church, G. M. Predicting ligand-binding function in families of bacterial receptors. *Proc. Natl. Acad. Sci. USA* **97**, 3965–3970 (2000). [PMC18125](https://pmc.ncbi.nlm.nih.gov/articles/PMC18125/)
- Isberg, V. et al. Generic GPCR residue numbers — aligning topology maps while minding the gaps. *Trends Pharmacol. Sci.* **36**, 22–31 (2015). [PubMed 25541108](https://pubmed.ncbi.nlm.nih.gov/25541108/)
- Full index of the 124 native transport SBP main-pocket complexes from 117 public RCSB PDB entries (including closed references [2DRI](https://www.rcsb.org/structure/2DRI) and [8WL7](https://www.rcsb.org/structure/8WL7)): [complexes.tsv](data/sbp-atlas/complexes.tsv). Cross-state open/closed alignment transfer additionally uses ligand-free open structures [1URP](https://www.rcsb.org/structure/1URP) and [8WL5](https://www.rcsb.org/structure/8WL5), which are not part of the 117-PDB / 124-complex holo list (see [open_closed_transfer.tsv](data/sbp-atlas/open_closed_transfer.tsv) and [dataset notes](data/sbp-atlas/README.md)).
