# SBP Design Method

SBP Design uses solute-binding proteins (SBPs) as scaffolds to design proteins that change conformation upon small-molecule binding. Our example pairs *Escherichia coli* D-ribose-binding protein (RbsB) with cortisol (CCD `HCY`) and considers both the ligand-free (`apo`) and ligand-bound (`holo`) states.

Hallucination Lab runs dual-state Hallucination with `hl` (`task = "sbp"`). **A3 favors an open apo cleft. W14 favors proximity to the ligand across the holo pocket.** A sequence prior favors the native amino acids at hinge sites. Region selection, full AF3 structure prediction, inverse folding and filtering run externally. The [example](README.md) runs the built-in preset. This page also describes how the RbsB–cortisol study selected and validated candidates.

<p align="center"><img src="figures/sbp-pipeline.svg" width="100%" alt="Select regions, then optimize one shared sequence in Hallucination Lab. External steps pair AF3 structures, redesign sequences by dual-state inverse folding, screen query-only predictions, and recheck the tagged construct with an MSA and physical diagnostics."></p>

## 1. Design rationale

Many solute binding proteins adopt a two-lobe (Venus-flytrap) fold in which an N-terminal lobe and a C-terminal lobe are connected by interdomain hinge strands. In RbsB-type scaffolds, crystal structures show an open ligand-free (`apo`) conformation ([1URP](https://www.rcsb.org/structure/1URP)) and a closed ligand-bound (`holo`) conformation ([2DRI](https://www.rcsb.org/structure/2DRI), bound to β-D-ribopyranose), making hinge-coupled conformational switching the target behavior for biosensor design.

Repurposing an RbsB-type scaffold for a new small molecule requires balancing pocket volume, pocket shape, and open–closed conformational contrast together:

- **Volume and shape.** Replacing a small native sugar such as D-ribose (10 heavy atoms) with a larger, rigid steroid such as cortisol ([HCY](https://www.rcsb.org/ligand/HCY), 26 heavy atoms) requires accommodating steric volume and distributing contacts across both lobes without disrupting either domain core.
- **Conformational contrast.** Optimizing only closed-state ligand contacts risks stabilizing a constitutively closed cleft even without ligand, whereas favoring only apo opening can leave the ligand poorly placed or detached from one lobe.

Dual-state design proposes candidate sequences. We predict both states with full [AlphaFold 3](https://github.com/google-deepmind/alphafold3) and select backbone pairs with intact lobes, an open apo cleft and cortisol inside the closed pocket. Inverse folding redesigns pocket residues on those pairs. Fresh predictions then test whether each new sequence reproduces both the motion and the ligand contacts.

## 2. Variable regions, contact windows, and structural equivalence

<p align="center"><img src="figures/sbp-rbsb-structure.png" width="100%" alt="Public crystal structures of E. coli RbsB chain A: Panel A aligns open 1URP and closed 2DRI on the N-lobe to show C-lobe hinge motion around native ribose; Panel B highlights fixed core, peripheral mutable wall, contact windows, hinge prior, and overlapping sites N105 and Q235 on closed 2DRI."></p>

*Figure 1: Crystal structures of E. coli RbsB (chain A). Panel A aligns open [1URP](https://www.rcsb.org/structure/1URP) and ribose-bound closed [2DRI](https://www.rcsb.org/structure/2DRI) on the N-lobe to show C-lobe hinge motion. Panel B maps the RbsB–cortisol regions and hinge/contact overlap (`N105`, `Q235`) onto 2DRI.*

### Cross-scaffold equivalence and generic numbering concept

Structural classifications group SBPs into families that share lobe topology and hinge connectivity (Berntsson et al., 2010 and Scheepers et al., 2016), and comparative work has related ligand-binding positions across bacterial receptor families (Johnson & Church, 2000). Following the idea of GPCRdb generic numbering (Isberg et al., 2015), we compare structurally equivalent positions within each lobe across related SBPs.

### Which contact regions recur across ligand sizes?

In 118 RbsB-type SBP complexes, small, medium and large ligands repeatedly contacted the same regions on both lobes. **Nine positions were frequent contacts in all three groups.**

We aligned the two lobes separately and compared all 271 positions in *E. coli* RbsB, without selecting sites in advance. Grouping ligands by heavy-atom count gave 12 frequent contact positions for small ligands, 12 for medium ligands and 14 for large ligands.

<p align="center"><img src="figures/sbp-public-atlas-evidence.svg" width="100%" alt="Six positions on the N-lobe and three on the C-lobe are frequent contacts in all three ligand size groups."></p>

*Figure 2: The nine shared positions on ribose-bound RbsB ([2DRI](https://www.rcsb.org/structure/2DRI), chain A) and their contact frequencies in each size group. The group sizes (n) count distinct protein sequences. Each percentage uses only sequences with a structural match at that position.*

These nine positions guide site selection. Excluding close homologs leaves 57 complexes and three positions that meet the frequency threshold in all groups. In the large-ligand group, 17 of 19 complexes bind nucleosides. The 14 windows below also account for pocket orientation in RbsB and the size of cortisol.

[Contact frequencies for all 271 positions](data/ligand_size_contacts.tsv) · [Data and methods](data/README.md)

### Mutable region, contact windows, and partition in RbsB–cortisol

The built-in RbsB–cortisol preset uses 1-based numbering on mature RbsB chain A (`2DRI`, 271 residues) and groups the mutable pocket by role into contact evaluation, hinge prior, and peripheral mutable shell (Figures 3–4 and table below).

<p align="center"><img src="figures/sbp-rbsb-mutable-contact.png" width="100%" alt="Dual-color structure of closed RbsB (2DRI chain A) comparing the 100-site mutable region (67 mutable-only sites in steel blue plus 33 holo contact sites across 14 windows—18 on the N-lobe and 15 on the C-lobe—in deep ink-blue) against the 171-site fixed core in soft gray and native ribose in crimson."></p>

*Figure 3: Among the 100 mutable sites on closed RbsB ([2DRI](https://www.rcsb.org/structure/2DRI), chain A), the 33 dark-blue sites belong to 14 contact evaluation windows. Panel A shows the front view (18 on the N-lobe, 15 on the C-lobe), and Panel B looks into the pocket cleft.*

<p align="center"><img src="figures/sbp-rbsb-region-partition.png" width="100%" alt="Mutable-region partition on closed RbsB (2DRI chain A) showing 171 fixed core sites in gray, 60 peripheral mutable shell sites in steel blue, 31 central contact-only sites in deep ink-blue, 7 hinge-only sites in ochre, and the 2 hinge-contact overlap sites N105 and Q235 highlighted in emerald-teal with close-up callouts."></p>

*Figure 4: Full mutable-region view (A) and hinge close-up (B) on [2DRI](https://www.rcsb.org/structure/2DRI) chain A. N105 and Q235 belong to both the hinge prior and contact evaluation. This partition is separate from the three apo opening pair layers.*

| Role | Sites | RbsB chain A (1-based) | Purpose and overlap |
|---|---:|---|---|
| Fixed scaffold core | 171 | All residues outside mutable set | Locked to wild type; preserves N- and C-lobe folds and outer support |
| Mutable pocket region (total) | 100 | `6–17`, `38–47`, `62–72`, `86–94`, `102–108`, `128–141`, `160–172`, `187–194`, `214–221`, `233–240` | Continuous cleft-facing mutable wall across both lobes; union of the three roles below |
| ↳ Peripheral mutable shell | 60 | `6–8`, `14`, `17`, `38–39`, `43–47`, `62–63`, `69–72`, `86–88`, `91–94`, `106–108`, `128–130`, `136`, `138–140`, `160–162`, `166–172`, `187–188`, `191–194`, `216–221`, `238–240` | Mutable shell surrounding the central windows and hinge inside the 100-site mutable set for steric volume and packing (not the whole-protein complement) |
| ↳ Central contact evaluation (14 windows) | 33 (2 overlap) | N-lobe: `9–13`, `15`, `16`, `40–42`, `64–68`, `89–90`, `235`; C-lobe: `105`, `131–135`, `137`, `141`, `163–165`, `189–190`, `214–215` | 31 contact-only sites + **2 overlapping hinge sites (`N105`, `Q235`)**; strictly inside mutable set to evaluate two-lobe ligand reachability |
| ↳ Hinge retention prior | 9 (2 overlap) | `102–105`, `233–237` | 7 hinge-only sites (`102–104`, `233–234`, `236–237`) + **2 overlapping contact-window sites (`N105`, `Q235`)**; favors the wild-type amino acid at each of these nine sites while allowing substitutions |
| Apo opening layers (independent) | 86 endpoint sites | `inner` (861 pairs), `middle` (553 pairs), `outer` (399 pairs) cross-lobe pairs | Discourages premature apo cleft closure (73 mutable + 13 fixed endpoints); separate from the mutable-region partition above |

Pocket windows are chosen from cleft-facing loop segments and helix/strand anchors while excluding buried supporting elements behind the pocket, intentionally retaining sparse natural-sugar windows (`40–42`, `64–68`, `105`, `131–135`) to cover the larger 26-heavy-atom cortisol cavity. Allowing each window to be satisfied by at least one residue–ligand contact distributes recognition across both lobes without forcing every pocket residue to contact the ligand at once. Each window site uses a fixed `Cβ`/`Cα`-to-ligand-heavy-atom distance cap aligned to AF3 distogram bin edges. These residue sets and caps are specific to RbsB–cortisol; other SBPs or ligands require custom definitions.

## 3. Dual-state Hallucination

### Role in the method

Hallucination adjusts **local pocket geometry and open–closed conformational contrast** by backpropagating sequence gradients through the AlphaFold 3 trunk and distogram head (Diffusion and Confidence heads are disabled). It outputs candidate sequences and coarse inter-token distograms; external AF3 prediction then uses those candidate sequences to obtain 3D backbones.

### Two structural objectives (`SbpDesignLoss`)

The two states share one set of editable sequence logits. A3 reads the `apo` (protein-only) AF3 distogram and W14 reads the `holo` (protein and ligand) distogram. Both have 64 bins with 63 edges from 2.3125 to 21.6875 Å at 0.3125 Å intervals.

**A3 · Apo opening (`apo_loss`)**

For each cross-lobe layer `l` with cutoff `width_A`, linear interpolation over the 63 bin edges builds cumulative weights `cdf_l(b)` for distance `≤ width_A`. For every pair `(i, j)` in layer `l`, `q_ij = ∑_b softmax(z_ij)_b · cdf_l(b)` estimates the close-contact probability. Two-sided smooth pooling aggregates per-site `logmeanexp` over N-side and C-side endpoints (`apo_tau = 0.02`):

```text
obs_l    = 0.5 · mean_i( lme_tau({q_ij}_j) ) + 0.5 · mean_j( lme_tau({q_ij}_i) )
gap_l    = max(0, (obs_l - ceiling_l) / coverage_scale_l)
apo_loss = ∑_l weight_l · gap_l²
```

Default layer weights are `0.10` (`inner`), `0.45` (`middle`), and `0.45` (`outer`).

**W14 · Holo ligand contacts (`holo_loss`)**

For each pocket window `W_r` (`r = 1..14`) and each site `i ∈ W_r` with fixed distance cap `D_i`, probabilities are summed over bins `1 ≤ k ≤ last_bin(D_i)` after a full 64-bin `softmax` (retaining bin `0`, `≤ 2.3125 Å`, in the denominator while excluding it from the contact sum to avoid rewarding steric overlap):

```text
q_ia          = ∑_{1 ≤ k ≤ last_bin(D_i)} softmax(z_ia)_k
s_r           = max_{i ∈ W_r, a ∈ ligand} q_ia
deficit_r     = max(0, holo_tau - s_r)
holo_unscaled = mean_r( deficit_r² )
holo_loss     = holo_weight · holo_unscaled
```

The preset uses `holo_tau = 0.50` and `holo_weight ≈ 2.7346`. Only the highest-probability pair contributes in each window. Each distance runs from a representative protein atom (usually Cβ, Cα for glycine) to a ligand heavy atom. A W14 loss of zero means all 14 windows reach the probability threshold. Hydrogen bonds, side-chain packing and clashes still require 3D checks.

### Sequence initialization and hinge prior

**Initialization happens once.** For all 100 editable sites, draw independent Gaussian noise with mean 0 and standard deviation 0.03 for each amino-acid logit and add 1 to the wild-type (WT) channel. The other 171 sites remain fixed at WT.

**Only nine hinge sites retain a WT preference during optimization.** The set `H` comprises `102–105` and `233–237`. All nine can mutate. `N105` and `Q235` also contribute to W14. The prior acts directly on amino-acid probabilities and is evaluated once per step on the shared sequence.

```text
hinge_coefficient = 0.0075
hinge_prior = hinge_coefficient · mean_{h ∈ H} (1 - p_{h, wt})
total_loss  = apo_loss + holo_loss + hinge_prior
```

In soft stages, `p_{h, wt}` is the WT probability. The hard stage uses the discrete identity in the forward pass and a straight-through estimator (STE) for gradients. At discrete evaluation the prior equals 0.0075 times the fraction of the nine sites that differ from WT.

**Only A3 and W14 determine structural feasibility.** The prior affects the total loss and sequence gradient. It contributes nothing to the maximum structural violation, so a sequence with a hinge substitution can satisfy both objectives.

```text
apo_max_violation  = max_l gap_l
holo_max_violation = max_r(deficit_r) / holo_tau
maximum_violation  = max(apo_max_violation, holo_max_violation)
```

### Software defaults and study settings

The [RbsB–cortisol preset](../../src/hallucination_lab/applications/sbp/data/rbsb_cortisol.json) runs 100 updates with 40 linear `raw_to_soft` steps, 40 quadratic `anneal` steps from temperature 1.0 to 0.2 and 20 `hard_ste` steps. Each state runs an initial forward pass and 10 recycles. Only the last pass contributes gradients. The preset uses `dynamic_argmax` atomic features and normalized SGD with learning rates of 0.12, 0.10 and 0.05 across the three stages.

| Setting | Hallucination Lab example | RbsB–cortisol backbone sampling in the study |
|---|---|---|
| Precision | The `balanced_cuda` backend defaults to TF32 for the final gradient pass | `FP16_PAIR32` (FP16 matrix operations with FP32 pair residuals) for the first 10 trunk passes, BF16 for the final trunk pass, FP32 for the distogram head |
| `final` | Discrete sequence at the last step | Discrete sequence at step 100 |
| `best` candidate pool | All discrete evaluations from step 0 through 100 | Steps 10, 20, …, 80 and 81–99 only. Exclude WT and keep the first occurrence of each sequence |
| `best` ranking | Lowest `eval_score`, earliest step on exact ties | Prefer `maximum_violation = 0`, then rank by increasing maximum structural violation, total loss and sequence SHA-256 |

`hl run` records the software selections and evaluation history in `report.md`, `sequences.fasta` and `history.json`. The preset also saves per-step distograms by default (`run.retain_distograms = true`). Selecting the study's intermediate sequence requires a separate ranking step. See [software ranking](../../docs/developer-guide/math.md) and [output files](../../docs/user-guide/results.md).

## 4. Dual-state inverse folding on paired backbones

**Select backbones.** For each distinct candidate sequence, run full AF3 with 10 recycles, no extra MSA and no templates. Predict five apo/holo pairs per seed for three seeds. After checking domain folds, motion and ligand geometry, select an intact, well-opened `apo` structure and a closed `holo` structure with a plausible cortisol pose inside the pocket. They must share a sequence but can come from different seeds. Only `holo` contains the ligand.

**Choose editable sites.** Remove protected sites from the original 100 and retain the parent identity elsewhere. In the later protocol, core contacts have a minimum residue–ligand heavy-atom distance ≤3 Å in the parent `holo` structure. A recurring interaction must be present in the selected pose and in at least three of five samples for each of at least two seeds.

| Backbone evidence | Arm | Protected sites |
|---|---|---|
| No recurring aromatic support | S | Core contacts and recurring polar side-chain interactions |
| Recurring aromatic support | B | All S sites plus the aromatic support |
| Same backbone with support | C | Aromatic support alone |

This left 92–99 sites editable per mask in that cohort. Earlier comparisons also included a fully editable 100-site arm.

**Two different equal weights.** For each mask, [LASErMPNN](https://github.com/polizzilab/LASErMPNN) and [LigandMPNN](https://github.com/dauparas/LigandMPNN) each generate half the samples independently. Within each model, the two states share the same previously sampled sequence prefix. At each editable site, average the two states’ amino-acid logits, apply softmax once at temperature 0.15 and feed the same sampled identity back to both states.

```text
z_shared = (z_apo + z_holo) / 2
p_shared = softmax(z_shared / 0.15)
```

Exclude cysteine and the unknown symbol X at editable sites. Use zero backbone noise and no extra amino-acid bias. Preserve ligand hydrogens and bond connectivity for LASErMPNN.

The study implemented this decoder outside Hallucination Lab. Earlier comparisons averaged probabilities after separate softmax operations. The upstream LASErMPNN option `--tied_probability_interpolation_lambda 0.5` averages probabilities and generally yields a different distribution. `hl run` performs only the design step in Section 3.

## 5. Structure prediction and filtering

The following thresholds describe the later RbsB–cortisol screen. Other scaffolds and ligands require their own references, contact definitions and chemistry thresholds.

### Screening and replicating predictions for the mature chain

Deduplicate redesigned sequences. Screen the untagged mature chain with AF3 at 10 recycles, no extra MSA and no templates (one seed, two prediction pairs). For selected candidates, predict five pairs per seed for three seeds. **All criteria below must hold in the same pair, matched by seed and sample index. At least two seeds must each pass at least three of five pairs.** Invalid samples stay in the denominator.

| Check | RbsB–cortisol criteria |
|---|---|
| Lobe integrity | Align each lobe independently to its reference. Require Cα RMSD ≤2.5 Å, secondary structure retention ≥85% and at least four helical residues at positions 136–140 |
| Motion | Align the N-lobe and project the C-lobe displacement onto the native open (`q = 0`) to closed (`q = 1`) axis. Require `apo q ≤ 0.30` and `holo q ≥ 0.70`. The off-axis RMSD may not exceed the larger of 3 Å and half the RMSD of the native displacement |
| Pocket occupancy | At least one wall residue on each lobe within 4.5 Å of the ligand, ≥50% of ligand heavy atoms within 5 Å of the wall and a ligand centroid within 6 Å of the reference position |
| Two-lobe recognition | Exclude hinge contacts. Require a strict hydrogen bond on one lobe and a strict hydrogen bond, aromatic support or nonpolar packing on the other. Packing requires at least two nonpolar side-chain atoms from one residue and at least two steroid carbons in contacts within 4 Å |
| Ligand geometry | Check all 26 heavy-atom assignments and chirality. Maximum absolute deviations from crystal reference medians are ≤0.09 Å for 29 bonds and ≤10° for 48 angles. Require C4=C5 of 1.27–1.40 Å, C19–C10–C5–C4 torsion of 90–115°, local deviation from planarity ≤12° and a protein–ligand heavy-atom separation ≥2.45 Å for every pair |

### Tagged construct verification and physical checks

After visual review, rerun AF3 at 10 recycles on selected expression constructs (initiator Met + 271 mature residues + C-terminal His₆). Replace the query row of a shared MSA with the construct sequence. Use the same MSA for both states and disable templates. Repeat the three-seed, five-pair assessment. The construct and MSA change together, so this comparison cannot isolate either effect.

For the physical checks, resample the representative `holo` pose 50 times with PLACER. Cluster the poses by complete linkage at 2 Å ligand heavy-atom RMSD. Inspect the two largest pose clusters. Require at least one with three or more members and a center within 2 Å ligand heavy-atom RMSD of the original pose. Relax the original pose and a qualifying cluster representative in two OpenMM stages, releasing the ligand in the second. Prioritize sequences that meet both conditions below.

- In both poses, ligand heavy-atom RMSD after pocket alignment stays within 1 Å of the pre-relaxation pose and at most one buried cortisol oxygen lacks polar compensation.
- Both relaxed poses retain two-lobe recognition and ligand geometry. The same two criteria also recur together in the tagged predictions.

PoseBusters, MMFF94s strain and Rosetta `beta_genpot` scores flag structures for review. Affinity, selectivity, switching and expression still require experimental validation.

## References

- Abramson, J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* **630**, 493–500 (2024). [doi:10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w) · [GitHub](https://github.com/google-deepmind/alphafold3)
- Fry, B., Slaw, K. & Polizzi, N. F. Zero-shot design of drug-binding proteins via neural iterative selection–expansion. *Nature* **656**, 237–249 (2026). [doi:10.1038/s41586-026-10670-w](https://doi.org/10.1038/s41586-026-10670-w) · [GitHub](https://github.com/polizzilab/LASErMPNN)
- Bjorkman, A. J. & Mowbray, S. L. Multiple open forms of ribose-binding protein trace the path of its conformational change. *J. Mol. Biol.* **279**, 651–664 (1998). [RCSB 1URP](https://www.rcsb.org/structure/1URP) · [doi:10.1006/jmbi.1998.1785](https://doi.org/10.1006/jmbi.1998.1785)
- Bjorkman, A. J. et al. Probing protein-protein interactions: the ribose-binding protein in bacterial transport and chemotaxis. *J. Biol. Chem.* **269**, 30206–30211 (1994). [RCSB 2DRI](https://www.rcsb.org/structure/2DRI) · [PubMed 7982928](https://pubmed.ncbi.nlm.nih.gov/7982928/)
- Berntsson, R. P.-A., Smits, S. H. J., Schmitt, L., Slotboom, D.-J. & Poolman, B. A structural classification of substrate-binding proteins. *FEBS Lett.* **584**, 2606–2617 (2010). [doi:10.1016/j.febslet.2010.04.043](https://doi.org/10.1016/j.febslet.2010.04.043)
- Scheepers, G. H., Lycklama a Nijeholt, J. A. & Poolman, B. An updated structural classification of substrate-binding proteins. *FEBS Lett.* **590**, 4393–4401 (2016). [PubMed 27714801](https://pubmed.ncbi.nlm.nih.gov/27714801/)
- Johnson, J. M. & Church, G. M. Predicting ligand-binding function in families of bacterial receptors. *Proc. Natl. Acad. Sci. USA* **97**, 3965–3970 (2000). [PMC18125](https://pmc.ncbi.nlm.nih.gov/articles/PMC18125/)
- Isberg, V. et al. Generic GPCR residue numbers — aligning topology maps while minding the gaps. *Trends Pharmacol. Sci.* **36**, 22–31 (2015). [PubMed 25541108](https://pubmed.ncbi.nlm.nih.gov/25541108/)
- Public ligand-size contact statistics for Figure 2 are in [ligand_size_contacts.tsv](data/ligand_size_contacts.tsv) (all 271 positions of [2DRI](https://www.rcsb.org/structure/2DRI) chain A) and [ligand_size_observations.tsv](data/ligand_size_observations.tsv), linked by `complex_id` to the 124-complex public index in [complexes.tsv](data/complexes.tsv). Alignment rules, thresholds, and archived earlier analyses are documented in [Public statistics](data/README.md).

[Multi-state Design](README.md) · [Public statistics](data/README.md) · [Mathematical definitions](../../docs/developer-guide/math.md) · [简体中文](method.zh-CN.md)
