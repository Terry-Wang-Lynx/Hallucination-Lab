# SBP Design Method

SBP Design uses solute-binding proteins (SBPs) as scaffolds to design proteins that change conformation upon small-molecule binding. Our example pairs *Escherichia coli* D-ribose-binding protein (RbsB) with cortisol (CCD `HCY`) and considers both the ligand-free (`apo`) and ligand-bound (`holo`) states.

The [built-in example](README.md) uses `hl` to optimize one sequence for two structural objectives. **A3 favors an open apo cleft. W14 favors contacts with the ligand in the holo pocket.** A sequence prior favors wild-type amino acids at the hinge. The diagram also shows the external tools used at different stages of the RbsB–cortisol study.

<p align="center"><img src="figures/sbp-pipeline.svg" width="100%" alt="Hallucination Lab optimizes one sequence for two states. Later runs used paired AF3 backbones, inverse folding with mean state logits and mature-chain screening. Selected designs from earlier runs underwent tagged verification with an MSA and physical checks."></p>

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

The preset uses `holo_tau = 0.50` and `holo_weight ≈ 2.7346`. Each window uses the maximum contact probability across residue–ligand atom pairs. Distances run from a representative protein atom (usually Cβ, Cα for glycine) to a ligand heavy atom. A W14 loss of zero means all 14 windows reach the probability threshold. Hydrogen bonds, side-chain packing and clashes still require 3D checks.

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

### Optimization schedule

The [RbsB–cortisol preset](../../src/hallucination_lab/applications/sbp/data/rbsb_cortisol.json) and the study used the same 100-step schedule. Each state uses `dynamic_argmax` atomic features and runs an initial forward pass plus 10 recycles. Gradients flow through the last pass only.

Normalized SGD uses the following schedule. The effective learning rate includes temperature scaling.

| Updates | Stage | Temperature `T` | Base rate | Effective rate |
|---|---|---|---:|---:|
| 1–40 | `raw_to_soft`, linear interpolation | 1.0 | 0.12 | 0.12 |
| 41–80 | `anneal`, step `j = 1, …, 40` | `0.2 + 0.8 × (1 − j/40)²` | 0.10 | `0.10 × T` |
| 81–100 | `hard_ste` | 0.2 | 0.05 | 0.01 |

### Precision and sequence selection

| Setting | Hallucination Lab example | RbsB–cortisol study |
|---|---|---|
| Precision | `auto` uses `balanced_cuda` when available (first 10 passes `FP16_BF16`, final pass TF32) and falls back to Native | First 10 passes `FP16_PAIR32` (FP16 matrix operations, FP32 pair residuals), final trunk pass BF16, distogram head FP32 |
| **Final** | Last discrete sequence | Discrete sequence at step 100 |
| **Best** | Lowest `eval_score` across steps 0–100, earliest step on ties | For AF3, consider steps 10, 20, …, 80 and 81–99. Exclude WT and keep each sequence’s first occurrence among these steps. |

The study ranked sequences meeting both objectives first (`maximum_violation = 0`), then sorted by increasing `maximum_violation`, total loss and sequence SHA-256. The optimizer’s internal **Best** also considered non-WT sequences first recorded at step 100.

Each run contributed **Final** and, if available, the intermediate **Best** to AF3 prediction. We predicted identical sequences only once per run.

`hl run` writes **Final** and **Best** to `report.md` and `sequences.fasta`. To rank the saved steps separately, use `step`, `sequences`, `score` and `terms.maximum_violation` in the `history` array of `history.json`. The preset saves per-step distograms by default (`run.retain_distograms = true`). See [software ranking](../../docs/developer-guide/math.md) and [output files](../../docs/user-guide/results.md).

## 4. Dual-state inverse folding on paired backbones

The protocol below uses the pocket masks and logit averaging adopted in the later RbsB–cortisol runs. Earlier runs also tested other masks and probability averaging.

**Select backbones.** We predicted both states for each distinct sequence selected from a trajectory. We used full AF3 with 10 recycles, no extra MSA and no templates, generating five predictions per state for each of three seeds. We selected an open `apo` backbone and a closed `holo` backbone with intact lobes and cortisol in the pocket. These structures had to share a sequence but could come from different seeds. Only `holo` contained the ligand.

**Choose editable sites.** Starting with the same 100 sites, we kept the parent amino acids at the protected sites listed below and everywhere outside the original set. Core contacts lie within 3 Å of a ligand heavy atom, measured from the nearest residue heavy atom in the selected `holo` pose. Recurring interactions had to occur in that pose and in at least three of five predictions for each of at least two seeds. For aromatic support, we counted only predictions that also passed the paired structural checks.

| Backbone evidence | Arm | Protected sites |
|---|---|---|
| No recurring aromatic support | S | Core contacts and recurring polar side-chain interactions |
| Recurring aromatic support | B | All S sites plus the aromatic support |
| Same backbone with support | C | Aromatic support alone |

This left 92–99 sites editable per mask in that cohort. Earlier comparisons also included a fully editable 100-site arm.

**Sample one sequence for both states.** For each mask, [LASErMPNN](https://github.com/polizzilab/LASErMPNN) and [LigandMPNN](https://github.com/dauparas/LigandMPNN) each generated half the samples independently. At each editable site, each model averaged its own `apo` and `holo` logits, applied softmax once at temperature 0.15, and passed the same sampled amino acid back to both states for the next step.

```text
z_shared = (z_apo + z_holo) / 2
p_shared = softmax(z_shared / 0.15)
```

At editable sites we excluded cysteine and the unknown symbol X, with zero backbone noise and no extra amino-acid bias.

For LASErMPNN, we mapped the 26 predicted heavy atoms of cortisol by name to the CCD `HCY` molecular graph. RDKit added 30 hydrogens while keeping the heavy atoms in place. LASErMPNN used the ligand atom coordinates and element types.

We used an external decoder for logit averaging. The [upstream LASErMPNN script](https://github.com/polizzilab/LASErMPNN/blob/main/run_inference_tied.py) with `--tied_probability_interpolation_lambda 0.5` averages the two states’ probabilities after softmax, which generally gives a different distribution.

## 5. Structure prediction and filtering

In the later protocol, we screened mature chains with AF3. The tagged-construct and physical checks described below were performed on selected candidates from an earlier inverse-folding protocol.

### Screening and replicating predictions for the mature chain

We removed duplicate sequences, parents and previously screened sequences. For each new mature chain, we ran AF3 with 10 recycles, no tag, no extra MSA and no templates. An initial screen (one seed, two pairs) guided selection for further prediction, including borderline cases and candidates from different parents.

We then predicted five pairs for each of three seeds. **The apo and holo predictions in a pair had to share the same seed and sample index.** We checked structure and basic ligand chemistry first, then assessed detailed geometry and contacts on both lobes. All checks in the table had to pass together in at least three of five pairs per seed for at least two seeds. Invalid samples stayed in the denominator.

| Check | RbsB–cortisol criteria |
|---|---|
| Lobe integrity | Align each lobe independently to its reference. Require Cα RMSD ≤2.5 Å, secondary structure retention ≥85% and at least four helical residues at positions 136–140 |
| Motion | Align the N-lobe and project the C-lobe displacement onto the native open (`q = 0`) to closed (`q = 1`) axis. Require `apo q ≤ 0.30` and `holo q ≥ 0.70`. The off-axis RMSD may not exceed the larger of 3 Å and half the RMSD of the native displacement |
| Pocket occupancy | At least one wall residue on each lobe within 4.5 Å of the ligand, ≥50% of ligand heavy atoms within 5 Å of the wall and a ligand centroid within 6 Å of the reference position |
| Two-lobe recognition | Exclude hinge contacts. Require a strict hydrogen bond on one lobe and a strict hydrogen bond, aromatic support or nonpolar packing on the other. Packing requires at least two nonpolar side-chain atoms from one residue and at least two steroid carbons in contacts within 4 Å |
| Ligand geometry | Check all 26 heavy-atom assignments and chirality. Maximum absolute deviations from crystal reference medians are ≤0.09 Å for 29 bonds and ≤10° for 48 angles. Require C4=C5 of 1.27–1.40 Å, C19–C10–C5–C4 torsion of 90–115°, local deviation from planarity ≤12° and a protein–ligand heavy-atom separation ≥2.45 Å for every pair |

### Tagged construct verification and physical checks

For candidates selected by visual review, we repeated the assessment with three seeds and five pairs per seed using the expression construct (initiator Met, 271 mature residues and a C-terminal His₆ tag). We replaced the query row of a shared construct-length MSA and used the same alignment for both states, with 10 AF3 recycles and no templates. We mapped positions back to the mature chain. The construct and MSA changed together, so the comparison cannot isolate either effect.

Candidates that passed the basic structural and chemical checks in the tagged construct advanced to physical review. We resampled the representative `holo` pose 50 times with PLACER and clustered poses by complete linkage at 2 Å symmetry-corrected ligand heavy-atom RMSD. Of the two largest clusters, at least one had to contain three or more samples and have a center within 2 Å of the original pose. We relaxed the original pose and a qualifying cluster representative in two OpenMM stages, restraining the backbone throughout and releasing the ligand in the second stage. We prioritized a candidate only if both the original pose and the cluster representative met the following criteria after relaxation.

- After pocket alignment, the ligand heavy-atom RMSD from each pose’s own pre-relaxation coordinates is at most 1 Å. At most one buried cortisol oxygen lacks a compensating polar interaction per pose.
- Both poses retain two-lobe recognition and ligand geometry. In the tagged AF3 predictions, these two criteria must also recur together in the same pairs.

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
