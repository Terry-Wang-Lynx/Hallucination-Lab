# SBP contacts by ligand size

Nine positions were frequent contacts in all three groups, six on the N-lobe and three on the C-lobe. The labels refer to the structure of *E. coli* RbsB ([2DRI](https://www.rcsb.org/structure/2DRI), chain A). At the same spatial position, another protein may have a different amino acid.

## Sample

Of the [124 main-pocket complexes](complexes.tsv), six bound ligands with four or fewer carbon atoms. We excluded those six and grouped the remaining 118 complexes by ligand heavy-atom count. They represent 111 PDB entries and 82 distinct protein sequences. Six sequences occur in two groups.

| Ligand size | Heavy atoms | Complexes | Sequences | Frequent contacts |
| --- | ---: | ---: | ---: | ---: |
| Small | ≤ 10 | 39 | 32 | 12 |
| Medium | 11–16 | 60 | 44 | 12 |
| Large | ≥ 17 | 19 | 12 | 14 |

## How to read the data

Join [observations](ligand_size_observations.tsv) to [complexes](complexes.tsv) by `complex_id`. The `included` column marks the 118 complexes used in Figure 2. The two lists of positions use the same RbsB numbering.

- **Mapped positions** are structural matches. We used whole-chain alignment only to assign the lobes. In 2DRI, the N-lobe spans residues 1–102 and 235–264, and the C-lobe spans 103–234 and 265–271. We aligned each lobe separately with [TM-align](https://doi.org/10.1093/nar/gki524) using Cα coordinates alone. We kept matches that agreed in both directions with a Cα deviation of at most 3 Å after alignment to RbsB.
- **Contact positions** are mapped residues whose nearest heavy atom lies within 4.5 Å of a ligand heavy atom in the original complex. The ligand and the residue identities played no part in the alignment.

For each position in each size group, we first averaged contacts across the mapped complexes of each sequence. We then averaged those fractions across sequences, giving each sequence equal weight. Unmapped positions contribute no vote.

In the [summary](ligand_size_contacts.tsv), `*_n` counts sequences with a match and `*_freq` gives the mean contact frequency. A position qualifies as frequent when at least half of the sequences have a match and the frequency is at least 50%. `shared_high` marks positions meeting both conditions in all three groups.

## What the comparison shows

In 117 of the 118 complexes, the ligand contacted at least one of the nine shared positions on each lobe. These are the same complexes used to identify the nine positions.

The exact set depends on the proteins in the sample. Removing the close homologs (`cohort = close`) leaves 57 complexes. Repeating the full comparison on those structures gives three shared positions. The large group also has limited chemical diversity, with nucleosides in 17 of its 19 complexes.

## Earlier analysis by structural similarity

The original analysis grouped all 124 complexes by structural similarity. [recompute.py](recompute.py) checks its two summaries, [summary_by_site.tsv](summary_by_site.tsv) and [summary_metrics.json](summary_metrics.json). Figure 2 uses the ligand-size tables above.

<details>
<summary>Archived earlier analysis notes (124-complex homology split, distance caps, and <code>recompute.py --check</code>)</summary>

### 1. Archived cohort, inclusion criteria, and alignment

- **Main holo cohort (`complexes.tsv`).** `124` complexes from `117` PDB entries (`84` sequences, `62` 70%-identity clusters, `53` ligands across `11` chemical classes), screened from `825` public PDB entries for native transport solute-binding proteins (Venus-flytrap fold) carrying main-pocket ligands.
  - **Main-pocket holo pose criteria.** After local pocket-region superposition onto *E. coli* RbsB (`2DRI` chain A), the bound ligand must have centroid offset `<= 13 Å` from native ribose, minimum heavy-atom distance `<= 6 Å` to native ribose, and at least `3` protein residues within `4.5 Å` of the ligand. Engineered variants, unresolved or buffer ligands, regulators, and soluble sensors are excluded from this native-transport cohort.
  - **Close homologs (`62` complexes, `58` PDBs, `35` 70%-clusters).** Bidirectional TM-score `>= 0.78` and `>= 230` aligned Cα to `2DRI` chain A, predominantly monosaccharides (`46`), polyols (`9`), modified sugars (`4`), and AI-2 (`3`).
  - **More distant homologs (`62` complexes, `59` PDBs, `28` 70%-clusters).** `19` boundary (`0.67 <= bidirectional TM < 0.78`, `>= 220` aligned Cα) plus `43` fringe (`TM_query >= 0.60`, `TM_RbsB >= 0.74`, `>= 230` aligned Cα), spanning nucleosides (`17`), amino acids (`16`), aromatic acids (`16`), sugars (`6`), and other classes. One 70%-cluster (`seq062`) spans close (`3MA0`, `4YWH`) and boundary (`3M9X`), giving `35 + 28 - 1 = 62` total clusters.
- **Additional open-state reference structures (`open_closed_transfer.tsv` only).** Ligand-free open structures `1URP` (*E. coli* RbsB) and `8WL5` (*Enterobacter cloacae* AlsB) are used solely to test open/closed cross-state alignment transfer against closed references `2DRI` and `8WL7`. Neither `1URP` nor `8WL5` is part of the `124` holo complexes (`117` PDB entries) in `complexes.tsv`.
- **Archived pure-geometry mapping.** `TM-align` receives Cα coordinates only with every residue masked to `ALA`, without sequence identity, ligand coordinates, or contact status. In this archived analysis, a correspondence to RbsB (`2DRI` chain A, `271` residues) or AlsB (`8WL7` chain A, `288` residues) was accepted only when forward and reverse whole-chain alignments agreed and independent per-lobe alignment yielded the same residue with lobe-superposed Cα deviation `<= 3.0 Å`. The two references share `259` reciprocal positions.
- **Cluster-equal weighting and exact quantiles.** Cluster-equal statistics assign total weight `1` to each observed 70%-sequence-identity cluster (`cluster70`, MMseqs2), split equally among its observations. Empirical quantiles (`P10/P25/P50/P75/P90`) are computed with exact rational arithmetic (`fractions.Fraction`) as the smallest ordered value whose cumulative cluster-equal probability reaches `>= q`.

### 2. Archived contact consensus sensitivity

Using `>= 50%` mapping coverage and `>= 50%` direct heavy-atom contact (`<= 4.5 Å`) over all `271` RbsB, `288` AlsB, and `259` reciprocal positions (`summary_metrics.json`).

| Subset | Weighting | RbsB (271) | AlsB (288) | Both refs independent (259) | Two-ref exact agree (259) |
|---|---|---:|---:|---:|---:|
| Close (`62` complexes / `35` C70) | Unweighted | 13 | 13 | 13 | 13 |
| Close (`62` complexes / `35` C70) | 70%-cluster-equal | 13 | 13 | 13 | 13 |
| All (`124` complexes / `62` C70) | Unweighted | 12 | 12 | 11 | 12 |
| All (`124` complexes / `62` C70) | 70%-cluster-equal | 13 | 13 | 12 | 13 |
| Far (`62` complexes / `28` C70) | Unweighted | 7 | 7 | 4 | 6 |
| Far (`62` complexes / `28` C70) | 70%-cluster-equal | 11 | 10 | 8 | 6 |

- **Close consensus (`13` pairs).** `S9/K32`, `N13/N36`, `F15/F38`, `F16/W39`, `D89/D114`, `R90/E115`, `A137/S170`, `R141/R174`, `F164/W198`, `Q189/A223`, `N190/N224`, `D215/D250`, and `Q235/Q270` (top 8 inner-core sites have `93.3%–100.0%` C70-equal contact across `34–35` close clusters).
- **Far cohort (`4` pairs under unweighted both-ref independent).** `N13/N36`, `D89/D114`, `R90/E115`, and `P237/P272`.
- **Open/closed cross-state transfer (`open_closed_transfer.tsv`).** Across all four open/closed pairs of RbsB (`1URP`/`2DRI`) and AlsB (`8WL5`/`8WL7`), independent per-lobe alignment recovers `13/13` consensus pairs (`255–257/259` full-scaffold reciprocal pairs), whereas requiring whole-chain agreement drops to `11/13` (missing `9, 13`) and `12/13` (missing `164`) in open–closed pairs.

### 3. Archived unconditioned vs. conditional per-site distance distributions

- **Window-table mapping rule (`window_site_distances.tsv.gz`).** Across `124 × 33 = 4,092` site-complex pairs, records where RbsB and AlsB map to conflicting residues (`conflict`, `3` rows) are excluded alongside `unmapped` (`1,081` rows), retaining only two-reference-agreed (`two_references`, `2,693`) and RbsB-alone reciprocal (`rbsb_only`, `315`) observations (`3,008` total).
- **Scope of unconditioned distances.** Within the `124` already-included main-pocket complexes, unconditioned means per-site distance observations are not further filtered by per-site direct contact (`<= 4.5 Å`).
- **Distance quantities.**
  - `heavy_A` is the minimum heavy-atom distance between any residue heavy atom and any ligand heavy atom in the crystal coordinates (`<= 4.5 Å` defines direct contact, with `4.0` and `5.0 Å` also checked in `recompute.py`).
  - `rep_nearest_A` is the distance from the AF3 representative atom (`Cβ`, or `Cα` for Gly) to the nearest ligand heavy atom, recorded for all reliably mapped residues without per-site contact filtering.
  - `rep_real_A` is the distance from `Cβ`/`Cα` to the nearest contacted ligand heavy atom (`heavy_A <= 4.5 Å`), recorded conditionally only when direct contact holds.

Representative sites from [`summary_by_site.tsv`](summary_by_site.tsv) (exact C70-equal quantiles across `33` window sites plus `P237`).

| RbsB / AlsB | Pattern | Close hit/map (C70) | Far hit/map (C70) | Unconditioned `Cβ/Cα` P10/50/90 Å (Close · Far) | Contact `Cβ/Cα` P50 Å (Cap) | By ligand class (Sugar · AA · Arom.) |
|---|---|---:|---:|---|---:|---|
| `F15 / F38` | Close core | `62/62` (100%) | `16/21` (82%) | `3.35/3.84/5.17` · `3.51/4.56/5.50` | `3.86` (`5.44`) | `64/64` · `3/3` · `0/0` |
| `D89 / D114` | Broadly retained | `61/61` (100%) | `36/40` (90%) | `3.95/4.77/5.04` · `3.65/4.82/5.79` | `4.77` (`5.12`) | `63/64` · `16/16` · `10/13` |
| `N190 / N224` | Distant drop-off | `61/62` (99%) | `6/34` (29%) | `3.39/3.54/4.08` · `3.45/7.59/8.30` | `3.54` (`4.50`) | `63/65` · `0/9` · `0/16` |
| `R141 / R174` | Long reach / shift | `60/62` (97%) | `26/47` (61%) | `7.73/8.08/8.24` · `6.58/7.84/9.12` | `8.02` (`8.25`) | `63/65` · `0/4` · `1/15` |
| `F164 / W198` | Coverage loss | `43/52` (86%) | `8/8` (100%) | `3.45/4.33/6.46` · `3.63/3.90/6.89` | `4.05` (`5.44`) | `48/56` · `0/0` · `0/0` |
| `Q235 / Q270` | Hinge overlap | `54/62` (93%) | `23/25` (87%) | `5.51/6.00/6.50` · `4.78/5.69/7.92` | `5.93` (`6.38`) | `57/65` · `0/2` · `0/0` |
| `N105 / N137` | Weak / overlap | `7/58` (10%) | `11/60` (24%) | `6.66/7.36/7.88` · `6.10/6.76/7.66` | `6.39` (`7.62`) | `8/64` · `1/15` · `7/16` |
| `N41 / E65` | Sparse window | `7/53` (18%) | `0/38` (0%) | `6.32/9.08/10.68` · `7.82/9.16/11.08` | `6.20` (`9.19`) | `7/55` · `0/16` · `0/14` |
| `P237 / P272` | Distant counterex. | `0/62` (0%) | `31/47` (50%) | Non-window (`heavy_A` C70 P10/50/90 `7.19/7.53/8.70` · `3.19/4.36/7.54`) | — | `0/65` · `16/16` · `14/14` |

### 4. Archived side-chain shift and 62-cluster LOCO cap check

- **Side-chain shift at position `141` (70%-cluster-equal, conditional on `<= 4.5 Å`).** Close-homolog Arg observations (`n = 53`, `30` C70 clusters) have C70-equal median `rep_nearest_A = 8.08 Å` (`rep_real_A = 8.08 Å`), whereas distant Phe observations (`n = 22`, `10` C70 clusters) have C70-equal median `rep_nearest_A = 7.01 Å` (`rep_real_A = 7.11 Å`).
- **Leave-one-cluster-out (LOCO) cap validation across all `62` `cluster70` groups.** Recomputing all `33` per-site AF3 distance caps on each 61-cluster training split and evaluating on the held-out cluster retains **`894 / 955` (`93.6%`)** true-contact windows, while **`185 / 360` (`51.4%`)** fully mapped non-contact windows still pass the representative-atom distance cap (notably `72 / 100` at window `105` and `33 / 33` at `131–135`).

### 5. Archived files and `recompute.py --check`

| File | Description |
|---|---|
| [`reference_sites.tsv`](reference_sites.tsv) | All `271` RbsB (`2DRI` A) and `288` AlsB (`8WL7` A) reference positions, lobe assignments, `259` reciprocal pairs, and RbsB–cortisol mutable/window/hinge annotations. |
| [`all_reference_mappings.tsv.gz`](all_reference_mappings.tsv.gz) | Archived whole-chain plus per-lobe mappings across all `124` complexes on both references (`R` = RbsB, `A` = AlsB). Do not mix with `ligand_size_observations.tsv`. |
| [`window_site_distances.tsv.gz`](window_site_distances.tsv.gz) | All `124 × 33 = 4,092` observations at the 33 RbsB holo contact-window sites (including `unmapped` and `conflict` states) with unconditioned `heavy_A` and `rep_nearest_A` plus conditional `rep_real_A`. |
| [`open_closed_transfer.tsv`](open_closed_transfer.tsv) | Cross-state alignment transfer across all four open/closed combinations of RbsB (`1URP`/`2DRI`) and AlsB (`8WL5`/`8WL7`). |
| [`summary_by_site.tsv`](summary_by_site.tsv) | Archived per-site summary table for all `33` RbsB window sites plus hinge-adjacent distant counterexample `P237` (exact C70-equal quantiles). |
| [`summary_metrics.json`](summary_metrics.json) | Archived cohort, consensus-count sensitivity, `P237` C70 counterexample, `R141` C70 side-chain shift, and 62-cluster LOCO cap metrics. |
| [`recompute.py`](recompute.py) | Standalone Python 3 standard-library script that recomputes and verifies the two archived summary files, [`summary_by_site.tsv`](summary_by_site.tsv) and [`summary_metrics.json`](summary_metrics.json), from the archived tables above. |

Run this verification command from your source checkout root.

```bash
python3 examples/sbp/data/recompute.py --check
```

</details>

[Multi-state Design](../README.md) · [Method](../method.md) · [Figure 2](../figures/sbp-public-atlas-evidence.svg) · [All 271 positions](ligand_size_contacts.tsv) · [Per-complex data](ligand_size_observations.tsv) · [简体中文](README.zh-CN.md)
