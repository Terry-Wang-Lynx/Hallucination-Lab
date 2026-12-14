# Hallucination Lab · Core Algorithm Mathematical Specification

This document specifies the mathematical definitions, differentiation boundaries, and
independent verification error criteria for all 13 PR1 core modules (`4.1`–`4.13`) of the
AlphaFold 3 Distogram Hallucination reference engine (unmodified official AF3 `b2f3d45`
Trunk + Distogram only; **zero Diffusion** and **zero ConfidenceHead**).

All public non-compute modules (`__init__`, `contracts`, `config`, `results`, `storage`,
`reports`, `runtime`, `api`, `cli`) keep stdlib-only top-level imports (zero eager `jax`,
`numpy`, or `alphafold3` import). Only `DesignVars` (editable protein sequence slots) are
differentiable optimization variables.

## 1. Input System (`4.1`)

- **Explicit alphabet (`aa_alphabet`)**: Ordered 20-standard-amino-acid bijection (default
  AF3 canonical order `(A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V)`, indices `0..19`) bound by
  immutable SHA-256 `alphabet_digest`. Arbitrary valid permutations map to AF3 channels via
  exact index gather $\pi$ / $\pi^{-1}$ with zero floating-point rounding.
- **Four-axis split lifecycle**:
  - Run-static `StateTopologyMap` (per state $s$): chain axis $C_s$, protein residue axis
    $R_s$ (20 standard AA only; ligands do not occupy $R_s$), token axis $T_s \ge R_s$
    (1 token per protein residue, ligand expanded by AF3 heavy-atom tokenization with
    `token_to_residue == -1`).
  - Per-step `StepAtomMap` (built outside JAX tracing from the hard sequence): atom axis
    $A_s$, `atom_to_token`, `token_atom_spans`, `chain_atom_spans`, padding buckets
    `(token_bucket, atom_bucket)`, and `atom_map_digest`.
- **Design bindings**: `DesignSpace` declares global variable lengths `{var_id: L_v}`
  ($L_v > 0$). Per-state `DesignBinding` maps `(var_id, var_indices)` to 0-based
  chain-local `residue_indices`. A source slot `(var_id, k)` may bind to multiple copies
  within or across states; bindings must partition `editable_residue_mask` exactly once
  with zero overlap, zero coverage gaps, zero fixed-region intrusion, and (in `run` mode)
  zero dangling slots. Fixed residues are frozen (`stop_gradient`); editable slots in
  `fixed_protein_aa` hold sentinel `-1`.
- **Supported vs rejected**: Standard 20-AA protein chains + multiple given ligands (CCD,
  SMILES, `user_ccd`). Nucleic acids (DNA/RNA), non-standard amino acids, and PTMs are
  explicitly rejected.
- **Verification**: Exact `0` error on discrete indices, masks, fixed-region invariance,
  and negative rejection cases.

## 2. Atomic Features (`4.2`)

Both strategies have equal first-class status and are configured independently of sequence
representation (`4.7`):

- **`dynamic_argmax`**: Combines the step's unique hard sequence $H_k$ with fixed regions
  and runs unmodified AF3 featurization (`feature_seed` derived from `root_seed`) to build
  `StepAtomMap`, `RefStructure`, `PredictedStructureInfo`, and `AtomCrossAtt`. Because AF3
  reference conformer generation consumes sequential RNG state, cache lookup is strictly
  keyed by `(tier0_key, "dynamic_argmax", feature_seed, state_hard_seq_digest)`.
- **`fixed_x`**: Represents editable protein residues via CCD `UNK` (`X`, 4 backbone heavy
  atoms `N, CA, C, O` on non-C-terminal residues per unmodified AF3 `chemical_components`),
  keeping atom topology and coordinates fixed across sequence edits.
- **Differentiation boundary**: Both modes are discrete / non-differentiable outside JAX
  tracing; `dynamic_argmax` is explicitly recorded as a detached branch
  (`"atomic_features_dynamic_argmax"`).

## 3. MSA (`4.3`)

- **Coverage**: Query-only, fixed-protein-only MSA, designed-protein-only MSA, all-protein
  MSA, partial region masking (`homolog_site_mask` orthogonal to `editable_residue_mask`),
  multi-chain mixes, per-state MSAs, and paired + unpaired MSAs.
- **Zero-leakage region masking**: For any site with `homolog_site_mask[t] == False`, all
  non-query homolog rows ($m \ge 1$) are overwritten with `GAP_IDX = 21` and deletion `0`
  *before* computing `profile`, pairing, or deduplication.
- **Background MSA sampling (`model.msa_sampling`, budget $B = \texttt{model.num\_msa}$, default `1024`)**:
  - `"af3"` (default): Unmodified AF3 per-recycle padding-consistent Gumbel `shuffle_msa`
    truncated to $B$ rows.
  - `"fixed"`: Requires `msa_crop_size >= B`. Let $V$ be the valid preprocessed merged row
    count. If $V \le B$, retains all $[0, \dots, V-1]$ in original order with trailing
    padding; if $V > B$, samples $B$ distinct rows uniformly without replacement using
    `PCG64(s_msa)` where $s_{\text{msa}}$ is the first 8 big-endian bytes of
    `SHA-256({"derivation":"sha256_pcg64_fixed_msa_v1","root_seed":root_seed,"state_id":state_id})`,
    without force-pinning query rows. Reused identically across steps, recycles, `score`,
    recomputation, and `resume`; bound in snapshot compatibility via `msa_selection_digests`.
- **Dynamic query & profile equations**: Query cells (`is_query_cell & editable_token_mask`)
  receive `msa_query_seq` mapped to AF3 channels `0..19` (gated by `msa_query_grad`). For
  editable columns with retained homologs (raw unpaired depth $N_c \ge 1$, static non-query
  homolog counts $H_{\text{hom}}[t, 0:31]$):
  $$\text{profile}[t, :] = \frac{\text{profile\_seq}_{\text{AF3},31}[t, :] + H_{\text{hom}}[t, :]}{N_c}, \qquad \text{deletion\_mean}[t] = \frac{\sum_{m=0}^{N_c-1} \text{del}_{m, t}}{N_c}$$
  (query row is always included in denominator $N_c$; ligand columns stay fixed at
  $\text{profile} = e_{21}$, $\text{deletion\_mean} = 0$, `msa_rows = 21`).

## 4. Template & Reference Structure (`4.4`)

- Supports official AF3 custom templates (none, custom, local, multi-template, custom
  residue mapping, per-chain and per-state isolation) without automatic template search.
- `ReferenceStructure` is strictly separated from `Template` inputs and is exposed only to
  loss evaluation (`StateLossView.reference_structures`), never injected into AF3 trunk
  template features.

## 5. Forward Computation & Precision Policy (`4.5`)

- **Locked AF3 Trunk + Distogram (`b2f3d45`)**:
  1. `create_target_feat_embedding`: concatenates `[aatype_feat (31), profile (31), deletion_mean (1)]`
     with deterministic `atom_cross_att_encoder` output (`384`) to `target_feat (447)`.
  2. Recycle loop (`num_recycles + 1` iterations, fresh zero `prev_pair`/`prev_single` per
     call, preserving official RNG split order): `_seq_pair_embedding`, `prev_embedding`,
     139-dim `_relative_encoding`, `_embed_bonds`, `_embed_template_pair`,
     `_embed_process_msa` (4-layer `msa_stack`), `single_activations`, 48-layer
     `PairFormerIteration`, casting `pair`/`single` to `float32` at each recycle end.
  3. `DistogramHead`: projects `float32` `pair` activations only; **zero** `DiffusionHead`
     or `ConfidenceHead` weights are loaded (only 173 Trunk + Distogram scopes out of 329
     in `af3.bin` are retained; 104 diffusion and 51 confidence scopes are pruned).
- **Recycle differentiation**: `recycle_grad_mode = "full"` differentiates through all
  `num_recycles + 1` iterations; `"last_only"` applies `stop_gradient` to recycled
  `prev_pair`/`prev_single` and records `"recycle_prev"` as detached.
- **Explicit `PrecisionPolicy` & `effective_kernel_policy`**: No silent precision casts.
  AF3 trunk supports `model_compute_dtype ∈ {"bfloat16", "float32"}` (rejecting `float64`
  for the AF3 trunk; `fp64_unit` is for core unit tests only). `precision.use_glu_kernel`
  controls the 11 exposed `Evoformer.Config` fields; unmodified `atom_cross_att_encoder`
  keeps `use_glu_kernel = True` with `tokamax.gated_linear_unit` default dispatch (and has
  no differentiable path from `DesignVars` within a step).

## 6. Distogram (`4.6`)

- Symmetrized projection from `float32` `pair_act`:
  $$H = \operatorname{Linear}_{128\to 64,\;\text{no bias}}(\text{pair\_act}_{\text{fp32}}), \qquad L_{i,j,b} = H_{i,j,b} + H_{j,i,b}, \qquad P_{i,j,b} = \operatorname{softmax}_b(L_{i,j,b})$$
- 64 bins with 63 edges `bin_edges = linspace(2.3125, 21.6875, 63)` (step $0.3125\,\text{\AA}$).
  Project endpoint convention: left-open/right-closed intervals
  $(-\infty, b_0], (b_0, b_1], \dots, (b_{62}, +\infty)$.
- Contact probability per official `distogram_head.py` (`bin_tops <= 8.001`, bins `0..18`,
  upper edge $7.9375\,\text{\AA}$):
  $$C_{i,j} = \text{pair\_mask}_{i,j}\sum_{b=0}^{18} P_{i,j,b}$$
- Cropped back to logical `(T_s, T_s, 64)` with `pair_valid_mask = token_valid[:, None] & token_valid[None, :]`
  (includes diagonal) and bound to `topology_digest`, `atom_map_digest`, `identity_digest`.
- **Limitation**: Distance distributions are reflection-invariant and do not prove 3D
  chirality, binding affinity, or experimental biological function.

## 7. Sequence Representation (`4.7`)

For editable variable $X \in \mathbb{R}^{L_v \times 20}$ with open parameters
`mode ∈ {"logits", "soft", "hard"}`, $\alpha > 0$ (`alpha`), $\tau > 0$ (`temperature`),
$w_s, w_h \in [0, 1]$, optional `aa_bias` $b$, `allowed_aa_mask` $M$, `bias_placement`,
`discrete_projection_mode`, and `ste_backend ∈ {"softmax", "identity", "none"}`:

- Mode constraints: `"logits"` requires $w_h = 0, w_s < 1$; `"soft"` requires
  $w_s = 1, w_h = 0$; `"hard"` requires $w_h > 0$. Pure-hard evaluation fixes
  `mode = "hard"`, $w_s = 1$, $w_h = 1$, `ste_backend = "none"`, all three channels
  `"hard_stop"`.
- Scaled logits: $Z = (\alpha X + b) / \tau$ (`"pre_temp"`, default) or
  $Z = (\alpha X) / \tau + b$ (`"post_temp"`).
- Overflow-safe masked softmax $\operatorname{softmax}_M(A)$ uses row max over
  $\{c: M_{i,c}=1\}$ so disallowed entries never produce `0 * inf = NaN`.
- Continuous blend: $S_{\text{cont}} = (1 - w_s)\,\tilde{Z} + w_s\,\operatorname{softmax}_M(Z)$
  (with masked entries zeroed in $\tilde{Z}$ when `logits_mask_zero=True`).
- Hard STE (`hard_ste`): forward equals exact one-hot $h = \text{one\_hot}(H_k)$ (from
  unique hard decision $H_k$), backward uses straight-through surrogate
  $h_{\text{ste}} = \operatorname{stop\_gradient}(h - g_{\text{src}}) + g_{\text{src}}$
  with $g_{\text{src}} = \operatorname{softmax}_M(Z)$ (`"softmax"`) or $Z$ (`"identity"`),
  explicitly declared as surrogate `"seq_rep_ste"`.
- Blended hard output: $(1 - w_h)\,S_{\text{cont}} + w_h\,h_{\text{ste}}$.
- Three independent feature channels (`token_seq_source`, `msa_query_source`,
  `profile_source`) can each select from `{"pseudo", "soft", "pssm", "hard_ste", "hard_stop"}`.

## 8. Optimization Schedule (`4.8`)

- Defined over the closed interval $k \in \{0, 1, \dots, N\}$ (including terminal point
  $k = N$ for $H_N$). Supports constant, multi-phase (`PhasedSchedule`), and causal
  adaptive schedules (strictly depending only on `obs.step_index <= t`).
- Phase progress $u(j, L) \in [0, 1]$ for step $j \in \{0, \dots, L-1\}$:
  `zero_to_one` ($0$ if $L=1$ else $j/(L-1)$), `colabdesign_1based` ($(j+1)/L$), or
  `switchcraft_0based` ($j/L$).
- Five parameter curves `ParamCurve(start=s, end=e, curve)`: `constant`, `linear`,
  `quadratic_decay` ($e + (s-e)(1-u)^2$), `cosine` ($e + \frac{1}{2}(s-e)(1+\cos(\pi u))$),
  and `exponential` ($s(e/s)^u$, $s,e>0$). Terminal rule `"last_phase_end"` evaluates at
  $u = 1.0$; `"explicit"` uses `terminal_spec`.

## 9. Loss Interface (`4.9`)

- `LossProtocol.compute(LossInput)` receives read-only per-state views
  (`forward_out`, `distogram`, `topology_map`, `atom_map`, `masks`, `seq_binding`,
  `static_context`, `reference_structures`), `design_vars`, `seq_rep`, `sched_params`, and
  `loss_cfg`, returning scalar `total_loss` (`loss_dtype`) and declared `terms`.
- Supports arbitrary nonlinear multistate objectives and direct dependencies on
  `design_vars`, `seq_rep`, and `seq_binding`.
- `LossMetadata` declares `loss_id`, `loss_version`, `params`, `term_descriptions`,
  `direction ∈ {"minimize", "maximize"}`, `comparability_scope`, and `diff_declaration`.
  Pure-hard `EvalProtocol` / `score` forbids reading continuous `design_vars`, soft
  probabilities, or schedule hyperparameters.

## 10. Backward Propagation & Multistate VJP (`4.10`, `4.12`)

Total objective and exact reverse-mode derivative (VJP):
$$\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\theta} = \underbrace{\frac{\partial \mathcal{L}}{\partial \theta}}_{\text{direct vars}} + \left(\frac{\partial R}{\partial \theta}\right)^{\!\top}\!\left[\underbrace{\frac{\partial \mathcal{L}}{\partial R}}_{\text{direct rep}} + \sum_{s\in S}\left(\frac{\partial B_s}{\partial R}\right)^{\!\top}\!\left(\underbrace{\frac{\partial \mathcal{L}}{\partial B_s}}_{\text{direct binding}} + \left(\frac{\partial F_s}{\partial B_s}\right)^{\!\top}\!\frac{\partial \mathcal{L}}{\partial F_s}\right)\right]$$

- **Shared-slot accumulation (`4.12`)**: When one source slot `(var_id, k)` binds to
  multiple positions within or across states, reverse-mode VJP performs exact scatter-add
  summation. Multi-chain identity merging/splitting (`asym_id`, `entity_id`, `sym_id`) is
  computed dynamically from the hard sequence per step as traced arrays (zero recompilation).
- **Two mathematically equivalent VJP modes (`run.vjp_mode`)**:
  - `"joint"`: Direct `jax.value_and_grad` over the combined closure.
  - `"two_pass"`: Memory-bounded per-state VJP supporting arbitrary nonlinear multistate
    losses and `aux_outputs` (Pass 1a representation/binding VJP → Pass 1b per-state
    AD-primal forward releasing VJP residuals → Pass 2a loss VJP → Pass 2b per-state VJP
    accumulation → Pass 2c unified pullback + direct vars gradient).
- `GradRecord` conservatively aggregates `diff_status`, `surrogate_sources`, and
  `detached_branches`. Non-finite loss, terms, or gradient leaves immediately raise
  `EXECUTION` with `(var_id, stage)` attribution (zero silent NaN suppression).

## 11. Optimizer (`4.11`)

- Built-in reference `AdamOptimizer` (plus `SGDOptimizer`) executes in `param_dtype` with
  optional coupled or decoupled weight decay, optional per-var/global gradient
  normalization, and standard bias-corrected moments ($s = \text{step} + 1$):
  $$m_s = \beta_1 m_{s-1} + (1 - \beta_1) g_t,\quad v_s = \beta_2 v_{s-1} + (1 - \beta_2) g_t^2,\quad \Delta_s = \eta_t \frac{m_s/(1-\beta_1^s)}{\sqrt{v_s/(1-\beta_2^s)} + \epsilon}$$
- Stage-3 preflight (`validate_builtin_optimizer_precision`) rejects degenerate
  hyperparameter/dtype combinations (e.g., `bfloat16` rounding `b2=0.999 -> 1.0` or
  `eps -> 0.0`) before directory allocation or weight load.
- Custom optimizers implement `init`, `step`, `serialize_state`, and `deserialize_state`
  with explicit `optimizer_id`, `optimizer_version`, `state_version`, and
  `restore_compatibility`. Fixed residues are excluded from `DesignVars` and cannot be
  mutated by any optimizer.

## 12. Timeline, `final`/`best`, and Snapshot Recovery (`4.13`)

- **Unique logical state points** $k \in \{0, \dots, N\}$ carry tuple
  $(V_k, O_k, S_k, K_k, H_k)$:
  1. Initial point $k = 0$: compute $H_0$ from $(V_0, S_0, K_0)$, evaluate under pure-hard
     `EvalProtocol`, and commit `commit_seq = 0`.
  2. Step $t \in \{0, \dots, N-1\}$: reuse $(S_t, H_t)$ on $V_t$ to compute `opt_loss_t`
     and total gradient $g_t$ → `Optimizer.step` yields $(V_{t+1}, O_{t+1})$ → advance
     schedule to $S_{t+1}$ → compute unique $H_{t+1}$ → pure-hard evaluate $H_{t+1}$ and
     commit `commit_seq = t + 1`.
- **`final` & `best` selection**: `final` is always the latest complete commit; `best`
  scans the entire comparable history under the same immutable `eval_protocol_digest`
  using strict `<` (`minimize`) or `>` (`maximize`), breaking ties strictly in favor of
  the earliest `commit_seq` (preserved across `resume`). `HardEvalDedupCache` may reuse
  identical evaluation payloads when `(tier0_key, eval_protocol_digest, eval_rng_identity, seq_digest)`
  all match, but never reuses an earlier `commit_seq`.
- **Snapshot & `resume`**: Snapshots confirm only after all hard evaluations through $k$
  complete and bind `code_digest`, `config_digest`, `problem_digest`, `eval_protocol_digest`,
  `msa_sampling`, `num_msa`, `msa_selection_digests`, `effective_kernel_policy`, and
  extension identities. `resume` verifies all digests read-only, leaves the parent
  immutable, and resumes cleanly from $V_k$ at step $t = k$.

## 13. Independent Verification Tolerances (Pre-Registered)

| Tier | Scope | Pre-Registered Criterion |
|---|---|---|
| Discrete / Identity / Constraints | Indices, masks, fixed regions, ligands, `final`/`best`, negative rejections | Exact `0` mismatch |
| FP64 Core Unit Algebra | Representation, STE, schedule, optimizer, multistate VJP, Joint vs Two-Pass | `atol <= 1e-12` |
| Official AF3 Same-Path Forward Parity | Unmodified AF3 `b2f3d45` Trunk + Distogram under matching config/path | `logits <= 1e-5`, `probs <= 1e-6`, `contact_probs <= 1e-6`, `bin_edges == 0`, `pair_valid_mask == 0` |
| Real AF3 Reverse-Mode Gradient Verification | Independent JVP reference & `remat` parity (`T4a`), Joint vs Two-Pass (`T4b`), calibrated FP32 finite-difference protocol + negative controls (`T4c r3`) | `<= 1e-4` (`T4a`), `<= 1e-5` (`T4b`), pre-registered calibrated directional + negative-control acceptance (`T4c r3`) |
| Same-Environment Repeat / Resume Parity | Same GPU, seed, config reruns & cross-process `checkpoint`+`stop`+`resume` | Discrete exact; `eval_score`, `opt_loss`, `grad_norm` `abs_diff <= 1e-4` |

See [known-limitations.md](known-limitations.md) for cross-compilation-graph precision
deferral (PR2), 24 GB VRAM scaling limits, and scientific/scope boundaries.
