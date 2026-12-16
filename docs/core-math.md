# Core Architecture and Math

[Back to README](../README.md) · [Getting Started](getting-started.md) · [API & CLI](api-and-cli.md) · [Troubleshooting](known-limitations.md)

Hallucination Lab uses the AlphaFold 3 trunk and distogram head to predict distance distributions. Balanced CUDA is the default backend. Native JAX provides the reference implementation based on the official AlphaFold 3 code (`b2f3d45`).

## Pipeline overview

```text
TOML / Python Spec (inputs.py)
  -> Per-Step Atomic Features (features.py: dynamic_argmax or fixed_x)
  -> Sequence Representation (representation.py: logits / soft / hard + STE)
  -> AF3 Trunk + Distogram (af3_adapter.py / sbp_cuda_fast.py)
  -> User Loss (loss.py: single-state or multistate)
  -> Reverse-Mode VJP (backward.py / multistate.py: joint or two_pass)
  -> Optimizer Step (optimizer.py: Adam / SGD / custom)
  -> Schedule Advance & Pure-Hard Eval (schedule.py / engine.py)
  -> Snapshot & final / best Selection (storage.py / results.py)
```

Only `DesignVars` (editable protein sequence tensors) are differentiable optimization variables.

## Inputs, alphabet, and design bindings

- Alphabet (`problem.aa_alphabet`): Explicit ordering of the 20 standard amino acids (default AF3 canonical order `A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V`, indices `0..19`), bound by SHA-256 `alphabet_digest`. Any permutation maps to AF3 channels via exact index gather $\pi$ / $\pi^{-1}$ with zero rounding error.
- Four-axis layout:
  - Run-static `StateTopologyMap` (per state $s$): chain axis $C_s$, protein residue axis $R_s$ (20 standard amino acids only; ligands do not occupy $R_s$), and token axis $T_s \ge R_s$ (1 token per protein residue; ligands expand by AF3 heavy-atom tokenization with `token_to_residue == -1`).
  - Per-step `StepAtomMap` (built outside JAX tracing from the active hard sequence): atom axis $A_s$, `atom_to_token`, `token_atom_spans`, `chain_atom_spans`, padding buckets `(token_bucket, atom_bucket)`, and `atom_map_digest`.
- Design bindings: `DesignSpace` declares global variable lengths `{var_id: L_v}` ($L_v > 0$). Per-state `DesignBinding` maps `(var_id, var_indices)` to 0-based chain-local `residue_indices`. One slot `(var_id, k)` can bind to multiple positions within or across states. Bindings must partition `editable_residue_mask` exactly once with no overlap, gap, fixed-region intrusion, or (in `run` mode) unused slots. Fixed residues stay frozen (`stop_gradient`).
- Entities: Accepts standard 20-AA protein chains and ligands (`CCD`, `SMILES`, `user_ccd`). Rejects DNA, RNA, non-standard amino acids, and post-translational modifications.

## Atomic feature strategies

Configurable independently of sequence representation; both run outside JAX tracing and are non-differentiable:

- `dynamic_argmax`: Combines the step's hard sequence $H_k$ with fixed regions and runs unmodified AF3 featurization (seeded deterministically from `root_seed`) to build `StepAtomMap`, `RefStructure`, `PredictedStructureInfo`, and `AtomCrossAtt`. Cache entries are keyed by `(tier0_key, "dynamic_argmax", feature_seed, state_hard_seq_digest)`. Recorded as detached branch `"atomic_features_dynamic_argmax"`.
- `fixed_x`: Represents editable protein residues with CCD `UNK` (`X`, backbone heavy atoms `N, CA, C, O` on non-C-terminal residues per unmodified AF3 `chemical_components`), keeping atom topology and coordinates fixed across edits.

## MSA handling and sampling

- Coverage: Supports query-only, fixed-chain-only, designed-chain-only, and all-protein MSAs, partial region masking (`homolog_site_mask`, independent of `editable_residue_mask`), multi-chain mixes, per-state MSAs, and paired + unpaired MSAs.
- Region masking: Where `homolog_site_mask[t] == False`, all non-query homolog rows ($m \ge 1$) are replaced with `GAP_IDX = 21` and deletion count `0` before computing `profile`, pairing, or deduplication.
- Sampling (`model.msa_sampling`, budget $B = \texttt{model.num\_msa}$, default `1024`):
  - `"af3"` (default): Official AF3 per-recycle Gumbel `shuffle_msa` (padding-consistent), truncated to $B$ rows.
  - `"fixed"`: Requires `msa_crop_size >= B`. With $V$ valid merged rows, keeps $[0, \dots, V-1]$ in order if $V \le B$, or samples $B$ distinct rows uniformly without replacement using `PCG64(s_msa)`, where $s_{\text{msa}}$ is the first 8 big-endian bytes of `SHA-256({"derivation":"sha256_pcg64_fixed_msa_v1","root_seed":root_seed,"state_id":state_id})`. Reused identically across steps, recycles, `score`, recomputation, and `resume`, and recorded in snapshots via `msa_selection_digests`.
- Dynamic query and profile update: Editable query cells receive `msa_query_seq` in AF3 channels `0..19` (gated by `msa_query_grad`). For editable columns with raw unpaired depth $N_c \ge 1$ and static non-query homolog counts $H_{\text{hom}}[t, 0:31]$:
  $$\text{profile}[t, :] = \frac{\text{profile\_seq}_{\text{AF3},31}[t, :] + H_{\text{hom}}[t, :]}{N_c}, \qquad \text{deletion\_mean}[t] = \frac{\sum_{m=0}^{N_c-1} \text{del}_{m, t}}{N_c}$$
  Ligand columns remain fixed at $\text{profile} = e_{21}$, $\text{deletion\_mean} = 0$, and `msa_rows = 21`.

## Templates and reference structures

- Supports official AF3 custom templates (none, single/multi-template, local, custom residue mapping, per-chain and per-state isolation) without automatic template search.
- `ReferenceStructure` is separate from `Template`: it is passed only to the user's Loss (`StateLossView.reference_structures`) and never enters AF3 trunk template features.

## Forward pass, backends, and precision

- AF3 Trunk + Distogram (`b2f3d45`):
  1. `create_target_feat_embedding` concatenates `[aatype_feat (31), profile (31), deletion_mean (1)]` with deterministic `atom_cross_att_encoder` output (`384`) into `target_feat (447)`.
  2. Recycle loop (`recycle_count + 1` iterations from zero `prev_pair`/`prev_single`): sequence/pair embedding, previous-recycle embedding, relative encoding, bond embedding, template pair embedding, 4-layer `msa_stack`, single activations, and 48-layer `PairFormerIteration`, casting `pair`/`single` to `float32` at each recycle boundary.
  3. `DistogramHead` projects `float32` `pair` activations only. Out of 329 parameter scopes in `af3.bin`, only the 173 Trunk + Distogram scopes load (104 Diffusion and 51 Confidence scopes are pruned).
- Implementations:
  - `balanced_cuda` (default): Runs non-differentiable recycle prefix iterations (`0 .. R-1`) in `FP16/BF16` via `libsbp_af3_trunk_r10.so`, and runs the differentiable final recycle forward and backward in `TF32` via `libsbp_af3_grad_r10.so` (`model.cuda_grad_precision` in `{"tf32", "bf16", "fp32"}`). Sequence variables, Loss, and default optimizer state remain `FP32`. When `recycle_count == 0`, only the differentiable pass runs.
  - `native`: Unaccelerated official AF3 JAX/XLA path (`bfloat16` trunk compute, mixed `bf16`/`fp32` weights, `float32` variables/output/loss).
  - `balanced_jax`: JAX/XLA `pr2_m2` rematerialization and caching path without native CUDA libraries.
  - `fast`: Runs the recycle prefix in `FP8` and defaults to `BF16` for the differentiable final pass.
- Recycle differentiation: `recycle_grad_mode = "full"` differentiates through all `recycle_count + 1` iterations; `"last_only"` applies `stop_gradient` to `prev_pair`/`prev_single` and records `"recycle_prev"` as detached. Omitted `recycle_grad_mode` defaults to `"last_only"` under CUDA implementations and `"full"` under non-CUDA implementations.
- Kernel policy (`effective_kernel_policy`): `precision.use_glu_kernel` controls the 11 exposed `Evoformer.Config` switches (`pairformer`, `msa_stack`, `template`); unmodified `atom_cross_att_encoder` keeps `use_glu_kernel = True` with `tokamax.gated_linear_unit` default dispatch (and has no differentiable path from `DesignVars` within a step). Active precision and kernel settings are recorded in run manifests.

## Distogram and contact probability

- Symmetrized projection from `float32` `pair_act`:
  $$H = \operatorname{Linear}_{128\to 64,\;\text{no bias}}(\text{pair\_act}_{\text{fp32}}), \qquad L_{i,j,b} = H_{i,j,b} + H_{j,i,b}, \qquad P_{i,j,b} = \operatorname{softmax}_b(L_{i,j,b})$$
- 64 bins defined by 63 edges `bin_edges = linspace(2.3125, 21.6875, 63)` (step $0.3125\,\text{\AA}$), with left-open/right-closed intervals $(-\infty, b_0], (b_0, b_1], \dots, (b_{62}, +\infty)$.
- Contact probability matches official `distogram_head.py` (`bin_tops <= 8.001`, bins `0..18`, upper edge $7.9375\,\text{\AA}$):
  $$C_{i,j} = \text{pair\_mask}_{i,j}\sum_{b=0}^{18} P_{i,j,b}$$
- Outputs crop to logical shape `(T_s, T_s, 64)` with `pair_valid_mask = token_valid[:, None] & token_valid[None, :]` (diagonal included). Pairwise distances are reflection-invariant.

## Sequence representations

For editable variable $X \in \mathbb{R}^{L_v \times 20}$ with `mode ∈ {"logits", "soft", "hard"}`, $\alpha > 0$, temperature $\tau > 0$, weights $w_s, w_h \in [0, 1]$, optional `aa_bias` $b$, `allowed_aa_mask` $M$, and `ste_backend ∈ {"softmax", "identity", "none"}`:

- Mode rules: `"logits"` requires $w_h = 0, w_s < 1$; `"soft"` requires $w_s = 1, w_h = 0$; `"hard"` requires $w_h > 0$. Pure-hard evaluation fixes `mode = "hard"`, $w_s = 1$, $w_h = 1$, `ste_backend = "none"`, and all three channels to `"hard_stop"`.
- Scaled logits: $Z = (\alpha X + b) / \tau$ (`"pre_temp"`, default) or $Z = (\alpha X) / \tau + b$ (`"post_temp"`).
- Masked softmax: $\operatorname{softmax}_M(A)$ takes the row maximum only over allowed entries $\{c: M_{i,c}=1\}$ so disallowed positions do not produce `0 * inf = NaN`.
- Effective raw logits $X_{\text{eff}}$: Equal to raw unscaled logits $X$, with disallowed channels zeroed only when `allowed_aa_mask` $M$ is supplied and `logits_mask_zero = True`.
- Continuous blend: $S_{\text{cont}} = (1 - w_s)\,X_{\text{eff}} + w_s\,\operatorname{softmax}_M(Z)$.
- Hard STE (`ste_one_hot`, via `jax.custom_jvp`): Forward output is exact `one_hot(H_k)` (exact `0.0`/`1.0` with zero floating-point residual). The custom JVP returns the proxy's tangent (identity Jacobian $\partial h_{\text{ste}} / \partial g_{\text{src}} = I$) where $g_{\text{src}} = \operatorname{softmax}_M(Z)$ for `ste_backend = "softmax"`, $g_{\text{src}} = X_{\text{eff}}$ (raw effective logits, not scaled $Z$) for `ste_backend = "identity"`, and zero gradient (`stop_gradient`) for `"none"`. Non-`"none"` modes are recorded as surrogate `"seq_rep_ste"`.
- Blended hard output: $(1 - w_h)\,S_{\text{cont}} + w_h\,h_{\text{ste}}$.
- Feature channels: `token_seq_source`, `msa_query_source`, and `profile_source` each select independently from `{"pseudo", "soft", "pssm", "hard_ste", "hard_stop"}`.

## Optimization schedules

- Defined on the closed interval $k \in \{0, 1, \dots, N\}$ (including terminal point $k = N$ for $H_N$). Supports constant schedules, multi-phase schedules (`PhasedSchedule`), presets (`colabdesign_3stage`, `bindcraft2_3stage`, `switchcraft_4stage`), and causal adaptive schedules (depending only on `obs.step_index <= t`).
- Phase progress $u(j, L) \in [0, 1]$ for step $j \in \{0, \dots, L-1\}$ supports `zero_to_one` ($0$ if $L=1$ else $j/(L-1)$), `colabdesign_1based` ($(j+1)/L$), and `switchcraft_0based` ($j/L$).
- Curve families `ParamCurve(start=s, end=e, curve)`: `constant`, `linear`, `quadratic_decay` ($e + (s-e)(1-u)^2$), `cosine` ($e + \frac{1}{2}(s-e)(1+\cos(\pi u))$), and `exponential` ($s(e/s)^u$, $s,e>0$). `terminal_rule = "last_phase_end"` evaluates at $u = 1.0$; `"explicit"` uses `terminal_spec`.

## Loss interface

- `LossProtocol.compute(LossInput)` receives read-only per-state views (`forward_out`, `distogram`, `topology_map`, `atom_map`, `masks`, `seq_binding`, `static_context`, `reference_structures`), `design_vars`, `seq_rep`, `sched_params`, and `loss_cfg`, and returns scalar `total_loss` (`loss_dtype`) plus declared `terms`.
- Arbitrary nonlinear multistate objectives and direct dependencies on `design_vars`, `seq_rep`, and `seq_binding` are supported.
- Pure-hard evaluation (`EvalProtocol` / `score`) passes `seq_rep = None` and forbids reading continuous variables or schedule parameters.

## Reverse-mode differentiation and multistate VJP

Total reverse-mode gradient across all states $S$:

$$\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\theta} = \underbrace{\frac{\partial \mathcal{L}}{\partial \theta}}_{\text{direct vars}} + \left(\frac{\partial R}{\partial \theta}\right)^{\!\top}\!\left[\underbrace{\frac{\partial \mathcal{L}}{\partial R}}_{\text{direct rep}} + \sum_{s\in S}\left(\frac{\partial B_s}{\partial R}\right)^{\!\top}\!\left(\underbrace{\frac{\partial \mathcal{L}}{\partial B_s}}_{\text{direct binding}} + \left(\frac{\partial F_s}{\partial B_s}\right)^{\!\top}\!\frac{\partial \mathcal{L}}{\partial F_s}\right)\right]$$

- Shared-slot accumulation: When one slot binds to multiple positions within or across states, reverse-mode VJP performs exact scatter-add summation. Dynamic multi-chain IDs (`asym_id`, `entity_id`, `sym_id`) are passed as traced arrays to avoid recompilation.
- VJP modes (`run.vjp_mode` and `model.execution_mode`):
  - `"joint"`: Direct `jax.value_and_grad` over all states together.
  - `"two_pass"`: Memory-bounded per-state VJP supporting nonlinear multistate losses and `aux_outputs`.
  - Resolution: An explicit `run.vjp_mode` (`"joint"` or `"two_pass"`) always takes precedence. When `run.vjp_mode = "auto"`:
    - Accelerated tiers (`balanced`, `fast`): `model.execution_mode = "speed"` selects `"joint"`; `"memory"` selects `"joint"` (1 state) or `"two_pass"` ($\ge 2$ states); `"auto"` selects `"joint"` (1–2 states) or `"two_pass"` ($\ge 3$ states).
    - `native`: `model.execution_mode` does not change computation; `run.vjp_mode = "auto"` selects `"joint"` (1 state) or `"two_pass"` ($\ge 2$ states).
- Non-finite loss, term, or gradient values raise `EXECUTION` immediately with `(var_id, stage)` attribution; NaNs are not masked.

## Optimizers

- `AdamOptimizer` runs in `param_dtype` with optional coupled or decoupled weight decay, optional per-variable or global gradient normalization, and bias-corrected first and second moments ($s = \text{step} + 1$):
  $$m_s = \beta_1 m_{s-1} + (1 - \beta_1) g_t,\quad v_s = \beta_2 v_{s-1} + (1 - \beta_2) g_t^2,\quad \Delta_s = \eta_t \frac{m_s/(1-\beta_1^s)}{\sqrt{v_s/(1-\beta_2^s)} + \epsilon}$$
- `SGDOptimizer` runs in `param_dtype` with optional momentum (`momentum`), Nesterov momentum (`nesterov`), coupled L2 weight decay (`weight_decay`), and optional gradient normalization (no second moments or decoupled weight decay).
- Precision preflight rejects degenerate hyperparameter/dtype pairs (such as `bfloat16` rounding $\beta_2 = 0.999 \to 1.0$ or $\epsilon \to 0$) before loading weights.
- Custom optimizers implement `init`, `step`, `serialize_state`, and `deserialize_state` with explicit identity and compatibility metadata. Fixed residues stay outside `DesignVars` and cannot be mutated.

## Step timeline and `final`/`best` selection

Each logical step $k \in \{0, \dots, N\}$ carries state $(V_k, O_k, S_k, K_k, H_k)$:

1. Initial point $k = 0$: compute $H_0$, evaluate under pure-hard `EvalProtocol`, and commit `commit_seq = 0`.
2. Update step $t \in \{0, \dots, N-1\}$: evaluate `opt_loss_t` and total gradient $g_t$ on $V_t$ → `Optimizer.step` produces $(V_{t+1}, O_{t+1})$ → advance schedule to $S_{t+1}$ → compute $H_{t+1}$ → pure-hard evaluate $H_{t+1}$ and commit `commit_seq = t + 1`.

`final` is always the latest complete commit. `best` scans all comparable commits under the same `eval_protocol_digest` using strict `<` (`minimize`) or `>` (`maximize`), breaking ties in favor of the earliest `commit_seq` (preserved across `resume`; see [API & CLI](api-and-cli.md) for snapshot recovery). `HardEvalDedupCache` reuses identical evaluation payloads when `(tier0_key, eval_protocol_digest, eval_rng_identity, seq_digest)` match, without reusing an earlier `commit_seq`.
