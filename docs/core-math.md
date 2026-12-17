# Core Architecture and Math

[Back to README](../README.md) · [Getting Started](getting-started.md) · [API & CLI](api-and-cli.md) · [Troubleshooting](known-limitations.md)

Hallucination Lab uses the AlphaFold 3 (AF3) trunk and distogram head to predict distance distributions. Balanced CUDA is the default backend. Native JAX provides the reference implementation based on the official AlphaFold 3 code (`b2f3d45`).

Jump to [Pipeline](#pipeline-overview) · [Inputs](#inputs-alphabet-and-design-bindings) · [MSA](#msa-handling-and-sampling) · [Backends and precision](#forward-pass-backends-and-precision) · [Distogram](#distogram-and-contact-probability) · [Representations](#sequence-representations) · [Schedules](#optimization-schedules) · [Loss](#loss-interface) · [VJP](#reverse-mode-differentiation-and-multistate-vjp) · [Optimizers](#optimizers) · [Final and best outputs](#final-and-best-outputs)

## Pipeline overview

```text
TOML / Python Spec (inputs.py)
  -> Per-Step Atomic Features (features.py: dynamic_argmax or fixed_x)
  -> Sequence Representation (representation.py: logits / soft / hard + STE)
  -> AF3 Trunk + Distogram (af3_adapter.py / cuda_runtime.py)
  -> User Loss (loss.py: single-state or multistate)
  -> Reverse-Mode VJP (backward.py / multistate.py: joint or two_pass)
  -> Optimizer Step (optimizer.py: Adam / SGD / custom)
  -> Advance the schedule and score the discrete sequence (schedule.py / engine.py)
  -> Record the result and update final and best (storage/store.py / results/tracker.py)
```

Only the editable protein sequence tensors in `DesignVars` are differentiable optimization variables.

## Inputs, alphabet, and design bindings

### Supported molecules

Hallucination Lab accepts standard 20-amino-acid protein chains and ligands defined with `CCD`, `SMILES`, or `user_ccd`. It rejects DNA, RNA, non-standard amino acids, and post-translational modifications.

### Amino acid alphabet

- `problem.aa_alphabet` sets an explicit ordering of the 20 standard amino acids and is bound by the SHA-256 `alphabet_digest`.
- The default uses the AF3 canonical order `A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V` with indices `0..19`.
- Any permutation maps to AF3 channels through exact index gathers `π` and `π⁻¹` with zero rounding error.

### Four-axis state layout

Each state `s` uses four axes split between a run-static topology map and a per-step atom map.

- `StateTopologyMap` is run-static and defines the chain axis `C_s`, the protein residue axis `R_s`, and the token axis `T_s ≥ R_s`.
- The residue axis `R_s` holds only the 20 standard amino acids. Ligands do not occupy `R_s`.
- Each protein residue maps to one token on `T_s`. Ligands expand under AF3 heavy-atom tokenization with `token_to_residue == -1`.
- `StepAtomMap` defines the fourth axis, the atom axis `A_s`, and is built per step outside JAX tracing from the active hard sequence. Alongside `A_s`, it stores `atom_to_token`, `token_atom_spans`, `chain_atom_spans`, the padding buckets `(token_bucket, atom_bucket)`, and `atom_map_digest`.

### Design variables and bindings

- `DesignSpace` declares global variable lengths `{var_id: L_v}` with `L_v > 0`.
- For each state, `DesignBinding` maps `(var_id, var_indices)` to 0-based chain-local `residue_indices`.
- One slot `(var_id, k)` can bind to multiple positions within a state or across states.
- Together, the bindings must partition `editable_residue_mask` exactly once without overlap, gaps, or intrusion into fixed regions.
- In `run` mode, unused slots are also disallowed. Fixed residues stay frozen through `stop_gradient`.

## Atomic feature strategies

Atomic feature strategies can be configured independently of the sequence representation. Both strategies run outside JAX tracing and are non-differentiable.

- `dynamic_argmax` combines the step's hard sequence `H_k` with the fixed regions and runs unmodified AF3 featurization to build `StepAtomMap`, `RefStructure`, `PredictedStructureInfo`, and `AtomCrossAtt`.
  - Featurization is seeded deterministically from `root_seed`.
  - Cache entries use the key `(tier0_key, "dynamic_argmax", feature_seed, state_hard_seq_digest)`.
  - The runtime records this strategy as the detached branch `"atomic_features_dynamic_argmax"`.
- `fixed_x` represents editable protein residues with CCD `UNK`, denoted `X`.
  - On non-C-terminal residues, unmodified AF3 `chemical_components` provides the backbone heavy atoms `N, CA, C, O`.
  - Atom topology and coordinates remain fixed across edits.

## MSA handling and sampling

### Coverage

Hallucination Lab supports multiple sequence alignment (MSA) configurations across query-only, fixed-chain-only, designed-chain-only, and all-protein setups. It also supports multi-chain mixes, per-state MSAs, and both paired and unpaired MSAs.

Partial region masking uses `homolog_site_mask`, which is independent of `editable_residue_mask`.

### Region masking

Where `homolog_site_mask[t] == False`, the cell at position `t` in every non-query homolog row (`m ≥ 1`) is replaced with `GAP_IDX = 21` and deletion count `0`. This masking runs before `profile` computation, pairing, and deduplication.

### Sampling

MSA sampling is controlled by `model.msa_sampling` with a row budget of `B = model.num_msa`, which defaults to `1024`.

- `"af3"` is the default mode. It runs the official AF3 per-recycle Gumbel `shuffle_msa` in a padding-consistent way and truncates the result to `B` rows.
- `"fixed"` requires `msa_crop_size >= B`. Given `V` valid merged rows, it keeps `[0, ..., V - 1]` in order when `V ≤ B`. Otherwise, it samples `B` distinct rows uniformly without replacement using `PCG64(s_msa)`.

In `"fixed"` mode, the selected rows are reused identically across steps, recycles, `score`, recomputation, and `resume`. Snapshots record the selection through `msa_selection_digests`.

<details>
<summary>Fixed-mode hash seed derivation</summary>

In `"fixed"` mode, `s_msa` is derived from `root_seed` and `state_id` as shown below.

```text
s_msa = first 8 big-endian bytes of SHA-256(
  {"derivation":"sha256_pcg64_fixed_msa_v1",
   "root_seed":root_seed,
   "state_id":state_id}
)
```

</details>

### Dynamic query and profile update

Editable query cells receive `msa_query_seq` in AF3 channels `0..19`, gated by `msa_query_grad`. For editable columns with raw unpaired depth `N_c ≥ 1` and static non-query homolog counts `H_hom[t, 0:31]`, `profile` and `deletion_mean` are computed by the expressions below.

```text
profile[t, :]    = (profile_seq_(AF3,31)[t, :] + H_hom[t, :]) / N_c
deletion_mean[t] = (1 / N_c) · ∑(m = 0 .. N_c - 1) del[m, t]
```

Ligand columns remain fixed at `profile = e_21`, `deletion_mean = 0`, and `msa_rows = 21`.

## Templates and reference structures

Hallucination Lab supports official AF3 custom templates without automatic template search. Runs can use no templates, single or multiple templates, local templates, and custom residue mappings, with per-chain and per-state isolation.

`ReferenceStructure` is separate from `Template`. It is passed only to the user loss in `StateLossView.reference_structures` and never enters AF3 trunk template features.

## Forward pass, backends, and precision

### Forward pass stages

The forward pass runs the AlphaFold 3 trunk and distogram head based on `b2f3d45` in three stages.

1. `create_target_feat_embedding` concatenates `[aatype_feat (31), profile (31), deletion_mean (1)]` with the deterministic `atom_cross_att_encoder` output of width `384` to form `target_feat (447)`.
2. The recycle loop runs `recycle_count + 1` iterations starting from zero `prev_pair` and `prev_single`. Each iteration computes the sequence and pair embeddings, previous-recycle embedding, relative encoding, bond embedding, and template pair embedding. It then runs the 4-layer `msa_stack`, computes single activations, and runs the 48-layer `PairFormerIteration`. At each recycle boundary, `pair` and `single` are cast to `float32`.
3. `DistogramHead` projects only the `float32` `pair` activations. Only the trunk and distogram parameter scopes from `af3.bin` are loaded, while diffusion and confidence scopes are pruned.

### Backends and precision

Four backend implementations are available.

- `balanced_cuda` is the default backend.
  - Non-differentiable recycle prefix iterations `0 .. R-1`, with `R = recycle_count`, run in `FP16/BF16` through `libhl_af3_trunk_r10.so`.
  - The differentiable final recycle forward and backward pass runs through `libhl_af3_grad_r10.so`, defaulting to `TF32` with `model.cuda_grad_precision` in `{"tf32", "bf16", "fp32"}`.
  - Sequence variables, the loss, and the default optimizer state remain in `FP32`.
  - When `recycle_count == 0`, only the differentiable pass runs.
- `native` is the unaccelerated official AF3 JAX/XLA path. Trunk computation runs in `bfloat16` with mixed `bf16` and `fp32` weights, while variables, outputs, and the loss stay in `float32`.
- `balanced_jax` uses the accelerated JAX/XLA path with static-input caching and MSA/template rematerialization, without native CUDA libraries.
- `fast` runs the recycle prefix in `FP8` and defaults to `BF16` for the differentiable final pass.

### Recycle differentiation

`recycle_grad_mode` controls gradient flow across recycles.

- `"full"` differentiates through all `recycle_count + 1` iterations.
- `"last_only"` applies `stop_gradient` to `prev_pair` and `prev_single` and records `"recycle_prev"` as detached.

When `recycle_grad_mode` is omitted, CUDA backends default to `"last_only"` and non-CUDA backends default to `"full"`.

### Kernel policy

Kernel selection is tracked as `effective_kernel_policy`, and active precision and kernel settings are recorded in run manifests.

- `precision.use_glu_kernel` controls the 11 exposed `Evoformer.Config` switches across `pairformer`, `msa_stack`, and `template`.
- The unmodified `atom_cross_att_encoder` keeps `use_glu_kernel = True` with default `tokamax.gated_linear_unit` dispatch. It has no differentiable path from `DesignVars` within a step.

## Distogram and contact probability

The distogram head applies a symmetrized projection to the `float32` `pair_act` tensor.

```text
H          = Linear(128 → 64, no bias)(pair_act_fp32)
L[i, j, b] = H[i, j, b] + H[j, i, b]
P[i, j, b] = softmax_b(L[i, j, b])
```

The 64 bins are defined by 63 edges `bin_edges = linspace(2.3125, 21.6875, 63)` with a step size of `0.3125 Å`. The bins form left-open and right-closed intervals `(-∞, b_0], (b_0, b_1], ..., (b_62, +∞)`.

Contact probability matches the official `distogram_head.py` definition, using bins `0..18` where `bin_tops <= 8.001` and the upper edge is `7.9375 Å`.

```text
C[i, j] = pair_mask[i, j] · ∑(b = 0..18) P[i, j, b]
```

Output layout and validity follow three rules.

- Outputs are cropped to the logical shape `(T_s, T_s, 64)`.
- The validity mask is `pair_valid_mask = token_valid[:, None] & token_valid[None, :]`, which includes the diagonal.
- Pairwise distances are reflection-invariant.

## Sequence representations

Sequence representations operate on an editable variable `X ∈ ℝ^(L_v × 20)`. Behavior is controlled by `mode ∈ {"logits", "soft", "hard"}`, scale `α > 0`, temperature `τ > 0`, weights `w_s, w_h ∈ [0, 1]`, and `ste_backend ∈ {"softmax", "identity", "none"}`, along with optional `aa_bias` `b` and `allowed_aa_mask` `M`.

### Modes and weight constraints

- `"logits"` requires `w_h = 0, w_s < 1`.
- `"soft"` requires `w_s = 1, w_h = 0`.
- `"hard"` requires `w_h > 0`.
- Pure-hard evaluation fixes `mode = "hard"`, `w_s = 1`, `w_h = 1`, and `ste_backend = "none"`, and sets all three feature channels to `"hard_stop"`.

### Continuous blend and masking

- Scaled logits `Z` use `Z = (αX + b) / τ` in the default `"pre_temp"` order, or `Z = (αX) / τ + b` in `"post_temp"` order.
- The masked softmax `softmax_M(A)` takes each row maximum only over allowed entries `{c : M[i, c] = 1}` so disallowed positions do not produce `0 * inf = NaN`.
- Effective raw logits `X_eff` equal the raw unscaled logits `X`. Disallowed channels in `X_eff` are zeroed only when `allowed_aa_mask` `M` is supplied and `logits_mask_zero = True`.
- The continuous blend is `S_cont = (1 - w_s) · X_eff + w_s · softmax_M(Z)`.

### Straight-through estimator and feature channels

The hard straight-through estimator (STE) operation `ste_one_hot` is implemented with `jax.custom_jvp`.

- Its forward output is exact `one_hot(H_k)`, holding exact `0.0` and `1.0` values with zero floating-point residual.
- Its custom JVP returns the proxy tangent with identity Jacobian `∂h_ste / ∂g_src = I`.
  - For `ste_backend = "softmax"`, the proxy is `g_src = softmax_M(Z)`.
  - For `ste_backend = "identity"`, the proxy is `g_src = X_eff`, using the raw effective logits rather than scaled `Z`.
  - For `ste_backend = "none"`, the gradient is zero through `stop_gradient`.
- Any `ste_backend` setting other than `"none"` is recorded as the surrogate `"seq_rep_ste"`.
- The blended hard output is `(1 - w_h) · S_cont + w_h · h_ste`.
- The three feature channels `token_seq_source`, `msa_query_source`, and `profile_source` each select independently from `{"pseudo", "soft", "pssm", "hard_ste", "hard_stop"}`.

## Optimization schedules

Optimization schedules are defined on the closed interval `k ∈ {0, 1, ..., N}`, including the terminal point `k = N` for `H_N`. Supported schedule types include constant schedules, multi-phase `PhasedSchedule` schedules, and the presets `colabdesign_3stage`, `bindcraft2_3stage`, and `switchcraft_4stage`. Causal adaptive schedules are also supported and depend only on steps with `obs.step_index <= t`.

### Phase progress

Within a phase of length `L`, phase progress `u(j, L) ∈ [0, 1]` at step `j ∈ {0, ..., L - 1}` uses one of three rules.

- `zero_to_one` equals `0` if `L = 1`, or `j / (L - 1)` otherwise.
- `colabdesign_1based` equals `(j + 1) / L`.
- `switchcraft_0based` equals `j / L`.

At the terminal point, `terminal_rule = "last_phase_end"` evaluates at `u = 1.0`, while `"explicit"` uses `terminal_spec`.

### Parameter curves

A `ParamCurve` has a start value `s`, an optional end value `e`, and a curve type. It supports `constant`, `linear`, and three nonlinear curves.

- `quadratic_decay` computes `e + (s - e) · (1 - u)^2`.
- `cosine` computes `e + (1/2) · (s - e) · (1 + cos(πu))`.
- `exponential` computes `s · (e / s)^u` for `s, e > 0`.

## Loss interface

`LossProtocol.compute(LossInput)` supports arbitrary nonlinear multistate objectives and can depend directly on `design_vars`, `seq_rep`, and `seq_binding`.

- Inputs provide read-only per-state views together with `design_vars`, `seq_rep`, `sched_params`, and `loss_cfg`.
- Each per-state view exposes `forward_out`, `distogram`, `topology_map`, `atom_map`, `masks`, `seq_binding`, `static_context`, and `reference_structures`.
- Outputs are a scalar `total_loss` in `loss_dtype` along with its declared `terms`.

During pure-hard evaluation under `EvalProtocol` and `score`, the interface passes `seq_rep = None` and forbids reading continuous variables or schedule parameters.

## Reverse-mode differentiation and multistate VJP

The expression below gives the total vector–Jacobian product (VJP) gradient. Here `θ` denotes the design variables, `R` the sequence representation, `B_s` the binding for state `s`, `F_s` the corresponding output, `S` the state set, and `L` the loss.

```text
dL/dθ = (∂L/∂θ)                            # direct vars
      + (∂R/∂θ)^T · [
          (∂L/∂R)                          # direct rep
          + ∑(s ∈ S) (∂B_s/∂R)^T · (
              (∂L/∂B_s)                    # direct binding
              + (∂F_s/∂B_s)^T · (∂L/∂F_s)
            )
        ]
```

When a single slot binds to multiple positions within one state or across states, reverse-mode VJP accumulates its gradient through exact scatter-add summation. To avoid recompilation, dynamic multi-chain IDs `asym_id`, `entity_id`, and `sym_id` are passed as traced arrays.

### VJP mode selection

Two VJP modes are controlled by `run.vjp_mode` and `model.execution_mode`.

- `"joint"` runs `jax.value_and_grad` directly across all states together.
- `"two_pass"` runs a memory-bounded per-state VJP that supports nonlinear multistate losses and `aux_outputs`.

An explicit `run.vjp_mode` value of `"joint"` or `"two_pass"` always takes precedence. When `run.vjp_mode = "auto"`, selection depends on the backend tier and state count. On `native`, `model.execution_mode` does not change computation.

| Tier | Mode | Selection |
|---|---|---|
| `balanced`<br>`fast` | `"speed"` | `"joint"` |
| `balanced`<br>`fast` | `"auto"` | `"joint"` for 1 or 2 states, `"two_pass"` for 3 or more states |
| `balanced`<br>`fast` | `"memory"` | `"joint"` for 1 state, `"two_pass"` for 2 or more states |
| `native` | any | `"joint"` for 1 state, `"two_pass"` for 2 or more states |

Any non-finite loss, term, or gradient value raises `EXECUTION` immediately with `(var_id, stage)` attribution. NaNs are not masked.

## Optimizers

### Built-in optimizers

`AdamOptimizer` runs in `param_dtype`. It supports optional coupled or decoupled weight decay, optional per-variable or global gradient normalization, and bias-corrected first and second moments with `s = step + 1`, using the update below.

```text
m_s = β_1 · m_(s-1) + (1 - β_1) · g_t
v_s = β_2 · v_(s-1) + (1 - β_2) · g_t^2
Δ_s = η_t · (m_s / (1 - β_1^s)) / (√(v_s / (1 - β_2^s)) + ε)
```

`SGDOptimizer` runs in `param_dtype`. It supports optional momentum via `momentum`, Nesterov momentum via `nesterov`, coupled L2 weight decay via `weight_decay`, and optional gradient normalization. It does not use second moments or decoupled weight decay.

### Preflight checks and custom optimizers

Precision preflight checks run before weights are loaded and reject degenerate hyperparameter and dtype pairs, such as `bfloat16` rounding `β_2 = 0.999 → 1.0` or `ε → 0`.

Custom optimizers implement `init`, `step`, `serialize_state`, and `deserialize_state`, and provide explicit identity and compatibility metadata. Fixed residues stay outside `DesignVars` and cannot be mutated.

## Step timeline and `final`/`best` selection

Each logical step `k ∈ {0, ..., N}` carries the state tuple `(V_k, O_k, S_k, K_k, H_k)` for design variables, optimizer state, schedule state, RNG state, and discrete hard sequence.

1. At the initial point `k = 0`, the engine computes `H_0`, evaluates it under pure-hard `EvalProtocol`, and commits `commit_seq = 0`.
2. At each update step `t ∈ {0, ..., N - 1}`, the engine evaluates `opt_loss_t` and the total gradient `g_t` on `V_t`. `Optimizer.step` then produces `(V_(t+1), O_(t+1))`, the schedule advances to `S_(t+1)`, and the engine computes `H_(t+1)`. Finally, the engine evaluates `H_(t+1)` under pure-hard `EvalProtocol` and commits `commit_seq = t + 1`.

### Final and best outputs

- `final` is the sequence from the last completed step.
- `best` scans all comparable commits that share the same `eval_protocol_digest`, using strict `<` for `minimize` or strict `>` for `maximize`.
- Ties break in favor of the earliest `commit_seq`, and that order is preserved across `resume`.
- `HardEvalDedupCache` reuses identical evaluation payloads when `(tier0_key, eval_protocol_digest, eval_rng_identity, seq_digest)` match, without reusing an earlier `commit_seq`.

Snapshot recovery is described in [API & CLI](api-and-cli.md).
