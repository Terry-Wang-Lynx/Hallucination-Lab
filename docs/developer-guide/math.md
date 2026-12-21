# Mathematical definitions

The engine uses the AlphaFold 3 (AF3) trunk and distogram head. It evaluates discrete sequences separately from the loss used during an update. This distinction explains why the score in `history` can differ from `opt_loss` at the same step.

For module names, precision and the AF3 source revision, see [architecture](architecture.md). The [configuration reference](../reference/parameters.md) lists defaults and valid values.

## Steps, Final and Best

At position `k` the state is `(V_k, O_k, S_k, K_k, H_k)`. The symbols stand for editable variables, optimizer state, schedule state, random state and the discrete sequence. With `N` completed updates, `k` runs from `0` through `N` inclusive.

1. At step zero the engine evaluates `H_0` and records `commit_seq = 0`. A complete run therefore has `N + 1` evaluations and `N` updates.
2. Update `t` uses `V_t` to compute `opt_loss_t` and gradient `g_t`. The optimizer and schedule advance, producing the inputs for `H_(t+1)`. The engine evaluates that discrete sequence and records `commit_seq = t + 1`.
3. **Final** is the last confirmed evaluation. **Best** compares evaluations with the same `eval_protocol_digest` using strict `<` for `minimize` and `>` for `maximize`. Ties retain the earliest commit, including after resume. Resuming requires the same evaluation protocol and a complete history through the checkpoint.

With `eval.rng_policy = "fixed"`, repeated sequences can reuse their evaluation within a run. Each step still gets its own record.

## Indices and bindings

The default order of the 20 standard amino acids is `A R N D C Q E G H I L K M F P S T W Y V` (indices `0..19`). `problem.aa_alphabet` can supply a permutation. The engine records `alphabet_digest` and uses inverse index gathers `π` and `π⁻¹` to map between orders without rounding.

| Axis in state `s` | Meaning |
| --- | --- |
| `C_s` | Chains. `StateTopologyMap` fixes the chain, residue and token axes for the run. |
| `R_s` | Protein residues only. Supplied ligands use CCD, SMILES or user CCD. |
| `T_s ≥ R_s` | One token per protein residue. AF3 assigns ligand heavy-atom tokens `token_to_residue = −1`. |
| `A_s` | Atoms in `StepAtomMap`. The map includes `atom_to_token`, token and chain spans, padding buckets and `atom_map_digest`. |

Each variable `v` has length `L_v > 0`. A `DesignBinding` maps variable slots to zero-based positions within a protein chain. A slot may occur at multiple positions or in several states. The bindings cover every editable residue exactly once and leave fixed residues untouched. A run cannot leave variable slots unused. Only `DesignVars` are optimization variables.

## Atomic features and templates

The atom map is built outside JAX tracing. Both strategies detach atomic features from differentiation. They are independent of the sequence representation.

- `dynamic_argmax` combines `H_k` with fixed residues and rebuilds the AF3 features for the resulting sequence. The detached branch is `atomic_features_dynamic_argmax`. The feature seed defaults to a deterministic function of the root seed and state ID.
- `fixed_x` substitutes CCD `UNK` (`X`) at editable positions and keeps the atomic carrier fixed. At non-C-terminal positions AF3 supplies the backbone heavy atoms `N`, `CA`, `C` and `O`.

The cache key in `engine/features.py` contains the static, topology and external environment digests, feature seed, mode and the digest of the actual or fixed carrier sequence.

AF3 templates are supplied per state and chain, with optional residue mappings. There is no automatic search. A `ReferenceStructure` is visible to a loss through `StateLossView.reference_structures` and never enters the trunk's template channel.

## MSA and profile

Multiple sequence alignments (MSAs) may be paired or unpaired, with coverage varying by chain and state. `homolog_site_mask` is independent of `editable_residue_mask`. A masked site in each non-query row becomes gap index `21` with zero deletions before profile calculation, pairing and deduplication.

For an editable column `t`, let `N_c ≥ 1` be the raw unpaired depth, `q` the query profile in 31 AF3 channels, and `H_hom` the non-query counts. The query row receives `msa_query_seq` in channels `0..19`.

```text
profile[t, :]    = (q[t, :] + H_hom[t, :]) / N_c
deletion_mean[t] = (1 / N_c) · ∑(m = 0..N_c−1) del[m, t]
```

Ligand columns use the unit vector `e_21`, deletion mean `0` and row value `21`. The MSA row budget is `B = model.num_msa` (default `1024`).

- `af3` uses AF3's Gumbel shuffle at each recycle and truncates to `B` rows.
- `fixed` requires `msa_crop_size ≥ B`. If the merged alignment has at most `B` valid rows, it keeps them in order. Otherwise it samples `B` distinct rows uniformly without replacement using `PCG64`. The selection is reused across steps, recycles, scoring, recomputation and resume. Prepared static inputs record `msa_selection_digest` per state (included in the problem digest checked on resume).

<details>
<summary>Fixed sampling seed</summary>

`contracts/env.py` encodes this object as sorted, compact JSON with ASCII escapes. The seed is the first eight bytes of its SHA-256 digest interpreted as an unsigned big-endian integer.

```text
{"derivation":"sha256_pcg64_fixed_msa_v1",
 "root_seed":root_seed,"state_id":state_id}
```

</details>

## Trunk and distance bins

The reference path follows AF3 revision `b2f3d45`. `create_target_feat_embedding` concatenates amino acid features (31), profile (31), deletion mean (1) and the atom encoder output (384) into 447 channels. Starting from zero `prev_pair` and `prev_single`, the trunk runs `recycle_count + 1` passes. The reference stack includes four MSA layers and 48 Pairformer layers. Pair and single activations are cast to FP32 at recycle boundaries.

With `full`, gradients flow through every recycle. With `last_only`, the previous pair and single tensors pass through `stop_gradient` and the detached branch is `recycle_prev`. CUDA implementations default to `last_only`, JAX implementations to `full`. The exposed `use_glu_kernel` switches cover Pairformer, MSA and template processing. The AF3 atom encoder keeps its own enabled GLU setting.

For token pair `(i, j)` the distogram head projects 128 channels onto 64 bins without a bias, symmetrizes the logits and normalizes over bins. `P` is cropped to `(T_s, T_s, 64)`.

```text
H          = Linear(128 → 64)(pair_act_fp32)
L[i, j, b] = H[i, j, b] + H[j, i, b]
P[i, j, b] = softmax_b(L[i, j, b])
```

The 63 edges are `b_k = 2.3125 + 0.3125k` Å for `k = 0..62`, ending at `21.6875` Å. Intervals are `(−∞, b_0]`, `(b_0, b_1]`, …, `(b_62, +∞)`. AF3's `distogram_head.py` includes bins with upper edge at most `8.001` Å for contact probability. These are bins `0..18`, ending at `7.9375` Å.

```text
pair_valid_mask[i, j] = token_valid[i] AND token_valid[j]
C[i, j] = pair_valid_mask[i, j] · ∑(b = 0..18) P[i, j, b]
```

The validity mask includes the diagonal. Pairwise distances are invariant under reflection.

**Distance windows.** The equation above defines AF3’s `contact_probs`. The six tasks other than Multi-state select whole bins by **lower edge** (zero for the first bin). For example, the default Pocket Design and Ligand Binder window `[2.3125, 8)` includes bins 1–19. Bin 19 spans `(7.9375, 8.25]` Å, so the window does not cut that bin at 8 Å. [Multi-state](../../examples/sbp/method.md) interpolates the open-state boundary and uses upper edges for closed-state caps.

## Sequence representation

Let `X` be an `L_v × 20` variable, `α > 0` its scale, `τ > 0` the temperature, `b` the optional bias and `M` the allowed-entry mask. Soft and hard weights `w_s` and `w_h` lie in `[0, 1]`. The following expressions correspond to `engine/representation.py`.

```text
Z_pre  = (αX + b) / τ
Z_post = (αX) / τ + b
P_soft = softmax_M(Z)
P_pssm = softmax_M(αX + b)
S_cont = (1 − w_s) · X_eff + w_s · P_soft
pseudo = (1 − w_h) · S_cont + w_h · h_ste
```

`Z` uses `Z_pre` for `pre_temp` and `Z_post` for `post_temp`. The masked softmax takes the row maximum over allowed entries only. `X_eff` is the unscaled `X` with disallowed entries set to zero only when a mask is supplied and `logits_mask_zero` is true.

| Mode | Constraint |
| --- | --- |
| `logits` | `w_h = 0`, `w_s < 1` |
| `soft` | `w_s = 1`, `w_h = 0` |
| `hard` | `w_h > 0` |

The straight-through estimator `ste_one_hot` uses `jax.custom_jvp`. Its forward value is exactly `one_hot(H_k)`. The tangent is the proxy tangent, with `∂h_ste/∂g_src = I` for the two active proxies. `softmax` uses `g_src = P_soft` and `identity` uses `g_src = X_eff`. The branch is recorded as `seq_rep_ste`. With `none`, `stop_gradient` gives zero tangent.

`token_seq_source`, `msa_query_source` and `profile_source` independently select `pseudo`, `soft`, `pssm`, `hard_ste` or `hard_stop`. Pure discrete evaluation uses hard mode, both weights set to one, `ste_backend="none"` and `hard_stop` for all three channels.

## Schedule progress and interpolation

For a phase of length `L` with local index `0 ≤ j < L`, `engine/schedule.py` defines three progress conventions. At the terminal point `k = N`, `last_phase_end` uses `u = 1` and `explicit` uses `terminal_spec`. Adaptive schedules see observations only through the current update.

```text
zero_to_one         u = 0 (L = 1), j / (L − 1) (L > 1)
colabdesign_1based  u = (j + 1) / L
switchcraft_0based  u = j / L
```

A `ParamCurve` starts at `s`. Its end `e` defaults to `s`. The exponential curve requires both endpoints to be positive. For `recycle_count`, the engine rounds the interpolated value to the nearest integer, with ties to even.

```text
constant         s
linear           s + (e − s) · u
quadratic_decay  e + (s − e) · (1 − u)²
cosine           e + ½ · (s − e) · (1 + cos(πu))
exponential      s · (e / s)^u
```

## Loss and multistate gradients

`LossProtocol.compute` receives read-only state views and, during optimization, design variables, representation, schedule parameters and loss configuration. Each state exposes forward outputs, distogram, topology, atom map, masks, bindings, static context and references. The result contains scalar `total_loss` and declared terms in `loss_dtype`. During discrete evaluation `seq_rep` is `None` and the loss cannot use continuous variables or schedule parameters.

Let `θ` denote the variables, `R` their representation, `B_s` the binding in state `s`, `F_s` that state's output and `L` the loss over states `S`. The vector–Jacobian product (VJP) includes direct loss dependencies at each level. Superscript `T` denotes transpose.

```text
dL/dθ = ∂L/∂θ + (∂R/∂θ)^T · [
    ∂L/∂R + ∑(s ∈ S) (∂B_s/∂R)^T · (
        ∂L/∂B_s + (∂F_s/∂B_s)^T · ∂L/∂F_s
    )
]
```

Repeated slots accumulate contributions by scatter-add. `joint` uses `jax.value_and_grad` over all states. `two_pass` processes per-state VJPs while retaining nonlinear cross-state loss terms. It releases intermediate autodiff data one state at a time, but keeps every state’s output for the loss. An explicit `run.vjp_mode` wins. The table applies to `auto` only.

| Tier | `model.execution_mode` | `joint` | `two_pass` |
| --- | --- | --- | --- |
| `balanced`, `fast` | `speed` | All | Never |
| `balanced`, `fast` | `auto` | 1–2 states | ≥ 3 states |
| `balanced`, `fast` | `memory` | 1 state | ≥ 2 states |
| `native` | Any | 1 state | ≥ 2 states |

## Optimizer state

In `engine/optimizer.py`, Adam uses `param_dtype`. For the effective gradient `g_t`, learning rate `η_t` and moment index `s = t + 1`, the bias-corrected update is as follows.

```text
m_s = β₁ · m_(s−1) + (1 − β₁) · g_t
v_s = β₂ · v_(s−1) + (1 − β₂) · g_t²
Δ_s = η_t · (m_s / (1 − β₁^s)) / (√(v_s / (1 − β₂^s)) + ε)
```

Adam supports coupled or decoupled weight decay. SGD supports momentum, Nesterov and coupled L2 decay. Both can normalize gradients per variable or globally. Precision checks reject cases such as `β₂ = 0.999` rounding to one in BF16 or `ε` rounding to zero. Non-finite losses, terms or gradients produce an `EXECUTION` error.
