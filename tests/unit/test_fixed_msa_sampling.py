"""CPU unit & real-AF3-sampling-entrypoint tests for model.msa_sampling = af3 | fixed.

Covers:
1. Boundary depths (V=1, V=2, V<B, V==B, V==B+1, V>B), padding exclusion, order preservation,
   and an independent bijection oracle against unmodified AF3 preprocessing.
2. Seed/state determinism, multi-state independence, sibling-state invariance, reproducibility
   of selection seed/digest, uniform without-replacement sampling without force-pinning query.
3. Multi-chain paired/unpaired/ligand/homolog-mask column & row metadata consistency, zero-leakage
   masking, and dynamic Query/profile updates across optimization steps.
4. Real production `_DifferentiableEvoformer._embed_process_msa` on CPU:
   - Original "af3" bit-exact regression against independent gumbel_argsort_sample_idx oracle
     and RNG split verification.
   - "fixed" mode RNG-key invariance in forward and reverse-mode value_and_grad, multi-recycle
     remat consistency, independent forward-mode jax.jvp + central FD gradient verification,
     query-selected vs query-omitted gradient behavior, and non-freezing of external RNG.
5. `AF3Adapter` guards & Tier 1b compile key isolation on CPU (synthetic LoadedAF3Params).
6. Config schema defaults, TOML/mapping/override precedence, merged msa_crop_size >= num_msa
   boundary, invalid config rejection, and zero-JAX import isolation.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from absl import flags as absl_flags
from alphafold3.model import model_config as af3_mc
from alphafold3.model.network import evoformer as af3_evo
from alphafold3.model.network import featurization as af3_featurization
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.config import CONFIG_SCHEMA, RunConfig, resolve_config
from hallucination_lab.contracts import (
    DesignBinding,
    ErrorCode,
    HallucinationLabError,
    LigandSpec,
    PrecisionPolicy,
    SeqRepresentationParams,
    derive_fixed_msa_seed,
)
from hallucination_lab.core.af3_adapter import (
    AF3Adapter,
    LoadedAF3Params,
    _DifferentiableEvoformer,
    _set_use_glu_kernel_recursive,
)
from hallucination_lab.core.features import FeatureStrategy, make_step_masks
from hallucination_lab.core.inputs import (
    InputPrepare,
    LigandChainInput,
    ProblemInputSpec,
    ProteinChainInput,
    StateInputSpec,
    select_fixed_msa_row_indices,
)
from hallucination_lab.core.multistate import MultistateBinder
from hallucination_lab.core.pytree import pack_step_features
from hallucination_lab.core.representation import SequenceRepresentation
from hallucination_lab.core.schedule import make_schedule_state
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    write_toml_config,
)

SOURCE_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = SOURCE_ROOT / "src"
_AA = "ACDEFGHIKLMNPQRSTVWY"


def _make_unique_a3m(query: str, num_homologs: int, *, species_prefix: str = "") -> str:
    """Create A3M where every homolog has a unique sequence and deterministic deletions."""
    lines = [">query", query]
    L = len(query)
    for i in range(num_homologs):
        chars = list(query)
        chars[i % L] = _AA[(i * 5 + 1) % len(_AA)]
        chars[(i * 2 + 1) % L] = "-" if (i % 5 == 4) else _AA[(i * 7 + 3) % len(_AA)]
        ins_pos = (i % (L - 1)) + 1
        seq = "".join(chars[:ins_pos]) + ("a" * ((i % 3) + 1)) + "".join(chars[ins_pos:])
        hdr = f">sp|P{i:05d}|H{i}_{species_prefix}" if species_prefix else f">hom_{i:03d}"
        lines.extend([hdr, seq])
    return "\n".join(lines) + "\n"


def _prepare_single_chain(
    *,
    num_homologs: int,
    msa_sampling: str,
    num_msa: int,
    msa_crop_size: int,
    root_seed: int = 17,
    state_id: str = "s0",
    seq: str = "ACDEFG",
):
    a3m = "" if num_homologs < 0 else _make_unique_a3m(seq, num_homologs)
    return InputPrepare().prepare(
        ProblemInputSpec(
            states=[
                StateInputSpec(
                    state_id=state_id,
                    chains=[ProteinChainInput(chain_id="A", sequence=seq, unpaired_msa=a3m)],
                    design_bindings=[
                        DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=(1, 2))
                    ],
                    token_buckets=(8,),
                    msa_crop_size=msa_crop_size,
                )
            ],
            design_vars={"v0": 2},
            precision_policy=PrecisionPolicy.fp32_verification(),
            root_seed=root_seed,
            msa_sampling=msa_sampling,  # type: ignore[arg-type]
            msa_num_msa=num_msa,
        )
    )


def _assemble_step(prepared, state_id: str, design_vars=None, *, msa_query_grad: bool = True, profile_grad: bool = True):
    st = prepared.state_statics[state_id]
    topo = prepared.topology_maps[state_id]
    v = prepared.init_vars if design_vars is None else design_vars
    sched = make_schedule_state(
        step_index=0,
        total_steps=1,
        is_terminal=False,
        phase_id="p0",
        rep_params=SeqRepresentationParams(
            mode="soft",
            alpha=1.0,
            temperature=1.0,
            soft_weight=1.0,
            hard_weight=0.0,
            msa_query_grad=msa_query_grad,
            profile_grad=profile_grad,
        ),
        atomic_feature_mode="fixed_x",
        recycle_count=0,
        recycle_grad_mode="full",
        loss_params={},
        opt_params={},
        internal_state={},
    )
    rep_eng = SequenceRepresentation()
    hd = rep_eng.project_hard(v, prepared.design_space, prepared.state_statics, prepared.topology_maps, sched, jax.random.PRNGKey(0), "d0")
    rep = rep_eng.apply(v, sched, hd, jax.random.PRNGKey(0))
    fs = FeatureStrategy()
    ident = fs.build_model_identity(st, topo, hd)
    atom_map = fs.prepare_atom_map(st, topo, hd, "fixed_x")
    masks = make_step_masks(prepared.static_masks[state_id], atom_map)
    binding = MultistateBinder().bind_state_seq(rep, st, topo, masks)
    feats = fs.assemble_step_features(st, topo, masks, atom_map, ident, binding, prepared.design_space.aa_alphabet, "fixed_x", sched.rep_params)
    return feats, atom_map, ident


# ---------------------------------------------------------------------------
# 1. Boundary depths, padding exclusion, order preservation & AF3 bijection oracle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case_name,num_homologs,budget,crop_size,expected_v",
    [
        ("v2_query_only_under", -1, 6, 12, 2),
        ("v4_under_budget", 2, 6, 12, 4),
        ("v6_exact_budget", 4, 6, 12, 6),
        ("v7_budget_plus_one", 5, 6, 12, 7),
        ("v16_deep_overbudget", 14, 6, 20, 16),
    ],
)
def test_boundary_depths_padding_order_and_bijection_oracle(
    case_name: str, num_homologs: int, budget: int, crop_size: int, expected_v: int
) -> None:
    prep_af3 = _prepare_single_chain(
        num_homologs=num_homologs, msa_sampling="af3", num_msa=budget, msa_crop_size=crop_size, root_seed=29
    )
    prep_fix = _prepare_single_chain(
        num_homologs=num_homologs, msa_sampling="fixed", num_msa=budget, msa_crop_size=crop_size, root_seed=29
    )
    m_af3 = prep_af3.state_statics["s0"].background_msa
    m_fix = prep_fix.state_statics["s0"].background_msa

    # Original AF3 mode keeps optional fixed-selection fields as default None.
    assert m_af3.msa_sampling == "af3"
    assert m_af3.selected_row_indices is None
    assert m_af3.msa_selection_digest is None
    assert int(m_af3.num_alignments) == expected_v

    K = min(expected_v, budget)
    assert m_fix.msa_sampling == "fixed"
    assert m_fix.msa_bucket == budget
    assert m_fix.msa_budget == budget
    assert m_fix.source_num_alignments == expected_v
    assert int(m_fix.num_alignments) == K
    assert m_fix.selected_row_indices is not None
    idx = np.asarray(m_fix.selected_row_indices)
    assert idx.dtype == np.int32 and idx.shape == (K,)
    assert not idx.flags.writeable
    with pytest.raises(ValueError):
        idx[0] = 0

    if expected_v <= budget:
        # Under or at budget: preserve ALL valid rows in exact original merged order.
        np.testing.assert_array_equal(idx, np.arange(expected_v, dtype=np.int32))
    else:
        # Over budget: uniform without replacement over [0, V), zero duplicates.
        assert len(set(idx.tolist())) == budget
        assert int(idx.min()) >= 0 and int(idx.max()) < expected_v

    # Padding must NEVER displace valid rows: [:K] valid, [K:budget] all-False mask.
    row_valid = np.any(np.asarray(m_fix.msa_mask, dtype=bool), axis=-1)
    assert bool(np.all(row_valid[:K])), f"{case_name}: padding displaced a valid row"
    assert not bool(np.any(row_valid[K:])), f"{case_name}: unexpected valid row in trailing padding"
    if K < budget:
        assert not bool(np.any(np.asarray(m_fix.static_rows)[K:]))
        assert not bool(np.any(np.asarray(m_fix.deletion_matrix)[K:]))
        assert not bool(np.any(np.asarray(m_fix.is_query_cell)[K:]))

    # Independent bijection oracle against unmodified AF3 merged arrays.
    for field in ("static_rows", "msa_mask", "deletion_matrix", "is_query_cell"):
        arr_af3 = np.asarray(getattr(m_af3, field))
        arr_fix = np.asarray(getattr(m_fix, field))
        np.testing.assert_array_equal(arr_fix[:K], arr_af3[idx], err_msg=f"{case_name}:{field}")

    # Column-level raw profile/deletion stats must be bit-identical between af3 and fixed.
    for col_field in ("static_homolog_profile_counts", "effective_unpaired_depth", "static_deletion_mean"):
        np.testing.assert_array_equal(
            np.asarray(getattr(m_fix, col_field)),
            np.asarray(getattr(m_af3, col_field)),
            err_msg=f"{case_name}:{col_field}",
        )


def test_boundary_v1_paired_dedup_single_row() -> None:
    """V=1 boundary via 2-chain query-only pairing+dedup: single valid row preserved with trailing pad."""
    spec_kw = dict(
        states=[
            StateInputSpec(
                state_id="s_v1",
                chains=[
                    ProteinChainInput(chain_id="A", business_entity_id="A", sequence="ACDEFG"),
                    ProteinChainInput(chain_id="B", business_entity_id="B", sequence="GHIKLM"),
                ],
                design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="B", residue_indices=(0, 1))],
                token_buckets=(16,),
                msa_crop_size=8,
                need_msa_pairing=True,
                resolve_msa_overlaps=True,
            )
        ],
        design_vars={"v0": 2},
        precision_policy=PrecisionPolicy.fp32_verification(),
        root_seed=5,
        msa_num_msa=4,
    )
    m_af3 = InputPrepare().prepare(ProblemInputSpec(msa_sampling="af3", **spec_kw)).state_statics["s_v1"].background_msa
    m_fix = InputPrepare().prepare(ProblemInputSpec(msa_sampling="fixed", **spec_kw)).state_statics["s_v1"].background_msa
    assert int(m_af3.num_alignments) == 1
    assert m_fix.source_num_alignments == 1 and int(m_fix.num_alignments) == 1
    np.testing.assert_array_equal(np.asarray(m_fix.selected_row_indices), np.array([0], dtype=np.int32))
    assert bool(np.all(np.asarray(m_fix.msa_mask)[0, :12]))
    assert not bool(np.any(np.asarray(m_fix.msa_mask)[1:, :]))


# ---------------------------------------------------------------------------
# 2. Seed/state determinism, multistate independence & uniform without replacement
# ---------------------------------------------------------------------------

def test_seed_state_determinism_multistate_independence_and_uniformity() -> None:
    a3m = _make_unique_a3m("ACDEFG", 16)  # V=18 merged rows
    s_a = StateInputSpec(
        state_id="state_a",
        chains=[ProteinChainInput(chain_id="A", sequence="ACDEFG", unpaired_msa=a3m)],
        design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1), chain_id="A", residue_indices=(1, 2))],
        token_buckets=(8,),
        msa_crop_size=20,
    )
    s_b = dataclasses.replace(s_a, state_id="state_b")

    p_ab_1 = InputPrepare().prepare(
        ProblemInputSpec(states=[s_a, s_b], design_vars={"v0": 2}, root_seed=42, msa_sampling="fixed", msa_num_msa=5)
    )
    p_ab_2 = InputPrepare().prepare(
        ProblemInputSpec(states=[s_a, s_b], design_vars={"v0": 2}, root_seed=42, msa_sampling="fixed", msa_num_msa=5)
    )
    p_ba = InputPrepare().prepare(
        ProblemInputSpec(states=[s_b, s_a], design_vars={"v0": 2}, root_seed=42, msa_sampling="fixed", msa_num_msa=5)
    )
    p_a_only = InputPrepare().prepare(
        ProblemInputSpec(states=[s_a], design_vars={"v0": 2}, root_seed=42, msa_sampling="fixed", msa_num_msa=5)
    )
    p_other_seed = InputPrepare().prepare(
        ProblemInputSpec(states=[s_a], design_vars={"v0": 2}, root_seed=43, msa_sampling="fixed", msa_num_msa=5)
    )

    ma1 = p_ab_1.state_statics["state_a"].background_msa
    ma2 = p_ab_2.state_statics["state_a"].background_msa
    mb1 = p_ab_1.state_statics["state_b"].background_msa
    ma_ba = p_ba.state_statics["state_a"].background_msa
    ma_solo = p_a_only.state_statics["state_a"].background_msa
    ma_s43 = p_other_seed.state_statics["state_a"].background_msa

    # Same (root_seed, state_id) reproducible and invariant to sibling ordering/presence.
    for other in (ma2, ma_ba, ma_solo):
        np.testing.assert_array_equal(np.asarray(ma1.selected_row_indices), np.asarray(other.selected_row_indices))
        assert ma1.msa_selection_seed == other.msa_selection_seed
        assert ma1.msa_selection_digest == other.msa_selection_digest
        assert ma1.msa_digest == other.msa_digest

    # Independent seed oracle check (explicit canonical JSON bytes -> single SHA-256[:8] big-endian).
    expected_seed_a = int.from_bytes(
        hashlib.sha256(
            b'{"derivation":"sha256_pcg64_fixed_msa_v1","root_seed":42,"state_id":"state_a"}'
        ).digest()[:8],
        "big",
    )
    assert ma1.msa_selection_seed == expected_seed_a
    assert derive_fixed_msa_seed(42, "state_a") == expected_seed_a
    # Distinct states with identical MSAs get distinct selections; different root_seed changes selection.
    assert ma1.msa_selection_seed != mb1.msa_selection_seed
    assert not np.array_equal(np.asarray(ma1.selected_row_indices), np.asarray(mb1.selected_row_indices))
    assert not np.array_equal(np.asarray(ma1.selected_row_indices), np.asarray(ma_s43.selected_row_indices))

    # Uniform without-replacement & non-forced-query-pinning across 300 deterministic seeds (V=10, B=4).
    counts = np.zeros(10, dtype=np.int64)
    non_sorted = 0
    for seed in range(300):
        draw = select_fixed_msa_row_indices(10, 4, root_seed=seed, state_id="uniform_s")
        assert draw.shape == (4,) and draw.dtype == np.int32 and not draw.flags.writeable
        assert len(set(draw.tolist())) == 4
        counts[draw] += 1
        if not np.all(draw[:-1] < draw[1:]):
            non_sorted += 1
    freqs = counts / 300.0
    # Expected marginal frequency = 0.40, std = 0.0283; [0.25, 0.55] is >5 sigma.
    assert bool(np.all((freqs >= 0.25) & (freqs <= 0.55))), f"Non-uniform frequencies: {freqs}"
    assert 0 < counts[0] < 300, f"Query row 0 must NOT be force-pinned when V > B (count={counts[0]})"
    assert non_sorted > 200, f"Expected shuffled selection order across seeds, non_sorted={non_sorted}/300"


# ---------------------------------------------------------------------------
# 3. Multi-chain pairing, partial mask zero-leakage & dynamic Query/profile
# ---------------------------------------------------------------------------

def test_multichain_paired_masked_zero_leakage_and_dynamic_query_profile() -> None:
    seq_a, seq_b = "ACDEFG", "GHIKLM"
    u_a = _make_unique_a3m(seq_a, 6)
    p_a = ">q\nACDEFG\n" + "\n".join(
        f">sp|P{i:05d}|A{i}_SP{i}\n{_AA[(i+2)%20]}CDEFG" for i in range(4)
    ) + "\n"
    # Include an identical-to-query homolog on chain B plus lowercase insertions.
    u_b = (
        f">q\n{seq_b}\n"
        f">hom_ident\n{seq_b}\n"
        + "\n".join(f">hb{i}\nG{'a'*(i%3+1)}H{_AA[(i+4)%20]}KLM" for i in range(6))
        + "\n"
    )
    p_b = ">q\nGHIKLM\n" + "\n".join(
        f">sp|Q{i:05d}|B{i}_SP{i}\nGHIKL{_AA[(i+6)%20]}" for i in range(4)
    ) + "\n"

    # Mutate masked columns (indices 0, 1 of chain B) in all non-query rows for zero-leakage check.
    def _perturb_cols(a3m_text: str, cols: tuple[int, ...], repl: str) -> str:
        out = []
        lines = a3m_text.strip().splitlines()
        for k in range(0, len(lines), 2):
            hdr, seq = lines[k], lines[k + 1]
            if k == 0:
                out.extend([hdr, seq])
                continue
            upper_idx = 0
            buf = []
            for ch in seq:
                if ch.islower():
                    # Perturb insertion right before masked col too
                    buf.append(ch if upper_idx not in cols else "zz")
                else:
                    buf.append(repl if upper_idx in cols else ch)
                    upper_idx += 1
            out.extend([hdr, "".join(buf)])
        return "\n".join(out) + "\n"

    def _build(u_b_in: str, p_b_in: str, mode: str, root_seed: int):
        return InputPrepare().prepare(
            ProblemInputSpec(
                states=[
                    StateInputSpec(
                        state_id="hetero",
                        chains=[
                            ProteinChainInput(chain_id="A", business_entity_id="A", sequence=seq_a, unpaired_msa=u_a, paired_msa=p_a),
                            ProteinChainInput(
                                chain_id="B",
                                business_entity_id="B",
                                sequence=seq_b,
                                unpaired_msa=u_b_in,
                                paired_msa=p_b_in,
                                homolog_site_mask=(False, False, True, True, True, True),
                            ),
                            LigandChainInput(chain_id="L", business_entity_id="L", ligand_spec=LigandSpec(kind="ccd", ccd_ids=("EDO",))),
                        ],
                        design_bindings=[DesignBinding(var_id="v0", var_indices=(0, 1, 2), chain_id="B", residue_indices=(0, 2, 4))],
                        token_buckets=(24,),
                        msa_crop_size=16,
                    )
                ],
                design_vars={"v0": 3},
                precision_policy=PrecisionPolicy.fp32_verification(),
                root_seed=root_seed,
                msa_sampling=mode,  # type: ignore[arg-type]
                msa_num_msa=6,
            )
        )

    prep_base = _build(u_b, p_b, "fixed", root_seed=11)
    prep_masked_mut = _build(_perturb_cols(u_b, (0, 1), "W"), _perturb_cols(p_b, (0, 1), "W"), "fixed", root_seed=11)
    prep_unmasked_mut = _build(_perturb_cols(u_b, (3,), "W"), p_b, "fixed", root_seed=11)
    prep_af3 = _build(u_b, p_b, "af3", root_seed=11)

    mb = prep_base.state_statics["hetero"].background_msa
    mm = prep_masked_mut.state_statics["hetero"].background_msa
    mu = prep_unmasked_mut.state_statics["hetero"].background_msa
    ma = prep_af3.state_statics["hetero"].background_msa

    # Zero-leakage on masked columns in fixed mode + positive control on unmasked column.
    assert mb.msa_digest == mm.msa_digest
    assert mb.msa_selection_digest == mm.msa_selection_digest
    assert mb.msa_digest != mu.msa_digest
    # Column stats match af3 bit-for-bit.
    np.testing.assert_array_equal(np.asarray(mb.static_homolog_profile_counts), np.asarray(ma.static_homolog_profile_counts))
    np.testing.assert_array_equal(np.asarray(mb.effective_unpaired_depth), np.asarray(ma.effective_unpaired_depth))
    np.testing.assert_array_equal(np.asarray(mb.static_deletion_mean), np.asarray(ma.static_deletion_mean))
    # Identical-to-query homolog must NOT be tagged as query cell; ligand column never query cell.
    qcell = np.asarray(mb.is_query_cell)
    assert not bool(np.any(qcell[:, 12:]))  # ligand tokens start at index 12

    # Dynamic Query & Profile across steps when DesignVars change.
    v0 = prep_base.init_vars
    v1 = {"v0": v0["v0"] + jnp.linspace(-1.5, 1.5, 60, dtype=jnp.float32).reshape(3, 20)}
    f0, _, _ = _assemble_step(prep_base, "hetero", v0)
    f1, _, _ = _assemble_step(prep_base, "hetero", v1)
    # Background MSA rows stay identical across steps; editable query & profile update dynamically.
    np.testing.assert_array_equal(np.asarray(f0.msa_static_rows), np.asarray(f1.msa_static_rows))
    np.testing.assert_array_equal(np.asarray(f0.deletion_matrix), np.asarray(f1.deletion_matrix))
    edit_tok = np.asarray(f0.editable_token_mask, dtype=bool)
    fixed_tok = np.asarray(f0.token_mask, dtype=bool) & (~edit_tok)
    assert float(jnp.max(jnp.abs(f0.profile[edit_tok] - f1.profile[edit_tok]))) > 1e-3
    assert float(jnp.max(jnp.abs(f0.msa_query_seq_32[edit_tok] - f1.msa_query_seq_32[edit_tok]))) > 1e-3
    np.testing.assert_array_equal(np.asarray(f0.profile[fixed_tok]), np.asarray(f1.profile[fixed_tok]))


# ---------------------------------------------------------------------------
# 4. REAL Production _DifferentiableEvoformer._embed_process_msa on CPU
# ---------------------------------------------------------------------------

def _tiny_evo_and_global_cfg(num_msa: int = 4):
    evo_cfg = af3_evo.Evoformer.Config(num_msa=num_msa, msa_channel=8, pair_channel=8, seq_channel=8)
    evo_cfg.msa_stack.num_layer = 1
    for f in dataclasses.fields(evo_cfg.msa_stack):
        sub = getattr(evo_cfg.msa_stack, f.name)
        if hasattr(sub, "num_intermediate_factor"):
            sub.num_intermediate_factor = 1
        if hasattr(sub, "num_intermediate_channel"):
            sub.num_intermediate_channel = 8
        if hasattr(sub, "num_head"):
            sub.num_head = 2
        if hasattr(sub, "num_outer_channel"):
            sub.num_outer_channel = 4
    _set_use_glu_kernel_recursive(evo_cfg, False)
    global_cfg = af3_mc.GlobalConfig(bfloat16="none", flash_attention_implementation="xla")
    return evo_cfg, global_cfg


def test_real_evoformer_msa_entrypoint_af3_regression_fixed_invariance_and_grads() -> None:
    """Directly exercises production `_DifferentiableEvoformer._embed_process_msa` on CPU."""
    if not absl_flags.FLAGS.is_parsed():
        absl_flags.FLAGS(["pytest"], known_only=True)
    num_msa = 4
    evo_cfg, global_cfg = _tiny_evo_and_global_cfg(num_msa=num_msa)

    # Prepare over-budget V=10 (1 query + 8 homologs + unpaired merge -> 10 valid rows) > num_msa=4.
    prep_af3 = _prepare_single_chain(num_homologs=8, msa_sampling="af3", num_msa=num_msa, msa_crop_size=12, root_seed=0)
    # Find one seed that includes query row and one seed that omits query row (proving non-pinning!).
    seed_with_q, seed_no_q = None, None
    for s in range(64):
        cand = _prepare_single_chain(num_homologs=8, msa_sampling="fixed", num_msa=num_msa, msa_crop_size=12, root_seed=s)
        has_q = bool(np.any(np.asarray(cand.state_statics["s0"].background_msa.is_query_cell)))
        if has_q and seed_with_q is None:
            seed_with_q = (s, cand)
        elif (not has_q) and seed_no_q is None:
            seed_no_q = (s, cand)
        if seed_with_q is not None and seed_no_q is not None:
            break
    assert seed_with_q is not None and seed_no_q is not None

    feats_af3, _, _ = _assemble_step(prep_af3, "s0")
    feats_fix_q, _, _ = _assemble_step(seed_with_q[1], "s0")
    feats_fix_noq, _, _ = _assemble_step(seed_no_q[1], "s0")
    diff_af3, aux_af3, _ = pack_step_features(feats_af3)
    diff_fq, aux_fq, _ = pack_step_features(feats_fix_q)
    diff_fnoq, aux_fnoq, _ = pack_step_features(feats_fix_noq)

    T = int(diff_af3.msa_query_seq_32.shape[0])
    pair_init = jnp.zeros((T, T, 8), dtype=jnp.float32)
    pair_mask = jnp.ones((T, T), dtype=jnp.float32)
    target_feat = jnp.concatenate([diff_fq.aatype_feat[:, :8], diff_fq.profile[:, :8]], axis=-1)

    def _make_tr(mode: str, msa_query_grad: bool = True, recycles: int = 0, remat: bool = False):
        def _fn(aux_in, q_in, tf_in, key_in):
            mod = _DifferentiableEvoformer(
                evo_cfg, global_cfg, msa_query_grad=msa_query_grad, remat_pairformer=False, msa_sampling=mode
            )
            if recycles == 0:
                return mod._embed_process_msa(aux_in, q_in, pair_init, pair_mask, key_in, tf_in)

            def _body(carry, _):
                p_c, k_c = carry
                k_next, subk = jax.random.split(k_c)
                p_next, k_after = mod._embed_process_msa(aux_in, q_in, p_c, pair_mask, subk, tf_in)
                return (p_next, k_next), k_after

            step_fn = hk.remat(_body) if remat else _body
            (p_final, k_final), rec_keys = hk.scan(step_fn, (pair_init, key_in), xs=None, length=recycles + 1)
            return p_final, (k_final, rec_keys)

        return hk.transform(_fn)

    tr_af3 = _make_tr("af3")
    tr_fix = _make_tr("fixed")
    tr_fix_nograd = _make_tr("fixed", msa_query_grad=False)
    tr_fix_rec = _make_tr("fixed", recycles=2, remat=False)
    tr_fix_rec_remat = _make_tr("fixed", recycles=2, remat=True)

    params = tr_af3.init(jax.random.PRNGKey(0), aux_af3, diff_af3.msa_query_seq_32, target_feat, jax.random.PRNGKey(0))
    # Perturb zero-initialized output projections so logits/grads are strongly non-trivial.
    params = jax.tree_util.tree_map(
        lambda x: x + 0.08 * jnp.sin(jnp.arange(x.size, dtype=jnp.float32).reshape(x.shape) + 0.3), params
    )

    # (A) Original "af3" bit-exact regression oracle + RNG split preservation.
    for key_seed in (1, 2):
        k_in = jax.random.PRNGKey(key_seed)
        out_af3, next_k_af3 = tr_af3.apply(params, jax.random.PRNGKey(0), aux_af3, diff_af3.msa_query_seq_32, target_feat, k_in)
        exp_next_k, sample_key = jax.random.split(k_in)
        np.testing.assert_array_equal(np.asarray(jax.random.key_data(next_k_af3)), np.asarray(jax.random.key_data(exp_next_k)))
        logits_oracle = (jnp.clip(jnp.sum(aux_af3.msa_mask, axis=-1), 0.0, 1.0) - 1.0) * 1e6
        trunc_idx = af3_featurization.gumbel_argsort_sample_idx(sample_key, logits_oracle)[:num_msa]
        aux_oracle = dataclasses.replace(
            aux_af3,
            msa_static_rows=aux_af3.msa_static_rows[trunc_idx],
            deletion_matrix=aux_af3.deletion_matrix[trunc_idx],
            msa_mask=aux_af3.msa_mask[trunc_idx],
            is_query_cell=aux_af3.is_query_cell[trunc_idx],
        )
        out_oracle, _ = tr_fix.apply(params, jax.random.PRNGKey(0), aux_oracle, diff_af3.msa_query_seq_32, target_feat, jax.random.PRNGKey(999))
        np.testing.assert_allclose(np.asarray(out_af3), np.asarray(out_oracle), atol=1e-6, rtol=1e-6)

    # Positive control: "af3" output varies across distinct keys when V > B.
    out_a1, _ = tr_af3.apply(params, jax.random.PRNGKey(0), aux_af3, diff_af3.msa_query_seq_32, target_feat, jax.random.PRNGKey(1))
    out_a2, _ = tr_af3.apply(params, jax.random.PRNGKey(0), aux_af3, diff_af3.msa_query_seq_32, target_feat, jax.random.PRNGKey(2))
    assert float(jnp.max(jnp.abs(out_a1 - out_a2))) > 1e-2

    # (B) "fixed" mode forward + reverse-mode grad invariance across RNG keys + non-MSA RNG preservation.
    probe_rng = np.random.default_rng(77)
    probe_w = jnp.asarray(probe_rng.normal(0.0, 0.1, size=(T, T, 8)), dtype=jnp.float32)
    probe_w = probe_w - jnp.mean(probe_w)

    def _out_fix(q_in, tf_in, aux_in, k_in, tr_obj=tr_fix):
        out, _ = tr_obj.apply(params, jax.random.PRNGKey(0), aux_in, q_in, tf_in, k_in)
        return out

    def _loss_fix(q_in, tf_in, aux_in, k_in, tr_obj=tr_fix):
        return jnp.sum(_out_fix(q_in, tf_in, aux_in, k_in, tr_obj) * probe_w)

    vg_fn = jax.jit(lambda q, tf, k: jax.value_and_grad(_loss_fix, argnums=(0, 1))(q, tf, aux_fq, k))
    fwd_out_jit = jax.jit(lambda q, tf: _out_fix(q, tf, aux_fq, jax.random.PRNGKey(11)))
    v1, (gq1, gtf1) = vg_fn(diff_fq.msa_query_seq_32, target_feat, jax.random.PRNGKey(11))
    v2, (gq2, gtf2) = vg_fn(diff_fq.msa_query_seq_32, target_feat, jax.random.PRNGKey(777))
    assert float(jnp.abs(v1 - v2)) == 0.0
    np.testing.assert_array_equal(np.asarray(gq1), np.asarray(gq2))
    np.testing.assert_array_equal(np.asarray(gtf1), np.asarray(gtf2))

    # Editable tokens get non-zero query grad; fixed/padded tokens get exact 0.0.
    edit_mask = np.asarray(aux_fq.editable_token_mask, dtype=bool)
    assert float(jnp.linalg.norm(gq1[edit_mask])) > 1e-3
    assert float(jnp.max(jnp.abs(gq1[~edit_mask]))) == 0.0
    # msa_query_grad=False zeroes query grad while preserving target_feat/profile grad.
    _, (gq_off, gtf_off) = jax.value_and_grad(lambda q, tf: _loss_fix(q, tf, aux_fq, jax.random.PRNGKey(11), tr_fix_nograd), argnums=(0, 1))(
        diff_fq.msa_query_seq_32, target_feat
    )
    assert float(jnp.max(jnp.abs(gq_off))) == 0.0
    assert float(jnp.linalg.norm(gtf_off)) > 1e-3

    # Query-omitted seed (V > B, query row not sampled): query grad is 0.0 while target_feat/profile grad > 0.
    _, (gq_noq, gtf_noq) = jax.value_and_grad(lambda q, tf: _loss_fix(q, tf, aux_fnoq, jax.random.PRNGKey(11)), argnums=(0, 1))(
        diff_fnoq.msa_query_seq_32, target_feat
    )
    assert float(jnp.max(jnp.abs(gq_noq))) == 0.0
    assert float(jnp.linalg.norm(gtf_noq)) > 1e-3

    # (C) Independent central FD oracle (subtract outputs in host FP64 before inner product with probe_w).
    rng_np = np.random.default_rng(1234)
    dq = jnp.asarray(rng_np.normal(size=diff_fq.msa_query_seq_32.shape), dtype=jnp.float32) * aux_fq.editable_token_mask[:, None]
    dq = dq / jnp.linalg.norm(dq)
    dtf = jnp.asarray(rng_np.normal(size=target_feat.shape), dtype=jnp.float32)
    dtf = dtf / jnp.linalg.norm(dtf)
    probe_f64 = np.asarray(probe_w, dtype=np.float64)
    vjp_dot = float(np.sum(np.asarray(gq1, dtype=np.float64) * np.asarray(dq, dtype=np.float64)) + np.sum(np.asarray(gtf1, dtype=np.float64) * np.asarray(dtf, dtype=np.float64)))
    for h in (3e-3, 1e-3):
        op = np.asarray(fwd_out_jit(diff_fq.msa_query_seq_32 + h * dq, target_feat + h * dtf), dtype=np.float64)
        om = np.asarray(fwd_out_jit(diff_fq.msa_query_seq_32 - h * dq, target_feat - h * dtf), dtype=np.float64)
        fd_val = float(np.sum((op - om) * probe_f64) / (2.0 * h))
        np.testing.assert_allclose(vjp_dot, fd_val, atol=2e-3, rtol=2e-3)
    # Dynamic query perturbation changes output in fixed mode.
    v_pert = float(np.sum(np.asarray(fwd_out_jit(diff_fq.msa_query_seq_32 + 0.5 * dq, target_feat), dtype=np.float64) * probe_f64))
    assert abs(v_pert - float(v1)) > 1e-3

    # (D) Multi-recycle (recycles=2) remat=True vs remat=False parity + external RNG NOT frozen.
    def _rec_loss(tr_obj, q_in, tf_in, k_in):
        out, _ = tr_obj.apply(params, jax.random.PRNGKey(0), aux_fq, q_in, tf_in, k_in)
        return jnp.sum(out * probe_w)

    vr0, (gqr0, gtfr0) = jax.value_and_grad(lambda q, tf: _rec_loss(tr_fix_rec, q, tf, jax.random.PRNGKey(5)), argnums=(0, 1))(
        diff_fq.msa_query_seq_32, target_feat
    )
    vr1, (gqr1, gtfr1) = jax.value_and_grad(lambda q, tf: _rec_loss(tr_fix_rec_remat, q, tf, jax.random.PRNGKey(99)), argnums=(0, 1))(
        diff_fq.msa_query_seq_32, target_feat
    )
    np.testing.assert_allclose(float(vr0), float(vr1), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(gqr0), np.asarray(gqr1), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(gtfr0), np.asarray(gtfr1), atol=1e-4, rtol=1e-4)

    # External recycle/template RNG keys must remain distinct across recycles and distinct input keys.
    _, (_, rec_keys_a) = tr_fix_rec.apply(params, jax.random.PRNGKey(0), aux_fq, diff_fq.msa_query_seq_32, target_feat, jax.random.PRNGKey(5))
    _, (_, rec_keys_b) = tr_fix_rec.apply(params, jax.random.PRNGKey(0), aux_fq, diff_fq.msa_query_seq_32, target_feat, jax.random.PRNGKey(99))
    rk_a = np.asarray(jax.random.key_data(rec_keys_a))
    rk_b = np.asarray(jax.random.key_data(rec_keys_b))
    assert not np.array_equal(rk_a[0], rk_a[1]), "Recycle keys collapsed inside fixed mode!"
    assert not np.array_equal(rk_a, rk_b), "External RNG frozen across input keys in fixed mode!"


# ---------------------------------------------------------------------------
# 5. AF3Adapter guards & Tier 1b compile-key isolation (no af3.bin needed)
# ---------------------------------------------------------------------------

def test_af3_adapter_guards_and_compile_key_isolation() -> None:
    policy = PrecisionPolicy.fp32_verification()
    fake_loaded = LoadedAF3Params(
        params={},
        scope_count=173,
        tensor_count=0,
        dtype_histogram={},
        identifier_hex="00",
        weights_digest="w_test",
        model_digest="m_test",
        precision_policy=policy,
    )
    with pytest.raises(ValueError):
        AF3Adapter(fake_loaded, num_msa=4, msa_sampling="invalid")  # type: ignore[arg-type]

    ad_af3 = AF3Adapter(fake_loaded, num_msa=4, msa_sampling="af3")
    ad_fix = AF3Adapter(fake_loaded, num_msa=4, msa_sampling="fixed")

    prep_af3 = _prepare_single_chain(num_homologs=6, msa_sampling="af3", num_msa=4, msa_crop_size=10, root_seed=1)
    prep_f1 = _prepare_single_chain(num_homologs=6, msa_sampling="fixed", num_msa=4, msa_crop_size=10, root_seed=1)
    prep_f2 = _prepare_single_chain(num_homologs=6, msa_sampling="fixed", num_msa=4, msa_crop_size=10, root_seed=2)
    f_af3, am_af3, id_af3 = _assemble_step(prep_af3, "s0")
    f_f1, am_f1, id_f1 = _assemble_step(prep_f1, "s0")
    f_f2, am_f2, _ = _assemble_step(prep_f2, "s0")

    # Cross-mode mismatch rejected before JIT compilation.
    with pytest.raises(ValueError, match="msa_sampling"):
        ad_af3.forward(f_f1, am_f1, id_f1, recycles=0, rng_key=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="msa_sampling"):
        ad_fix.forward(f_af3, am_af3, id_af3, recycles=0, rng_key=jax.random.PRNGKey(0))

    # Tier 1b compile key includes msa_sampling, never includes msa_selection_digest.
    k_fix1 = ad_fix._compile_key(f_f1, am_f1, 0, "full", False)
    k_fix2 = ad_fix._compile_key(f_f2, am_f2, 0, "full", False)
    k_af3 = ad_af3._compile_key(dataclasses.replace(f_f1, msa_sampling="af3"), am_f1, 0, "full", False)
    assert f_f1.msa_selection_digest != f_f2.msa_selection_digest
    assert k_fix1 == k_fix2, "msa_selection_digest leaked into Tier 1b compile key!"
    assert k_fix1 != k_af3, "msa_sampling missing from Tier 1b compile key!"


# ---------------------------------------------------------------------------
# 6. Config schema, defaults, invalid matrix, merged constraint & import isolation
# ---------------------------------------------------------------------------

def test_config_schema_defaults_merged_constraint_invalid_matrix_and_import_isolation(tmp_path: Path) -> None:
    # Pure-stdlib import isolation (no jax / numpy / alphafold3).
    env = dict(os.environ, PYTHONPATH=str(SRC_DIR))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, hallucination_lab.contracts, hallucination_lab.config; "
            "bad=[m for m in ('jax','numpy','alphafold3') if m in sys.modules]; "
            "assert not bad, bad",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr

    assert "model.msa_sampling" in CONFIG_SCHEMA
    assert CONFIG_SCHEMA["model.msa_sampling"].default == "af3"
    assert RunConfig().msa_sampling == "af3"
    assert RunConfig(msa_sampling="fixed").msa_sampling == "fixed"
    with pytest.raises(HallucinationLabError) as exc_rc:
        RunConfig(msa_sampling="bogus")  # type: ignore[arg-type]
    assert exc_rc.value.diagnostic.code == ErrorCode.CONFIG

    # Default omitted -> "af3" from default; TOML vs mapping vs override parity.
    base_cfg = make_compact_single_state_config(total_steps=2)
    base_cfg["model"]["num_msa"] = 8
    base_cfg["problem"]["states"][0]["msa_crop_size"] = 8  # exact boundary == num_msa
    r_def = resolve_config(config=base_cfg)
    assert r_def.effective["model"]["msa_sampling"] == "af3"
    assert r_def.sources["model.msa_sampling"] == "default"

    cfg_fixed = copy.deepcopy(base_cfg)
    cfg_fixed["model"]["msa_sampling"] = "fixed"
    toml_path = write_toml_config(tmp_path / "fixed.toml", cfg_fixed)
    r_toml = resolve_config(config_path=toml_path)
    r_map = resolve_config(config=cfg_fixed)
    r_ovr = resolve_config(config=base_cfg, overrides={"model": {"msa_sampling": "fixed"}})
    assert r_toml.effective["model"]["msa_sampling"] == "fixed"
    assert r_ovr.sources["model.msa_sampling"] == "override"
    assert r_toml.config_digest == r_map.config_digest == r_ovr.config_digest

    # Merged constraint in fixed mode: msa_crop_size == num_msa - 1 MUST fail with ErrorCode.CONFIG.
    cfg_bad_crop = copy.deepcopy(cfg_fixed)
    cfg_bad_crop["problem"]["states"][0]["msa_crop_size"] = 7
    with pytest.raises(HallucinationLabError) as exc_crop:
        resolve_config(config=cfg_bad_crop)
    assert exc_crop.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_crop.value.diagnostic.phase == "config.merged"
    assert exc_crop.value.diagnostic.field == "problem.states[0].msa_crop_size"

    # Invalid values matrix in both base and overrides + raw base error not masked by valid override.
    for bad_val in ("random", "", "FIXED", "Fixed", "af3 ", 123, True, None, ["fixed"], {}):
        bad_cfg = copy.deepcopy(base_cfg)
        bad_cfg["model"]["msa_sampling"] = bad_val
        with pytest.raises(HallucinationLabError) as exc_b:
            resolve_config(config=bad_cfg)
        assert exc_b.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_b.value.diagnostic.field == "model.msa_sampling"
        assert_diagnostic_redacted(
            {"code": exc_b.value.diagnostic.code.value, "phase": exc_b.value.diagnostic.phase, "field": exc_b.value.diagnostic.field, "message": exc_b.value.diagnostic.message, "impact": exc_b.value.diagnostic.impact},
            forbidden_substrings=("random",) if bad_val == "random" else (),
        )
        # Valid override must NEVER mask invalid base value.
        with pytest.raises(HallucinationLabError) as exc_unmasked:
            resolve_config(config=bad_cfg, overrides={"model": {"msa_sampling": "fixed"}})
        assert exc_unmasked.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_unmasked.value.diagnostic.field == "model.msa_sampling"

        with pytest.raises(HallucinationLabError) as exc_o:
            resolve_config(config=base_cfg, overrides={"model": {"msa_sampling": bad_val}})
        assert exc_o.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_o.value.diagnostic.field == "model.msa_sampling"


def test_run_config_optional_num_msa_validation() -> None:
    """Contract §1: M3 typed RunConfig supports optional num_msa: int | None = None."""
    rc = RunConfig(msa_sampling="fixed", num_msa=8)
    assert rc.msa_sampling == "fixed" and rc.num_msa == 8
    with pytest.raises(HallucinationLabError) as exc:
        RunConfig(msa_sampling="fixed", num_msa=0)
    assert exc.value.diagnostic.code == ErrorCode.CONFIG


def test_validate_adapter_msa_explicit_af3_num_msa_and_legacy_compat() -> None:
    """Explicitly declared msa_sampling adapters must match explicit expected num_msa in both af3 and fixed modes."""
    from types import SimpleNamespace
    from hallucination_lab.core.loss import validate_adapter_msa_config, validate_adapter_msa_sampling

    prep_af3 = _prepare_single_chain(num_homologs=10, msa_sampling="af3", num_msa=8, msa_crop_size=16, root_seed=42)
    prep_fix = _prepare_single_chain(num_homologs=10, msa_sampling="fixed", num_msa=8, msa_crop_size=16, root_seed=42)

    # Explicit af3 adapter with mismatched num_msa is rejected upfront when expected_num_msa is explicit.
    ad_af3_16 = SimpleNamespace(msa_sampling="af3", num_msa=16)
    with pytest.raises(HallucinationLabError) as exc_cfg:
        validate_adapter_msa_config(ad_af3_16, expected_msa_sampling="af3", expected_num_msa=8, phase="api.run")
    assert exc_cfg.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_cfg.value.diagnostic.field == "adapter.num_msa"

    with pytest.raises(HallucinationLabError) as exc_samp:
        validate_adapter_msa_sampling(prep_af3, ad_af3_16, expected_msa_sampling="af3", expected_num_msa=8, phase="api.check")
    assert exc_samp.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_samp.value.diagnostic.field == "adapter.num_msa"

    # Matching budget, omitted expected_num_msa, omitted adapter.num_msa, and legacy adapter (no msa_sampling) all pass under af3.
    validate_adapter_msa_sampling(prep_af3, SimpleNamespace(msa_sampling="af3", num_msa=8), expected_msa_sampling="af3", expected_num_msa=8)
    validate_adapter_msa_sampling(prep_af3, ad_af3_16, expected_msa_sampling="af3", expected_num_msa=None)
    validate_adapter_msa_sampling(prep_af3, SimpleNamespace(msa_sampling="af3"), expected_msa_sampling="af3", expected_num_msa=8)
    legacy_ad = SimpleNamespace(num_msa=1024)
    validate_adapter_msa_sampling(prep_af3, legacy_ad, expected_msa_sampling="af3", expected_num_msa=8)

    # Invalid adapter.num_msa rejected as CONTRACT; check_match=False defers mismatch for resume INTEGRITY path.
    with pytest.raises(HallucinationLabError) as exc_bad_num:
        validate_adapter_msa_config(SimpleNamespace(msa_sampling="af3", num_msa=0), expected_msa_sampling="af3", expected_num_msa=8)
    assert exc_bad_num.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_bad_num.value.diagnostic.field == "adapter.num_msa"
    validate_adapter_msa_config(ad_af3_16, expected_msa_sampling="af3", expected_num_msa=8, check_match=False)

    # Fixed mode still rejects legacy adapter without msa_sampling and preserves mismatch_code=INTEGRITY on budget mismatch.
    with pytest.raises(HallucinationLabError) as exc_leg_fix:
        validate_adapter_msa_sampling(prep_fix, legacy_ad, expected_msa_sampling="fixed", expected_num_msa=8)
    assert exc_leg_fix.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_leg_fix.value.diagnostic.field == "adapter.msa_sampling"

    with pytest.raises(HallucinationLabError) as exc_fix_int:
        validate_adapter_msa_sampling(
            prep_fix,
            SimpleNamespace(msa_sampling="fixed", num_msa=16),
            expected_msa_sampling="fixed",
            expected_num_msa=8,
            mismatch_code=ErrorCode.INTEGRITY,
        )
    assert exc_fix_int.value.diagnostic.code == ErrorCode.INTEGRITY
    assert exc_fix_int.value.diagnostic.field == "adapter.num_msa"
