"""T1 unit tests: stdlib-only contracts, zero JAX import, alphabet, immutability/rep_key/bias invariants & core.pytree."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys

import pytest

from hallucination_lab import __version__
from hallucination_lab import contracts
from hallucination_lab.core import alphabet


def test_zero_jax_numpy_af3_on_fresh_import() -> None:
    """Importing top-level package, contracts, core, and core.alphabet MUST NOT import JAX/NumPy/AF3."""
    src_dir = str((Path(__file__).resolve().parents[2] / "src").resolve())
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "import hallucination_lab\n"
        "import hallucination_lab.contracts\n"
        "import hallucination_lab.core\n"
        "import hallucination_lab.core.alphabet\n"
        "forbidden = [m for m in ('jax', 'jaxlib', 'numpy', 'alphafold3', 'haiku', 'tokamax') if m in sys.modules]\n"
        "print(json.dumps({'version': hallucination_lab.__version__, 'forbidden': forbidden}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        env={"PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["version"] == __version__
    assert out["forbidden"] == [], f"Unexpected backend imports: {out['forbidden']}"


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/hallucination_lab/__init__.py",
        "src/hallucination_lab/contracts.py",
        "src/hallucination_lab/core/__init__.py",
        "src/hallucination_lab/core/alphabet.py",
    ],
)
def test_stdlib_only_ast_imports(rel_path: str) -> None:
    """Verify stdlib-only modules import nothing outside Python stdlib."""
    file_path = Path(__file__).resolve().parents[2] / rel_path
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib, f"{rel_path} imports non-stdlib module {root!r}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            root = node.module.split(".")[0]
            assert root in stdlib, f"{rel_path} imports from non-stdlib module {root!r}"


def test_alphabet_canonical_af3_order_and_permutation() -> None:
    assert len(alphabet.AA_ALPHABET_AF3) == 20
    assert alphabet.AA_ALPHABET_AF3 == tuple("ARNDCQEGHILKMFPSTWYV")
    assert alphabet.AF3_NUM_POLYMER_TYPES == 31
    assert alphabet.AF3_MSA_ONEHOT_DIM == 32
    assert alphabet.AF3_UNK_AA_IDX == 20
    assert alphabet.AF3_GAP_IDX == 21
    assert alphabet.alphabet_to_af3_permutation(alphabet.AA_ALPHABET_AF3) == tuple(range(20))

    rev = tuple(reversed(alphabet.AA_ALPHABET_AF3))
    perm = alphabet.alphabet_to_af3_permutation(rev)
    inv = alphabet.af3_to_alphabet_permutation(rev)
    assert perm == tuple(reversed(range(20)))
    assert all(perm[inv[j]] == j for j in range(20))
    assert alphabet.compute_alphabet_digest(rev) != alphabet.AF3_ALPHABET_DIGEST

    P = alphabet.permutation_matrix_to_af3(rev)
    assert len(P) == 20 and all(len(row) == 20 for row in P)
    for i, aa in enumerate(rev):
        mapped = P[i]
        af3_j = alphabet.AF3_AA_TO_INDEX[aa]
        assert mapped[af3_j] == 1.0
        assert sum(mapped) == 1.0

    encoded = alphabet.encode_sequence("ACDEFGHIKLMNPQRSTVWY", rev)
    assert alphabet.decode_sequence(encoded, rev) == "ACDEFGHIKLMNPQRSTVWY"

    with pytest.raises(ValueError, match="Unsupported amino acid"):
        alphabet.encode_sequence("AXA")
    with pytest.raises(ValueError, match="bijection"):
        alphabet.validate_aa_alphabet(tuple("A" * 20))


def test_precision_policy_honest_storage_compute_separation() -> None:
    native = contracts.PrecisionPolicy.native_af3()
    assert native.model_weights_storage_dtype == "native_mixed_bf16_fp32"
    assert native.model_compute_dtype == "bfloat16"
    assert native.policy_digest == native.compute_digest()

    fp32 = contracts.PrecisionPolicy.fp32_verification()
    assert fp32.model_weights_storage_dtype == "float32"
    assert fp32.model_compute_dtype == "float32"
    assert fp32.matmul_precision == "highest"
    assert fp32.flash_attention_implementation == "xla"
    assert fp32.use_glu_kernel is False
    assert fp32.policy_digest != native.policy_digest

    with pytest.raises(ValueError, match="model_weights_storage_dtype='float32'"):
        contracts.PrecisionPolicy(
            model_weights_storage_dtype="native_mixed_bf16_fp32",
            model_compute_dtype="float32",
        )
    with pytest.raises(ValueError, match="policy_digest mismatch"):
        contracts.PrecisionPolicy(policy_digest="deadbeef")


def test_diff_declaration_conservative_aggregation() -> None:
    a = contracts.DiffDeclaration(diff_kind="analytic")
    s = contracts.DiffDeclaration(diff_kind="surrogate", surrogate_sources=("seq_rep_ste",))
    d = contracts.DiffDeclaration(diff_kind="detached", detached_branches=("recycle_prev",))

    assert contracts.aggregate_diff_declarations([a, a]).diff_kind == "analytic"
    agg_s = contracts.aggregate_diff_declarations([a, s])
    assert agg_s.diff_kind == "surrogate"
    assert agg_s.surrogate_sources == ("seq_rep_ste",)
    agg_sd = contracts.aggregate_diff_declarations([a, s, d])
    assert agg_sd.diff_kind == "detached"
    assert agg_sd.surrogate_sources == ("seq_rep_ste",)
    assert agg_sd.detached_branches == ("recycle_prev",)

    with pytest.raises(ValueError):
        contracts.DiffDeclaration(diff_kind="analytic", detached_branches=("x",))


def test_blocker1_digest_rejection_and_immutable_freeze() -> None:
    """Reject forged digests and prevent post-construction Mapping mutation."""
    lig = contracts.LigandSpec(kind="ccd", ccd_ids=("ATP",))
    with pytest.raises(ValueError, match="ligand_digest mismatch"):
        contracts.LigandSpec(kind="ccd", ccd_ids=("ATP",), ligand_digest="bad")

    raw_vars = {"v0": 5, "v1": 8}
    ds = contracts.DesignSpace(
        vars=raw_vars,
        aa_alphabet=alphabet.AA_ALPHABET_AF3,
        alphabet_digest=alphabet.AF3_ALPHABET_DIGEST,
    )
    raw_vars["v0"] = 999
    assert ds.vars["v0"] == 5
    assert ds.verify_digest() == ds.space_digest
    with pytest.raises(TypeError):
        ds.vars["v0"] = 10  # type: ignore[index]
    with pytest.raises(ValueError, match="space_digest mismatch"):
        contracts.DesignSpace(
            vars={"v0": 5},
            aa_alphabet=alphabet.AA_ALPHABET_AF3,
            alphabet_digest=alphabet.AF3_ALPHABET_DIGEST,
            space_digest="forged",
        )

    var_seqs = {"v0": "ACDEF"}
    state_chain_seqs = {"s0": {"A": "ACDEF"}}
    ligand_digests = {"s0": {"B": lig.ligand_digest}}
    cand = contracts.DiscreteCandidate(
        var_seqs=var_seqs,
        state_chain_seqs=state_chain_seqs,
        ligand_digests=ligand_digests,
        alphabet_digest=alphabet.AF3_ALPHABET_DIGEST,
    )
    # Mutating caller dicts MUST NOT affect DiscreteCandidate or its digest.
    var_seqs["v0"] = "WWWWW"
    state_chain_seqs["s0"]["A"] = "WWWWW"
    ligand_digests["s0"]["B"] = "tampered"
    assert cand.var_seqs["v0"] == "ACDEF"
    assert cand.state_chain_seqs["s0"]["A"] == "ACDEF"
    assert cand.ligand_digests["s0"]["B"] == lig.ligand_digest
    assert cand.verify_digest() == cand.seq_digest
    with pytest.raises(TypeError):
        cand.state_chain_seqs["s0"]["A"] = "GGGGG"  # type: ignore[index]
    with pytest.raises(ValueError, match="seq_digest mismatch"):
        contracts.DiscreteCandidate(
            var_seqs={"v0": "ACDEF"},
            state_chain_seqs={"s0": {"A": "ACDEF"}},
            ligand_digests={"s0": {"B": lig.ligand_digest}},
            alphabet_digest=alphabet.AF3_ALPHABET_DIGEST,
            seq_digest="forged",
        )

    hard_ids = {"v0": [0, 4, 3, 6, 13]}
    h0 = contracts.HardDecision(
        step_index=0,
        var_hard_aa_ids=hard_ids,  # type: ignore[arg-type]
        discrete_candidate=cand,
        projection_mode="logits_argmax",
        schedule_digest="s_dig",
        rng_key_digest="k_dig",
    )
    hard_ids["v0"][0] = 19
    assert h0.var_hard_aa_ids["v0"] == (0, 4, 3, 6, 13)
    assert h0.verify_digest() == h0.decision_digest
    with pytest.raises(ValueError, match="decision_digest mismatch"):
        contracts.HardDecision(
            step_index=0,
            var_hard_aa_ids={"v0": (0, 4, 3, 6, 13)},
            discrete_candidate=cand,
            projection_mode="logits_argmax",
            schedule_digest="s_dig",
            rng_key_digest="k_dig",
            decision_digest="forged",
        )

    loss_params = {"weights": {"contact": 1.0}, "nested": [1, 2]}
    proto = contracts.EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=3,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=contracts.PrecisionPolicy.native_af3(),
        loss_id="test_loss",
        loss_version="1.0",
        loss_params=loss_params,
    )
    loss_params["weights"]["contact"] = 999.0
    loss_params["nested"].append(3)
    assert proto.loss_params["weights"]["contact"] == 1.0
    assert proto.loss_params["nested"] == (1, 2)
    assert proto.verify_digest() == proto.eval_protocol_digest
    with pytest.raises(ValueError, match="eval_protocol_digest mismatch"):
        contracts.EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=3,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=contracts.PrecisionPolicy.native_af3(),
            loss_id="test_loss",
            loss_version="1.0",
            eval_protocol_digest="forged",
        )
    # r1a #2: pure-hard eval enforces hard_stop across all 3 channels.
    hard_rep = proto.pure_hard_rep_params()
    assert hard_rep.mode == "hard"
    assert hard_rep.ste_backend == "none"
    assert hard_rep.token_seq_source == "hard_stop"
    assert hard_rep.msa_query_source == "hard_stop"
    assert hard_rep.profile_source == "hard_stop"
    assert hard_rep.msa_query_grad is False and hard_rep.profile_grad is False


def test_blocker2_shared_rep_key_signatures() -> None:
    """Representation.project_hard/apply and Backward.value_and_grad expose rep_key."""
    sig_proj = inspect.signature(contracts.RepresentationProtocol.project_hard)
    sig_apply = inspect.signature(contracts.RepresentationProtocol.apply)
    sig_bwd = inspect.signature(contracts.BackwardProtocol.value_and_grad)
    assert "rep_key" in sig_proj.parameters
    assert "rep_key" in sig_apply.parameters
    assert "rep_key" in sig_bwd.parameters


def test_schedule_closed_interval_and_representation_invariants() -> None:
    rep = contracts.SeqRepresentationParams(mode="soft", soft_weight=1.0, hard_weight=0.0)
    assert rep.bias_placement == "pre_temp"
    assert rep.msa_query_grad is True and rep.profile_grad is True

    s0 = contracts.ScheduleState(
        step_index=0,
        total_steps=5,
        is_terminal=False,
        phase_id="p0",
        rep_params=rep,
        atomic_feature_mode="dynamic_argmax",
        recycle_count=1,
    )
    assert s0.recycle_grad_mode == "full"

    s5 = contracts.ScheduleState(
        step_index=5,
        total_steps=5,
        is_terminal=True,
        phase_id="terminal",
        rep_params=rep,
        atomic_feature_mode="dynamic_argmax",
        recycle_count=1,
    )
    assert s5.is_terminal is True

    with pytest.raises(ValueError, match="outside closed interval"):
        contracts.ScheduleState(
            step_index=6,
            total_steps=5,
            is_terminal=True,
            phase_id="oob",
            rep_params=rep,
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
        )

    with pytest.raises(ValueError, match="inconsistent"):
        contracts.ScheduleState(
            step_index=5,
            total_steps=5,
            is_terminal=False,
            phase_id="bad_term",
            rep_params=rep,
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
        )

    with pytest.raises(ValueError, match="mode='logits'"):
        contracts.SeqRepresentationParams(mode="logits", soft_weight=1.0, hard_weight=0.0)
    with pytest.raises(ValueError, match="mode='hard'"):
        contracts.SeqRepresentationParams(mode="hard", soft_weight=1.0, hard_weight=0.0)


def test_receipt_and_chain_spec_invariants() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        contracts.Receipt(
            version=1,
            operation="check",
            request_id="r1",
            run_id=None,
            request_status=contracts.RequestStatus.DONE,
            run_status=None,
            payload=None,
            error=None,
        )

    lig = contracts.LigandSpec(kind="ccd", ccd_ids=("ATP",))
    chain_lig = contracts.ChainSpec(
        chain_id="lig_1",
        business_entity_id="lig_atp",
        copy_index=1,
        kind="ligand",
        ligand_spec=lig,
        residue_span=None,
        token_span=(10, 41),
        af3_chain_id="B",
    )
    assert chain_lig.af3_chain_id == "B"
    assert contracts.ERROR_EXIT_CODES[contracts.ErrorCode.EXECUTION] == 5


def test_blocker3_aa_bias_and_mask_validation_and_normalization() -> None:
    """Global (20,) & multi-var Mapping[VarId, (L_v, 20)] bias; reject implicit broadcast."""
    import jax.numpy as jnp
    from hallucination_lab.core import pytree

    ds = contracts.DesignSpace(
        vars={"v_short": 4, "v_long": 7},
        aa_alphabet=alphabet.AA_ALPHABET_AF3,
        alphabet_digest=alphabet.AF3_ALPHABET_DIGEST,
    )
    # Global (20,) broadcasts explicitly to each variable length.
    b_global = jnp.arange(20, dtype=jnp.float32) * 0.1
    norm_g = pytree.normalize_aa_bias(b_global, ds, jnp.float32)
    assert norm_g is not None
    assert norm_g["v_short"].shape == (4, 20)
    assert norm_g["v_long"].shape == (7, 20)
    assert bool(jnp.allclose(norm_g["v_short"][0], b_global))

    # Per-var Mapping with heterogeneous lengths (subset fills missing var with zeros).
    b_map = {"v_short": jnp.ones((4, 20), dtype=jnp.float32) * 0.5}
    norm_m = pytree.normalize_aa_bias(b_map, ds, jnp.float32)
    assert norm_m is not None
    assert norm_m["v_short"].shape == (4, 20)
    assert norm_m["v_long"].shape == (7, 20)
    assert bool(jnp.all(norm_m["v_short"] == 0.5))
    assert bool(jnp.all(norm_m["v_long"] == 0.0))

    # Reject bare (L, 20) or (1, 20) or (20, 1) implicit broadcast.
    for bad in [jnp.zeros((4, 20)), jnp.zeros((1, 20)), jnp.zeros((20, 1))]:
        with pytest.raises(ValueError, match="exact shape \\(20,\\)"):
            pytree.normalize_aa_bias(bad, ds, jnp.float32)

    # Reject unknown VarId, mismatched length, or non-finite values.
    with pytest.raises(ValueError, match="unknown var_id"):
        pytree.normalize_aa_bias({"missing": jnp.zeros((4, 20))}, ds, jnp.float32)
    with pytest.raises(ValueError, match="exact shape \\(7, 20\\)"):
        pytree.normalize_aa_bias({"v_long": jnp.zeros((4, 20))}, ds, jnp.float32)
    with pytest.raises(ValueError, match="non-finite"):
        pytree.normalize_aa_bias(jnp.full((20,), jnp.nan), ds, jnp.float32)

    # Allowed AA mask checks.
    mask_ok = {"v_short": jnp.ones((4, 20), dtype=jnp.bool_)}
    norm_mask = pytree.normalize_allowed_aa_mask(mask_ok, ds)
    assert norm_mask is not None and norm_mask["v_long"].shape == (7, 20)
    bad_empty = jnp.ones((4, 20), dtype=jnp.bool_).at[2, :].set(False)
    with pytest.raises(ValueError, match="zero allowed AAs"):
        pytree.normalize_allowed_aa_mask({"v_short": bad_empty}, ds)
    with pytest.raises(ValueError, match="bool dtype"):
        pytree.normalize_allowed_aa_mask({"v_short": jnp.ones((4, 20), dtype=jnp.float32)}, ds)


def test_blocker4_pytree_pack_unpack_zero_recompile_and_full_aux_vjp() -> None:
    """Zero recompile across dynamic digests & full Y_s cotangents incl. aux (r1a #3)."""
    import jax
    import jax.numpy as jnp
    from hallucination_lab.core import pytree

    compile_traces = {"count": 0}

    @jax.jit
    def kernel(id_num: pytree.IdentityNumeric, x: jax.Array) -> jax.Array:
        compile_traces["count"] += 1
        return jnp.sum(x * id_num.entity_id.astype(jnp.float32))

    id1 = contracts.ModelIdentityFeatures(
        asym_id=jnp.array([1, 1, 2, 2], dtype=jnp.int32),
        entity_id=jnp.array([1, 1, 2, 2], dtype=jnp.int32),
        sym_id=jnp.array([1, 1, 1, 1], dtype=jnp.int32),
        token_bucket=4,
        identity_digest="digest_split_1",
    )
    id2 = contracts.ModelIdentityFeatures(
        asym_id=jnp.array([1, 1, 2, 2], dtype=jnp.int32),
        entity_id=jnp.array([1, 1, 1, 1], dtype=jnp.int32),
        sym_id=jnp.array([1, 1, 2, 2], dtype=jnp.int32),
        token_bucket=4,
        identity_digest="digest_merged_2",
    )
    x = jnp.ones((4,), dtype=jnp.float32)
    y1 = float(kernel(pytree.pack_identity(id1), x))
    y2 = float(kernel(pytree.pack_identity(id2), x))
    assert compile_traces["count"] == 1, "Dynamic identity_digest triggered unwanted JIT recompile!"
    assert y1 == 6.0 and y2 == 4.0

    # Complete Y_s including nested differentiable aux_outputs + non-diff metadata survives VJP!
    def forward_with_aux(theta: jax.Array) -> tuple[pytree.ForwardOutputNumeric, pytree.ForwardOutputNonDiff, pytree.ForwardOutputMeta]:
        logits = jnp.broadcast_to(theta[:, None, None], (2, 2, 64))
        probs = jax.nn.softmax(logits, axis=-1)
        contact_probs = jnp.sum(probs[..., :19], axis=-1)
        out = contracts.StateForwardOutput(
            state_id="s0",
            distogram=contracts.DistogramOutput(
                logits=logits,
                probs=probs,
                bin_edges=jnp.linspace(2.3125, 21.6875, 63, dtype=jnp.float32),
                contact_probs=contact_probs,
                pair_valid_mask=jnp.ones((2, 2), dtype=jnp.bool_),
                topology_digest="topo",
                atom_map_digest="atom_a",
                identity_digest="id_a",
            ),
            aux_outputs={
                "pair": theta[:, None] * jnp.ones((2, 3), dtype=jnp.float32),
                "nested": {"single": theta * 3.0, "label": "non_diff_tag", "step": 7},
            },
            topology_digest="topo",
            atom_map_digest="atom_a",
            identity_digest="id_a",
        )
        return pytree.pack_forward_output(out)

    theta0 = jnp.array([1.5, -0.5], dtype=jnp.float32)
    y_diff, y_nondiff, y_meta = forward_with_aux(theta0)
    rebuilt = pytree.unpack_forward_output(y_diff, y_nondiff, y_meta)
    assert rebuilt.aux_outputs["nested"]["label"] == "non_diff_tag"
    assert rebuilt.aux_outputs["nested"]["step"] == 7

    # Two-pass VJP test where Loss depends ONLY on aux_outputs["nested"]["single"] + logits:
    def loss_from_y(y: pytree.ForwardOutputNumeric) -> jax.Array:
        s_out = pytree.unpack_forward_output(y, y_nondiff, y_meta)
        return jnp.sum(s_out.aux_outputs["nested"]["single"] ** 2) + 0.5 * jnp.sum(s_out.distogram.logits)

    loss_val, loss_vjp = jax.vjp(loss_from_y, y_diff)
    (cotangent_y,) = loss_vjp(jnp.ones_like(loss_val))
    _, fwd_vjp = jax.vjp(lambda th: forward_with_aux(th)[0], theta0)
    (grad_two_pass,) = fwd_vjp(cotangent_y)
    # Analytic gradient: d/dtheta [sum((3*theta)^2) + 0.5 * 2 * 64 * sum(theta)] = 18*theta + 64
    expected_grad = 18.0 * theta0 + 64.0
    assert bool(jnp.allclose(grad_two_pass, expected_grad, atol=1e-5, rtol=1e-5))


def test_core_loss_zero_jax_numpy_on_fresh_import() -> None:
    """Importing hallucination_lab.core.loss MUST NOT eagerly import JAX, NumPy, or AF3."""
    src_dir = str((Path(__file__).resolve().parents[2] / "src").resolve())
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "import hallucination_lab.core.loss\n"
        "forbidden = [m for m in ('jax', 'jaxlib', 'numpy', 'alphafold3', 'haiku', 'tokamax') if m in sys.modules]\n"
        "print(json.dumps({'forbidden': forbidden}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        env={"PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["forbidden"] == [], f"Unexpected backend imports in core.loss: {out['forbidden']}"


def test_precheck_contracts_backward_kwargs_loop_state_spec_digest_and_canonical_history() -> None:
    """Verify B1 BackwardProtocol kwargs, B5 LoopState.schedule_spec_digest, and B6 source_step==commit_seq."""
    sig_bwd = inspect.signature(contracts.BackwardProtocol.value_and_grad)
    assert "precision_policy" in sig_bwd.parameters
    assert sig_bwd.parameters["precision_policy"].default is None
    assert "return_aux_embeddings" in sig_bwd.parameters
    assert sig_bwd.parameters["return_aux_embeddings"].default is False

    # LoopState.schedule_spec_digest compatible default "" and type check.
    cand = contracts.DiscreteCandidate(
        var_seqs={"v0": "ACDE"},
        state_chain_seqs={"s0": {"A": "ACDE"}},
        ligand_digests={"s0": {}},
        alphabet_digest=alphabet.AF3_ALPHABET_DIGEST,
    )
    sched_s0 = contracts.ScheduleState(
        step_index=0,
        total_steps=2,
        is_terminal=False,
        phase_id="p0",
        rep_params=contracts.SeqRepresentationParams(),
        atomic_feature_mode="fixed_x",
        recycle_count=0,
        schedule_digest="s_dig_0",
    )
    h0 = contracts.HardDecision(
        step_index=0,
        var_hard_aa_ids={"v0": (0, 4, 3, 6)},
        discrete_candidate=cand,
        projection_mode="logits_argmax",
        schedule_digest="s_dig_0",
        rng_key_digest="k0",
    )
    opt_s0 = contracts.OptimizerState(
        optimizer_id="opt",
        optimizer_version="1.0",
        state_version=1,
        step=0,
        payload={},
    )
    ls_default = contracts.LoopState(
        step_index=0,
        commit_seq=0,
        design_vars={},
        optimizer_state=opt_s0,
        schedule_state=sched_s0,
        rng_state={},
        hard_decision=h0,
    )
    assert ls_default.schedule_spec_digest == ""
    ls_with_spec = contracts.LoopState(
        step_index=0,
        commit_seq=0,
        design_vars={},
        optimizer_state=opt_s0,
        schedule_state=sched_s0,
        rng_state={},
        hard_decision=h0,
        schedule_spec_digest="spec_abc",
    )
    assert ls_with_spec.schedule_spec_digest == "spec_abc"
    with pytest.raises(ValueError, match="schedule_spec_digest"):
        contracts.LoopState(
            step_index=0,
            commit_seq=0,
            design_vars={},
            optimizer_state=opt_s0,
            schedule_state=sched_s0,
            rng_state={},
            hard_decision=h0,
            schedule_spec_digest=123,  # type: ignore[arg-type]
        )

    # B6: Canonical 0..N history enforces source_step == commit_seq.
    proto = contracts.EvalProtocol(
        atomic_feature_mode="fixed_x",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=contracts.PrecisionPolicy.fp64_unit(),
        loss_id="eval.test",
        loss_version="1.0",
        loss_params={},
    )
    ev0 = contracts.CandidateEval(
        commit_seq=0,
        source_step=0,
        candidate=cand,
        eval_score=1.0,
        eval_terms={"t": 1.0},
        eval_direction="minimize",
        eval_protocol_digest=proto.eval_protocol_digest,
        topology_digests={"s0": "t0"},
        atom_map_digests={"s0": "a0"},
        identity_digests={"s0": "i0"},
    )
    ev1_bad_step = contracts.CandidateEval(
        commit_seq=1,
        source_step=99,
        candidate=cand,
        eval_score=0.5,
        eval_terms={"t": 0.5},
        eval_direction="minimize",
        eval_protocol_digest=proto.eval_protocol_digest,
        topology_digests={"s0": "t0"},
        atom_map_digests={"s0": "a1"},
        identity_digests={"s0": "i1"},
    )
    with pytest.raises(contracts.HallucinationLabError) as exc_sel:
        contracts.select_final_and_best([ev0, ev1_bad_step], proto)
    assert exc_sel.value.diagnostic.code == contracts.ErrorCode.INTEGRITY
    assert exc_sel.value.diagnostic.field == "source_step"

    with pytest.raises(contracts.HallucinationLabError) as exc_res:
        contracts.validate_resume_parent_history(
            [ev0, ev1_bad_step],
            proto,
            expected_last_commit_seq=1,
        )
    assert exc_res.value.diagnostic.code == contracts.ErrorCode.INTEGRITY
    assert exc_res.value.diagnostic.field == "source_step"

    # Non-zero-start explicit subset preserves non-canonical flexibility.
    f_sub, b_sub = contracts.select_final_and_best([ev1_bad_step], proto, require_zero_start=False)
    assert f_sub is ev1_bad_step and b_sub is ev1_bad_step
