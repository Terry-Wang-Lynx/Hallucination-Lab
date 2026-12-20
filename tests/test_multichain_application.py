"""Unit, config, interaction-graph, core-field, override, and CPU integration tests for Multi-chain Design.

Pure configuration, graph validation, and CLI schema tests run without JAX or AF3.
End-to-end engine tests (shared variables, fixed chains, partial edits, Final/Best
same-step integrity, batch, and resume) skip cleanly when JAX or AF3 is absent.
Isolated FP64 math/gradient verification lives in ``tests/test_design_applications_fp64.py``.
"""

from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import hallucination_lab
from hallucination_lab.applications import multichain
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import (
    DiffDeclaration,
    DistogramOutput,
    ErrorCode,
    HallucinationLabError,
    PrecisionPolicy,
    StateForwardOutput,
    receipt_to_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_EAGER = ("jax", "jaxlib", "numpy", "alphafold3")


def _make_toy_adapter(*, num_msa: int = 2, on_forward: Any = None):
    """Differentiable toy AF3AdapterProtocol for CPU end-to-end engine testing."""
    import jax
    import jax.numpy as jnp

    class _ToyAdapter:
        adapter_digest = "toy_multichain_cpu_adapter_v1"
        model_digest = "toy_multichain_cpu_adapter_v1"
        weights_digest = "toy_multichain_no_af3_weights"

        def __init__(self) -> None:
            self.precision_policy = PrecisionPolicy.fp32_verification()
            self.num_msa = num_msa
            self.msa_sampling = "fixed"
            self.remat_pairformer = False
            self.remat_recycle = False
            rng = np.random.default_rng(43)
            self._w = rng.normal(0.0, 0.35, size=(31, 64))
            self._calls = 0

        def forward(
            self,
            feats_s: Any,
            atom_map_s: Any,
            identity_s: Any,
            recycles: int,
            rng_key: Any,
            *,
            recycle_grad_mode: str = "full",
            return_aux_embeddings: bool = False,
        ) -> StateForwardOutput:
            self._calls += 1
            if on_forward is not None:
                on_forward(self._calls, feats_s, atom_map_s, identity_s)
            t_s = feats_s.num_tokens
            dtype = jnp.asarray(feats_s.aatype_feat).dtype
            aa_t = jnp.asarray(feats_s.aatype_feat, dtype=dtype)[:t_s]
            prof_t = jnp.asarray(feats_s.profile, dtype=dtype)[:t_s]
            w = jnp.asarray(self._w, dtype=dtype)
            proj = (aa_t + 0.5 * prof_t) @ w
            half = proj[:, None, :] + 0.5 * proj[None, :, :]
            logits = half + jnp.swapaxes(half, 0, 1)
            probs = jax.nn.softmax(logits, axis=-1)
            contact_probs = jnp.sum(probs[..., :19], axis=-1)
            dgram = DistogramOutput(
                logits=logits,
                probs=probs,
                bin_edges=jnp.linspace(2.3125, 21.6875, 63, dtype=dtype),
                contact_probs=contact_probs,
                pair_valid_mask=jnp.ones((t_s, t_s), dtype=jnp.bool_),
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
            )
            return StateForwardOutput(
                state_id=feats_s.state_id,
                distogram=dgram,
                aux_outputs={},
                recycle_count=recycles,
                recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
                model_digest=self.adapter_digest,
                weights_digest="toy_multichain_no_af3_weights",
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                finite_ok=True,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )

    return _ToyAdapter()


# =============================================================================
# 1. Pure-config, lazy-import, preset, graph, core-field & override tests (No JAX)
# =============================================================================


def test_multichain_lazy_import_boundary() -> None:
    pkg_parent = str(Path(hallucination_lab.__file__).resolve().parents[1])
    probe = f"""
import importlib, sys
for mod in (
    "hallucination_lab.applications",
    "hallucination_lab.applications.multichain",
    "hallucination_lab.applications.multichain.defaults",
    "hallucination_lab.applications.multichain.loss",
    "hallucination_lab.applications.multichain.symmetry",
    "hallucination_lab.applications.multichain.api",
    "hallucination_lab.applications.multichain.cli",
):
    importlib.import_module(mod)
leaked = [m for m in {FORBIDDEN_EAGER!r} if m in sys.modules]
assert not leaked, f"Eager heavy imports leaked: {{leaked}}"
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = pkg_parent
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run([sys.executable, "-B", "-c", probe], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_multichain_default_a2b2_preset_toml_parity_and_backends(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    preset, digest = multichain.load_preset_data()
    assert preset["preset_id"] == "a2b2_denovo"
    assert len(digest) == 64

    cfg = multichain.build_multichain_config(weights_path=fake_w)
    assert cfg["problem"]["init_mode"] == "random"
    assert cfg["problem"]["design_vars"] == {"group_a": 64, "group_b": 64}
    state = cfg["problem"]["states"][0]
    assert state["state_id"] == "multichain_a2b2"
    assert state["token_buckets"] == [256]
    assert [(c["chain_id"], c["business_entity_id"], c["copy_index"], c["length"]) for c in state["chains"]] == [
        ("A", "group_a", 1, 64),
        ("C", "group_a", 2, 64),
        ("B", "group_b", 1, 64),
        ("D", "group_b", 2, 64),
    ]
    assert [(b["var_id"], b["chain_id"], len(b["residue_indices"])) for b in state["design_bindings"]] == [
        ("group_a", "A", 64),
        ("group_a", "C", 64),
        ("group_b", "B", 64),
        ("group_b", "D", 64),
    ]
    assert cfg["loss"]["id"] == multichain.MULTICHAIN_LOSS_ID
    assert cfg["loss"]["params"]["interactions"] == [["A", "B"], ["A", "D"], ["C", "B"], ["C", "D"]]
    assert cfg["loss"]["params"]["inter_contact_weight"] == 0.50
    assert cfg["loss"]["params"]["intra_contact_weight"] == 0.30
    assert cfg["loss"]["params"]["interface_entropy_weight"] == 0.20
    assert (cfg["schedule"]["soft_iters"], cfg["schedule"]["temp_iters"], cfg["schedule"]["hard_iters"]) == (40, 40, 20)

    res_api = resolve_config(config=cfg, operation="run")
    assert res_api.effective["model"]["implementation"] == "balanced_cuda"
    for impl in ("native", "balanced_jax", "balanced_cuda", "fast"):
        r_impl = resolve_config(config=cfg, overrides={"model": {"implementation": impl}}, operation="run")
        assert r_impl.effective["model"]["implementation"] == impl

    toml_p = REPO_ROOT / "examples/multichain/a2b2_denovo.toml"
    res_toml = resolve_config(config_path=toml_p, overrides={"model": {"weights_path": str(fake_w)}}, operation="run")
    assert res_toml.config_digest == res_api.config_digest

    # CLI show-config and --version work without JAX/AF3
    out, err = io.StringIO(), io.StringIO()
    assert multichain.main(["--version"], stdout=out, stderr=err) == 0
    assert hallucination_lab.__version__ in err.getvalue()

    out2, err2 = io.StringIO(), io.StringIO()
    assert multichain.main(["show-config", "--weights", str(fake_w)], stdout=out2, stderr=err2) == 0
    shown = json.loads(out2.getvalue())
    assert shown["problem"]["design_vars"] == {"group_a": 64, "group_b": 64}


def test_multichain_interaction_graph_validation_errors(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    groups_4 = [
        {"group_id": "ga", "chain_ids": ["A", "C"], "length": 16},
        {"group_id": "gb", "chain_ids": ["B", "D"], "length": 16},
    ]

    # Missing explicit interactions for custom chain_groups (never guessed)
    with pytest.raises(HallucinationLabError) as exc_missing:
        multichain.build_multichain_config(preset=None, weights_path=fake_w, chain_groups=groups_4)
    assert exc_missing.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_missing.value.diagnostic.field == "interactions"

    bad_graphs: list[tuple[Any, str]] = [
        ([], "interactions"),
        ([["A", "Z"], ["A", "D"], ["C", "B"], ["C", "D"]], "interactions[0]"),  # unknown chain
        ([["A", "A"], ["A", "B"], ["B", "C"], ["C", "D"]], "interactions[0]"),  # self-loop
        ([["A", "B"], ["B", "A"], ["C", "B"], ["C", "D"]], "interactions[1]"),  # duplicate undirected edge
        ([["A", "B"], ["A", "D"]], "interactions"),  # uncovered chain C
        ([["A", "B"], ["C", "D"]], "interactions"),  # disconnected 2-component graph
        ([["A"]], "interactions[0]"),  # malformed edge
    ]
    for bad_edges, expected_field in bad_graphs:
        with pytest.raises(HallucinationLabError) as exc_g:
            multichain.build_multichain_config(
                preset=None,
                weights_path=fake_w,
                chain_groups=groups_4,
                interactions=bad_edges,
            )
        assert exc_g.value.diagnostic.code == ErrorCode.CONFIG, bad_edges
        assert exc_g.value.diagnostic.field == expected_field, (bad_edges, exc_g.value.diagnostic.field)

        # Direct loss param validator enforces the same graph checks
        with pytest.raises(HallucinationLabError) as exc_l:
            multichain.normalize_multichain_loss_params(
                state_id="s",
                chain_ids=["A", "C", "B", "D"],
                interactions=bad_edges,
            )
        assert exc_l.value.diagnostic.code == ErrorCode.CONFIG, bad_edges
        assert exc_l.value.diagnostic.field == expected_field, (bad_edges, exc_l.value.diagnostic.field)

    # Zero-weight bridge edge would disconnect effective graph (A-B, B-C, C-D with weights [1, 0, 1]) -> reject
    chain_groups_line = [
        {"group_id": "g1", "chain_id": "A", "length": 12},
        {"group_id": "g2", "chain_id": "B", "length": 12},
        {"group_id": "g3", "chain_id": "C", "length": 12},
        {"group_id": "g4", "chain_id": "D", "length": 12},
    ]
    with pytest.raises(HallucinationLabError) as exc_zero_bridge:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=chain_groups_line,
            interactions=[["A", "B"], ["B", "C"], ["C", "D"]],
            interaction_weights=[1.0, 0.0, 1.0],
        )
    assert exc_zero_bridge.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_zero_bridge.value.diagnostic.field == "interaction_weights[1]"

    with pytest.raises(HallucinationLabError) as exc_zero_bridge_loss:
        multichain.normalize_multichain_loss_params(
            state_id="s",
            chain_ids=["A", "B", "C", "D"],
            interactions=[["A", "B"], ["B", "C"], ["C", "D"]],
            interaction_weights=[1.0, 0.0, 1.0],
        )
    assert exc_zero_bridge_loss.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_zero_bridge_loss.value.diagnostic.field == "interaction_weights[1]"

    # Single physical chain cannot form a multi-chain complex
    with pytest.raises(HallucinationLabError) as exc_one:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[{"group_id": "solo", "chain_id": "A", "length": 16}],
            interactions=[["A", "A"]],
        )
    assert exc_one.value.diagnostic.code == ErrorCode.CONFIG

    # All fixed chains (zero design variables) rejected
    with pytest.raises(HallucinationLabError) as exc_all_fix:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[
                {"group_id": "a", "chain_id": "A", "sequence": "ACDEFGHIKLMNPQRS", "fixed": True},
                {"group_id": "b", "chain_id": "B", "sequence": "MNPQRSTVWYACDEFG", "fixed": True},
            ],
            interactions=[["A", "B"]],
        )
    assert exc_all_fix.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_all_fix.value.diagnostic.field == "chain_groups"


def test_multichain_core_fields_preserved_and_override_semantics(tmp_path: Path) -> None:
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    msa_p = tmp_path / "copy2.a3m"
    msa_p.write_text(">q\nACGT\n>h1\nMNGK\n", encoding="utf-8")

    # 1. Legal core chain fields (copy_index, business_entity_id, homolog_site_mask, MSA, templates, fixed_residues)
    cfg = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {
                "group_id": "fix_homodimer",
                "sequence": "ACGT",
                "fixed": True,
                "business_entity_id": "ent_fix",
                "copies": [
                    {
                        "chain_id": "A",
                        "copy_index": 1,
                        "homolog_site_mask": [True, False, True, False],
                        "unpaired_msa": ">q\nACGT\n>h1\nMNGK\n",
                        "fixed_residues": {"0": "A"},
                        "ptms": [],
                    },
                    {
                        "chain_id": "C",
                        "copy_index": 2,
                        "homolog_site_mask": [False, True, False, True],
                        "unpaired_msa_path": msa_p,
                    },
                ],
            },
            {
                "group_id": "des_partner",
                "chain_id": "B",
                "length": 12,
            },
        ],
        interactions=[["A", "B"], ["C", "B"]],
    )
    eff = resolve_config(config=cfg, operation="run").effective
    eff_chains = eff["problem"]["states"][0]["chains"]
    assert [(c["chain_id"], c["business_entity_id"], c["copy_index"]) for c in eff_chains] == [
        ("A", "ent_fix", 1),
        ("C", "ent_fix", 2),
        ("B", "des_partner", 1),
    ]
    assert eff_chains[0]["homolog_site_mask"] == (True, False, True, False)
    assert eff_chains[1]["homolog_site_mask"] == (False, True, False, True)
    assert eff_chains[1]["unpaired_msa_path"] == str(msa_p)
    assert eff["model"]["num_msa"] == 64

    # 2. Explicit non-protein kind rejected at builder with CONFIG
    for bad_kind in ("dna", "rna", "ligand", None, 123):
        with pytest.raises(HallucinationLabError) as exc_kind:
            multichain.build_multichain_config(
                preset=None,
                weights_path=fake_w,
                chain_groups=[
                    {"group_id": "a", "chain_id": "A", "sequence": "ACGT", "kind": bad_kind},
                    {"group_id": "b", "chain_id": "B", "length": 8},
                ],
                interactions=[["A", "B"]],
            )
        assert exc_kind.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_kind.value.diagnostic.field == "chain_groups[0].kind"

    # 3. Non-empty ptms and invalid core fields are NOT swallowed — core rejects them with CONFIG
    for bad_extra in (
        {"ptms": [{"xyz": 1}]},
        {"copy_index": 0},
        {"homolog_site_mask": [True, False]},
        {"length": 99},
        {"unknown_chain_field": 1},
    ):
        cfg_bad = multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[
                {"group_id": "a", "chain_id": "A", "sequence": "ACGT", "fixed": True, **bad_extra},
                {"group_id": "b", "chain_id": "B", "length": 8},
            ],
            interactions=[["A", "B"]],
        )
        with pytest.raises(HallucinationLabError) as exc_core:
            resolve_config(config=cfg_bad, operation="run")
        assert exc_core.value.diagnostic.code == ErrorCode.CONFIG, bad_extra

    # 4. Init overrides, custom loss re-assert vs switch, and custom optimizer switch
    custom_loss = {
        "id": "custom.mc_loss",
        "version": "2.0.0",
        "direction": "maximize",
        "comparability_scope": "custom_mc_v2",
        "params": {"a": 1.5, "b": 0.5},
    }
    cfg_same_loss = multichain.build_multichain_config(
        weights_path=fake_w,
        loss=custom_loss,
        overrides={"loss.id": "custom.mc_loss", "loss.params.b": 2.0},
    )
    eff_same = resolve_config(config=cfg_same_loss, operation="run").effective["loss"]
    assert eff_same["version"] == "2.0.0"
    assert eff_same["direction"] == "maximize"
    assert eff_same["comparability_scope"] == "custom_mc_v2"
    assert dict(eff_same["params"]) == {"a": 1.5, "b": 2.0}

    cfg_switch_loss = multichain.build_multichain_config(
        weights_path=fake_w,
        loss=custom_loss,
        overrides={"loss.id": "custom.other", "loss.params.c": 3.0},
    )
    eff_sw = resolve_config(config=cfg_switch_loss, operation="run").effective["loss"]
    assert eff_sw["id"] == "custom.other"
    assert eff_sw["comparability_scope"] is None
    assert dict(eff_sw["params"]) == {"c": 3.0}

    cfg_switch_opt = multichain.build_multichain_config(
        weights_path=fake_w,
        overrides={"optimizer.id": "hallucination_lab.sgd", "optimizer.params.learning_rate": 0.05},
    )
    eff_opt = resolve_config(config=cfg_switch_opt, operation="run").effective["optimizer"]
    assert eff_opt["id"] == "hallucination_lab.sgd"
    assert eff_opt["params"]["learning_rate"] == 0.05

    # Init override on redesign complex (override to random must not leave stale init_vars)
    cfg_red_ov = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {"group_id": "a", "chain_id": "A", "sequence": "ACDEFGHIKLMNPQRS"},
            {"group_id": "b", "chain_id": "B", "sequence": "MNPQRSTVWYACDEFG"},
        ],
        interactions=[["A", "B"]],
        overrides={"problem.init_mode": "random"},
    )
    assert cfg_red_ov["problem"]["init_mode"] == "random"
    assert "init_vars" not in cfg_red_ov["problem"]
    assert resolve_config(config=cfg_red_ov, operation="run").effective["problem"]["init_mode"] == "random"



def test_multichain_shared_copy_effective_fixed_residues_validation(tmp_path: Path) -> None:
    """Verify sequence-group copies enforce identical effective fixed residues without false-rejecting valid redundancy."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    # 1. No sequence + conflicting fixed_residues across copies -> reject with CONFIG
    with pytest.raises(HallucinationLabError) as exc_diff:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[
                {
                    "group_id": "dimer",
                    "length": 12,
                    "editable_residues_1based": list(range(2, 13)),
                    "copies": [
                        {"chain_id": "A", "fixed_residues": {0: "A"}},
                        {"chain_id": "B", "fixed_residues": {0: "G"}},
                    ],
                }
            ],
            interactions=[["A", "B"]],
        )
    assert exc_diff.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_diff.value.diagnostic.field == "chain_groups[0].copies[1].fixed_residues"

    # 1b. No sequence + one copy sets fixed_residues, sibling omits it -> reject with CONFIG
    with pytest.raises(HallucinationLabError) as exc_miss:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[
                {
                    "group_id": "dimer",
                    "length": 12,
                    "editable_residues_1based": list(range(2, 13)),
                    "copies": [
                        {"chain_id": "A", "fixed_residues": {0: "A"}},
                        {"chain_id": "B"},
                    ],
                }
            ],
            interactions=[["A", "B"]],
        )
    assert exc_miss.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_miss.value.diagnostic.field == "chain_groups[0].copies[1].fixed_residues"

    # 1c. Group-level fixed_residues overridden inconsistently by one copy -> reject with CONFIG
    with pytest.raises(HallucinationLabError) as exc_ov:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[
                {
                    "group_id": "dimer",
                    "length": 12,
                    "editable_residues_1based": list(range(2, 13)),
                    "fixed_residues": {0: "A"},
                    "copies": [
                        {"chain_id": "A"},
                        {"chain_id": "B", "fixed_residues": {}},
                    ],
                }
            ],
            interactions=[["A", "B"]],
        )
    assert exc_ov.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov.value.diagnostic.field == "chain_groups[0].copies[1].fixed_residues"

    # 1d. Duplicate int/str key on same copy -> reject with CONFIG instead of silent overwrite
    with pytest.raises(HallucinationLabError) as exc_dup_k:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[
                {
                    "group_id": "dimer",
                    "length": 12,
                    "editable_residues_1based": list(range(2, 13)),
                    "copies": [
                        {"chain_id": "A", "fixed_residues": {0: "A", "0": "G"}},
                        {"chain_id": "B", "fixed_residues": {0: "A"}},
                    ],
                }
            ],
            interactions=[["A", "B"]],
        )
    assert exc_dup_k.value.diagnostic.code == ErrorCode.CONFIG

    # 2. No sequence + identical fixed_residues across copies (mixed int/str keys) -> accepted
    cfg_same_fr = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {
                "group_id": "dimer",
                "length": 12,
                "editable_residues_1based": list(range(2, 13)),
                "copies": [
                    {"chain_id": "A", "fixed_residues": {0: "A"}},
                    {"chain_id": "B", "fixed_residues": {"0": "A"}},
                ],
            }
        ],
        interactions=[["A", "B"]],
    )
    eff_same_fr = resolve_config(config=cfg_same_fr, operation="run").effective
    assert eff_same_fr["problem"]["states"][0]["chains"][0]["fixed_residues"] == {"0": "A"}
    assert eff_same_fr["problem"]["states"][0]["chains"][1]["fixed_residues"] == {"0": "A"}

    # 3. Existing shared sequence + single copy redundantly annotating identical fixed_residues -> accepted
    cfg_redundant = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {
                "group_id": "dimer",
                "sequence": "ACDEFGHIKLMN",
                "editable_residues_1based": list(range(2, 13)),
                "copies": [
                    {"chain_id": "A", "fixed_residues": {0: "A"}},
                    {"chain_id": "B"},
                ],
            }
        ],
        interactions=[["A", "B"]],
    )
    eff_red = resolve_config(config=cfg_redundant, operation="run").effective
    assert eff_red["problem"]["states"][0]["chains"][0]["fixed_residues"] == {"0": "A"}
    assert eff_red["problem"]["states"][0]["chains"][1]["fixed_residues"] is None

    # 3b. Existing shared sequence + one copy annotating conflicting fixed_residues -> rejected with CONFIG
    with pytest.raises(HallucinationLabError) as exc_seq_conf:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[
                {
                    "group_id": "dimer",
                    "sequence": "ACDEFGHIKLMN",
                    "editable_residues_1based": list(range(2, 13)),
                    "copies": [
                        {"chain_id": "A", "fixed_residues": {0: "G"}},
                        {"chain_id": "B"},
                    ],
                }
            ],
            interactions=[["A", "B"]],
        )
    assert exc_seq_conf.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_seq_conf.value.diagnostic.field == "chain_groups[0].copies[1].fixed_residues"


def test_multichain_post_merge_cli_and_override_field_level_errors(tmp_path: Path) -> None:
    """Verify CLI check (--set / --config) and Python overrides report field-level CONFIG errors without weakening custom-loss isolation."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    toml_p = REPO_ROOT / "examples/multichain/a2b2_denovo.toml"

    def _run_cli_check(argv: list[str]) -> tuple[int, dict[str, Any]]:
        out, err = io.StringIO(), io.StringIO()
        code = multichain.main(argv, stdout=out, stderr=err)
        stream = out.getvalue() if code == 0 else err.getvalue()
        return code, json.loads(stream)

    # 1. Default preset + disconnected interactions override -> exit 2 with field=loss.params.interactions
    code1, doc1 = _run_cli_check([
        "check", "--operation", "run", "--weights", str(fake_w),
        "--set", 'loss.params.interactions=[["A","B"],["C","D"]]',
    ])
    assert code1 == 2
    assert doc1["error"]["code"] == "CONFIG"
    assert doc1["error"]["field"] == "loss.params.interactions"
    assert "connected" in doc1["error"]["message"].lower()

    # 2. Default preset + zero interaction_weight override -> exit 2 with field=loss.params.interaction_weights[2]
    code2, doc2 = _run_cli_check([
        "check", "--operation", "run", "--weights", str(fake_w),
        "--set", "loss.params.interaction_weights=[1,1,0,1]",
    ])
    assert code2 == 2
    assert doc2["error"]["code"] == "CONFIG"
    assert doc2["error"]["field"] == "loss.params.interaction_weights[2]"

    # 3. TOML --config + subset chain_ids & interactions omitting C, D -> exit 2 with field=loss.params.chain_ids
    code3, doc3 = _run_cli_check([
        "check", "--operation", "run", "--config", str(toml_p), "--weights", str(fake_w),
        "--set", 'loss.params.chain_ids=["A","B"]',
        "--set", 'loss.params.interactions=[["A","B"]]',
    ])
    assert code3 == 2
    assert doc3["error"]["code"] == "CONFIG"
    assert doc3["error"]["field"] == "loss.params.chain_ids"
    assert "C" in doc3["error"]["message"] and "D" in doc3["error"]["message"]

    # 4. TOML --config + self-loop, unknown chain, duplicate undirected edge, unknown state_id
    for sets, exp_field in (
        (['loss.params.interactions=[["A","A"],["A","B"],["B","C"],["C","D"]]'], "loss.params.interactions[0]"),
        (['loss.params.interactions=[["A","Z"],["A","D"],["C","B"],["C","D"]]'], "loss.params.interactions[0]"),
        (['loss.params.interactions=[["A","B"],["B","A"],["C","B"],["C","D"]]'], "loss.params.interactions[1]"),
        (['loss.params.state_id="missing_state"'], "loss.params.state_id"),
    ):
        argv = ["check", "--operation", "run", "--config", str(toml_p), "--weights", str(fake_w)]
        for s in sets:
            argv.extend(["--set", s])
        rc, doc = _run_cli_check(argv)
        assert rc == 2, (sets, doc)
        assert doc["error"]["code"] == "CONFIG", (sets, doc)
        assert doc["error"]["field"] == exp_field, (sets, doc)

    # 5. Batch check with --config + --seeds + bad --set also reports field-level CONFIG
    code_bat, doc_bat = _run_cli_check([
        "check", "--operation", "batch", "--config", str(toml_p), "--seeds", "0,1",
        "--weights", str(fake_w), "--output", str(tmp_path / "bat_out"),
        "--set", "loss.params.interaction_weights=[1,1,0,1]",
    ])
    assert code_bat == 2
    assert doc_bat["error"]["code"] == "CONFIG"
    assert doc_bat["error"]["field"] == "loss.params.interaction_weights[2]"

    # 6. Python build_multichain_config(..., overrides=...) validates post-merge built-in loss too
    with pytest.raises(HallucinationLabError) as exc_ov_g:
        multichain.build_multichain_config(
            weights_path=fake_w,
            overrides={"loss.params.interactions": [["A", "B"], ["C", "D"]]},
        )
    assert exc_ov_g.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov_g.value.diagnostic.field == "loss.params.interactions"

    with pytest.raises(HallucinationLabError) as exc_ov_sub:
        multichain.build_multichain_config(
            weights_path=fake_w,
            overrides={"loss.params.chain_ids": ["A", "B"], "loss.params.interactions": [["A", "B"]]},
        )
    assert exc_ov_sub.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov_sub.value.diagnostic.field == "loss.params.chain_ids"

    # 7. Custom user loss via overrides is NOT blocked by built-in multichain validator
    cfg_custom = multichain.build_multichain_config(
        weights_path=fake_w,
        overrides={"loss.id": "custom.user_loss", "loss.params.custom_flag": 123},
    )
    assert cfg_custom["loss"]["id"] == "custom.user_loss"
    assert cfg_custom["loss"]["params"] == {"custom_flag": 123}



def test_multichain_post_merge_shared_entity_parity_and_batch_config_alias(tmp_path: Path) -> None:
    """Verify post-merge symbolic sequence parity for shared business_entity_id copies across builder overrides, TOML/CLI, and batch config=q alias."""
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    toml_p = REPO_ROOT / "examples/multichain/a2b2_denovo.toml"

    # Trigger 1: valid no-sequence dimer overridden via problem.states so copy B diverges on fixed_residues['0']
    valid_dimer_groups = [
        {
            "group_id": "dimer",
            "length": 12,
            "editable_residues_1based": list(range(2, 13)),
            "copies": [
                {"chain_id": "A", "fixed_residues": {0: "A"}},
                {"chain_id": "B", "fixed_residues": {0: "A"}},
            ],
        }
    ]
    base_cfg = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=valid_dimer_groups,
        interactions=[["A", "B"]],
    )
    bad_states = copy.deepcopy(base_cfg["problem"]["states"])
    bad_states[0]["chains"][1]["fixed_residues"]["0"] = "G"

    with pytest.raises(HallucinationLabError) as exc_ov_states:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=valid_dimer_groups,
            interactions=[["A", "B"]],
            overrides={"problem.states": bad_states},
        )
    assert exc_ov_states.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov_states.value.diagnostic.field == "problem.states[0].chains[1].fixed_residues"

    # Same broken config passed directly to multichain.check(config=...) is also rejected
    bad_direct = copy.deepcopy(base_cfg)
    bad_direct["problem"]["states"] = bad_states
    with pytest.raises(HallucinationLabError) as exc_direct:
        multichain.check(target_operation="run", config=bad_direct)
    assert exc_direct.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_direct.value.diagnostic.field == "problem.states[0].chains[1].fixed_residues"

    # Trigger 2: default A2B2 TOML with chain C's binding switched to var_id='group_b' while A/C still share business_entity_id='group_a'
    bad_toml_txt = toml_p.read_text(encoding="utf-8").replace(
        '[[problem.states.design_bindings]]\nvar_id = "group_a"\nchain_id = "C"',
        '[[problem.states.design_bindings]]\nvar_id = "group_b"\nchain_id = "C"',
        1,
    )
    assert 'var_id = "group_b"\nchain_id = "C"' in bad_toml_txt
    bad_toml = tmp_path / "a2b2_bad_binding.toml"
    bad_toml.write_text(bad_toml_txt, encoding="utf-8")

    out_b, err_b = io.StringIO(), io.StringIO()
    rc_b = multichain.main(
        ["check", "--operation", "run", "--config", str(bad_toml), "--weights", str(fake_w)],
        stdout=out_b,
        stderr=err_b,
    )
    assert rc_b == 2, out_b.getvalue()
    doc_b = json.loads(err_b.getvalue())
    assert doc_b["error"]["code"] == "CONFIG"
    assert doc_b["error"]["field"] == "problem.states[0].design_bindings[1]"

    # Trigger 2b: shifted var_indices on copy C with same business_entity_id='group_a' -> rejected
    bad_shift = copy.deepcopy(multichain.build_multichain_config(weights_path=fake_w))
    bad_shift["problem"]["states"][0]["design_bindings"][1]["var_indices"] = list(reversed(range(64)))
    with pytest.raises(HallucinationLabError) as exc_shift:
        multichain.check(target_operation="run", config=bad_shift)
    assert exc_shift.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_shift.value.diagnostic.field == "problem.states[0].design_bindings[1]"

    # Positive controls:
    # (a) Valid homomer with identical shared bindings passes post-merge validation
    multichain.validate_merged_multichain_config(base_cfg)
    # (b) Heteromer chains with distinct business_entity_id and different lengths/vars (or shared motif var) are NOT forced homologous
    het_cfg = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {"group_id": "ent_a", "chain_id": "A", "length": 14},
            {"group_id": "ent_b", "chain_id": "B", "length": 20},
        ],
        interactions=[["A", "B"]],
    )
    multichain.validate_merged_multichain_config(het_cfg)

    # Trigger 3: batch queue passed via inline config=q alias must be probed and validated identically to batch_config=q
    q_bad_loss = multichain.build_multichain_batch_config([1, 2], weights_path=fake_w)
    q_bad_loss["tasks"][0]["config"]["loss"]["params"].update(chain_ids=["A", "B"], interactions=[["A", "B"]])
    for kw in ("batch_config", "config"):
        with pytest.raises(HallucinationLabError) as exc_q:
            multichain.check(
                target_operation="batch",
                inputs={"output_dir": str(tmp_path / f"bat_{kw}")},
                **{kw: q_bad_loss},
            )
        assert exc_q.value.diagnostic.code == ErrorCode.CONFIG, kw
        assert exc_q.value.diagnostic.field == "loss.params.chain_ids", kw

    # Trigger 3b: batch queue passed via config=q with broken shared-entity copy parity in task[1] is also rejected
    q_bad_copy = multichain.build_multichain_batch_config([1, 2], weights_path=fake_w)
    q_bad_copy["tasks"][1]["config"]["problem"]["states"][0]["design_bindings"][1]["var_id"] = "group_b"
    with pytest.raises(HallucinationLabError) as exc_qc:
        multichain.check(
            target_operation="batch",
            inputs={"output_dir": str(tmp_path / "bat_copy")},
            config=q_bad_copy,
        )
    assert exc_qc.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_qc.value.diagnostic.field == "problem.states[0].design_bindings[1]"

    # Trigger 3c: batch queue via config=q with task-level overrides introducing bad interaction_weights -> rejected
    q_bad_tov = multichain.build_multichain_batch_config([1, 2], weights_path=fake_w)
    q_bad_tov["tasks"][0]["overrides"] = {"loss": {"params": {"interaction_weights": [1, 0, 1, 1]}}}
    with pytest.raises(HallucinationLabError) as exc_qtov:
        multichain.check(
            target_operation="batch",
            inputs={"output_dir": str(tmp_path / "bat_tov")},
            config=q_bad_tov,
        )
    assert exc_qtov.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_qtov.value.diagnostic.field == "loss.params.interaction_weights[1]"

    # Trigger 3d (positive): valid batch queue via BOTH config=q and batch_config=q (including task/top overrides) succeeds
    q_ok = multichain.build_multichain_batch_config([1, 2], weights_path=fake_w)
    q_ok["tasks"][0]["overrides"] = {"loss": {"params": {"interaction_weights": [1.0, 2.0, 1.0, 2.0]}}}
    for kw in ("batch_config", "config"):
        rec_ok = multichain.check(
            target_operation="batch",
            inputs={"output_dir": str(tmp_path / f"bat_ok_{kw}")},
            overrides={"run.eval_seed": 77},
            **{kw: q_ok},
        )
        assert rec_ok.request_status == "DONE", kw
        assert rec_ok.payload["batch_preview"]["task_count"] == 2, kw

    # Positive control (c): distinct business_entity_id chains sharing a var_id are NOT forced homologous
    het_shared_var = copy.deepcopy(het_cfg)
    het_shared_var["problem"]["states"][0]["design_bindings"][1] = {
        "var_id": "ent_a",
        "chain_id": "B",
        "var_indices": list(range(14)),
        "residue_indices": list(range(14)),
    }
    het_shared_var["problem"]["states"][0]["chains"][1]["fixed_residues"] = {str(i): "A" for i in range(14, 20)}
    multichain.validate_merged_multichain_config(het_shared_var)


def _make_dummy_custom_loss(
    loss_id: str,
    params: dict[str, Any],
    *,
    comparability_scope: str = "custom",
) -> Any:
    from hallucination_lab.contracts.models import DiffDeclaration, LossMetadata  # noqa: PLC0415

    class _DummyCustomLoss:
        def __init__(self) -> None:
            self._meta = LossMetadata(
                loss_id=loss_id,
                loss_version="1.0.0",
                params=params,
                term_descriptions={"total": "custom"},
                direction="minimize",
                comparability_scope=comparability_scope,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )

        @property
        def metadata(self) -> LossMetadata:
            return self._meta

        def compute(self, loss_input: Any) -> Any:  # pragma: no cover - check-only helper
            raise AssertionError("not called in check")

    return _DummyCustomLoss()


def test_multichain_custom_loss_and_builtin_extension_binding_validation(tmp_path: Path) -> None:
    """Verify custom-loss freedom + copy-parity enforcement and ExtensionRef.spec / str / no-loss_ref batch validation (no JAX/AF3)."""
    from hallucination_lab.applications import _common as app_common  # noqa: PLC0415
    from hallucination_lab.applications.multichain import api as mc_api  # noqa: PLC0415
    from hallucination_lab.contracts.models import ExtensionBindings  # noqa: PLC0415

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    # 1. Custom loss with arbitrary params passes single preparation + config resolution + batch check
    custom_params = {"free_flag": 42, "interactions": "anything"}
    custom_cfg = copy.deepcopy(multichain.build_multichain_config(weights_path=fake_w))
    custom_cfg["loss"] = {
        "id": "custom.other",
        "version": "1.0.0",
        "params": custom_params,
        "direction": "minimize",
        "comparability_scope": "custom",
    }
    custom_ext = ExtensionBindings(opt_loss=_make_dummy_custom_loss("custom.other", custom_params))
    _req_c, m_ext_c = app_common._prepare_single(
        mc_api.MULTICHAIN_APP_SPEC, "check", config=custom_cfg, extensions=custom_ext
    )
    assert m_ext_c is not None and m_ext_c.opt_loss is custom_ext.opt_loss
    assert resolve_config(config=custom_cfg, operation="run").effective["loss"]["params"] == custom_params

    q_custom_ok = {
        "version": 1,
        "tasks": [
            {"task_id": "c1", "config": copy.deepcopy(custom_cfg)},
            {"task_id": "c2", "config": copy.deepcopy(custom_cfg)},
        ],
    }
    rec_q_custom = multichain.check(
        target_operation="batch",
        inputs={"output_dir": str(tmp_path / "bat_custom_ok")},
        config=q_custom_ok,
        extensions=custom_ext,
    )
    assert rec_q_custom.request_status == "DONE"
    assert rec_q_custom.payload["batch_preview"]["task_count"] == 2

    # 2. Same custom loss with conflicting shared business_entity_id binding MUST still be rejected (single & batch)
    custom_bad_copy = copy.deepcopy(custom_cfg)
    custom_bad_copy["problem"]["states"][0]["design_bindings"][1]["var_id"] = "group_b"
    with pytest.raises(HallucinationLabError) as exc_c_single:
        multichain.check(target_operation="run", config=custom_bad_copy, extensions=custom_ext)
    assert exc_c_single.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_c_single.value.diagnostic.field == "problem.states[0].design_bindings[1]"

    q_custom_bad = {
        "version": 1,
        "tasks": [
            {"task_id": "c1", "config": copy.deepcopy(custom_cfg)},
            {"task_id": "c2", "config": copy.deepcopy(custom_bad_copy)},
        ],
    }
    for kw in ("batch_config", "config"):
        with pytest.raises(HallucinationLabError) as exc_c_bat:
            multichain.check(
                target_operation="batch",
                inputs={"output_dir": str(tmp_path / f"bat_custom_bad_{kw}")},
                extensions=custom_ext,
                **{kw: q_custom_bad},
            )
        assert exc_c_bat.value.diagnostic.code == ErrorCode.CONFIG, kw
        assert exc_c_bat.value.diagnostic.field == "problem.states[0].design_bindings[1]", kw

    # 3. Plain batch_config WITHOUT loss_ref (auto-bound ExtensionRef) with invalid built-in loss -> field-level CONFIG
    bad_builtin_cfg = copy.deepcopy(multichain.build_multichain_config(weights_path=fake_w))
    bad_builtin_cfg["loss"]["params"]["interaction_weights"] = [1.0, 0.0, 1.0, 1.0]
    q_no_ref = {
        "version": 1,
        "tasks": [
            {"task_id": "t1", "config": copy.deepcopy(multichain.build_multichain_config(weights_path=fake_w))},
            {"task_id": "t2", "config": copy.deepcopy(bad_builtin_cfg)},
        ],
    }
    for kw in ("batch_config", "config"):
        with pytest.raises(HallucinationLabError) as exc_noref:
            multichain.check(
                target_operation="batch",
                inputs={"output_dir": str(tmp_path / f"bat_noref_{kw}")},
                **{kw: q_no_ref},
            )
        assert exc_noref.value.diagnostic.code == ErrorCode.CONFIG, kw
        assert exc_noref.value.diagnostic.field == "loss.params.interaction_weights[1]", kw

    # 4. Explicit default_extensions() (ExtensionRef) and str locator CANNOT bypass built-in loss validation (single & batch)
    explicit_builtin_exts = [
        ("default_ext", multichain.default_extensions()),
        ("str_locator", ExtensionBindings(opt_loss=multichain.MULTICHAIN_LOSS_LOCATOR)),
    ]
    for label, ext in explicit_builtin_exts:
        with pytest.raises(HallucinationLabError) as exc_s_ext:
            multichain.check(target_operation="run", config=bad_builtin_cfg, extensions=ext)
        assert exc_s_ext.value.diagnostic.code == ErrorCode.CONFIG, label
        assert exc_s_ext.value.diagnostic.field == "loss.params.interaction_weights[1]", label

        with pytest.raises(HallucinationLabError) as exc_b_ext:
            multichain.check(
                target_operation="batch",
                inputs={"output_dir": str(tmp_path / f"bat_ext_{label}")},
                batch_config=q_no_ref,
                extensions=ext,
            )
        assert exc_b_ext.value.diagnostic.code == ErrorCode.CONFIG, label
        assert exc_b_ext.value.diagnostic.field == "loss.params.interaction_weights[1]", label

    # 5. Caller-supplied custom LossProtocol object reusing built-in loss_id keeps param freedom while enforcing copy parity
    same_id_params = {"custom_only_param": 7}
    same_id_cfg = copy.deepcopy(multichain.build_multichain_config(weights_path=fake_w))
    same_id_cfg["loss"]["params"] = same_id_params
    same_id_cfg["loss"]["comparability_scope"] = "custom"
    same_id_ext = ExtensionBindings(opt_loss=_make_dummy_custom_loss(multichain.MULTICHAIN_LOSS_ID, same_id_params))
    _req_s, m_ext_s = app_common._prepare_single(
        mc_api.MULTICHAIN_APP_SPEC, "check", config=same_id_cfg, extensions=same_id_ext
    )
    assert m_ext_s is not None and m_ext_s.opt_loss is same_id_ext.opt_loss
    assert resolve_config(config=same_id_cfg, operation="run").effective["loss"]["params"] == same_id_params

    same_id_bad_copy = copy.deepcopy(same_id_cfg)
    same_id_bad_copy["problem"]["states"][0]["design_bindings"][1]["var_id"] = "group_b"
    with pytest.raises(HallucinationLabError) as exc_same_id_copy:
        multichain.check(target_operation="run", config=same_id_bad_copy, extensions=same_id_ext)
    assert exc_same_id_copy.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_same_id_copy.value.diagnostic.field == "problem.states[0].design_bindings[1]"


# =============================================================================
# 2. End-to-end CPU integration tests (requires JAX + AF3)
# =============================================================================


def test_multichain_end_to_end_homomer_heteromer_fixed_partial_batch_resume(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    short_sched = {
        "kind": "colabdesign_3stage",
        "soft_iters": 1,
        "temp_iters": 1,
        "hard_iters": 1,
        "recycle_count": 0,
        "recycle_grad_mode": "last_only",
        "learning_rate": 0.25,
    }
    fp32_prec = {
        "tier": "native",
        "param_dtype": "float32",
        "model_compute_dtype": "float32",
        "model_weights_storage_dtype": "float32",
        "output_dtype": "float32",
        "loss_dtype": "float32",
        "matmul_precision": "highest",
        "flash_attention_implementation": "xla",
        "use_glu_kernel": False,
    }
    model_native = {"implementation": "native", "num_msa": 2, "msa_sampling": "fixed"}

    # (A) De novo A2B2 shared-copy complex: verify single forward per step, shared copies stay identical,
    #     independent groups diverge, and Final/Best each come from one coherent commit_seq (no splicing).
    observed_identities: list[tuple[list[int], list[int]]] = []

    def _on_fwd(_c, _f, _a, ident):
        observed_identities.append((
            np.asarray(ident.entity_id).tolist(),
            np.asarray(ident.sym_id).tolist(),
        ))

    adapter = _make_toy_adapter(num_msa=2, on_forward=_on_fwd)
    cfg_a2b2 = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {"group_id": "group_a", "chain_ids": ["A", "C"], "length": 14},
            {"group_id": "group_b", "chain_ids": ["B", "D"], "length": 14},
        ],
        interactions=[["A", "B"], ["A", "D"], ["C", "B"], ["C", "D"]],
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    a2b2_dir = tmp_path / "a2b2_run"
    rc = receipt_to_dict(multichain.run(output_dir=a2b2_dir, config=cfg_a2b2, adapter=adapter))
    assert rc["run_status"] == "COMPLETED"
    multichain.export(run_dir=a2b2_dir, output_dir=tmp_path / "a2b2_exp", format="json")
    summary = json.loads((tmp_path / "a2b2_exp/summary.json").read_text(encoding="utf-8"))

    # Verify per-chain and per-interface terms are all logged and Final/Best are coherent single-step records
    expected_terms = {
        "inter_contact", "intra_contact", "interface_entropy", "inter_contact_nll", "intra_contact_nll",
        "intra_contact:A", "intra_contact:C", "intra_contact:B", "intra_contact:D",
        "inter_contact:A-B", "interface_entropy:A-B",
        "inter_contact:A-D", "interface_entropy:A-D",
        "inter_contact:C-B", "interface_entropy:C-B",
        "inter_contact:C-D", "interface_entropy:C-D",
    }
    history_doc = json.loads((tmp_path / "a2b2_exp/history.json").read_text(encoding="utf-8"))
    history_by_seq = {rec_h["commit_seq"]: rec_h for rec_h in history_doc["commits"]}

    for role in ("final", "best"):
        entry = summary[role]
        cseq = entry["commit_seq"]
        assert cseq in history_by_seq
        hist_cand = history_by_seq[cseq]["candidate"]
        cand = entry["candidate_eval"]["candidate"]
        # Final/Best chain group must exactly match the single commit_seq in history (never spliced across steps)
        assert cand["state_chain_seqs"] == hist_cand["state_chain_seqs"]
        assert cand["var_seqs"] == hist_cand["var_seqs"]
        seqs = cand["state_chain_seqs"]["multichain_design"]
        assert seqs["A"] == seqs["C"] == cand["var_seqs"]["group_a"]
        assert seqs["B"] == seqs["D"] == cand["var_seqs"]["group_b"]
        assert set(entry["candidate_eval"]["eval_terms"].keys()) == expected_terms

    # Verify AF3 identity assigned shared entity_id + distinct sym_id (1, 2) to copies A/C and B/D
    last_ent, last_sym = observed_identities[-1]
    assert last_ent[0:14] == last_ent[14:28]  # A and C same entity_id
    assert last_sym[0] == 1 and last_sym[14] == 2
    assert last_ent[28:42] == last_ent[42:56]  # B and D same entity_id
    assert last_sym[28] == 1 and last_sym[42] == 2

    # (B) Fixed chain + partially edited homodimer + full redesign heteromer + wt score
    fixed_seq = "KVFGRCELAAAMKRHGLD"
    part_seq = "MKTAYIAKQRQISFVKSH"
    edit_pos = [3, 4, 8, 9, 14]
    cfg_mix = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {"group_id": "anchor", "chain_id": "A", "sequence": fixed_seq, "fixed": True},
            {"group_id": "dimer", "chain_ids": ["B", "C"], "sequence": part_seq, "editable_residues_1based": edit_pos},
        ],
        interactions=[["A", "B"], ["A", "C"]],
        schedule=short_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    sc_wt = receipt_to_dict(multichain.score(config=cfg_mix, wt=True, adapter=_make_toy_adapter(num_msa=2)))
    assert sc_wt["request_status"] == "DONE"
    mix_dir = tmp_path / "mix_run"
    rc_mix = receipt_to_dict(multichain.run(output_dir=mix_dir, config=cfg_mix, adapter=_make_toy_adapter(num_msa=2)))
    assert rc_mix["run_status"] == "COMPLETED"
    multichain.export(run_dir=mix_dir, output_dir=tmp_path / "mix_exp", format="json")
    s_mix = json.loads((tmp_path / "mix_exp/summary.json").read_text(encoding="utf-8"))
    for role in ("final", "best"):
        seqs = s_mix[role]["candidate_eval"]["candidate"]["state_chain_seqs"]["multichain_design"]
        assert seqs["A"] == fixed_seq
        assert seqs["B"] == seqs["C"]
        for i0, ch in enumerate(part_seq):
            if (i0 + 1) not in edit_pos:
                assert seqs["B"][i0] == ch, f"Fixed residue {i0 + 1} mutated in {role}!"

    # (C) Resume from snapshot & multi-seed batch
    long_sched = {**short_sched, "soft_iters": 2, "temp_iters": 1, "hard_iters": 1}
    cfg_res = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[{"group_id": "homo", "chain_ids": ["A", "B", "C"], "length": 12}],
        interactions=[["A", "B"], ["B", "C"], ["A", "C"]],
        schedule=long_sched,
        eval_recycle_count=0,
        precision=fp32_prec,
        model=model_native,
    )
    # Run 4 steps with live checkpoint after step 1 + stop after snapshot, then resume to completion
    res_src = tmp_path / "homo_src"
    ctl_state: dict[str, Any] = {"rdir": None, "ckpt_sent": False, "stop_sent": False}

    def _on_started(_rid: str, rdir: Path) -> None:
        ctl_state["rdir"] = rdir

    def _on_res_fwd(call_idx: int, _f: Any, _a: Any, _i: Any) -> None:
        rdir = ctl_state["rdir"]
        if rdir is None:
            return
        # Call 1 = commit 0 eval; Call 2 = step 1 opt -> request checkpoint so commit 1 snapshots cleanly
        if call_idx == 2 and not ctl_state["ckpt_sent"]:
            ctl_state["ckpt_sent"] = True
            multichain.checkpoint(run_dir=rdir)
        # Call 4 = step 2 opt -> snapshot at commit 1 is confirmed; request graceful stop
        elif call_idx == 4 and not ctl_state["stop_sent"]:
            ctl_state["stop_sent"] = True
            multichain.stop(run_dir=rdir)

    rc_src = receipt_to_dict(
        multichain.run(
            output_dir=res_src,
            config=cfg_res,
            adapter=_make_toy_adapter(num_msa=2, on_forward=_on_res_fwd),
            on_run_started=_on_started,
        )
    )
    assert rc_src["run_status"] == "STOPPED"
    st_src = receipt_to_dict(multichain.status(run_dir=res_src))
    snaps = st_src["payload"]["snapshots"]
    assert snaps, st_src
    snap_id = snaps[-1]["snapshot_id"]
    res_dst = tmp_path / "homo_resumed"
    rc_res = receipt_to_dict(
        multichain.resume(
            output_dir=res_dst,
            run_dir=res_src,
            snapshot_id=snap_id,
            adapter=_make_toy_adapter(num_msa=2),
        )
    )
    assert rc_res["run_status"] == "COMPLETED"
    multichain.export(run_dir=res_dst, output_dir=tmp_path / "homo_res_exp", format="json")
    s_res = json.loads((tmp_path / "homo_res_exp/summary.json").read_text(encoding="utf-8"))
    assert s_res["num_opt_steps"] == 4
    seqs_res = s_res["final"]["candidate_eval"]["candidate"]["state_chain_seqs"]["multichain_design"]
    assert seqs_res["A"] == seqs_res["B"] == seqs_res["C"]

    bat_dir = tmp_path / "mc_batch"
    brc = receipt_to_dict(
        multichain.batch(output_dir=bat_dir, config=cfg_mix, seeds=[11, 22], adapter=_make_toy_adapter(num_msa=2))
    )
    assert brc["request_status"] == "DONE"
    assert brc["payload"]["batch_status"] == "COMPLETED"
    assert len(brc["payload"]["tasks"]) == 2


def test_multichain_fixed_residues_prepare_candidate_and_core_editable_conflict(tmp_path: Path) -> None:
    """Verify identical no-sequence fixed_residues materialize identical copies and editable overlap delegates to core."""
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    from hallucination_lab.api.inputs import _build_problem_input_spec, build_candidate_from_var_seqs
    from hallucination_lab.core.inputs import prepare_problem

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    # 1. Identical fixed_residues on both copies without sequence -> A and B materialize identically
    cfg_ok = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {
                "group_id": "dimer",
                "length": 12,
                "editable_residues_1based": list(range(2, 13)),
                "copies": [
                    {"chain_id": "A", "fixed_residues": {0: "A"}},
                    {"chain_id": "B", "fixed_residues": {"0": "A"}},
                ],
            }
        ],
        interactions=[["A", "B"]],
    )
    resolved = resolve_config(config=cfg_ok, operation="run")
    spec, _, _ = _build_problem_input_spec(resolved.effective, precision_policy=PrecisionPolicy.fp32_verification())
    pp = prepare_problem(spec)
    cand = build_candidate_from_var_seqs(pp, {"dimer": "C" * 11})
    seqs = cand.state_chain_seqs["multichain_design"]
    assert seqs["A"] == "ACCCCCCCCCCC"
    assert seqs["B"] == "ACCCCCCCCCCC"

    # 2. fixed_residues landing on an editable position reuses existing core CONTRACT rejection
    cfg_overlap = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {
                "group_id": "dimer",
                "length": 12,
                "editable_residues_1based": list(range(2, 13)),
                "copies": [
                    {"chain_id": "A", "fixed_residues": {0: "A", 1: "G"}},
                    {"chain_id": "B", "fixed_residues": {0: "A"}},
                ],
            }
        ],
        interactions=[["A", "B"]],
    )
    res_ov = resolve_config(config=cfg_overlap, operation="run")
    spec_ov, _, _ = _build_problem_input_spec(res_ov.effective, precision_policy=PrecisionPolicy.fp32_verification())
    with pytest.raises(HallucinationLabError) as exc_core:
        prepare_problem(spec_ov)
    assert exc_core.value.diagnostic.code == ErrorCode.CONTRACT
    assert "declared fixed yet bound" in exc_core.value.diagnostic.message


def test_multichain_custom_loss_single_check_with_af3(tmp_path: Path) -> None:
    """Verify positive single-run check() with custom LossProtocol objects passes full AF3 preflight."""
    pytest.importorskip("alphafold3")
    from hallucination_lab.contracts.models import ExtensionBindings  # noqa: PLC0415

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    custom_params = {"free_flag": 42, "interactions": "anything"}
    custom_cfg = copy.deepcopy(multichain.build_multichain_config(weights_path=fake_w))
    custom_cfg["loss"] = {
        "id": "custom.other",
        "version": "1.0.0",
        "params": custom_params,
        "direction": "minimize",
        "comparability_scope": "custom",
    }
    rec_c = multichain.check(
        target_operation="run",
        config=custom_cfg,
        extensions=ExtensionBindings(opt_loss=_make_dummy_custom_loss("custom.other", custom_params)),
    )
    assert rec_c.request_status == "DONE"
    assert rec_c.payload["ok"] is True

    same_id_params = {"custom_only_param": 7}
    same_id_cfg = copy.deepcopy(multichain.build_multichain_config(weights_path=fake_w))
    same_id_cfg["loss"]["params"] = same_id_params
    same_id_cfg["loss"]["comparability_scope"] = "custom"
    rec_s = multichain.check(
        target_operation="run",
        config=same_id_cfg,
        extensions=ExtensionBindings(opt_loss=_make_dummy_custom_loss(multichain.MULTICHAIN_LOSS_ID, same_id_params)),
    )
    assert rec_s.request_status == "DONE"
    assert rec_s.payload["ok"] is True


# =============================================================================
# 4. Cyclic symmetry (C2 / C3 / C4) config, validation, bindings & end-to-end tests
# =============================================================================


def _make_asymmetric_toy_adapter(*, num_msa: int = 2, on_forward: Any | None = None) -> Any:
    """Toy adapter with per-token position-dependent projections so chain symmetry is genuinely broken."""
    import jax
    import jax.numpy as jnp

    from hallucination_lab.contracts import DiffDeclaration, DistogramOutput, PrecisionPolicy, StateForwardOutput

    class _AsymToyAdapter:
        model_digest = "toy_multichain_asym_symmetry_adapter"
        adapter_digest = "toy_multichain_asym_symmetry_adapter"
        weights_digest = "toy_multichain_asym_no_af3_weights"

        def __init__(self) -> None:
            self.precision_policy = PrecisionPolicy.fp32_verification()
            self.num_msa = num_msa
            self.msa_sampling = "fixed"
            self.remat_pairformer = False
            self.remat_recycle = False
            rng = np.random.default_rng(2026)
            self._w = rng.normal(0.0, 0.35, size=(31, 64))
            self._pos_scale = rng.uniform(0.6, 1.5, size=(64, 1))
            self._calls = 0

        def forward(
            self,
            feats_s: Any,
            atom_map_s: Any,
            identity_s: Any,
            recycles: int,
            rng_key: Any,
            *,
            recycle_grad_mode: str = "full",
            return_aux_embeddings: bool = False,
        ) -> StateForwardOutput:
            self._calls += 1
            if on_forward is not None:
                on_forward(self._calls, feats_s, atom_map_s, identity_s)
            t_s = feats_s.num_tokens
            dtype = jnp.asarray(feats_s.aatype_feat).dtype
            aa_t = jnp.asarray(feats_s.aatype_feat, dtype=dtype)[:t_s]
            prof_t = jnp.asarray(feats_s.profile, dtype=dtype)[:t_s]
            w = jnp.asarray(self._w, dtype=dtype)
            scale = jnp.asarray(self._pos_scale[:t_s], dtype=dtype)
            proj = ((aa_t + 0.5 * prof_t) @ w) * scale
            half = proj[:, None, :] + 0.5 * proj[None, :, :]
            logits = half + jnp.swapaxes(half, 0, 1)
            probs = jax.nn.softmax(logits, axis=-1)
            contact_probs = jnp.sum(probs[..., :19], axis=-1)
            dgram = DistogramOutput(
                logits=logits,
                probs=probs,
                bin_edges=jnp.linspace(2.3125, 21.6875, 63, dtype=dtype),
                contact_probs=contact_probs,
                pair_valid_mask=jnp.ones((t_s, t_s), dtype=jnp.bool_),
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
            )
            return StateForwardOutput(
                state_id=feats_s.state_id,
                distogram=dgram,
                aux_outputs={},
                recycle_count=recycles,
                recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
                model_digest=self.adapter_digest,
                weights_digest=self.weights_digest,
                topology_digest=feats_s.topology_digest,
                atom_map_digest=atom_map_s.atom_map_digest,
                identity_digest=identity_s.identity_digest,
                precision_policy_digest=self.precision_policy.policy_digest,
                finite_ok=True,
                diff_declaration=DiffDeclaration(diff_kind="analytic"),
            )

    return _AsymToyAdapter()


def test_multichain_symmetry_config_validation_and_custom_bindings(tmp_path: Path) -> None:
    """Validate symmetry schema, units coverage, role parity, cyclic closure, overrides, and custom bindings."""
    from hallucination_lab.contracts.models import ExtensionBindings, ExtensionRef

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")

    # 1. Default preset leaves symmetry disabled (omitted from loss.params)
    cfg_default = multichain.build_multichain_config(weights_path=fake_w)
    assert "symmetry" not in cfg_default["loss"]["params"]

    # 2. Valid C2 A2B2 via parameter and via dotted overrides (--set equivalent)
    cfg_c2 = multichain.build_multichain_config(
        weights_path=fake_w,
        symmetry={"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1},
    )
    assert cfg_c2["loss"]["params"]["symmetry"] == {
        "type": "C2",
        "units": [["A", "B"], ["C", "D"]],
        "weight": 0.1,
    }
    cfg_c2_ov = multichain.build_multichain_config(
        weights_path=fake_w,
        overrides=[
            'loss.params.symmetry.type="C2"',
            'loss.params.symmetry.units=[["A","B"],["C","D"]]',
            "loss.params.symmetry.weight=0.1",
        ],
    )
    assert cfg_c2_ov["loss"]["params"]["symmetry"] == cfg_c2["loss"]["params"]["symmetry"]

    # Valid C3 and C4 homomers (including explicit weight=0.0)
    cfg_c3 = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[{"group_id": "sub", "chain_ids": ["A", "B", "C"], "length": 16}],
        interactions=[["A", "B"], ["B", "C"], ["C", "A"]],
        symmetry={"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 1.0},
    )
    assert cfg_c3["loss"]["params"]["symmetry"]["type"] == "C3"

    cfg_c4_zero = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[{"group_id": "sub", "chain_ids": ["A", "B", "C", "D"], "length": 16}],
        interactions=[["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]],
        symmetry={"type": "C4", "units": [["A"], ["B"], ["C"], ["D"]], "weight": 0.0},
    )
    assert cfg_c4_zero["loss"]["params"]["symmetry"]["weight"] == 0.0

    # Valid C2 with fixed identical scaffold chains + editable shared partner chains
    cfg_c2_partial = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=[
            {"group_id": "scaf", "chain_ids": ["A", "C"], "sequence": "ACDEFGHIKLMN", "fixed": True},
            {"group_id": "part", "chain_ids": ["B", "D"], "sequence": "PQRSTVWYACDE", "editable_residues_1based": [1, 2, 3]},
        ],
        interactions=[["A", "B"], ["C", "D"], ["A", "D"], ["C", "B"]],
        symmetry={"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": 0.5},
    )
    assert cfg_c2_partial["loss"]["params"]["symmetry"]["type"] == "C2"

    # 3. Exhaustive invalid symmetry schema / topology / role parity rejections
    bad_specs = [
        ("not_a_map", "loss.params.symmetry"),
        ({"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1, "extra": 1}, "loss.params.symmetry.extra"),
        ({"type": "C2", "units": [["A", "B"], ["C", "D"]]}, "loss.params.symmetry.weight"),
        ({"units": [["A", "B"], ["C", "D"]], "weight": 0.1}, "loss.params.symmetry.type"),
        ({"type": "D2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1}, "loss.params.symmetry.type"),
        ({"type": "c2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1}, "loss.params.symmetry.type"),
        ({"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": -0.1}, "loss.params.symmetry.weight"),
        ({"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": True}, "loss.params.symmetry.weight"),
        ({"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": float("nan")}, "loss.params.symmetry.weight"),
        ({"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": float("inf")}, "loss.params.symmetry.weight"),
        ({"type": "C3", "units": [["A", "B"], ["C", "D"]], "weight": 0.1}, "loss.params.symmetry.units"),
        ({"type": "C2", "units": [[], []], "weight": 0.1}, "loss.params.symmetry.units[0]"),
        ({"type": "C2", "units": [["A", "B"], ["C"]], "weight": 0.1}, "loss.params.symmetry.units[1]"),
        ({"type": "C2", "units": [["A", "A"], ["B", "C"]], "weight": 0.1}, "loss.params.symmetry.units[0][1]"),
        ({"type": "C2", "units": [["A", "B"], ["C", "Z"]], "weight": 0.1}, "loss.params.symmetry.units[1][1]"),
        ({"type": "C2", "units": [["A"], ["C"]], "weight": 0.1}, "loss.params.symmetry.units"),
        ({"type": "C2", "units": [["A", "B"], ["D", "C"]], "weight": 0.1}, "problem.states[0].design_bindings"),
    ]
    for bad_sym, expected_field_prefix in bad_specs:
        # 3a. Direct kwarg to build_multichain_config
        with pytest.raises(HallucinationLabError) as exc_kw:
            multichain.build_multichain_config(weights_path=fake_w, symmetry=bad_sym)
        assert exc_kw.value.diagnostic.code == ErrorCode.CONFIG
        kw_expected = expected_field_prefix.removeprefix("loss.params.")
        assert exc_kw.value.diagnostic.field.startswith(kw_expected), (
            f"kwarg bad_sym={bad_sym!r}: got field={exc_kw.value.diagnostic.field!r}, expected prefix {kw_expected!r}"
        )
        # 3b. Post-merge override path (CLI --set / TOML equivalent) prefixes with loss.params.*
        with pytest.raises(HallucinationLabError) as exc_ov:
            multichain.build_multichain_config(weights_path=fake_w, overrides={"loss": {"params": {"symmetry": bad_sym}}})
        assert exc_ov.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_ov.value.diagnostic.field.startswith(expected_field_prefix), (
            f"override bad_sym={bad_sym!r}: got field={exc_ov.value.diagnostic.field!r}, expected prefix {expected_field_prefix!r}"
        )

    with pytest.raises(HallucinationLabError) as exc_c3_open:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[{"group_id": "s", "chain_ids": ["A", "B", "C"], "length": 12}],
            interactions=[["A", "B"], ["B", "C"]],
            overrides={"loss": {"params": {"symmetry": {"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 0.1}}}},
        )
    assert exc_c3_open.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_c3_open.value.diagnostic.field.startswith("loss.params.interactions")

    with pytest.raises(HallucinationLabError) as exc_c4_open:
        multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            chain_groups=[{"group_id": "s", "chain_ids": ["A", "B", "C", "D"], "length": 12}],
            interactions=[["A", "B"], ["B", "C"], ["C", "D"]],
            overrides={"loss": {"params": {"symmetry": {"type": "C4", "units": [["A"], ["B"], ["C"], ["D"]], "weight": 0.1}}}},
        )
    assert exc_c4_open.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_c4_open.value.diagnostic.field.startswith("loss.params.interactions")

    with pytest.raises(HallucinationLabError) as exc_c2_unclosed:
        multichain.build_multichain_config(
            weights_path=fake_w,
            interactions=[["A", "B"], ["C", "D"], ["A", "D"]],
            overrides={"loss": {"params": {"symmetry": {"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1}}}},
        )
    assert exc_c2_unclosed.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_c2_unclosed.value.diagnostic.field.startswith("loss.params.interactions")

    # Post-merge state role mismatches (distinct business_entity_id, length mismatch, fixed AA mismatch)
    cfg_len_bad = copy.deepcopy(cfg_c3)
    cfg_len_bad["problem"]["states"][0]["chains"][1]["length"] = 14
    cfg_len_bad["problem"]["states"][0]["chains"][1]["business_entity_id"] = "other_ent"
    cfg_len_bad["problem"]["states"][0]["design_bindings"][1]["var_indices"] = list(range(14))
    cfg_len_bad["problem"]["states"][0]["design_bindings"][1]["residue_indices"] = list(range(14))
    with pytest.raises(HallucinationLabError) as exc_len:
        multichain.validate_merged_multichain_config(cfg_len_bad)
    assert exc_len.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_len.value.diagnostic.field == "problem.states[0].chains[1]"

    cfg_fixed_bad = copy.deepcopy(cfg_c2_partial)
    cfg_fixed_bad["problem"]["states"][0]["chains"][1]["business_entity_id"] = "scaf_other"
    cfg_fixed_bad["problem"]["states"][0]["chains"][1]["sequence"] = "GCDEFGHIKLMN"
    with pytest.raises(HallucinationLabError) as exc_fix:
        multichain.validate_merged_multichain_config(cfg_fixed_bad)
    assert exc_fix.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_fix.value.diagnostic.field == "problem.states[0].chains[1].sequence"

    # eval.loss.params.symmetry is also validated when built-in
    cfg_eval_bad = copy.deepcopy(cfg_default)
    cfg_eval_bad["eval"]["loss"] = copy.deepcopy(cfg_default["loss"])
    cfg_eval_bad["eval"]["loss"]["params"]["symmetry"] = {"type": "C2", "units": [["A", "B"], ["D", "C"]], "weight": 0.1}
    with pytest.raises(HallucinationLabError) as exc_ev:
        multichain.validate_merged_multichain_config(cfg_eval_bad)
    assert exc_ev.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ev.value.diagnostic.field.startswith("problem.states[0].design_bindings")

    # 4. Custom LossProtocol / custom ExtensionRef / custom loss_impl / named / task bindings
    cfg_custom_sym = copy.deepcopy(cfg_default)
    cfg_custom_sym["loss"]["params"]["symmetry"] = {"custom_sym_mode": "user_defined_D3"}

    for builtin_bind in (
        ExtensionBindings(opt_loss=ExtensionRef(multichain.MULTICHAIN_LOSS_LOCATOR)),
        None,
    ):
        with pytest.raises(HallucinationLabError) as exc_bi:
            multichain.check(target_operation="run", config=cfg_custom_sym, extensions=builtin_bind)
        assert exc_bi.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_bi.value.diagnostic.field == "loss.params.symmetry.custom_sym_mode"

    with pytest.raises(HallucinationLabError) as exc_bi_str:
        multichain.check(
            target_operation="run",
            config=cfg_custom_sym,
            inputs={"loss_impl": multichain.MULTICHAIN_LOSS_LOCATOR},
        )
    assert exc_bi_str.value.diagnostic.code == ErrorCode.CONFIG

    cfg_custom_id = copy.deepcopy(cfg_custom_sym)
    cfg_custom_id["loss"]["comparability_scope"] = "custom"
    from hallucination_lab.applications._common import _prepare_batch, _prepare_single
    from hallucination_lab.applications.multichain.api import MULTICHAIN_APP_SPEC

    _prepare_single(
        MULTICHAIN_APP_SPEC,
        "run",
        config=cfg_custom_id,
        extensions=ExtensionBindings(opt_loss=_make_dummy_custom_loss(multichain.MULTICHAIN_LOSS_ID, cfg_custom_id["loss"]["params"])),
    )
    _prepare_single(
        MULTICHAIN_APP_SPEC,
        "run",
        config=cfg_custom_id,
        extensions=ExtensionBindings(opt_loss=ExtensionRef("my.custom:build_loss")),
    )
    _prepare_single(
        MULTICHAIN_APP_SPEC,
        "run",
        config=cfg_custom_id,
        inputs={"loss_impl": "my.custom:build_loss"},
    )
    b_custom = {
        "version": 1,
        "tasks": [
            {"task_id": "t_custom_named", "config": cfg_custom_id, "loss_ref": "my_ref"},
            {"task_id": "t_custom_task", "config": cfg_custom_id},
        ],
    }
    _prepare_batch(
        MULTICHAIN_APP_SPEC,
        operation="batch",
        batch_config=b_custom,
        named_extensions={"my_ref": ExtensionBindings(opt_loss=ExtensionRef("my.custom:build_loss"))},
        task_extensions={"t_custom_task": ExtensionBindings(opt_loss=ExtensionRef("my.custom:build_loss"))},
    )


def test_multichain_symmetry_end_to_end_zero_weight_score_resume_and_batch(tmp_path: Path) -> None:
    """End-to-end Toy-Adapter test: symmetry metadata, terms, zero-weight parity, score, resume, and batch."""
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    short_sched = {
        "kind": "colabdesign_3stage",
        "soft_iters": 2,
        "temp_iters": 1,
        "hard_iters": 1,
        "recycle_count": 0,
        "recycle_grad_mode": "last_only",
        "learning_rate": 0.1,
    }
    fp32_prec = {
        "tier": "native",
        "param_dtype": "float32",
        "model_compute_dtype": "float32",
        "model_weights_storage_dtype": "float32",
        "output_dtype": "float32",
        "loss_dtype": "float32",
        "matmul_precision": "highest",
        "flash_attention_implementation": "xla",
        "use_glu_kernel": False,
    }
    model_native = {"implementation": "native", "num_msa": 2, "msa_sampling": "fixed"}

    def _c3_cfg(sym: dict[str, Any] | None) -> dict[str, Any]:
        return multichain.build_multichain_config(
            preset=None,
            weights_path=fake_w,
            root_seed=3,
            chain_groups=[{"group_id": "sub", "chain_ids": ["A", "B", "C"], "length": 10}],
            interactions=[["A", "B"], ["B", "C"], ["C", "A"]],
            symmetry=sym,
            schedule=short_sched,
            eval_recycle_count=0,
            precision=fp32_prec,
            model=model_native,
        )

    sym_zero = {"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 0.0}
    sym_one = {"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 1.0}
    cfg_off = _c3_cfg(None)
    cfg_zero = _c3_cfg(sym_zero)
    cfg_one = _c3_cfg(sym_one)

    d_off = tmp_path / "run_off"
    d_zero = tmp_path / "run_zero"
    d_one = tmp_path / "run_one"
    rc_off = receipt_to_dict(multichain.run(output_dir=d_off, config=cfg_off, adapter=_make_asymmetric_toy_adapter()))
    rc_zero = receipt_to_dict(multichain.run(output_dir=d_zero, config=cfg_zero, adapter=_make_asymmetric_toy_adapter()))
    rc_one = receipt_to_dict(multichain.run(output_dir=d_one, config=cfg_one, adapter=_make_asymmetric_toy_adapter()))
    assert rc_off["run_status"] == "COMPLETED"
    assert rc_zero["run_status"] == "COMPLETED"
    assert rc_one["run_status"] == "COMPLETED"

    for rdir, ename in ((d_off, "exp_off"), (d_zero, "exp_zero"), (d_one, "exp_one")):
        multichain.export(run_dir=rdir, output_dir=tmp_path / ename, format="json")

    s_off = json.loads((tmp_path / "exp_off/summary.json").read_text(encoding="utf-8"))
    s_zero = json.loads((tmp_path / "exp_zero/summary.json").read_text(encoding="utf-8"))
    s_one = json.loads((tmp_path / "exp_one/summary.json").read_text(encoding="utf-8"))
    rcfg_zero = json.loads((tmp_path / "exp_zero/resolved_config.json").read_text(encoding="utf-8"))
    rcfg_one = json.loads((tmp_path / "exp_one/resolved_config.json").read_text(encoding="utf-8"))

    assert rcfg_zero["effective"]["loss"]["params"]["symmetry"] == sym_zero
    assert rcfg_one["effective"]["loss"]["params"]["symmetry"] == sym_one
    assert s_off["final"]["candidate_eval"]["eval_score"] == s_zero["final"]["candidate_eval"]["eval_score"]
    assert s_off["final"]["candidate_eval"]["eval_terms"] == s_zero["final"]["candidate_eval"]["eval_terms"]
    assert s_off["final"]["candidate_eval"]["candidate"]["var_seqs"] == s_zero["final"]["candidate_eval"]["candidate"]["var_seqs"]
    assert s_off["best"]["commit_seq"] == s_zero["best"]["commit_seq"]

    dig_off = s_off["final"]["candidate_eval"]["eval_protocol_digest"]
    dig_zero = s_zero["final"]["candidate_eval"]["eval_protocol_digest"]
    dig_one = s_one["final"]["candidate_eval"]["eval_protocol_digest"]
    assert len({dig_off, dig_zero, dig_one}) == 3

    terms_one = s_one["final"]["candidate_eval"]["eval_terms"]
    assert terms_one["symmetry"] > 0.0
    assert abs(terms_one["symmetry_weighted"] - terms_one["symmetry"]) < 1e-6
    assert abs(s_one["final"]["candidate_eval"]["eval_score"] - (terms_one["base_loss"] + terms_one["symmetry_weighted"])) < 1e-6
    assert int(round(terms_one["symmetry_valid_comparisons"])) == 145
    assert int(round(terms_one["symmetry_valid_block_classes"])) == 2

    var_off = s_off["final"]["candidate_eval"]["candidate"]["var_seqs"]
    var_one = s_one["final"]["candidate_eval"]["candidate"]["var_seqs"]
    sc_off = receipt_to_dict(multichain.score(config=cfg_one, var_seqs=var_off, adapter=_make_asymmetric_toy_adapter()))
    sc_one = receipt_to_dict(multichain.score(config=cfg_one, var_seqs=var_one, adapter=_make_asymmetric_toy_adapter()))
    assert sc_off["payload"]["eval_protocol_digest"] == sc_one["payload"]["eval_protocol_digest"] == dig_one
    assert "base_loss" in sc_off["payload"]["eval_terms"] and "symmetry" in sc_off["payload"]["eval_terms"]

    res_src = tmp_path / "sym_res_src"
    ctl: dict[str, Any] = {"rdir": None, "ckpt": False, "stop": False}

    def _on_started(_rid: str, rdir: Path) -> None:
        ctl["rdir"] = rdir

    def _on_fwd(call_idx: int, _f: Any, _a: Any, _i: Any) -> None:
        rdir = ctl["rdir"]
        if rdir is None:
            return
        if call_idx == 2 and not ctl["ckpt"]:
            ctl["ckpt"] = True
            multichain.checkpoint(run_dir=rdir)
        elif call_idx == 4 and not ctl["stop"]:
            ctl["stop"] = True
            multichain.stop(run_dir=rdir)

    rc_src = receipt_to_dict(
        multichain.run(
            output_dir=res_src,
            config=cfg_one,
            adapter=_make_asymmetric_toy_adapter(on_forward=_on_fwd),
            on_run_started=_on_started,
        )
    )
    assert rc_src["run_status"] == "STOPPED"
    snaps = receipt_to_dict(multichain.status(run_dir=res_src))["payload"]["snapshots"]
    assert snaps
    res_dst = tmp_path / "sym_res_dst"
    rc_res = receipt_to_dict(
        multichain.resume(
            output_dir=res_dst,
            run_dir=res_src,
            snapshot_id=snaps[-1]["snapshot_id"],
            adapter=_make_asymmetric_toy_adapter(),
        )
    )
    assert rc_res["run_status"] == "COMPLETED"
    multichain.export(run_dir=res_dst, output_dir=tmp_path / "sym_res_exp", format="json")
    s_res = json.loads((tmp_path / "sym_res_exp/summary.json").read_text(encoding="utf-8"))
    rcfg_res = json.loads((tmp_path / "sym_res_exp/resolved_config.json").read_text(encoding="utf-8"))
    assert rcfg_res["effective"]["loss"]["params"]["symmetry"] == sym_one
    assert s_res["final"]["candidate_eval"]["eval_protocol_digest"] == dig_one
    assert abs(s_res["final"]["candidate_eval"]["eval_score"] - s_one["final"]["candidate_eval"]["eval_score"]) < 1e-6
    assert s_res["best"]["commit_seq"] == s_one["best"]["commit_seq"]

    bat_dir = tmp_path / "sym_batch"
    brc = receipt_to_dict(
        multichain.batch(output_dir=bat_dir, config=cfg_one, seeds=[5, 6], adapter=_make_asymmetric_toy_adapter())
    )
    assert brc["request_status"] == "DONE"
    assert brc["payload"]["batch_status"] == "COMPLETED"
    assert len(brc["payload"]["tasks"]) == 2


def test_multichain_symmetry_builtin_instances_and_public_aliases_reject_role_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built-in instances and public export aliases must enforce symmetry role parity in run/score/batch."""
    from hallucination_lab.applications import multichain  # noqa: PLC0415
    from hallucination_lab.contracts.models import ExtensionBindings, ExtensionRef, RequestStatus  # noqa: PLC0415

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"fake")

    cfg_good_nosym = multichain.build_multichain_config(weights_path=fake_w)
    cfg_good_sym = multichain.build_multichain_config(
        weights_path=fake_w,
        symmetry={"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1},
    )
    cfg_bad = multichain.build_multichain_config(weights_path=fake_w)
    # Graph is closed and lengths match, but A (group_a) <-> D (group_b) violates shared-variable role parity.
    cfg_bad["loss"]["params"]["symmetry"] = {"type": "C2", "units": [["A", "B"], ["D", "C"]], "weight": 0.1}
    p_bad = copy.deepcopy(cfg_bad["loss"]["params"])
    p_good = copy.deepcopy(cfg_good_sym["loss"]["params"])
    score_in = {"candidate": {"var_seqs": {"group_a": "A" * 64, "group_b": "G" * 64}}}

    inst_bad = multichain.build_multichain_loss(**p_bad)
    inst_good = multichain.build_multichain_loss(**p_good)
    alias_ref = ExtensionRef("hallucination_lab.applications.multichain:build_multichain_loss")
    cls_alias_ref = ExtensionRef("hallucination_lab.applications.multichain:MultichainDesignLoss")
    cls_canon_ref = ExtensionRef("hallucination_lab.applications.multichain.loss:MultichainDesignLoss")

    # Module re-exporting built-in factory and prebuilt built-in instance
    mod_file = tmp_path / "mc_builtin_alias_mod.py"
    mod_file.write_text(
        "from hallucination_lab.applications import multichain as m\n"
        "reexport_factory = m.build_multichain_loss\n"
        f"PREBUILT_BAD = m.build_multichain_loss(**{p_bad!r})\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    # 1. Single run check rejections across instances, public aliases, class refs, CLI impl, and eval_loss fallback
    for ext in (
        ExtensionBindings(opt_loss=inst_bad),
        ExtensionBindings(opt_loss=multichain.MultichainDesignLoss(**p_bad)),
        ExtensionBindings(opt_loss=alias_ref),
        ExtensionBindings(opt_loss="hallucination_lab.applications.multichain:build_multichain_loss"),
        ExtensionBindings(opt_loss=cls_alias_ref),
        ExtensionBindings(opt_loss=cls_canon_ref),
        ExtensionBindings(opt_loss=ExtensionRef("mc_builtin_alias_mod:reexport_factory")),
        ExtensionBindings(opt_loss=ExtensionRef("mc_builtin_alias_mod:PREBUILT_BAD")),
        ExtensionBindings(
            opt_loss=_make_dummy_custom_loss(multichain.MULTICHAIN_LOSS_ID, p_bad),
            eval_loss=inst_bad,
        ),
        ExtensionBindings(
            opt_loss=_make_dummy_custom_loss(multichain.MULTICHAIN_LOSS_ID, p_bad),
            eval_loss=alias_ref,
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            multichain.check(target_operation="run", config=cfg_bad, extensions=ext)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG

    # CLI --loss-impl with public alias
    with pytest.raises(HallucinationLabError) as ei_cli:
        multichain.check(
            target_operation="run",
            config=cfg_bad,
            inputs={"loss_impl": "hallucination_lab.applications.multichain:build_multichain_loss"},
        )
    assert ei_cli.value.diagnostic.code == ErrorCode.CONFIG

    # Live built-in instance with bad symmetry against a valid cfg (must validate the instance's actual params!)
    with pytest.raises(HallucinationLabError) as ei_inst_mismatch:
        multichain.check(
            target_operation="run",
            config=cfg_good_nosym,
            extensions=ExtensionBindings(opt_loss=inst_bad),
        )
    assert ei_inst_mismatch.value.diagnostic.code == ErrorCode.CONFIG

    # 2. Score preflight rejections (via opt_loss fallback, explicit eval_loss instance, and eval_loss alias)
    for ext in (
        ExtensionBindings(opt_loss=inst_bad),
        ExtensionBindings(eval_loss=inst_bad),
        ExtensionBindings(eval_loss=alias_ref),
        ExtensionBindings(
            opt_loss=_make_dummy_custom_loss(multichain.MULTICHAIN_LOSS_ID, p_bad),
            eval_loss=inst_bad,
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei_sc:
            multichain.check(target_operation="score", config=cfg_bad, inputs=score_in, extensions=ext)
        assert ei_sc.value.diagnostic.code == ErrorCode.CONFIG

    # Explicit [eval.loss] with bad symmetry + built-in eval_loss instance or alias
    cfg_eval_bad = copy.deepcopy(cfg_good_sym)
    cfg_eval_bad["eval"]["loss"] = copy.deepcopy(cfg_bad["loss"])
    for eval_b in (inst_bad, alias_ref):
        with pytest.raises(HallucinationLabError) as ei_ev:
            multichain.check(
                target_operation="run",
                config=cfg_eval_bad,
                extensions=ExtensionBindings(opt_loss=inst_good, eval_loss=eval_b),
            )
        assert ei_ev.value.diagnostic.code == ErrorCode.CONFIG

    # 3. Named queue batch, task_extensions, CLI bindings, and seed-sweep batch rejections
    bcfg_named = {
        "version": 1,
        "tasks": [{"task_id": "t1", "config": copy.deepcopy(cfg_bad), "loss_ref": "builtin"}],
    }
    for named_b in (ExtensionBindings(opt_loss=inst_bad), ExtensionBindings(opt_loss=alias_ref)):
        with pytest.raises(HallucinationLabError) as ei_bn:
            multichain.check(
                target_operation="batch",
                batch_config=bcfg_named,
                named_extensions={"builtin": named_b},
            )
        assert ei_bn.value.diagnostic.code == ErrorCode.CONFIG

    with pytest.raises(HallucinationLabError) as ei_bcli:
        multichain.check(
            target_operation="batch",
            batch_config=bcfg_named,
            inputs={"loss_bindings": ["builtin=hallucination_lab.applications.multichain:build_multichain_loss"]},
        )
    assert ei_bcli.value.diagnostic.code == ErrorCode.CONFIG

    bcfg_task = {"version": 1, "tasks": [{"task_id": "t1", "config": copy.deepcopy(cfg_bad)}]}
    for task_b in (ExtensionBindings(opt_loss=inst_bad), ExtensionBindings(opt_loss=alias_ref)):
        with pytest.raises(HallucinationLabError) as ei_bt:
            multichain.check(
                target_operation="batch",
                batch_config=bcfg_task,
                task_extensions={"t1": task_b},
            )
        assert ei_bt.value.diagnostic.code == ErrorCode.CONFIG

    with pytest.raises(HallucinationLabError) as ei_bs:
        multichain.check(
            target_operation="batch",
            config=cfg_bad,
            seeds=[0, 1],
            extensions=ExtensionBindings(opt_loss=inst_bad),
        )
    assert ei_bs.value.diagnostic.code == ErrorCode.CONFIG

    with pytest.raises(HallucinationLabError) as ei_bs_default:
        multichain.check(
            target_operation="batch",
            seeds=[0, 1],
            weights_path=fake_w,
            extensions=ExtensionBindings(opt_loss=inst_bad),
        )
    assert ei_bs_default.value.diagnostic.code == ErrorCode.CONFIG

    with pytest.raises(HallucinationLabError) as ei_bs_task:
        multichain.check(
            target_operation="batch",
            config=cfg_bad,
            seeds=[0, 1],
            task_extensions={
                "seed_0": ExtensionBindings(opt_loss=_make_dummy_custom_loss(multichain.MULTICHAIN_LOSS_ID, p_bad)),
                "seed_1": ExtensionBindings(opt_loss=inst_bad),
            },
        )
    assert ei_bs_task.value.diagnostic.code == ErrorCode.CONFIG


def test_multichain_symmetry_valid_builtin_aliases_overrides_and_custom_same_id_freedom_with_af3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid built-in instances/aliases/overrides pass full AF3 preflight, while custom same-ID losses retain freedom."""
    pytest.importorskip("alphafold3")
    from hallucination_lab.applications import multichain  # noqa: PLC0415
    from hallucination_lab.contracts.models import ExtensionBindings, ExtensionRef, RequestStatus  # noqa: PLC0415

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"fake")

    cfg_good_sym = multichain.build_multichain_config(
        weights_path=fake_w,
        symmetry={"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1},
    )
    cfg_bad = multichain.build_multichain_config(weights_path=fake_w)
    cfg_bad["loss"]["params"]["symmetry"] = {"type": "C2", "units": [["A", "B"], ["D", "C"]], "weight": 0.1}
    p_good = copy.deepcopy(cfg_good_sym["loss"]["params"])
    p_bad = copy.deepcopy(cfg_bad["loss"]["params"])
    score_in = {"candidate": {"var_seqs": {"group_a": "A" * 64, "group_b": "G" * 64}}}

    inst_good = multichain.build_multichain_loss(**p_good)
    inst_bad = multichain.build_multichain_loss(**p_bad)
    alias_ref = ExtensionRef("hallucination_lab.applications.multichain:build_multichain_loss")

    # 1. Valid built-in instances, public aliases, and fixing overrides succeed on run, score, and named batch
    for ext in (ExtensionBindings(opt_loss=inst_good), ExtensionBindings(opt_loss=alias_ref)):
        rc = multichain.check(target_operation="run", config=cfg_good_sym, extensions=ext)
        assert rc.request_status == RequestStatus.DONE

    rc_ov = multichain.check(
        target_operation="run",
        config=cfg_bad,
        overrides={"loss": {"params": {"symmetry": {"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1}}}},
        extensions=ExtensionBindings(opt_loss=alias_ref),
    )
    assert rc_ov.request_status == RequestStatus.DONE

    for ext in (ExtensionBindings(eval_loss=inst_good), ExtensionBindings(eval_loss=alias_ref)):
        rc_sc = multichain.check(target_operation="score", config=cfg_good_sym, inputs=score_in, extensions=ext)
        assert rc_sc.request_status == RequestStatus.DONE

    bcfg_good_named = {
        "version": 1,
        "tasks": [{"task_id": "t1", "config": copy.deepcopy(cfg_good_sym), "loss_ref": "builtin"}],
    }
    for named_b in (ExtensionBindings(opt_loss=inst_good), ExtensionBindings(opt_loss=alias_ref)):
        rc_bn = multichain.check(
            target_operation="batch",
            batch_config=bcfg_good_named,
            named_extensions={"builtin": named_b},
        )
        assert rc_bn.request_status == RequestStatus.DONE

    # Mismatched cfg(bad) vs live built-in instance(good) is still blocked by engine CONTRACT check
    with pytest.raises(HallucinationLabError) as ei_mm:
        multichain.check(
            target_operation="run",
            config=cfg_bad,
            extensions=ExtensionBindings(opt_loss=inst_good),
        )
    assert ei_mm.value.diagnostic.code == ErrorCode.CONTRACT

    # 2. Custom same-ID LossProtocol instance, custom subclass, custom factory ref, and score eval_loss override stay free
    from hallucination_lab.applications.multichain.defaults import MULTICHAIN_LOSS_COMPARABILITY_SCOPE  # noqa: PLC0415

    custom_same_id = _make_dummy_custom_loss(
        multichain.MULTICHAIN_LOSS_ID,
        p_bad,
        comparability_scope=MULTICHAIN_LOSS_COMPARABILITY_SCOPE,
    )

    class _CustomSubclassLoss(multichain.MultichainDesignLoss):
        pass

    rc_custom = multichain.check(
        target_operation="run",
        config=cfg_bad,
        extensions=ExtensionBindings(opt_loss=custom_same_id),
    )
    assert rc_custom.request_status == RequestStatus.DONE

    rc_custom_seeds = multichain.check(
        target_operation="batch",
        config=cfg_bad,
        seeds=[0, 1],
        task_extensions={
            "seed_0": ExtensionBindings(opt_loss=custom_same_id),
            "seed_1": ExtensionBindings(opt_loss=custom_same_id),
        },
    )
    assert rc_custom_seeds.request_status == RequestStatus.DONE

    rc_sub = multichain.check(
        target_operation="run",
        config=cfg_bad,
        extensions=ExtensionBindings(opt_loss=_CustomSubclassLoss(**p_bad)),
    )
    assert rc_sub.request_status == RequestStatus.DONE

    rc_score_ov = multichain.check(
        target_operation="score",
        config=cfg_bad,
        inputs=score_in,
        extensions=ExtensionBindings(
            opt_loss=inst_bad,
            eval_loss=custom_same_id,
        ),
    )
    assert rc_score_ov.request_status == RequestStatus.DONE

    mod_file = tmp_path / "mc_custom_same_id_factory.py"
    mod_file.write_text(
        "from hallucination_lab.applications import multichain as m\n"
        "from hallucination_lab.applications.multichain.defaults import MULTICHAIN_LOSS_COMPARABILITY_SCOPE\n"
        "from hallucination_lab.contracts import DiffDeclaration, LossMetadata\n"
        "class CustomFactoryLoss:\n"
        "    def __init__(self, **params):\n"
        "        self._meta = LossMetadata(\n"
        "            loss_id=m.MULTICHAIN_LOSS_ID,\n"
        "            loss_version=m.MULTICHAIN_LOSS_VERSION,\n"
        "            params=dict(params),\n"
        "            term_descriptions={'custom': 'custom'},\n"
        "            direction='minimize',\n"
        "            comparability_scope=MULTICHAIN_LOSS_COMPARABILITY_SCOPE,\n"
        "            diff_declaration=DiffDeclaration(diff_kind='analytic'),\n"
        "        )\n"
        "    @property\n"
        "    def metadata(self):\n"
        "        return self._meta\n"
        "    def compute(self, loss_input):\n"
        "        raise AssertionError('unused')\n"
        "def make_custom(**params):\n"
        "    return CustomFactoryLoss(**params)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    rc_fac = multichain.check(
        target_operation="run",
        config=cfg_bad,
        extensions=ExtensionBindings(opt_loss=ExtensionRef("mc_custom_same_id_factory:make_custom")),
    )
    assert rc_fac.request_status == RequestStatus.DONE


def test_multichain_default_preset_deferred_validation_and_ov_init_semantics(tmp_path: Path) -> None:
    """Verify omitted-config default preset preserves builder OV preprocessing and defers loss validation (no AF3)."""
    from hallucination_lab.applications import _common as app_common  # noqa: PLC0415
    from hallucination_lab.applications import multichain  # noqa: PLC0415
    from hallucination_lab.applications.multichain import api as mc_api  # noqa: PLC0415
    from hallucination_lab.applications.multichain.defaults import (  # noqa: PLC0415
        MULTICHAIN_DEFAULT_LOSS_REF,
        MULTICHAIN_LOSS_COMPARABILITY_SCOPE,
        _build_multichain_config_unvalidated,
    )
    from hallucination_lab.contracts.models import ExtensionBindings, ExtensionRef  # noqa: PLC0415

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"fake")

    base_cfg = multichain.build_multichain_config(weights_path=fake_w)
    custom_params = copy.deepcopy(base_cfg["loss"]["params"])
    custom_params["symmetry"] = {"custom_sym_mode": "free"}
    ov_custom = {"loss.params.symmetry": {"custom_sym_mode": "free"}}
    bad_role_sym = {"type": "C2", "units": [["A", "B"], ["D", "C"]], "weight": 0.1}
    ov_bad_role = {"loss.params.symmetry": bad_role_sym}
    p_bad_role = copy.deepcopy(base_cfg["loss"]["params"])
    p_bad_role["symmetry"] = bad_role_sym
    inst_bad = multichain.build_multichain_loss(**p_bad_role)
    alias_ref = ExtensionRef("hallucination_lab.applications.multichain:build_multichain_loss")
    custom_loss = _make_dummy_custom_loss(
        multichain.MULTICHAIN_LOSS_ID,
        custom_params,
        comparability_scope=MULTICHAIN_LOSS_COMPARABILITY_SCOPE,
    )
    seqs = {"group_a": "A" * 64, "group_b": "G" * 64}
    zero_vars = {"group_a": [[0.0] * 20 for _ in range(64)], "group_b": [[0.0] * 20 for _ in range(64)]}

    # 1. Omitted-config default preset with custom same-ID loss passes _prepare_single/_prepare_batch
    #    while preserving exact builder OV preprocessing (init_sequences -> sequence, init_vars -> explicit).
    req_seq, _ = app_common._prepare_single(
        mc_api.MULTICHAIN_APP_SPEC,
        "run",
        weights_path=fake_w,
        overrides={**ov_custom, "problem.init_sequences": seqs},
        extensions=ExtensionBindings(opt_loss=custom_loss),
    )
    ref_seq = multichain.build_multichain_config(weights_path=fake_w, overrides={"problem.init_sequences": seqs})
    assert req_seq.config["problem"]["init_mode"] == "sequence" == ref_seq["problem"]["init_mode"]
    assert req_seq.config["problem"]["init_sequences"] == seqs == ref_seq["problem"]["init_sequences"]
    assert "init_std" not in req_seq.config["problem"]
    assert req_seq.config["loss"]["params"]["symmetry"] == {"custom_sym_mode": "free"}

    req_iv, _ = app_common._prepare_single(
        mc_api.MULTICHAIN_APP_SPEC,
        "run",
        weights_path=fake_w,
        overrides={**ov_custom, "problem.init_vars": zero_vars},
        extensions=ExtensionBindings(opt_loss=custom_loss),
    )
    ref_iv = multichain.build_multichain_config(weights_path=fake_w, overrides={"problem.init_vars": zero_vars})
    assert req_iv.config["problem"]["init_mode"] == "explicit" == ref_iv["problem"]["init_mode"]
    assert req_iv.config["problem"]["init_vars"] == zero_vars == ref_iv["problem"]["init_vars"]

    # Explicit init_mode conflicts still rejected with CONFIG
    for bad_init_ov in (
        {"problem.init_mode": "random", "problem.init_sequences": seqs},
        {"problem.init_mode": "sequence", "problem.init_vars": zero_vars},
    ):
        with pytest.raises(HallucinationLabError) as ei_init:
            app_common._prepare_single(mc_api.MULTICHAIN_APP_SPEC, "run", weights_path=fake_w, overrides=bad_init_ov)
        assert ei_init.value.diagnostic.code == ErrorCode.CONFIG

    # run.root_seed override drives wt_noisy init_vars identically in public & internal builders
    wt_groups = [
        {"group_id": "a", "chain_id": "A", "sequence": "ACDEFGHIKLMNPQRS"},
        {"group_id": "b", "chain_id": "B", "sequence": "MNPQRSTVWYACDEFG"},
    ]
    c_wt_0 = multichain.build_multichain_config(
        preset=None, weights_path=fake_w, chain_groups=wt_groups, interactions=[["A", "B"]], init_mode="wt_noisy", root_seed=0
    )
    c_wt_42_arg = multichain.build_multichain_config(
        preset=None, weights_path=fake_w, chain_groups=wt_groups, interactions=[["A", "B"]], init_mode="wt_noisy", root_seed=42
    )
    c_wt_42_ov = multichain.build_multichain_config(
        preset=None,
        weights_path=fake_w,
        chain_groups=wt_groups,
        interactions=[["A", "B"]],
        init_mode="wt_noisy",
        root_seed=0,
        overrides={"run.root_seed": 42},
    )
    c_wt_42_rt = _build_multichain_config_unvalidated(
        preset=None,
        weights_path=fake_w,
        chain_groups=wt_groups,
        interactions=[["A", "B"]],
        init_mode="wt_noisy",
        root_seed=0,
        overrides={"run.root_seed": 42},
    )
    assert c_wt_42_ov["problem"]["init_vars"] == c_wt_42_arg["problem"]["init_vars"] == c_wt_42_rt["problem"]["init_vars"]
    assert c_wt_42_ov["problem"]["init_vars"] != c_wt_0["problem"]["init_vars"]

    # Default seeds batch preserves per-seed root_seed and applies other run/loss overrides cleanly
    req_b, _, _, _ = app_common._prepare_batch(
        mc_api.MULTICHAIN_APP_SPEC,
        operation="check",
        seeds=[11],
        weights_path=fake_w,
        overrides={**ov_custom, "run.root_seed": 999, "run.eval_seed": 77},
        extensions=ExtensionBindings(opt_loss=custom_loss),
    )
    t0 = req_b.config["tasks"][0]
    assert t0["task_id"] == "seed_11"
    assert t0["config"]["run"]["root_seed"] == 11
    assert t0["config"]["run"]["eval_seed"] == 77
    assert t0["config"]["loss"]["params"]["symmetry"] == {"custom_sym_mode": "free"}

    # 2. Omitted-config default preset still rejects invalid built-in (default, alias, instance) on run/score/batch
    for ext in (None, ExtensionBindings(opt_loss=alias_ref), ExtensionBindings(opt_loss=inst_bad)):
        with pytest.raises(HallucinationLabError) as ei_r:
            multichain.check(target_operation="run", weights_path=fake_w, overrides=ov_bad_role, extensions=ext)
        assert ei_r.value.diagnostic.code == ErrorCode.CONFIG
        with pytest.raises(HallucinationLabError) as ei_b:
            multichain.check(target_operation="batch", seeds=[11], weights_path=fake_w, overrides=ov_bad_role, extensions=ext)
        assert ei_b.value.diagnostic.code == ErrorCode.CONFIG

    with pytest.raises(HallucinationLabError) as ei_sc_def:
        multichain.check(target_operation="score", weights_path=fake_w, inputs={"candidate": {"var_seqs": seqs}}, overrides=ov_custom)
    assert ei_sc_def.value.diagnostic.code == ErrorCode.CONFIG

    with pytest.raises(HallucinationLabError) as ei_bn_bad:
        multichain.check(
            target_operation="batch",
            seeds=[11],
            weights_path=fake_w,
            overrides=ov_bad_role,
            named_extensions={MULTICHAIN_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=inst_bad)},
        )
    assert ei_bn_bad.value.diagnostic.code == ErrorCode.CONFIG

    with pytest.raises(HallucinationLabError) as ei_bt_part:
        multichain.check(
            target_operation="batch",
            seeds=[11, 12],
            weights_path=fake_w,
            overrides=ov_custom,
            task_extensions={"seed_11": ExtensionBindings(opt_loss=custom_loss)},
        )
    assert ei_bt_part.value.diagnostic.code == ErrorCode.CONFIG

    # 3. Standalone public builders still enforce built-in validation contract unconditionally
    with pytest.raises(HallucinationLabError) as ei_pub1:
        multichain.build_multichain_config(weights_path=fake_w, overrides=ov_custom)
    assert ei_pub1.value.diagnostic.code == ErrorCode.CONFIG
    with pytest.raises(HallucinationLabError) as ei_pub2:
        multichain.build_multichain_batch_config([11], weights_path=fake_w, overrides=ov_bad_role)
    assert ei_pub2.value.diagnostic.code == ErrorCode.CONFIG


def test_multichain_default_preset_custom_same_id_preflight_with_af3(tmp_path: Path) -> None:
    """Verify omitted-config default preset with custom same-ID loss passes full AF3 preflight (run/score/batch)."""
    pytest.importorskip("alphafold3")
    from hallucination_lab.api.inputs import _thaw_api  # noqa: PLC0415
    from hallucination_lab.applications import multichain  # noqa: PLC0415
    from hallucination_lab.applications.multichain.defaults import (  # noqa: PLC0415
        MULTICHAIN_DEFAULT_LOSS_REF,
        MULTICHAIN_LOSS_COMPARABILITY_SCOPE,
    )
    from hallucination_lab.contracts.models import ExtensionBindings, RequestStatus  # noqa: PLC0415

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"fake")

    base_cfg = multichain.build_multichain_config(weights_path=fake_w)
    custom_params = copy.deepcopy(base_cfg["loss"]["params"])
    custom_params["symmetry"] = {"custom_sym_mode": "free"}
    ov_custom = {"loss.params.symmetry": {"custom_sym_mode": "free"}}
    seqs = {"group_a": "A" * 64, "group_b": "G" * 64}
    score_in = {"candidate": {"var_seqs": seqs}}
    custom_loss = _make_dummy_custom_loss(
        multichain.MULTICHAIN_LOSS_ID,
        custom_params,
        comparability_scope=MULTICHAIN_LOSS_COMPARABILITY_SCOPE,
    )

    rc_exp = multichain.check(
        target_operation="run",
        weights_path=fake_w,
        config=base_cfg,
        extensions=ExtensionBindings(opt_loss=custom_loss),
        overrides=ov_custom,
    )
    rc_def = multichain.check(
        target_operation="run",
        weights_path=fake_w,
        extensions=ExtensionBindings(opt_loss=custom_loss),
        overrides=ov_custom,
    )
    assert rc_exp.request_status == RequestStatus.DONE
    assert rc_def.request_status == RequestStatus.DONE
    assert rc_def.payload["resolved_config"]["config_digest"] == rc_exp.payload["resolved_config"]["config_digest"]

    # Combined custom symmetry + init_sequences-only override preserves resolved init_mode=sequence
    rc_def_seq = multichain.check(
        target_operation="run",
        weights_path=fake_w,
        extensions=ExtensionBindings(opt_loss=custom_loss),
        overrides={**ov_custom, "problem.init_sequences": seqs},
    )
    assert rc_def_seq.request_status == RequestStatus.DONE
    eff_seq = _thaw_api(rc_def_seq.payload["resolved_config"]["effective"])
    assert eff_seq["problem"]["init_mode"] == "sequence"
    assert eff_seq["problem"]["init_sequences"] == seqs

    # Score with opt custom and eval-only custom (omitted [eval.loss])
    for ext in (ExtensionBindings(opt_loss=custom_loss), ExtensionBindings(eval_loss=custom_loss)):
        rc_sc = multichain.check(
            target_operation="score",
            weights_path=fake_w,
            inputs=score_in,
            extensions=ext,
            overrides=ov_custom,
        )
        assert rc_sc.request_status == RequestStatus.DONE

    # Default seeds=[11] batch with global, named, and per-task custom bindings
    assert multichain.check(
        target_operation="batch",
        seeds=[11],
        weights_path=fake_w,
        extensions=ExtensionBindings(opt_loss=custom_loss),
        overrides=ov_custom,
    ).request_status == RequestStatus.DONE
    assert multichain.check(
        target_operation="batch",
        seeds=[11],
        weights_path=fake_w,
        named_extensions={MULTICHAIN_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=custom_loss)},
        overrides=ov_custom,
    ).request_status == RequestStatus.DONE
    assert multichain.check(
        target_operation="batch",
        seeds=[11],
        weights_path=fake_w,
        task_extensions={"seed_11": ExtensionBindings(opt_loss=custom_loss)},
        overrides=ov_custom,
    ).request_status == RequestStatus.DONE

    # Loss ID switch safety on omitted-config default run & seeds batch
    other_loss = _make_dummy_custom_loss("custom.other_mc", {"free_x": 7}, comparability_scope="custom_scope")
    ov_other = {"loss.id": "custom.other_mc", "loss.comparability_scope": "custom_scope", "loss.params.free_x": 7}
    assert multichain.check(
        target_operation="run",
        weights_path=fake_w,
        extensions=ExtensionBindings(opt_loss=other_loss),
        overrides=ov_other,
    ).request_status == RequestStatus.DONE
    assert multichain.check(
        target_operation="batch",
        seeds=[11],
        weights_path=fake_w,
        extensions=ExtensionBindings(opt_loss=other_loss),
        overrides=ov_other,
    ).request_status == RequestStatus.DONE
