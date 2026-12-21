"""Multi-chain options, graph validation, overrides and copy parity."""

from __future__ import annotations

import copy
from pathlib import Path
import tomllib
from typing import Any

import pytest

from hallucination_lab.applications import multichain
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import ErrorCode, HallucinationLabError


REPO_ROOT = Path(__file__).resolve().parents[1]


def _checked(**options):
    config = multichain.build_config(**options)
    multichain.validate_config(config)
    return config


def test_multichain_interaction_graph_validation_errors() -> None:
    groups_4 = [
        {"group_id": "ga", "chain_ids": ["A", "C"], "length": 16},
        {"group_id": "gb", "chain_ids": ["B", "D"], "length": 16},
    ]

    # Missing explicit interactions for custom chain_groups (never guessed)
    with pytest.raises(HallucinationLabError) as exc_missing:
        _checked(preset=None, chain_groups=groups_4)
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
            _checked(
                preset=None,
                chain_groups=groups_4,
                interactions=bad_edges,
            )
        assert exc_g.value.diagnostic.code == ErrorCode.CONFIG, bad_edges
        assert exc_g.value.diagnostic.field == expected_field, (bad_edges, exc_g.value.diagnostic.field)

        # Direct loss param validator enforces the same graph checks
        with pytest.raises(HallucinationLabError) as exc_l:
            multichain.build_loss(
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
        _checked(
            preset=None,
            chain_groups=chain_groups_line,
            interactions=[["A", "B"], ["B", "C"], ["C", "D"]],
            interaction_weights=[1.0, 0.0, 1.0],
        )
    assert exc_zero_bridge.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_zero_bridge.value.diagnostic.field == "interaction_weights[1]"

    with pytest.raises(HallucinationLabError) as exc_zero_bridge_loss:
        multichain.build_loss(
            state_id="s",
            chain_ids=["A", "B", "C", "D"],
            interactions=[["A", "B"], ["B", "C"], ["C", "D"]],
            interaction_weights=[1.0, 0.0, 1.0],
        )
    assert exc_zero_bridge_loss.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_zero_bridge_loss.value.diagnostic.field == "interaction_weights[1]"

    # Single physical chain cannot form a multi-chain complex
    with pytest.raises(HallucinationLabError) as exc_one:
        _checked(
            preset=None,
            chain_groups=[{"group_id": "solo", "chain_id": "A", "length": 16}],
            interactions=[["A", "A"]],
        )
    assert exc_one.value.diagnostic.code == ErrorCode.CONFIG

    # All fixed chains (zero design variables) rejected
    with pytest.raises(HallucinationLabError) as exc_all_fix:
        _checked(
            preset=None,
            chain_groups=[
                {"group_id": "a", "chain_id": "A", "sequence": "ACDEFGHIKLMNPQRS", "fixed": True},
                {"group_id": "b", "chain_id": "B", "sequence": "MNPQRSTVWYACDEFG", "fixed": True},
            ],
            interactions=[["A", "B"]],
        )
    assert exc_all_fix.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_all_fix.value.diagnostic.field == "chain_groups"


def test_multichain_core_fields_preserved_and_override_semantics(tmp_path: Path) -> None:
    msa_p = tmp_path / "copy2.a3m"
    msa_p.write_text(">q\nACGT\n>h1\nMNGK\n", encoding="utf-8")

    # 1. Legal core chain fields (copy_index, business_entity_id, homolog_site_mask, MSA, templates, fixed_residues)
    cfg = _checked(
        preset=None,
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
            _checked(
                preset=None,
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
        cfg_bad = _checked(
            preset=None,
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
    cfg_same_loss = _checked(
        loss=custom_loss,
        overrides={"loss.id": "custom.mc_loss", "loss.params.b": 2.0},
    )
    eff_same = resolve_config(config=cfg_same_loss, operation="run").effective["loss"]
    assert eff_same["version"] == "2.0.0"
    assert eff_same["direction"] == "maximize"
    assert eff_same["comparability_scope"] == "custom_mc_v2"
    assert dict(eff_same["params"]) == {"a": 1.5, "b": 2.0}

    cfg_switch_loss = _checked(
        loss=custom_loss,
        overrides={"loss.id": "custom.other", "loss.params.c": 3.0},
    )
    eff_sw = resolve_config(config=cfg_switch_loss, operation="run").effective["loss"]
    assert eff_sw["id"] == "custom.other"
    assert eff_sw["comparability_scope"] is None
    assert dict(eff_sw["params"]) == {"c": 3.0}

    cfg_switch_opt = _checked(
        overrides={"optimizer.id": "hallucination_lab.sgd", "optimizer.params.learning_rate": 0.05},
    )
    eff_opt = resolve_config(config=cfg_switch_opt, operation="run").effective["optimizer"]
    assert eff_opt["id"] == "hallucination_lab.sgd"
    assert eff_opt["params"]["learning_rate"] == 0.05

    # Init override on redesign complex (override to random must not leave stale init_vars)
    cfg_red_ov = _checked(
        preset=None,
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



def test_multichain_shared_copy_effective_fixed_residues_validation() -> None:
    """Verify sequence-group copies enforce identical effective fixed residues without false-rejecting valid redundancy."""
    # 1. No sequence + conflicting fixed_residues across copies -> reject with CONFIG
    with pytest.raises(HallucinationLabError) as exc_diff:
        _checked(
            preset=None,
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
        _checked(
            preset=None,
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
        _checked(
            preset=None,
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
        _checked(
            preset=None,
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
    cfg_same_fr = _checked(
        preset=None,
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
    cfg_redundant = _checked(
        preset=None,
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
        _checked(
            preset=None,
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


def test_multichain_post_merge_check_and_override_field_level_errors() -> None:
    """Verify application checks and builder overrides report field-level CONFIG errors without weakening custom-loss isolation."""
    def rejected(*overrides, field):
        with pytest.raises(HallucinationLabError) as err:
            _checked(overrides=overrides)
        diagnostic = err.value.diagnostic
        assert diagnostic.code == ErrorCode.CONFIG
        assert diagnostic.field == field
        return diagnostic.message

    # Merged defaults must report the same field-level diagnostics.
    message = rejected('loss.params.interactions=[["A","B"],["C","D"]]', field="loss.params.interactions")
    assert "connected" in message.lower()
    weights = "loss.params.interaction_weights=[1,1,0,1]"
    rejected(weights, field="loss.params.interaction_weights[2]")
    message = rejected(
        'loss.params.chain_ids=["A","B"]', 'loss.params.interactions=[["A","B"]]',
        field="loss.params.chain_ids",
    )
    assert "C" in message and "D" in message

    for override, field in (
        ('loss.params.interactions=[["A","A"],["A","B"],["B","C"],["C","D"]]', "loss.params.interactions[0]"),
        ('loss.params.interactions=[["A","Z"],["A","D"],["C","B"],["C","D"]]', "loss.params.interactions[0]"),
        ('loss.params.interactions=[["A","B"],["B","A"],["C","B"],["C","D"]]', "loss.params.interactions[1]"),
        ('loss.params.state_id="missing_state"', "loss.params.state_id"),
    ):
        rejected(override, field=field)
    # Python build_multichain_config(..., overrides=...) validates post-merge built-in loss too
    with pytest.raises(HallucinationLabError) as exc_ov_g:
        _checked(
            overrides={"loss.params.interactions": [["A", "B"], ["C", "D"]]},
        )
    assert exc_ov_g.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov_g.value.diagnostic.field == "loss.params.interactions"

    with pytest.raises(HallucinationLabError) as exc_ov_sub:
        _checked(
            overrides={"loss.params.chain_ids": ["A", "B"], "loss.params.interactions": [["A", "B"]]},
        )
    assert exc_ov_sub.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov_sub.value.diagnostic.field == "loss.params.chain_ids"

    # Custom user loss via overrides is NOT blocked by built-in multichain validator
    cfg_custom = _checked(
        overrides={"loss.id": "custom.user_loss", "loss.params.custom_flag": 123},
    )
    assert cfg_custom["loss"]["id"] == "custom.user_loss"
    assert cfg_custom["loss"]["params"] == {"custom_flag": 123}


def test_multichain_post_merge_shared_entity_parity(tmp_path: Path) -> None:
    """Verify post-merge symbolic sequence parity for shared business_entity_id copies after merging overrides or reading TOML."""
    toml_p = REPO_ROOT / "tests/fixtures/applications/multichain/a2b2_denovo.toml"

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
    base_cfg = _checked(
        preset=None,
        chain_groups=valid_dimer_groups,
        interactions=[["A", "B"]],
    )
    bad_states = copy.deepcopy(base_cfg["problem"]["states"])
    bad_states[0]["chains"][1]["fixed_residues"]["0"] = "G"

    with pytest.raises(HallucinationLabError) as exc_ov_states:
        _checked(
            preset=None,
            chain_groups=valid_dimer_groups,
            interactions=[["A", "B"]],
            overrides={"problem.states": bad_states},
        )
    assert exc_ov_states.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov_states.value.diagnostic.field == "problem.states[0].chains[1].fixed_residues"

    # Same broken config passed directly to validate_config is also rejected
    bad_direct = copy.deepcopy(base_cfg)
    bad_direct["problem"]["states"] = bad_states
    with pytest.raises(HallucinationLabError) as exc_direct:
        multichain.validate_config(bad_direct)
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

    with pytest.raises(HallucinationLabError) as exc_toml:
        multichain.validate_config(tomllib.loads(bad_toml.read_text()))
    assert exc_toml.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_toml.value.diagnostic.field == "problem.states[0].design_bindings[1]"

    # Trigger 2b: shifted var_indices on copy C with same business_entity_id='group_a' -> rejected
    bad_shift = copy.deepcopy(_checked())
    bad_shift["problem"]["states"][0]["design_bindings"][1]["var_indices"] = list(reversed(range(64)))
    with pytest.raises(HallucinationLabError) as exc_shift:
        multichain.validate_config(bad_shift)
    assert exc_shift.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_shift.value.diagnostic.field == "problem.states[0].design_bindings[1]"

    # Positive controls:
    # (a) Valid homomer with identical shared bindings passes post-merge validation
    multichain.validate_config(base_cfg)
    # (b) Heteromer chains with distinct business_entity_id and different lengths/vars (or shared motif var) are NOT forced homologous
    het_cfg = _checked(
        preset=None,
        chain_groups=[
            {"group_id": "ent_a", "chain_id": "A", "length": 14},
            {"group_id": "ent_b", "chain_id": "B", "length": 20},
        ],
        interactions=[["A", "B"]],
    )
    multichain.validate_config(het_cfg)


def test_multichain_symmetry_config_validation() -> None:
    """Validate symmetry schema, units coverage, role parity, cyclic closure, and overrides."""
    # 1. Default preset leaves symmetry disabled (omitted from loss.params)
    cfg_default = _checked()
    assert "symmetry" not in cfg_default["loss"]["params"]

    # 2. Valid C2 A2B2 via parameter and via dotted overrides (--set equivalent)
    cfg_c2 = _checked(
        symmetry={"type": "C2", "units": [["A", "B"], ["C", "D"]], "weight": 0.1},
    )
    assert cfg_c2["loss"]["params"]["symmetry"] == {
        "type": "C2",
        "units": [["A", "B"], ["C", "D"]],
        "weight": 0.1,
    }
    cfg_c2_ov = _checked(
        overrides=[
            'loss.params.symmetry.type="C2"',
            'loss.params.symmetry.units=[["A","B"],["C","D"]]',
            "loss.params.symmetry.weight=0.1",
        ],
    )
    assert cfg_c2_ov["loss"]["params"]["symmetry"] == cfg_c2["loss"]["params"]["symmetry"]

    # Valid C3 and C4 homomers (including explicit weight=0.0)
    cfg_c3 = _checked(
        preset=None,
        chain_groups=[{"group_id": "sub", "chain_ids": ["A", "B", "C"], "length": 16}],
        interactions=[["A", "B"], ["B", "C"], ["C", "A"]],
        symmetry={"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 1.0},
    )
    assert cfg_c3["loss"]["params"]["symmetry"]["type"] == "C3"

    cfg_c4_zero = _checked(
        preset=None,
        chain_groups=[{"group_id": "sub", "chain_ids": ["A", "B", "C", "D"], "length": 16}],
        interactions=[["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]],
        symmetry={"type": "C4", "units": [["A"], ["B"], ["C"], ["D"]], "weight": 0.0},
    )
    assert cfg_c4_zero["loss"]["params"]["symmetry"]["weight"] == 0.0

    # Valid C2 with fixed identical scaffold chains + editable shared partner chains
    cfg_c2_partial = _checked(
        preset=None,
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
            _checked(symmetry=bad_sym)
        assert exc_kw.value.diagnostic.code == ErrorCode.CONFIG
        kw_expected = expected_field_prefix.removeprefix("loss.params.")
        assert exc_kw.value.diagnostic.field.startswith(kw_expected), (
            f"kwarg bad_sym={bad_sym!r}: got field={exc_kw.value.diagnostic.field!r}, expected prefix {kw_expected!r}"
        )
        # 3b. Post-merge override path prefixes with loss.params.*
        with pytest.raises(HallucinationLabError) as exc_ov:
            _checked(overrides={"loss": {"params": {"symmetry": bad_sym}}})
        assert exc_ov.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_ov.value.diagnostic.field.startswith(expected_field_prefix), (
            f"override bad_sym={bad_sym!r}: got field={exc_ov.value.diagnostic.field!r}, expected prefix {expected_field_prefix!r}"
        )

    with pytest.raises(HallucinationLabError) as exc_c3_open:
        _checked(
            preset=None,
            chain_groups=[{"group_id": "s", "chain_ids": ["A", "B", "C"], "length": 12}],
            interactions=[["A", "B"], ["B", "C"]],
            overrides={"loss": {"params": {"symmetry": {"type": "C3", "units": [["A"], ["B"], ["C"]], "weight": 0.1}}}},
        )
    assert exc_c3_open.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_c3_open.value.diagnostic.field.startswith("loss.params.interactions")

    with pytest.raises(HallucinationLabError) as exc_c4_open:
        _checked(
            preset=None,
            chain_groups=[{"group_id": "s", "chain_ids": ["A", "B", "C", "D"], "length": 12}],
            interactions=[["A", "B"], ["B", "C"], ["C", "D"]],
            overrides={"loss": {"params": {"symmetry": {"type": "C4", "units": [["A"], ["B"], ["C"], ["D"]], "weight": 0.1}}}},
        )
    assert exc_c4_open.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_c4_open.value.diagnostic.field.startswith("loss.params.interactions")

    with pytest.raises(HallucinationLabError) as exc_c2_unclosed:
        _checked(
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
        multichain.validate_config(cfg_len_bad)
    assert exc_len.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_len.value.diagnostic.field == "problem.states[0].chains[1]"

    cfg_fixed_bad = copy.deepcopy(cfg_c2_partial)
    cfg_fixed_bad["problem"]["states"][0]["chains"][1]["business_entity_id"] = "scaf_other"
    cfg_fixed_bad["problem"]["states"][0]["chains"][1]["sequence"] = "GCDEFGHIKLMN"
    with pytest.raises(HallucinationLabError) as exc_fix:
        multichain.validate_config(cfg_fixed_bad)
    assert exc_fix.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_fix.value.diagnostic.field == "problem.states[0].chains[1].sequence"

    # eval.loss.params.symmetry is also validated when built-in
    cfg_eval_bad = copy.deepcopy(cfg_default)
    cfg_eval_bad["eval"]["loss"] = copy.deepcopy(cfg_default["loss"])
    cfg_eval_bad["eval"]["loss"]["params"]["symmetry"] = {"type": "C2", "units": [["A", "B"], ["D", "C"]], "weight": 0.1}
    with pytest.raises(HallucinationLabError) as exc_ev:
        multichain.validate_config({**cfg_eval_bad, "loss": cfg_eval_bad["eval"]["loss"]})
    assert exc_ev.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ev.value.diagnostic.field.startswith("problem.states[0].design_bindings")

def test_multichain_default_preset_init_override_semantics():
    seqs = {"group_a": "A" * 64, "group_b": "G" * 64}
    zero_vars = {"group_a": [[0.0] * 20 for _ in range(64)], "group_b": [[0.0] * 20 for _ in range(64)]}
    seq_cfg = _checked(overrides={"problem.init_sequences": seqs})
    assert seq_cfg["problem"]["init_mode"] == "sequence"
    assert seq_cfg["problem"]["init_sequences"] == seqs
    assert "init_std" not in seq_cfg["problem"]
    iv_cfg = _checked(overrides={"problem.init_vars": zero_vars})
    assert iv_cfg["problem"]["init_mode"] == "explicit"
    assert iv_cfg["problem"]["init_vars"] == zero_vars
    for bad_init_ov in (
        {"problem.init_mode": "random", "problem.init_sequences": seqs},
        {"problem.init_mode": "sequence", "problem.init_vars": zero_vars},
    ):
        with pytest.raises(HallucinationLabError) as ei_init:
            _checked(overrides=bad_init_ov)
        assert ei_init.value.diagnostic.code == ErrorCode.CONFIG

    # run.root_seed override drives wt_noisy init_vars identically for direct and nested inputs
    wt_groups = [
        {"group_id": "a", "chain_id": "A", "sequence": "ACDEFGHIKLMNPQRS"},
        {"group_id": "b", "chain_id": "B", "sequence": "MNPQRSTVWYACDEFG"},
    ]
    c_wt_0 = multichain.build_config(
        preset=None, chain_groups=wt_groups, interactions=[["A", "B"]], init_mode="wt_noisy", root_seed=0
    )
    c_wt_42_arg = multichain.build_config(
        preset=None, chain_groups=wt_groups, interactions=[["A", "B"]], init_mode="wt_noisy", root_seed=42
    )
    c_wt_42_ov = multichain.build_config(
        preset=None,
        chain_groups=wt_groups,
        interactions=[["A", "B"]],
        init_mode="wt_noisy",
        root_seed=0,
        overrides={"run.root_seed": 42},
    )
    assert c_wt_42_ov["problem"]["init_vars"] == c_wt_42_arg["problem"]["init_vars"]
    assert c_wt_42_ov["problem"]["init_vars"] != c_wt_0["problem"]["init_vars"]


@pytest.mark.usefixtures("af3")
def test_multichain_fixed_residues_prepare_candidate_and_core_editable_conflict():
    from hallucination_lab.api.inputs import problem
    from hallucination_lab.contracts import PrecisionPolicy
    from hallucination_lab.engine.inputs import prepare_problem
    from hallucination_lab.engine.representation import _materialize_discrete_candidate

    def prepare(first_copy):
        config = _checked(
            preset=None,
            chain_groups=[{
                "group_id": "dimer",
                "length": 12,
                "editable_residues_1based": list(range(2, 13)),
                "copies": [
                    {"chain_id": "A", "fixed_residues": first_copy},
                    {"chain_id": "B", "fixed_residues": {"0": "A"}},
                ],
            }],
            interactions=[["A", "B"]],
        )
        return prepare_problem(problem(config, PrecisionPolicy.fp32_verification(), []))

    prepared = prepare({0: "A"})
    symbol = prepared.design_space.aa_alphabet.index("C")
    candidate = _materialize_discrete_candidate(
        {"dimer": (symbol,) * 11}, prepared.design_space, prepared.state_statics, prepared.topology_maps,
    )
    chains = candidate.state_chain_seqs["multichain_design"]
    assert chains["A"] == chains["B"] == "ACCCCCCCCCCC"
    with pytest.raises(HallucinationLabError, match="declared fixed yet bound") as exc:
        prepare({0: "A", 1: "G"})
    assert exc.value.diagnostic.code == ErrorCode.CONTRACT
