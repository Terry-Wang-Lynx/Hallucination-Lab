"""Public application entry points with short inputs and a CPU-only test adapter."""

import json

import pytest
import tomli_w

import hallucination_lab as hl
from conftest import make_compact_config_dict
from hallucination_lab import commands, environment
from hallucination_lab.api.task_config import TASKS
from hallucination_lab.applications import multichain
from hallucination_lab.contracts import ErrorCode, LossMetadata
from hallucination_lab.engine.loss import FunctionalLoss
from test_denovo_and_ligand_binder import _make_toy_adapter
from test_task_inputs import GEOMETRY, SEQ, SITES


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HL_WEIGHTS_PATH", "")
    monkeypatch.setattr(environment, "report", lambda *_: {"native": False, "message": "No weights"})


@pytest.mark.parametrize("task", TASKS)
def test_example_check_matches_cli_and_python(task, repo_root, tmp_path, capsys):
    path = repo_root / "examples" / task / "example.toml"
    spec = hl.Task(task, name=f"demo-{task}", input="example", backend="native")
    plan = spec.check()
    assert commands.main(["check", str(path), "--backend", "native", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"file": str(path), **plan}
    assert plan["output_dir"] == str(tmp_path / "runs" / spec.name)
    assert plan["total_steps"] > 0 and plan["resumable"] and not plan["ready"]
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("task,options,variable,chains", [
    ("denovo", dict(protein=SEQ), "denovo", ["A"]),
    ("binder", dict(target={"A": SEQ, "C": SEQ[::-1]}, binder=SEQ), "binder", ["B"]),
    ("vhh", dict(target={"A": SEQ, "C": SEQ[::-1]}, vhh=SEQ), "vhh_cdr", ["B"]),
    ("pocket", dict(protein=SEQ, ligands=["smiles:CCO", "smiles:CC"]), "pocket", ["A"]),
    ("ligand_binder", dict(protein=SEQ, ligands=["smiles:CCO"]), "binder", ["A"]),
    ("multichain", dict(
        chain_groups=[dict(group_id="pair", chain_ids=["A", "B"], sequence=SEQ,
                           editable_residues_1based=SITES)],
        interfaces=["A:B"], symmetry=dict(type="C2", units=[["A"], ["B"]], weight=0.1),
    ), "pair", ["A", "B"]),
    ("sbp", dict(protein=SEQ, ligands=["smiles:CCO"], **GEOMETRY), "sbp_site", ["sbp_apo:A", "sbp_holo:A"]),
])
@pytest.mark.usefixtures("af3")
def test_check_score_and_run_fixed_input(task, options, variable, chains, tmp_path):
    adapter = _make_toy_adapter()
    inputs = {} if task == "multichain" else {"editable": "2-4,7"}
    config = make_compact_config_dict(total_steps=1)
    spec = hl.Task(
        task, backend="native", precision=config["precision"], schedule=config["schedule"],
        model=dict(num_msa=2, msa_sampling="fixed"), init_mode="sequence", **inputs, **options,
    )
    calls = []

    def evaluate(step):
        calls.append(step.index)
        assert step.sequence.keys() == step.output.keys()
        assert set(step.output) == ({"sbp_apo", "sbp_holo"} if task == "sbp" else {"main"})
        return 7, {"marker": 7}

    assert spec.check(adapter=adapter)["resumable"]
    plan = spec.check(adapter=adapter, loss=evaluate)
    assert plan["ready"] and not plan["resumable"]
    assert not calls and adapter._calls == 0
    record = spec.score({variable: "AAAA"}, adapter=adapter, loss=evaluate)
    assert calls == [None] and adapter._calls == (2 if task == "sbp" else 1)
    assert record.score == 7 and record.terms == {"marker": 7}
    targets = {"A": SEQ, "C": SEQ[::-1]} if task in ("binder", "vhh") else {}
    assert record.sequences == targets | {chain: "AAAAFGA" + SEQ[7:] for chain in chains}
    assert not (tmp_path / "runs").exists()

    # A constant callback leaves the starting sequence unchanged.
    calls.clear()
    result = spec.run(adapter=adapter, loss=evaluate)
    assert result.status == "COMPLETED" and not result.resumable
    assert result.final.step == 1 and result.best.step == 0
    assert result.final.sequences == result.best.sequences == targets | {chain: SEQ for chain in chains}
    assert result.final.terms == result.best.terms == record.terms
    assert hl.open_run(result.run_dir).history == result.history
    assert any(index is not None for index in calls)


def test_sbp_cli_check_reports_invalid_loss_field(tmp_path, capsys):
    path = tmp_path / "invalid.toml"
    path.write_text(tomli_w.dumps(dict(
        task="sbp", protein=SEQ, ligands=["smiles:CCO"], editable="2-4,7", hinge="A:4", **GEOMETRY,
        overrides={"loss.params.mutable_residues_1based": [len(SEQ) + 1]},
    )))
    assert commands.main(["check", str(path), "--backend", "native", "--json"]) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == ErrorCode.CONFIG.value
    assert error["field"] == "hinge_residues_1based"
    assert "mutable_residues_1based" in error["message"]
    assert not (tmp_path / "runs").exists()


def build_same_id_loss(custom_flag):
    assert custom_flag == 7
    return FunctionalLoss(
        LossMetadata(
            loss_id=multichain.LOSS_ID, loss_version="1.0.0", params={"custom_flag": custom_flag},
            term_descriptions={}, direction="minimize", comparability_scope="test",
        ),
        lambda inputs: pytest.fail("check must not call the loss"),
    )


def _multichain_options():
    return dict(model=dict(msa_sampling="fixed", num_msa=2), precision=make_compact_config_dict()["precision"])


@pytest.mark.usefixtures("af3")
def test_multichain_same_id_custom_loss_keeps_its_params_and_checks_shared_copies():
    adapter = _make_toy_adapter()
    custom = build_same_id_loss(7)
    plan = hl.Task("multichain", backend="native", **_multichain_options()).check(adapter=adapter, loss=custom)
    assert plan["ready"] and not plan["resumable"]
    ref = hl.ExtensionRef(f"{__name__}:build_same_id_loss")
    config = multichain.build_config(state_id="main", **_multichain_options())
    config["loss"].update(params={"custom_flag": 7}, comparability_scope="test")
    task = hl.Task("multichain", backend="native", **config)
    plan = task.check(adapter=adapter, loss=ref)
    assert plan["ready"] and plan["resumable"] and not adapter._calls
    task.options["problem"]["states"][0]["design_bindings"][1]["var_id"] = "group_b"
    with pytest.raises(hl.HallucinationLabError) as exc:
        task.check(adapter=adapter, loss=custom)
    assert exc.value.diagnostic.code == ErrorCode.CONFIG
    assert exc.value.diagnostic.field == "problem.states[0].design_bindings[1]"


@pytest.mark.parametrize("role", ["loss", "eval_loss"])
@pytest.mark.usefixtures("af3")
def test_multichain_checks_symmetry_of_selected_provider(role):
    adapter = _make_toy_adapter()
    config = multichain.build_config(state_id="main", **_multichain_options())
    if role == "eval_loss":
        config["eval"]["loss"] = multichain.build_config(state_id="main")["loss"]
    params = (config if role == "loss" else config["eval"])["loss"]["params"]
    params["symmetry"] = dict(type="C2", units=[["A", "B"], ["D", "C"]], weight=0.1)
    instance = multichain.build_loss(**params)
    ref = hl.ExtensionRef("hallucination_lab.applications.multichain:build_loss")
    task = hl.Task("multichain", backend="native", **_multichain_options())
    explicit = hl.Task("multichain", backend="native", **config)
    for spec, provider in ((task, instance), (explicit, ref)):
        with pytest.raises(hl.HallucinationLabError) as exc:
            spec.check(adapter=adapter, **{role: provider})
        assert exc.value.diagnostic.code == ErrorCode.CONFIG
        assert exc.value.diagnostic.field.startswith("problem.states[0].design_bindings")
    params["symmetry"]["units"] = [["A", "B"], ["C", "D"]]
    plan = explicit.check(adapter=adapter, **{role: ref})
    assert plan["ready"] and plan["resumable"] and not adapter._calls
