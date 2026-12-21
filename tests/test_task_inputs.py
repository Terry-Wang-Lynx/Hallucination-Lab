"""Compact TOML, Python and expanded builder input parity. No model calls."""

from copy import deepcopy

import pytest
import tomli_w

import hallucination_lab as hl
from hallucination_lab.contracts import HallucinationLabError, thaw_json_value
from hallucination_lab.api.task_config import TASKS, build_task

SEQ = "ACDEFGHIKLMNPQRSTVWY"
SITES = [2, 3, 4, 7]
GEOMETRY = {
    "apo_layers": [dict(pairs_1based=[[1, 2]], width_A=1.0, ceiling=0.5, coverage_scale=1.0, weight=1.0)],
    "holo_windows": [dict(sites=[dict(residue_1based=2, distance_cap_A=6.0)])],
}
LIGAND = dict(chain_id="L", kind="smiles", smiles="CCO")


def _config(task, files=None):
    original = deepcopy(task.options)
    resolved, _, _ = build_task(
        task.task, task.options, base_dir=task.base_dir, backend="native", adapter=object(), files=files,
    )
    assert task.options == original
    return thaw_json_value(resolved.effective)


@pytest.mark.parametrize("task", TASKS)
def test_explicit_example_matches_installed_defaults(task):
    assert _config(hl.Task(task, input="example")) == _config(hl.Task(task))


@pytest.mark.parametrize("task,inline,expanded", [
    ("denovo", dict(protein=SEQ, editable="2-4,7"), dict(sequence=SEQ, editable_residues_1based=SITES)),
    ("binder", dict(target=SEQ, binder=SEQ, editable="B:2-4,7"),
     dict(target_sequence=SEQ, binder_sequence=SEQ, editable_residues_1based=SITES)),
    ("vhh", dict(target=SEQ, vhh=SEQ, editable="B:2-4,7"),
     dict(target_sequence=SEQ, vhh_sequence=SEQ, cdr_residues_1based=SITES)),
    ("ligand_binder", dict(protein=SEQ, ligands=["smiles:CCO"]), dict(sequence=SEQ, ligand=LIGAND)),
    ("pocket", dict(protein=SEQ, ligands=["smiles:CCO"], editable="A:2-4,7"),
     dict(sequence=SEQ, ligand=LIGAND, pocket_residues_1based=SITES)),
    ("multichain", dict(chains={"A": SEQ, "B": 20}, interfaces=["A:B"]),
     dict(chain_groups=[dict(chain_id="A", sequence=SEQ), dict(chain_id="B", length=20)], interactions=[["A", "B"]])),
    ("sbp", dict(protein=SEQ, ligands=["smiles:CCO"], editable="2-4,7", hinge="A:4", **GEOMETRY),
     dict(sequence=SEQ, ligand=LIGAND, mutable_residues_1based=SITES, hinge_residues_1based=[4], **GEOMETRY)),
])
def test_compact_matches_fasta_and_expanded_without_preset(tmp_path, monkeypatch, task, inline, expanded):
    folder = tmp_path / "input"
    folder.mkdir()
    fasta = folder / "sample.fa"
    fasta.write_text(f">sample description\n{SEQ[:8].lower()}\n{SEQ[8:]}\n")
    data = {k: "sample.fa" if v == SEQ else v for k, v in inline.items()}
    if task == "multichain":
        data["chains"] = {"A": "sample.fa", "B": 20}
    path = folder / "task.toml"
    path.write_text(tomli_w.dumps(dict(task=task, **data)))
    loaded = hl.load(path)
    monkeypatch.chdir(tmp_path)
    paths = []
    cfg = _config(loaded, paths)
    assert set(paths) == {fasta}
    assert cfg == _config(hl.Task(task, **inline)) == _config(hl.Task(task, preset=None, **expanded))
    for state in cfg["problem"]["states"]:
        assert state.get("token_buckets") is None
        assert all(not chain.get("unpaired_msa") for chain in state["chains"])
        if "editable" in inline:
            assert state["design_bindings"][0]["residue_indices"] == [1, 2, 3, 6]


def test_multichain_fasta_uses_header_ids_and_keeps_fixed_chains(tmp_path):
    path = tmp_path / "chains.fasta"
    path.write_text(f">A first\n{SEQ}\n>B second\n{SEQ[::-1]}\n")
    targets = {"A": SEQ, "B": SEQ[::-1]}
    binder = _config(hl.Task("binder", target=path, length=24))
    assert binder == _config(hl.Task("binder", target=targets, length=24))
    state = binder["problem"]["states"][0]
    assert [chain["chain_id"] for chain in state["chains"]] == ["A", "B", "C"]
    assert [b["chain_id"] for b in state["design_bindings"]] == ["C"]
    assert "hotspot_residues_1based" not in binder["loss"]["params"]
    pocket = _config(hl.Task("pocket", protein=path, ligands=["ccd:CFF"], editable="A:2-4,7,B:20"))
    assert pocket["loss"]["params"]["pocket_residues_1based"] == {"A": SITES, "B": [20]}
    assert [b["residue_indices"] for b in pocket["problem"]["states"][0]["design_bindings"]] == [[1, 2, 3, 6], [19]]
    assert _config(hl.Task("multichain", protein=path, interfaces=["A:B"])) == _config(
        hl.Task("multichain", chains=targets, interfaces=["A:B"])
    )


def test_interfaces_accept_explicit_shared_copies_and_symmetry():
    cfg = _config(hl.Task(
        "multichain", chain_groups=[dict(chain_ids=["A", "B"], length=20)], interfaces=["A:B"],
        symmetry=dict(type="C2", units=[["A"], ["B"]], weight=0.1),
    ))
    state = cfg["problem"]["states"][0]
    assert len({b["var_id"] for b in state["design_bindings"]}) == 1
    assert cfg["loss"]["params"]["symmetry"]["type"] == "C2"


@pytest.mark.parametrize("task", ["ligand_binder", "pocket", "sbp"])
def test_user_ccd_stays_on_its_chain(task, tmp_path):
    ligand = dict(kind="user_ccd", ccd_ids=["XYZ"], user_ccd_path="data/test.cif")
    cfg = _config(hl.Task(
        task, base_dir=tmp_path, protein=SEQ, ligands=[ligand], editable="2-4", **(GEOMETRY if task == "sbp" else {}),
    ))
    chain = cfg["problem"]["states"][-1]["chains"][-1]
    assert chain["ligand_kind"] == "user_ccd"
    assert chain["user_ccd_path"] == str(tmp_path / "data" / "test.cif")
    assert chain["ccd_ids"] == ["XYZ"]


@pytest.mark.parametrize("task,options,match", [
    ("denovo", dict(protein=SEQ, input="example"), "example"),
    ("denovo", dict(protein=SEQ, sequence=SEQ), "sequence"),
    ("denovo", dict(protein="ACDX"), "amino acids"),
    ("denovo", dict(length=20, editable="1-2"), "existing sequence"),
    ("binder", dict(target=SEQ), "length or binder"),
    ("binder", dict(length=20), "target"),
    ("binder", dict(target=SEQ, binder=SEQ, binder_chain_id="A"), "distinct"),
    ("vhh", dict(target=SEQ, vhh=SEQ), "editable"),
    ("ligand_binder", dict(length=22), "ligands"),
    ("pocket", dict(protein=SEQ, ligands=["ccd:CFF"]), "editable"),
    ("pocket", dict(protein={"A": SEQ, "B": SEQ}, editable="2-3", ligands=["ccd:CFF"]), "chain ID"),
    ("multichain", dict(chains={"A": 30, "B": 30}), "interfaces"),
    ("multichain", dict(chains={"A": 30, "B": 30}, interfaces=["A-B"]), "A:B"),
    ("sbp", dict(protein=SEQ, editable="1-2", ligands=["ccd:CFF", "smiles:CCO"]), "exactly one"),
    ("sbp", dict(protein=SEQ, editable="1-2", ligands=["ccd:CFF"]), "apo_layers"),
])
def test_incomplete_or_conflicting_custom_input_cannot_use_example(task, options, match):
    with pytest.raises((ValueError, HallucinationLabError), match=match):
        _config(hl.Task(task, **options))


@pytest.mark.parametrize("editable", ["", "0", "3-2", "21", "1-2,2", "1-", "2,,3", "B:2", "1-9999999999"])
def test_invalid_editable_ranges(editable):
    with pytest.raises(ValueError, match="editable"):
        _config(hl.Task("denovo", protein=SEQ, editable=editable))


@pytest.mark.parametrize("contents", ["", "ACDT", ">\nACDT", ">A", ">A\nACDT\n>A\nACDT", ">A\nACDT\n>B\nACDT"])
def test_single_record_validation(tmp_path, contents):
    path = tmp_path / "invalid.fa"
    path.write_text(contents)
    with pytest.raises(ValueError, match="FASTA|amino acids"):
        _config(hl.Task("denovo", protein=path))


@pytest.mark.parametrize("task,details", [
    ("binder", dict(target_unpaired_msa_path="target.a3m")),
    ("sbp", dict(holo_windows=GEOMETRY["holo_windows"])),
    ("pocket", dict(protein_chain_id="D")),
    ("denovo", dict(fixed_residues_1based={1: "C"})),
    ("vhh", dict(editable_cdrs=["CDR1"])),
    ("multichain", dict(symmetry=dict(type="C2", units=[["A", "B"], ["C", "D"]], weight=0.1))),
    ("ligand_binder", dict(protein_chain_id="D")),
])
def test_partial_inputs_require_explicit_selection_of_example(task, details):
    with pytest.raises(ValueError, match="example"):
        _config(hl.Task(task, **details))
    _config(hl.Task(task, input="example", **details))


def test_check_lists_compact_sources_without_model_calls(tmp_path, monkeypatch):
    from rdkit import Chem
    from conftest import make_compact_config_dict
    from test_denovo_and_ligand_binder import _make_toy_adapter

    data = tmp_path / "input"
    data.mkdir()
    fasta, sdf = data / "protein.fa", data / "ligand.sdf"
    fasta.write_text(f">L\n{SEQ}\n")
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(Chem.MolFromSmiles("CCO"))
    path = data / "task.toml"
    path.write_text(tomli_w.dumps(dict(
        task="ligand_binder", protein=fasta.name, ligands=[sdf.name], precision=make_compact_config_dict()["precision"],
        model=dict(msa_sampling="fixed", num_msa=2),
    )))
    task = hl.load(path)
    monkeypatch.chdir(tmp_path)
    adapter = _make_toy_adapter()
    checked = task.check(adapter=adapter)
    assert checked["inputs"] == [str(fasta), str(sdf)]
    assert checked["output_dir"] == str(tmp_path / "runs" / "ligand_binder")
    assert not (tmp_path / "runs").exists() and adapter._calls == 0
    chains = _config(task)["problem"]["states"][0]["chains"]
    assert [c["chain_id"] for c in chains] == ["L", "M"]
    assert chains[-1]["smiles"] == "CCO"


def test_existing_extensionless_fasta_precedes_sequence_and_long_input_stays_inline(tmp_path):
    path = tmp_path / "target"
    path.write_text(f">A\n{SEQ}\n")
    paths = []
    cfg = _config(hl.Task("binder", target="target", length=20, base_dir=tmp_path), paths)
    assert paths == [path] and cfg["problem"]["states"][0]["chains"][0]["sequence"] == SEQ
    cfg = _config(hl.Task("denovo", protein=SEQ * 30, base_dir=tmp_path))
    assert cfg["problem"]["states"][0]["chains"][0]["sequence"] == SEQ * 30


@pytest.mark.parametrize("task", ["pocket", "ligand_binder"])
def test_preset_rejects_compact_ligands_but_accepts_native_mappings(task):
    from importlib import import_module

    preset = import_module(f"hallucination_lab.applications.{task}.defaults").DEFAULT_PRESET_ID
    for value in ("ccd:CFF", "input.sdf", {"kind": "sdf", "path": "input.sdf"}):
        with pytest.raises(ValueError, match="Remove preset.*ligands"):
            _config(hl.Task(task, preset=preset, ligands=[value]))
    cfg = _config(hl.Task(task, preset=preset, ligands=[LIGAND]))
    assert cfg["problem"]["states"][0]["chains"][-1]["smiles"] == "CCO"


@pytest.mark.parametrize("task", ["denovo", "multichain", "ligand_binder"])
@pytest.mark.parametrize("role", ["loss", "eval_loss"])
def test_full_config_validates_the_selected_application_loss(task, role, monkeypatch):
    monkeypatch.setenv("HL_WEIGHTS_PATH", "")
    cfg = _config(hl.Task(task))
    section = cfg["loss"]
    if role == "eval_loss":
        section = cfg["eval"]["loss"] = deepcopy(section)
    section["params"]["state_id"] = "missing"
    spec = hl.Task(task, **cfg)
    with pytest.raises(HallucinationLabError, match="Unknown state_id"):
        spec.check(backend="native", save=False)
    # Replacing this role removes the invalid built-in from the execution plan.
    changed, _, _ = build_task(
        task, cfg, base_dir=spec.base_dir, backend="native", adapter=object(), callbacks={role: lambda step: 0.0},
    )
    replaced = changed.effective
    assert (replaced if role == "loss" else replaced["eval"])["loss"]["id"] != section["id"]


@pytest.mark.parametrize("with_extra_loss", [False, True], ids=["builtin", "extra_loss"])
def test_extra_loss_keeps_multichain_coverage_validation(repo_root, monkeypatch, with_extra_loss):
    callbacks = {}
    if with_extra_loss:
        callbacks["extra_loss"] = lambda step: 0.0
    monkeypatch.setenv("HL_WEIGHTS_PATH", "")
    task = hl.load(repo_root / "tests/fixtures/applications/multichain/a2b2_denovo.toml")
    task.options["loss"]["params"].update(chain_ids=["A", "B"], interactions=[["A", "B"]])
    with pytest.raises(HallucinationLabError, match="cover all physical chains"):
        task.check(backend="native", save=False, **callbacks)


@pytest.mark.parametrize("task", ["multichain", "ligand_binder"])
def test_custom_loss_replaces_builtin_before_validation(task):
    from hallucination_lab.api.callbacks import bind_task
    from hallucination_lab.api.task import _validate_losses
    from hallucination_lab.api.task_config import application

    app = application(task)
    config = app.build_config(overrides={"loss.params": {"custom_flag": 7}})
    changed, bindings = bind_task(config, {"loss": lambda step: 0.0})
    assert changed["loss"]["id"] != app.LOSS_ID
    assert bindings.opt_loss.metadata.loss_id == changed["loss"]["id"]
    _validate_losses(task, changed)
    assert config["loss"]["params"]["custom_flag"] == 7
    with pytest.raises(HallucinationLabError, match="custom_flag"):
        _validate_losses(task, config)
