"""Check the interactive prompts, generated files and Task inputs without a model."""

import tomllib

import pytest

import hallucination_lab as hl
from hallucination_lab.api.task_config import TASKS, build_task
from hallucination_lab.commands import main

SEQ = "ACDEFGHIKLMNPQRSTVWY"


def _answers(monkeypatch, *values):
    answers = iter(values)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    return answers


@pytest.mark.parametrize("task", TASKS)
def test_example_matches_bundled_task(monkeypatch, tmp_path, repo_root, task):
    monkeypatch.chdir(tmp_path)
    answers = _answers(monkeypatch, task, "", "")
    assert main(["init"]) == 0
    assert not list(answers)
    path = tmp_path / f"demo-{task}.toml"
    example = repo_root / "examples" / task / "example.toml"
    assert tomllib.loads(path.read_text()) == tomllib.loads(example.read_text())


@pytest.mark.parametrize("task,answers,fields", [
    ("denovo", ["20"], dict(length=20)),
    ("denovo", [SEQ, "2-4,7"], dict(protein=SEQ, editable="2-4,7")),
    ("binder", ["input.fa", "20"], dict(target="input.fa", length=20)),
    ("binder", [SEQ, "input.fa", ""], dict(target=SEQ, binder="input.fa")),
    ("vhh", [SEQ, "input.fa", "B:2-4,7"], dict(target=SEQ, vhh="input.fa", editable="B:2-4,7")),
    ("ligand_binder", ["ccd:CFF", "20"], dict(ligands=["ccd:CFF"], length=20)),
    ("ligand_binder", ["smiles:CCO", SEQ, ""], dict(ligands=["smiles:CCO"], protein=SEQ)),
    ("pocket", ["input.fa", "smiles:CCO", "2-4"], dict(protein="input.fa", ligands=["smiles:CCO"], editable="2-4")),
    ("multichain", [f"A={SEQ}, B=20", "A:B"], dict(chains={"A": SEQ, "B": 20}, interfaces=["A:B"])),
    ("multichain", ["chains.fa", "A:B, B:C"], dict(protein="chains.fa", interfaces=["A:B", "B:C"])),
    ("sbp", [SEQ, "smiles:CCO", "2-4", "1,2", "1.0", "0.5", "1", "1", "2", "6"], dict(
        protein=SEQ, ligands=["smiles:CCO"], editable="2-4",
        apo_layers=[dict(pairs_1based=[[1, 2]], width_A=1.0, ceiling=0.5, coverage_scale=1.0, weight=1.0)],
        holo_windows=[dict(sites=[dict(residue_1based=2, distance_cap_A=6.0)])],
    )),
])
def test_custom_task_matches_python_after_chdir(monkeypatch, tmp_path, task, answers, fields):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "inputs"
    folder.mkdir()
    (folder / "input.fa").write_text(f">sample\n{SEQ}\n")
    (folder / "chains.fa").write_text("".join(f">{cid}\n{SEQ}\n" for cid in "ABC"))
    pending = _answers(monkeypatch, task, "custom", *answers)
    assert main(["init", "--name", "test", "-o", "inputs/task.toml"]) == 0
    assert not list(pending)
    loaded = hl.load("inputs/task.toml")
    assert (loaded.task, loaded.name, loaded.options) == (task, "test", fields)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    actual = build_task(task, loaded.options, base_dir=loaded.base_dir, backend="native", adapter=object())
    expected = build_task(task, fields, base_dir=folder, backend="native", adapter=object())
    assert actual[0].effective == expected[0].effective


def test_flags_and_sdf_path_preserved(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init", "--length", "100", "--name", "my-run"]) == 0
    assert hl.load("my-run.toml").options == {"length": 100}
    _answers(monkeypatch, "data/my ligand.sdf", "20")
    assert main(["init", "--task", "ligand_binder", "--custom", "-o", "my task.toml"]) == 0
    assert hl.load("my task.toml").options == {"ligands": ["data/my ligand.sdf"], "length": 20}
    assert "hl check 'my task.toml'" in capsys.readouterr().out


@pytest.mark.parametrize("task,answers,hint", [
    ("denovo", ["typo"], "custom"),
    ("denovo", ["custom", "0"], "positive length"),
    ("vhh", ["custom", SEQ, SEQ, ""], "CDR"),
    ("multichain", ["custom", "A=20,A=30"], "each chain once"),
    ("sbp", ["custom", SEQ, "ccd:CFF", "2-4", "1"], "two positions"),
])
def test_invalid_answer_leaves_no_file(tmp_path, monkeypatch, capsys, task, answers, hint):
    monkeypatch.chdir(tmp_path)
    _answers(monkeypatch, *answers)
    assert main(["init", "--task", task, "-o", "bad.toml"]) != 0
    assert not (tmp_path / "bad.toml").exists()
    assert hint in capsys.readouterr().err
