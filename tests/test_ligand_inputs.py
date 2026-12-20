"""Compact task ligand inputs, independent of model weights and accelerators."""

from pathlib import Path

import pytest
from rdkit import Chem

from hallucination_lab.api.ligands import read_ligands


def _record(smiles, *, v3000=False):
    block = Chem.MolToMolBlock(Chem.MolFromSmiles(smiles), forceV3000=v3000)
    return block + ">  <note>\nexample\n\n$$$$\n"


@pytest.mark.parametrize("smiles", ["C[C@H](O)C(=O)[O-]", "C[C@@H](O)C(=O)[O-]", "C/C=C/C", "[2H]O[2H]"])
@pytest.mark.parametrize("v3000", [False, True])
def test_sdf_matches_isomeric_smiles(tmp_path, smiles, v3000):
    path = tmp_path / "sample.SDF"
    path.write_text(_record(smiles, v3000=v3000), newline="\r\n")
    files = []
    result = read_ligands([path.name], base_dir=tmp_path, used_ids={"A"}, files=files)
    assert result == read_ligands(["smiles:" + smiles], base_dir=tmp_path, used_ids={"A"})
    assert files == [path]


def test_mixed_inputs_reserve_explicit_ids_and_preserve_native_fields(tmp_path):
    (tmp_path / "one.sdf").write_text(_record("CCO"))
    (tmp_path / "two.sdf").write_text(_record("CO"))
    user = dict(kind="user_ccd", chain_id="L", ccd_ids=["XYZ"], user_ccd_path=Path("x.cif"))
    inline = dict(kind="user_ccd", chain_id="X", ccd_ids=["ZZZ"], user_ccd_mmcif="data_ZZZ")
    native = dict(kind="ligand", ligand_kind="ccd", chain_id="B", ccd_ids=["GOL"], copy_index=2)
    inputs = [Path("one.sdf"), "ccd:CFF", user, inline, native, dict(kind="sdf", path="two.sdf", chain_id="Z")]
    used = {"A", "M"}
    files = []
    assert read_ligands(inputs, base_dir=tmp_path, used_ids=used, files=files) == [
        dict(kind="smiles", chain_id="N", smiles="CCO"),
        dict(kind="ccd", chain_id="O", ccd_ids=["CFF"]),
        dict(user, user_ccd_path=str(tmp_path / "x.cif")),
        inline,
        dict(kind="ccd", chain_id="B", ccd_ids=["GOL"], copy_index=2),
        dict(kind="smiles", chain_id="Z", smiles="CO"),
    ]
    assert files == [tmp_path / "one.sdf", tmp_path / "two.sdf"]
    assert used == {"A", "M"}
    assert user["user_ccd_path"] == Path("x.cif") and native["kind"] == "ligand"


@pytest.mark.parametrize("content, message", [
    ("", "valid"),
    ("bad input\n$$$$\n", "valid"),
    (_record("CCO") + _record("O"), "one SDF record"),
    (_record("CCO") + "broken second record", "one SDF record"),
    (Chem.MolToMolBlock(Chem.MolFromSmiles("CCO")) + _record("O"), "one SDF record"),
    (_record("CCO.O"), "connected molecule"),
    (_record("C*"), "query or dummy"),
    (_record("C[C@H](O)C(=O)[O-] |&1:1|"), "stereo groups"),
])
def test_sdf_errors_name_the_file(tmp_path, content, message):
    (tmp_path / "bad.sdf").write_text(content)
    with pytest.raises(ValueError, match=f"bad.sdf.*{message}"):
        read_ligands(["bad.sdf"], base_dir=tmp_path, used_ids=set())


def test_zero_order_bond_cannot_be_silently_changed_to_a_query(tmp_path):
    mol = Chem.MolFromSmiles("CC")
    mol.GetBondWithIdx(0).SetBondType(Chem.BondType.ZERO)
    (tmp_path / "zero.sdf").write_text(Chem.MolToMolBlock(mol) + "$$$$\n")
    with pytest.raises(ValueError, match="zero-order bond"):
        read_ligands(["zero.sdf"], base_dir=tmp_path, used_ids=set())


def test_missing_file_identifies_config_relative_path(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        read_ligands(["data/missing.sdf"], base_dir=tmp_path, used_ids=set())
    assert Path(exc.value.filename) == tmp_path / "data/missing.sdf"


@pytest.mark.parametrize("values, message", [
    ([], "non-empty list"),
    ("ccd:CFF", "non-empty list"),
    (["ccd:"], "ccd:CODE"),
    (["smiles: "], "smiles:SMILES"),
    (["unknown.pdb"], "sdf"),
    ([dict(kind="sdf", path="a.sdf", smiles="CO")], "cannot combine"),
    ([dict(kind="ccd", ligand_kind="smiles", smiles="CO")], "conflicts"),
    ([dict(kind="ccd", ccd_ids=["GOL"], chain_id="A")], "Duplicate chain_id"),
    ([dict(kind="smiles", smiles="CO", chain_id="Q")] * 2, "Duplicate chain_id"),
])
def test_invalid_ligands(tmp_path, values, message):
    with pytest.raises(ValueError, match=message):
        read_ligands(values, base_dir=tmp_path, used_ids={"A"})
