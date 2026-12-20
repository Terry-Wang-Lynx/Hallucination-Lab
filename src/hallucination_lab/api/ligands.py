"""Translate compact ligand inputs to the existing application builder format."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from itertools import chain, count
from pathlib import Path


def _sdf_smiles(path: Path) -> str:
    """Read one molecular graph. Coordinates and SD properties are not model inputs."""
    from rdkit import Chem

    # Even strict RDKit readers can skip a malformed second record or treat a
    # second mol block without its separator as data attached to the first.
    record = bytearray()
    with path.open("rb") as stream:
        for line in stream:
            record.extend(line)
            if line.rstrip() == b"$$$$":
                break
        if any(line.strip() for line in stream) or record.count(b"\nM  END") > 1:
            raise ValueError(f"{path} must contain exactly one SDF record. Use separate files for multiple ligands.")

    mol = next(Chem.ForwardSDMolSupplier(BytesIO(record), strictParsing=True), None)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"{path} does not contain a valid, non-empty SDF molecule.")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"{path} must contain one connected molecule. Supply separate ligands for disconnected fragments.")
    if mol.HasQuery() or any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise ValueError(f"{path} contains a query or dummy atom. Supply a fully specified molecule.")
    if Chem.GetMolSubstanceGroups(mol) or any(
        group.GetGroupType() != Chem.StereoGroupType.STEREO_ABSOLUTE for group in mol.GetStereoGroups()
    ):
        raise ValueError(f"{path} contains substance groups or relative stereo groups unsupported by SMILES.")
    atrop = (Chem.BondStereo.STEREOATROPCW, Chem.BondStereo.STEREOATROPCCW)
    if any(b.GetBondType() == Chem.BondType.ZERO or b.GetStereo() in atrop for b in mol.GetBonds()):
        raise ValueError(f"{path} contains a zero-order bond or axial stereo information unsupported by SMILES.")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _ligand(value, field: str, base_dir: Path, files: list[Path] | None) -> dict:
    if isinstance(value, (str, Path)):
        prefix, sep, text = str(value).partition(":")
        if sep and prefix == "ccd" and text.strip():
            return {"kind": "ccd", "ccd_ids": [text.strip()]}
        if sep and prefix == "smiles" and text.strip():
            return {"kind": "smiles", "smiles": text.strip()}
        if Path(value).suffix.lower() == ".sdf":
            value = {"kind": "sdf", "path": value}
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a .sdf file, ccd:CODE, smiles:SMILES, or a ligand mapping.")

    ligand = dict(value)
    kind = ligand.pop("ligand_kind", ligand.get("kind"))
    if ligand.get("kind", kind) not in ("ligand", kind):
        raise ValueError(f"{field}.kind conflicts with ligand_kind.")
    ligand["kind"] = kind
    if kind == "sdf":
        source = ligand.pop("path", None)
        if not isinstance(source, (str, Path)) or not str(source).strip():
            raise ValueError(f"{field}.path must name an SDF file.")
        if ligand.keys() & {"smiles", "ccd_ids", "user_ccd_path", "user_ccd_mmcif"}:
            raise ValueError(f"{field} cannot combine an SDF file with another ligand definition.")
        path = (base_dir / Path(source).expanduser()).resolve()
        ligand.update(kind="smiles", smiles=_sdf_smiles(path))
        if files is not None:
            files.append(path)
    elif kind not in ("ccd", "smiles", "user_ccd"):
        raise ValueError(f"{field} needs a ligand kind of ccd, smiles, user_ccd or sdf.")
    if ligand.get("user_ccd_path") is not None:
        source = ligand["user_ccd_path"]
        if not isinstance(source, (str, Path)) or not str(source).strip():
            raise ValueError(f"{field}.user_ccd_path must name a CCD file.")
        ligand["user_ccd_path"] = str((base_dir / Path(source).expanduser()).resolve())
    return ligand


def read_ligands(
    values, *, base_dir: Path, used_ids: set[str], files: list[Path] | None = None,
) -> list[dict]:
    """Reserve all explicit chain IDs before assigning unused IDs in input order."""
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("ligands must be a non-empty list of ligand inputs.")
    ligands = [_ligand(value, f"ligands[{i}]", base_dir, files) for i, value in enumerate(values)]
    reserved = set(used_ids)
    for i, ligand in enumerate(ligands):
        if "chain_id" in ligand:
            cid = ligand["chain_id"]
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"ligands[{i}].chain_id must be a non-empty string.")
            cid = cid.strip()
            if cid in reserved:
                raise ValueError(f"Duplicate chain_id {cid!r} in ligands[{i}].")
            ligand["chain_id"] = cid
            reserved.add(cid)
    candidates = chain("LMNOPQRSTUVWXYZCDEFGHIJK", (f"L{i}" for i in count(1)))
    for ligand in ligands:
        if "chain_id" not in ligand:
            ligand["chain_id"] = next(cid for cid in candidates if cid not in reserved)
    return ligands
