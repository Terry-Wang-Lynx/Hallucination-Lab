"""Standard-library unit tests for pocket.structure bin mapping, CB/CA, and multi-model parsing."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from hallucination_lab.applications._common import AF3_DISTOGRAM_EDGES_A
from hallucination_lab.applications.pocket import defaults as pocket_defaults
from hallucination_lab.applications.pocket.structure import (
    distance_to_af3_bin,
    extract_reference_scaffold_pairs,
)
from hallucination_lab.contracts import ErrorCode, HallucinationLabError

# 14-residue synthetic scaffold: pos 1=GLY, pos 7=SER, pos 14=ALA (seqsep >= 6 between 1, 7, 14).
# Coordinates along x-axis:
#   pos  1 GLY: CA=0.0
#   pos  7 SER: CA=1.0, CB=6.0 (altloc A; altloc B CB=50.0 must be ignored)
#   pos 14 ALA: CA=3.0, CB=18.0
# Intact CB/Gly-CA pairs within 15.0 A:
#   (1, 7):  |6.0 - 0.0|  = 6.0  <= 15.0  -> included
#   (1, 14): |18.0 - 0.0| = 18.0 >  15.0  -> excluded
#   (7, 14): |18.0 - 6.0| = 12.0 <= 15.0  -> included
# If ALA 14 CB is removed, falling back to CA=3.0 would falsely keep (7, 14) AND add (1, 14).
# Correctly skipping missing non-Gly CB must leave only (1, 7) (count decreases 2 -> 1).
_SYNTH_SEQ = "GAAAAASAAAAAAA"

_MMCIF_HEADER = """data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_asym_id
"""

_MMCIF_HEADER_WITH_MODEL = _MMCIF_HEADER + "_atom_site.pdbx_PDB_model_num\n"


def _mmcif_atom(
    atom_id: int,
    atom_name: str,
    alt_id: str,
    comp_id: str,
    chain_id: str,
    seq_id: int,
    x: float,
    model_num: int | None = None,
) -> str:
    suffix = f" {model_num}" if model_num is not None else ""
    return f"ATOM {atom_id} C {atom_name} {alt_id} {comp_id} {chain_id} {seq_id} {x:.3f} 0.000 0.000 {chain_id}{suffix}\n"


def _pdb_atom(
    atom_id: int,
    atom_name: str,
    alt_id: str,
    comp_id: str,
    chain_id: str,
    seq_id: int,
    x: float,
    icode: str = " ",
) -> str:
    return (
        f"ATOM  {atom_id:5d} {atom_name:<4s}{alt_id:1s}{comp_id:>3s} "
        f"{chain_id:1s}{seq_id:4d}{icode:1s}   {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           C\n"
    )


class DistanceToAf3BinTest(unittest.TestCase):
    def test_all_63_boundaries_exact_and_nextafter(self) -> None:
        self.assertEqual(len(AF3_DISTOGRAM_EDGES_A), 63)
        self.assertEqual(AF3_DISTOGRAM_EDGES_A[0], 2.3125)
        self.assertEqual(AF3_DISTOGRAM_EDGES_A[-1], 21.6875)

        for idx, edge in enumerate(AF3_DISTOGRAM_EDGES_A):
            below = math.nextafter(edge, -math.inf)
            above = math.nextafter(edge, math.inf)
            with self.subTest(idx=idx, edge=edge):
                self.assertEqual(distance_to_af3_bin(below), idx)
                self.assertEqual(distance_to_af3_bin(edge), idx)
                self.assertEqual(distance_to_af3_bin(above), idx + 1)

    def test_first_and_last_bins(self) -> None:
        for d in (0.0, 0.5, 1.5, 2.3125):
            self.assertEqual(distance_to_af3_bin(d), 0)

        for d in (math.nextafter(21.6875, math.inf), 21.6876, 22.0, 50.0, 1e6):
            self.assertEqual(distance_to_af3_bin(d), 63)

    def test_regular_interior_distances(self) -> None:
        for idx in range(1, len(AF3_DISTOGRAM_EDGES_A)):
            midpoint = 0.5 * (AF3_DISTOGRAM_EDGES_A[idx - 1] + AF3_DISTOGRAM_EDGES_A[idx])
            self.assertEqual(distance_to_af3_bin(midpoint), idx)

        self.assertEqual(distance_to_af3_bin(2.5), 1)
        self.assertEqual(distance_to_af3_bin(3.8), 5)
        self.assertEqual(distance_to_af3_bin(8.0), 19)
        self.assertEqual(distance_to_af3_bin(15.0), 41)


class ReferenceScaffoldParsingTest(unittest.TestCase):
    def _assert_synthetic_format(self, suffix: str, intact_text: str, missing_cb_text: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            intact_path = Path(td) / f"intact{suffix}"
            missing_path = Path(td) / f"missing_cb{suffix}"
            intact_path.write_text(intact_text, encoding="utf-8")
            missing_path.write_text(missing_cb_text, encoding="utf-8")

            intact_pairs = extract_reference_scaffold_pairs(intact_path, {"A": _SYNTH_SEQ})
            missing_pairs = extract_reference_scaffold_pairs(missing_path, {"A": _SYNTH_SEQ})

        expected_intact = [
            ["A", 1, "A", 7, distance_to_af3_bin(6.0)],
            ["A", 7, "A", 14, distance_to_af3_bin(12.0)],
        ]
        expected_missing = [
            ["A", 1, "A", 7, distance_to_af3_bin(6.0)],
        ]
        self.assertEqual(intact_pairs, expected_intact)
        self.assertEqual(missing_pairs, expected_missing)
        self.assertLess(len(missing_pairs), len(intact_pairs))

    def test_mmcif_gly_ca_nongly_cb_and_missing_cb_skipped(self) -> None:
        base_atoms = [
            _mmcif_atom(1, "CA", ".", "GLY", "A", 1, 0.0),
            _mmcif_atom(2, "CA", "A", "SER", "A", 7, 1.0),
            _mmcif_atom(3, "CB", "A", "SER", "A", 7, 6.0),
            _mmcif_atom(4, "CB", "B", "SER", "A", 7, 50.0),
            _mmcif_atom(5, "CA", ".", "ALA", "A", 14, 3.0),
        ]
        ala_cb = _mmcif_atom(6, "CB", ".", "ALA", "A", 14, 18.0)
        intact = _MMCIF_HEADER + "".join(base_atoms + [ala_cb]) + "#\n"
        missing_cb = _MMCIF_HEADER + "".join(base_atoms) + "#\n"
        self._assert_synthetic_format(".cif", intact, missing_cb)

    def test_mmcif_quoted_columns_and_missing_author_chain(self) -> None:
        header = _MMCIF_HEADER.replace("_atom_site.Cartn_x", "_atom_site.note\n_atom_site.Cartn_x")
        rows = """ATOM 1 C CA . GLY A 1 '0' 0 0 0 ?
ATOM 2 C "CB" . SER A 7 'note 12 0 0 end' 6 0 0 .
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "quoted.cif"
            path.write_text(header + rows)
            pairs = extract_reference_scaffold_pairs(path, {"A": _SYNTH_SEQ})
            self.assertEqual(pairs, [["A", 1, "A", 7, distance_to_af3_bin(6.0)]])

    def test_ambiguous_reference_positions(self) -> None:
        cif = _mmcif_atom(1, "CA", ".", "GLY", "A", 1, 0.0)
        pdb = _pdb_atom(1, "CA", " ", "GLY", "A", 1, 0.0)
        with tempfile.TemporaryDirectory() as td:
            for name, text, error in (
                ("duplicate.pdb", pdb * 2, "Duplicate"),
                ("duplicate.cif", _MMCIF_HEADER + cif * 2, "Duplicate"),
                ("chains.cif", _MMCIF_HEADER + cif + cif.replace("GLY A", "GLY B"), "Ambiguous"),
            ):
                path = Path(td) / name
                path.write_text(text)
                with self.subTest(name=name), self.assertRaisesRegex(HallucinationLabError, error):
                    extract_reference_scaffold_pairs(path, {"A": _SYNTH_SEQ})

    def test_pdb_gly_ca_nongly_cb_and_missing_cb_skipped(self) -> None:
        base_atoms = [
            _pdb_atom(1, "CA", " ", "GLY", "A", 1, 0.0),
            _pdb_atom(2, "CA", "A", "SER", "A", 7, 1.0),
            _pdb_atom(3, "CB", "A", "SER", "A", 7, 6.0),
            _pdb_atom(4, "CB", "B", "SER", "A", 7, 50.0),
            _pdb_atom(5, "CA", " ", "ALA", "A", 14, 3.0),
        ]
        ala_cb = _pdb_atom(6, "CB", " ", "ALA", "A", 14, 18.0)
        intact = "".join(base_atoms + [ala_cb]) + "END\n"
        missing_cb = "".join(base_atoms) + "END\n"
        self._assert_synthetic_format(".pdb", intact, missing_cb)

    def test_pdb_insertion_code_rejected_in_both_orders(self) -> None:
        base = _pdb_atom(1, "CA", " ", "GLY", "A", 1, 0.0)
        res_10 = _pdb_atom(2, "CB", " ", "ALA", "A", 10, 6.0)
        res_10a = _pdb_atom(3, "CB", " ", "ALA", "A", 10, 12.0, icode="A")
        for order, records in (
            ("10_then_10A", (base, res_10, res_10a)),
            ("10A_then_10", (base, res_10a, res_10)),
        ):
            with self.subTest(order=order), tempfile.TemporaryDirectory() as td:
                p = Path(td) / f"{order}.pdb"
                p.write_text("".join(records) + "END\n", encoding="utf-8")
                with self.assertRaises(HallucinationLabError) as ctx:
                    extract_reference_scaffold_pairs(p, {"A": _SYNTH_SEQ})
                diag = ctx.exception.diagnostic
                self.assertEqual(diag.code, ErrorCode.CONFIG)
                self.assertEqual(diag.field, "reference_structure")
                self.assertIn("chain 'A'", diag.message)
                self.assertIn("10A", diag.message)

    def test_pdb_unselected_chain_insertion_code_ignored(self) -> None:
        records = (
            _pdb_atom(1, "CA", " ", "GLY", "X", 1, 0.0),
            _pdb_atom(2, "CB", " ", "ALA", "X", 10, 6.0),
            _pdb_atom(3, "CB", " ", "ALA", "Z", 10, 12.0, icode="A"),
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mapped.pdb"
            p.write_text("".join(records) + "END\n", encoding="utf-8")
            pairs = extract_reference_scaffold_pairs(p, {"A": _SYNTH_SEQ}, chain_map={"A": "X"})
        self.assertEqual(pairs, [["A", 1, "A", 10, distance_to_af3_bin(6.0)]])

    def test_mmcif_multimodel_uses_first_model_only(self) -> None:
        # Model 1: (1, 7) d=9.0 -> bin 22; (7, 14) d=7.5 -> bin 17; (1, 14) d=16.5 > 15.0 excluded.
        # Model 2: collapses (1, 7, 14) to x=0.0 (bins 0, 0) and adds extra res 8 CB (must not mix in).
        atoms = [
            _mmcif_atom(1, "CA", ".", "GLY", "A", 1, 0.0, model_num=1),
            _mmcif_atom(2, "CB", ".", "SER", "A", 7, 9.0, model_num=1),
            _mmcif_atom(3, "CB", ".", "ALA", "A", 14, 16.5, model_num=1),
            _mmcif_atom(4, "CA", ".", "GLY", "A", 1, 0.0, model_num=2),
            _mmcif_atom(5, "CB", ".", "SER", "A", 7, 0.0, model_num=2),
            _mmcif_atom(6, "CB", ".", "ALA", "A", 8, 2.0, model_num=2),
            _mmcif_atom(7, "CB", ".", "ALA", "A", 14, 0.0, model_num=2),
        ]
        text = _MMCIF_HEADER_WITH_MODEL + "".join(atoms) + "#\n"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "multi.cif"
            p.write_text(text, encoding="utf-8")
            pairs = extract_reference_scaffold_pairs(p, {"A": _SYNTH_SEQ})

        self.assertEqual(
            pairs,
            [
                ["A", 1, "A", 7, 22],
                ["A", 7, "A", 14, 17],
            ],
        )

    def test_pdb_multimodel_uses_first_model_only(self) -> None:
        model1 = (
            "MODEL        1\n"
            + _pdb_atom(1, "CA", " ", "GLY", "A", 1, 0.0)
            + _pdb_atom(2, "CB", " ", "SER", "A", 7, 9.0)
            + _pdb_atom(3, "CB", " ", "ALA", "A", 14, 16.5)
        )
        model2 = (
            "MODEL        2\n"
            + _pdb_atom(4, "CA", " ", "GLY", "A", 1, 0.0)
            + _pdb_atom(5, "CB", " ", "SER", "A", 7, 0.0)
            + _pdb_atom(6, "CB", " ", "ALA", "A", 8, 2.0)
            + _pdb_atom(7, "CB", " ", "ALA", "A", 14, 0.0)
        )
        expected = [
            ["A", 1, "A", 7, 22],
            ["A", 7, "A", 14, 17],
        ]
        with tempfile.TemporaryDirectory() as td:
            p_endmdl = Path(td) / "multi_endmdl.pdb"
            p_endmdl.write_text(model1 + "ENDMDL\n" + model2 + "ENDMDL\nEND\n", encoding="utf-8")
            self.assertEqual(extract_reference_scaffold_pairs(p_endmdl, {"A": _SYNTH_SEQ}), expected)

            # Even without ENDMDL between models, encountering the second MODEL record stops parsing.
            p_no_endmdl = Path(td) / "multi_no_endmdl.pdb"
            p_no_endmdl.write_text(model1 + model2 + "END\n", encoding="utf-8")
            self.assertEqual(extract_reference_scaffold_pairs(p_no_endmdl, {"A": _SYNTH_SEQ}), expected)

    def test_ntf2_8uqf_intact_1102_and_missing_ser6_cb_skipped(self) -> None:
        cif_path = Path(__file__).resolve().parents[2] / "inputs" / "8UQF.cif"
        if not cif_path.is_file():
            self.skipTest(f"Optional local 8UQF fixture not found: {cif_path}")

        preset, _ = pocket_defaults.load_preset_data(pocket_defaults.DEFAULT_PRESET_ID)
        sc = preset["scaffold"]
        chain_id = sc["chain_id"]
        seq = sc["sequence"]
        pocket_res = list(sc["pocket_residues_1based"])
        preset_pairs = [list(p) for p in preset["reference_scaffold_pairs"]]

        intact_pairs = extract_reference_scaffold_pairs(
            cif_path,
            {chain_id: seq},
            excluded_residues_by_chain_1based={chain_id: pocket_res},
        )
        self.assertEqual(len(intact_pairs), 1102)
        self.assertEqual(intact_pairs, preset_pairs)

        lines = cif_path.read_text(encoding="utf-8").splitlines(keepends=True)
        ser6_cb = [ln for ln in lines if ln.startswith("ATOM   5    C CB  . SER A 1 6 ")]
        self.assertEqual(len(ser6_cb), 1)
        no_ser6_cb_text = "".join(ln for ln in lines if ln != ser6_cb[0])

        with tempfile.TemporaryDirectory() as td:
            tmp_cif = Path(td) / "8UQF_no_ser6_cb.cif"
            tmp_cif.write_text(no_ser6_cb_text, encoding="utf-8")
            dropped_pairs = extract_reference_scaffold_pairs(
                tmp_cif,
                {chain_id: seq},
                excluded_residues_by_chain_1based={chain_id: pocket_res},
            )

        expected_dropped = [p for p in intact_pairs if p[1] != 6 and p[3] != 6]
        self.assertEqual(dropped_pairs, expected_dropped)
        self.assertLess(len(dropped_pairs), len(intact_pairs))
        self.assertFalse(any(p[1] == 6 or p[3] == 6 for p in dropped_pairs))


if __name__ == "__main__":
    unittest.main()
