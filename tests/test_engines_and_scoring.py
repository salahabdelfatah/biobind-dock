"""Offline tests for Boltz-2/Chai-1/Vina adapters, symmetry-aware RMSD, and exact DockQ."""

from pathlib import Path
import numpy as np
import pytest
import yaml

from biobind_dock.engines import parse_vina_pdbqt_models, write_boltz_yaml, write_chai_inputs
from biobind_dock.prep import _format_pdb_atom_line, extract_chain_sequences
from biobind_dock.scoring import compute_dockq_metrics, compute_symmetry_aware_ligand_rmsd


def test_boltz_yaml_and_chai_restraints_writers(tmp_path: Path) -> None:
    yp = write_boltz_yaml(
        tmp_path / "job.yaml",
        receptor_seqs={"A": "MKTAYIAK"},
        binder_type="peptide",
        binder_seq_or_smiles="VDQLIDL",
        binder_chain_id="B",
        pocket_contacts=[["A", 3], ["A", 5]],
        max_distance_a=6.0,
    )
    data = yaml.safe_load(yp.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["constraints"][0]["pocket"]["binder"] == "B"
    assert data["constraints"][0]["pocket"]["contacts"] == [["A", 3], ["A", 5]]

    # Write minimal chain info for Chai-1 residue-letter prefix
    pdb = tmp_path / "rec.pdb"
    lines = [_format_pdb_atom_line("ATOM", i, "CA", "ALA", "A", i, "", float(i), 0.0, 0.0, 1.0, 0.0, "C") for i in range(1, 6)]
    lines.extend(["TER", "END"])
    pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cinfo = extract_chain_sequences(pdb)

    chai_files = write_chai_inputs(
        tmp_path / "chai",
        receptor_seqs={"A": "AAAAA"},
        binder_type="small_molecule",
        binder_seq_or_smiles="NC(=[NH2+])c1ccccc1",
        binder_chain_id="B",
        pocket_contacts=[["A", 2]],
        chain_info=cinfo,
    )
    assert ">ligand|name=lig_B" in chai_files["fasta_path"].read_text(encoding="utf-8")
    restraints = chai_files["constraint_path"].read_text(encoding="utf-8").splitlines()
    assert len(restraints[0].split(",")) == 10
    assert "A,A2,B,,pocket" in restraints[1]


def test_parse_vina_pdbqt_models(tmp_path: Path) -> None:
    pdbqt = tmp_path / "docked.pdbqt"
    pdbqt.write_text(
        "MODEL 1\n"
        "REMARK VINA RESULT:   -7.4      0.000      0.000\n"
        "ATOM      1  C1  BEN B   1       1.000   2.000   3.000  1.00  0.00     0.000 A \n"
        "ATOM      2  N1  BEN B   1       2.200   2.000   3.000  1.00  0.00     0.000 NA\n"
        "ENDMDL\n"
        "MODEL 2\n"
        "REMARK VINA RESULT:   -6.8      1.200      2.100\n"
        "ATOM      1  C1  BEN B   1       5.000   2.000   3.000  1.00  0.00     0.000 A \n"
        "ATOM      2  N1  BEN B   1       6.200   2.000   3.000  1.00  0.00     0.000 NA\n"
        "ENDMDL\n",
        encoding="utf-8",
    )
    poses = parse_vina_pdbqt_models(pdbqt, tmp_path / "poses", resname="BEN")
    assert len(poses) == 2
    assert poses[0]["vina_kcal_mol"] == pytest.approx(-7.4)
    assert poses[1]["vina_kcal_mol"] == pytest.approx(-6.8)
    assert Path(poses[0]["ligand_pdb"]).is_file()


def test_symmetry_aware_ligand_rmsd_invariant_to_atom_permutation() -> None:
    ref_xyz = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.7, 1.2, 0.0], [2.5, 0.0, 0.0]])
    ref_el = ["C", "C", "C", "N"]
    # Permute the three symmetric carbons completely
    pred_xyz = ref_xyz[[2, 0, 1, 3]]
    pred_el = [ref_el[i] for i in [2, 0, 1, 3]]
    rmsd = compute_symmetry_aware_ligand_rmsd(pred_xyz, pred_el, ref_xyz, ref_el)
    assert rmsd == pytest.approx(0.0, abs=1e-10)


def test_dockq_exact_for_identical_and_displaced_complex(tmp_path: Path) -> None:
    def _write_complex(path: Path, shift_x: float = 0.0) -> Path:
        lines = []
        s = 0
        for r in range(1, 7):
            s += 1
            lines.append(_format_pdb_atom_line("ATOM", s, "CA", "ALA", "A", r, "", float(r * 3.8), 0.0, 0.0, 1.0, 0.0, "C"))
        lines.append("TER")
        for r in range(1, 4):
            s += 1
            lines.append(_format_pdb_atom_line("ATOM", s, "CA", "VAL", "B", r, "", float(r * 3.8) + shift_x, 3.5, 0.0, 1.0, 0.0, "C"))
        lines.extend(["TER", "END"])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    ref = _write_complex(tmp_path / "ref.pdb", shift_x=0.0)
    decoy = _write_complex(tmp_path / "decoy.pdb", shift_x=25.0)

    dq_self = compute_dockq_metrics(ref, ref, ["A"], ["B"])
    assert dq_self["DockQ"] == pytest.approx(1.0)
    assert dq_self["CAPRI_class"] == "High"

    dq_bad = compute_dockq_metrics(decoy, ref, ["A"], ["B"])
    assert dq_bad["fnat"] == pytest.approx(0.0)
    assert dq_bad["DockQ"] < 0.23
    assert dq_bad["CAPRI_class"] == "Incorrect"
