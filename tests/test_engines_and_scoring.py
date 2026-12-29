"""Offline tests for Boltz-2/Chai-1/Vina adapters, symmetry-aware RMSD, and exact DockQ."""

from pathlib import Path
import numpy as np
import pytest
import yaml

from biobind_dock.config import DockJobConfig, PocketConfig
from biobind_dock.engines import (
    _sanitize_rigid_receptor_pdbqt,
    parse_vina_pdbqt_models,
    write_boltz_yaml,
    write_chai_inputs,
)
from biobind_dock.prep import _format_pdb_atom_line, extract_chain_sequences
from biobind_dock.scoring import (
    compute_dockq_metrics,
    compute_symmetry_aware_ligand_rmsd,
    rank_and_evaluate_poses,
)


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


def test_parse_vina_pdbqt_disambiguates_duplicate_bare_atom_names(tmp_path: Path) -> None:
    pdbqt = tmp_path / "dup.pdbqt"
    pdbqt.write_text(
        "MODEL 1\n"
        "REMARK VINA RESULT:   -6.1      0.000      0.000\n"
        "ATOM      1  C   BEN B   1       0.000   0.000   0.000  1.00  0.00     0.000 A \n"
        "ATOM      2  C   BEN B   1       1.400   0.000   0.000  1.00  0.00     0.000 A \n"
        "ATOM      3  N   BEN B   1       2.700   0.000   0.000  1.00  0.00     0.000 NA\n"
        "ENDMDL\n",
        encoding="utf-8",
    )
    poses = parse_vina_pdbqt_models(pdbqt, tmp_path / "dup_poses", resname="BEN")
    names = [
        ln[12:16].strip()
        for ln in Path(poses[0]["ligand_pdb"]).read_text(encoding="utf-8").splitlines()
        if ln.startswith("HETATM")
    ]
    assert names == ["C1", "C2", "N1"]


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


def test_sanitize_rigid_receptor_pdbqt_strips_torsion_tags(tmp_path: Path) -> None:
    pdbqt = tmp_path / "rec.pdbqt"
    pdbqt.write_text(
        "MODEL 1\n"
        "ROOT\n"
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 C \n"
        "ENDROOT\n"
        "BRANCH   1   2\n"
        "ENDBRANCH   1   2\n"
        "TORSDOF 0\n"
        "ENDMDL\n",
        encoding="utf-8",
    )
    _sanitize_rigid_receptor_pdbqt(pdbqt)
    out_lines = [ln.strip() for ln in pdbqt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(out_lines) == 1
    assert out_lines[0].startswith("ATOM")


def test_rank_and_evaluate_cofold_uniprot_uses_pose_frame(tmp_path: Path) -> None:
    # Crystal receptor at origin (ASP is residue 2)
    seq = "ADSGKP"
    aa3 = {"A": "ALA", "D": "ASP", "S": "SER", "G": "GLY", "K": "LYS", "P": "PRO"}
    rec_lines = [
        _format_pdb_atom_line("ATOM", i, "CA", aa3[aa], "A", i, "", float(i * 3.8), 0.0, 0.0, 1.0, 0.0, "C")
        for i, aa in enumerate(seq, start=1)
    ]
    rec_lines.extend(["TER", "END"])
    rec_pdb = tmp_path / "crystal_rec.pdb"
    rec_pdb.write_text("\n".join(rec_lines) + "\n", encoding="utf-8")
    chain_info = extract_chain_sequences(rec_pdb)

    # Shifted Boltz-2-like complex (+50, +50, +50 A) with binder right beside ASP2 in shifted frame
    shift = 50.0
    pose_lines = [
        _format_pdb_atom_line("ATOM", i, "CA", aa3[aa], "A", i, "", float(i * 3.8) + shift, shift, shift, 1.0, 0.9, "C")
        for i, aa in enumerate(seq, start=1)
    ]
    pose_lines.append("TER")
    pose_lines.append(
        _format_pdb_atom_line("ATOM", len(seq) + 1, "CA", "VAL", "B", 1, "", 2 * 3.8 + shift, shift + 3.0, shift, 1.0, 0.9, "C")
    )
    pose_lines.extend(["TER", "END"])
    pose_pdb = tmp_path / "boltz_pose_0.pdb"
    pose_pdb.write_text("\n".join(pose_lines) + "\n", encoding="utf-8")

    cfg = DockJobConfig(
        job_name="CofoldShiftTest",
        uniprot_id="P12345",
        binder_type="peptide",
        engine="boltz2",
        receptor_chains=["A"],
        binder_chains=["B"],
        binder_sequence="V",
        pocket=PocketConfig(mode="blind_cofold"),
    )
    uni_sites = {
        "accession": "P12345",
        "protein_name": "ShiftTest",
        "sequence": seq,
        "pin_residues": [2],
        "pin_details": [{"type": "Binding site", "start": 2, "end": 2, "description": "Asp2"}],
        "regions": [],
    }
    poses = [
        {
            "pose_id": "boltz_model_0",
            "engine": "boltz2",
            "pose_index": 0,
            "complex_pdb": pose_pdb,
            "ligand_pdb": None,
            "ligand_sdf": None,
            "iptm": 0.91,
            "ptm": 0.90,
            "plddt": 90.0,
            "vina_kcal_mol": None,
        }
    ]
    df, u_reports = rank_and_evaluate_poses(poses, cfg, rec_pdb, chain_info, uniprot_sites=uni_sites)
    assert df.loc[0, "uniprot_verdict"] == "Verified On-Target"
    assert u_reports[0]["pose_id"] == df.loc[0, "pose_id"]
