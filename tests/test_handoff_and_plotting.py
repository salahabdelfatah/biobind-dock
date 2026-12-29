"""Offline tests for 1-command biobind-md handoff export and 300-DPI figure generation."""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from biobind_dock.config import DockJobConfig, HandoffConfig, PocketConfig
from biobind_dock.handoff import export_to_biobind_md
from biobind_dock.plotting import (
    plot_docking_funnel,
    plot_pocket_and_pose_3d_projection,
    plot_pose_leaderboard,
    plot_uniprot_contact_map,
)


def test_handoff_exports_valid_biobind_md_yaml(tmp_path: Path) -> None:
    rec = tmp_path / "rec.pdb"
    rec.write_text("ATOM      1  CA  ASP A 189       0.000   0.000   0.000  1.00  0.00           C\nTER\nEND\n", encoding="utf-8")
    lig = tmp_path / "lig.pdb"
    lig.write_text("HETATM    1  C1  BEN B   1       2.000   0.000   0.000  1.00  0.00           C\nEND\n", encoding="utf-8")
    cplx = tmp_path / "complex.pdb"
    cplx.write_text(rec.read_text(encoding="utf-8") + lig.read_text(encoding="utf-8"), encoding="utf-8")

    cfg = DockJobConfig(
        job_name="3PTB_Test",
        pdb_id="3PTB",
        binder_type="small_molecule",
        engine="vina",
        ligand_resname="BEN",
        ligand_smiles="NC(=[NH2+])c1ccccc1",
        ligand_charge=1,
        pocket=PocketConfig(mode="auto_pocket"),
        handoff=HandoffConfig(export_top_n=1, production_ns=20.0),
    )
    poses = [{"pose_id": "vina_pose_1", "engine": "vina", "complex_pdb": cplx, "ligand_pdb": lig, "ligand_sdf": None}]
    ranked_df = pd.DataFrame([{"rank": 1, "pose_id": "vina_pose_1", "engine": "vina", "vina_kcal_mol": -7.5}])
    u_reps = [{"verdict": "Verified On-Target", "contacted_pin_ids": ["A:ASP:189", "A:SER:190"]}]

    exported = export_to_biobind_md(ranked_df, poses, cfg, rec, tmp_path / "out", uniprot_reports=u_reps)
    assert len(exported) == 1
    md_yaml = yaml.safe_load(Path(exported[0]["biobind_md_yaml"]).read_text(encoding="utf-8"))
    assert md_yaml["ligand_type"] == "small_molecule"
    assert md_yaml["ligand_resname"] == "BEN"
    assert md_yaml["md"]["force_field"] == "amber99sb-ildn"
    assert md_yaml["analysis"]["expected_hotspots"] == ["A:ASP:189", "A:SER:190"]


def test_plotting_suite_generates_all_four_figures(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {"rank": 1, "pose_id": "pose_1", "iptm": 0.88, "vina_kcal_mol": -7.4, "DockQ": 0.82, "ligand_rmsd_A": 0.9, "uniprot_min_dist_A": 2.9, "uniprot_verdict": "Verified On-Target", "n_contacts_4p5A": 25},
            {"rank": 2, "pose_id": "pose_2", "iptm": 0.41, "vina_kcal_mol": -5.1, "DockQ": 0.15, "ligand_rmsd_A": 6.4, "uniprot_min_dist_A": 14.2, "uniprot_verdict": "Off-Target / Allosteric Alert", "n_contacts_4p5A": 8},
        ]
    )
    p1 = plot_pose_leaderboard(df, tmp_path, "TestJob")
    p2 = plot_docking_funnel(df, tmp_path, "TestJob")
    p3 = plot_pocket_and_pose_3d_projection(
        np.array([[0.0, 0.0, 0.0], [5.0, 2.0, 1.0], [8.0, 0.0, 3.0]]),
        tmp_path,
        "TestJob",
        pocket_centers=[(4.0, 1.0, 1.0)],
        pose_centroids=np.array([[4.2, 1.2, 0.8]]),
        uniprot_pin_xyz=np.array([[5.0, 2.0, 1.0]]),
    )
    p4 = plot_uniprot_contact_map([188, 189, 190, 191], [0.2, 1.0, 0.8, 0.1], [189, 190], tmp_path, "TestJob")
    for p in (p1, p2, p3, p4):
        assert p.is_file() and p.stat().st_size > 1000
