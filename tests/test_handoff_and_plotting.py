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
from biobind_dock.prep import _format_pdb_atom_line
from biobind_dock.visualize3d import (
    analyze_atomic_interactions,
    assign_secondary_structure,
    plot_2d_atomic_interaction_diagram,
    render_pymol_binding_site,
    write_interactive_3dmol_html,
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


def test_visualize3d_small_molecule_and_peptide_offline(tmp_path: Path) -> None:
    # 1. Small-molecule complex with salt bridge (ASP189 OD1 <-> BEN N1) and H-bond (SER190 OG <-> BEN N2)
    sm_lines = [
        _format_pdb_atom_line("ATOM", 1, "CA", "ASP", "A", 189, "", -2.0, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 2, "OD1", "ASP", "A", 189, "", -0.2, 0.0, 0.0, 1.0, 0.0, "O"),
        _format_pdb_atom_line("ATOM", 3, "OD2", "ASP", "A", 189, "", -1.4, 2.2, 0.0, 1.0, 0.0, "O"),
        _format_pdb_atom_line("ATOM", 4, "CA", "SER", "A", 190, "", 3.5, 5.2, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 5, "OG", "SER", "A", 190, "", 2.0, 4.3, 0.0, 1.0, 0.0, "O"),
        _format_pdb_atom_line("ATOM", 6, "CA", "TRP", "A", 215, "", 5.2, -1.5, 0.5, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 7, "CZ2", "TRP", "A", 215, "", 4.1, -1.2, 0.2, 1.0, 0.0, "C"),
        "TER",
        _format_pdb_atom_line("HETATM", 8, "N1", "BEN", "B", 1, "", 2.6, -0.3, 0.0, 1.0, 0.0, "N"),
        _format_pdb_atom_line("HETATM", 9, "C1", "BEN", "B", 1, "", 2.5, 1.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("HETATM", 10, "N2", "BEN", "B", 1, "", 1.3, 1.6, 0.0, 1.0, 0.0, "N"),
        _format_pdb_atom_line("HETATM", 11, "C2", "BEN", "B", 1, "", 3.8, 1.8, 0.0, 1.0, 0.0, "C"),
        "TER",
        "END",
    ]
    sm_pdb = tmp_path / "sm_complex.pdb"
    sm_pdb.write_text("\n".join(sm_lines) + "\n", encoding="utf-8")

    info = analyze_atomic_interactions(
        sm_pdb, receptor_chains=["A"], ligand_resname="BEN", uniprot_pin_resnums=[189, 190]
    )
    assert info["binder_mode"] == "small_molecule"
    assert any(it["kind"] == "Salt Bridge" and it["resnum"] == 189 and it["is_uniprot_pin"] for it in info["interactions"])
    assert any(it["kind"] == "H-Bond" and it["resnum"] == 190 for it in info["interactions"])
    assert len(info["binder_bonds"]) >= 3

    p2d_sm = plot_2d_atomic_interaction_diagram(
        sm_pdb, tmp_path / "plots", "SMTest", receptor_chains=["A"], ligand_resname="BEN",
        uniprot_pin_resnums=[189, 190], subtitle="Unit test small molecule",
    )
    assert p2d_sm.is_file() and p2d_sm.stat().st_size > 5000

    viz = render_pymol_binding_site(
        sm_pdb, tmp_path / "plots", "SMTest", receptor_chains=["A"], ligand_resname="BEN",
        uniprot_pin_resnums=[189, 190], subtitle="Unit test 3D",
    )
    assert Path(viz["png"]).is_file() and Path(viz["png"]).stat().st_size > 5000
    assert Path(viz["pml"]).is_file()
    assert "bb_emerald" in Path(viz["pml"]).read_text(encoding="utf-8")

    html_p = write_interactive_3dmol_html(
        sm_pdb, tmp_path / "plots" / "sm.html", "SMTest", receptor_chains=["A"],
        ligand_resname="BEN", uniprot_pin_resnums=[189, 190],
    )
    assert html_p.is_file() and "3Dmol.createViewer" in html_p.read_text(encoding="utf-8")

    # 2. Peptide complex (2D schematic + H-bond detection)
    pep_lines = [
        _format_pdb_atom_line("ATOM", 1, "CA", "GLY", "A", 1, "", 0.0, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 2, "N", "GLY", "A", 1, "", 0.0, 1.5, 0.0, 1.0, 0.0, "N"),
        _format_pdb_atom_line("ATOM", 3, "CA", "LEU", "A", 2, "", 3.8, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 4, "O", "LEU", "A", 2, "", 3.8, 1.8, 0.0, 1.0, 0.0, "O"),
        "TER",
        _format_pdb_atom_line("ATOM", 5, "CA", "ASP", "B", 1, "", 0.0, 4.4, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 6, "OD1", "ASP", "B", 1, "", 0.0, 4.3, 0.0, 1.0, 0.0, "O"),
        _format_pdb_atom_line("ATOM", 7, "CA", "LEU", "B", 2, "", 3.8, 4.5, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 8, "N", "LEU", "B", 2, "", 3.8, 4.6, 0.0, 1.0, 0.0, "N"),
        "TER",
        "END",
    ]
    pep_pdb = tmp_path / "pep_complex.pdb"
    pep_pdb.write_text("\n".join(pep_lines) + "\n", encoding="utf-8")

    p2d_pep = plot_2d_atomic_interaction_diagram(
        pep_pdb, tmp_path / "plots", "PepTest", receptor_chains=["A"], binder_chains=["B"],
        uniprot_pin_seq_indices=[1], subtitle="Unit test peptide",
    )
    assert p2d_pep.is_file() and p2d_pep.stat().st_size > 5000


def _nerf_place(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg: float, torsion_deg: float) -> np.ndarray:
    bc = c - b
    bc = bc / np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n = n / np.linalg.norm(n)
    m = np.cross(n, bc)
    ang = np.radians(angle_deg)
    tor = np.radians(torsion_deg)
    return c + bond_len * (-np.cos(ang) * bc + np.sin(ang) * np.cos(tor) * m + np.sin(ang) * np.sin(tor) * n)


def _build_ideal_segment(
    n_res: int,
    phi_deg: float,
    psi_deg: float,
    resnames: list[str],
    chain: str,
    start_resnum: int,
    origin: tuple[float, float, float],
    atom_serial_start: int,
) -> tuple[list[str], int]:
    lines: list[str] = []
    serial = atom_serial_start
    ox, oy, oz = origin
    n_cur = np.array([ox, oy, oz], dtype=np.float64)
    ca_cur = np.array([ox + 1.46, oy, oz], dtype=np.float64)
    c_cur = np.array([ox + 2.01, oy + 1.42, oz], dtype=np.float64)

    for i in range(n_res):
        rn = resnames[i % len(resnames)]
        resnum = start_resnum + i
        o_cur = _nerf_place(n_cur, ca_cur, c_cur, 1.23, 120.5, psi_deg + 180.0)
        for aname, pos, elem in (("N", n_cur, "N"), ("CA", ca_cur, "C"), ("C", c_cur, "C"), ("O", o_cur, "O")):
            lines.append(_format_pdb_atom_line("ATOM", serial, aname, rn, chain, resnum, "", float(pos[0]), float(pos[1]), float(pos[2]), 1.0, 95.0, elem))
            serial += 1
        # Add simple CB atom for non-GLY residues
        if rn != "GLY":
            cb_cur = _nerf_place(n_cur, c_cur, ca_cur, 1.53, 110.5, -122.0)
            lines.append(_format_pdb_atom_line("ATOM", serial, "CB", rn, chain, resnum, "", float(cb_cur[0]), float(cb_cur[1]), float(cb_cur[2]), 1.0, 95.0, "C"))
            serial += 1
        if i < n_res - 1:
            n_next = _nerf_place(n_cur, ca_cur, c_cur, 1.33, 116.2, psi_deg)
            ca_next = _nerf_place(ca_cur, c_cur, n_next, 1.46, 121.7, 180.0)
            c_next = _nerf_place(c_cur, n_next, ca_next, 1.52, 111.0, phi_deg)
            n_cur, ca_cur, c_cur = n_next, ca_next, c_next
    return lines, serial


def test_secondary_structure_assignment_and_rich_skeleton_diagram(tmp_path: Path) -> None:
    # Build ideal alpha-helix (8 res, chain A 1-8) on upper side and extended beta-strand (6 res, chain A 20-25) below
    h_lines, serial = _build_ideal_segment(
        8, -57.0, -47.0, ["ALA", "LEU", "PHE", "GLU", "TRP", "HIS", "GLN", "ALA"], "A", 1, (0.0, 4.5, 0.0), 1
    )
    e_lines, serial = _build_ideal_segment(
        6, -135.0, 135.0, ["VAL", "ILE", "PHE", "TYR", "LEU", "GLY"], "A", 20, (0.0, -4.5, 0.0), serial
    )
    # 4-residue peptide ligand sandwiched near the pocket groove between helix & strand
    p_lines, serial = _build_ideal_segment(
        4, -120.0, 120.0, ["ASP", "GLN", "ILE", "LEU"], "B", 1, (1.5, 0.5, 0.0), serial
    )
    cplx_pdb = tmp_path / "helix_strand_complex.pdb"
    cplx_pdb.write_text("\n".join(h_lines + e_lines + ["TER"] + p_lines + ["TER", "END"]) + "\n", encoding="utf-8")

    info = analyze_atomic_interactions(
        cplx_pdb, receptor_chains=["A"], binder_chains=["B"], uniprot_pin_resnums=[3, 22]
    )
    ss_list = assign_secondary_structure(info["receptor_residues"])
    assert "H" in ss_list, f"Expected helix assignment 'H' in {ss_list}"
    assert "E" in ss_list, f"Expected beta-strand assignment 'E' in {ss_list}"

    out_png = plot_2d_atomic_interaction_diagram(
        cplx_pdb,
        tmp_path / "plots",
        "HelixStrandTest",
        receptor_chains=["A"],
        binder_chains=["B"],
        uniprot_pin_resnums=[3, 22],
        subtitle="ipTM 0.950 | DockQ 0.850 (High) | UniProt TEST01: Verified On-Target",
        metrics={
            "Complex": "HelixStrandTest",
            "ipTM": "0.950",
            "DockQ": "0.850 (High)",
            "UniProt": "TEST01",
            "Status": "Verified On-Target",
        },
    )
    assert out_png.is_file() and out_png.stat().st_size > 20000
