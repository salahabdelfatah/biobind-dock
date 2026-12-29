"""Offline tests for geometric pocket detection, UniProt alignment, and site validation."""

from pathlib import Path
import numpy as np
import pytest

from biobind_dock.config import DockJobConfig, PocketConfig
from biobind_dock.pocket import compute_box_from_coords, detect_pockets_geometric, select_binding_site
from biobind_dock.prep import _format_pdb_atom_line, extract_chain_sequences
from biobind_dock.uniprot_site import (
    map_uniprot_to_pdb_residues,
    needleman_wunsch_align,
    parse_uniprot_functional_sites,
    validate_pose_against_uniprot,
)


def _write_cup_receptor(path: Path) -> tuple[Path, np.ndarray]:
    """Create a synthetic concave pocket/cup centered around (0, 0, 0)."""
    lines: list[str] = []
    serial = 0
    resnum = 0
    pocket_center = np.array([0.0, 0.0, 0.0])

    # Build hemispherical shell at radius 6.0 A (open on +Z side)
    for x in np.linspace(-8.0, 8.0, 9):
        for y in np.linspace(-8.0, 8.0, 9):
            for z in np.linspace(-8.0, 3.0, 6):
                d = float(np.sqrt(x * x + y * y + z * z))
                if 5.2 <= d <= 7.2:
                    serial += 1
                    resnum += 1
                    rname = "ASP" if resnum == 1 else "ALA"
                    lines.append(_format_pdb_atom_line("ATOM", serial, "CA", rname, "A", resnum, "", float(x), float(y), float(z), 1.0, 0.0, "C"))
    lines.extend(["TER", "END"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, pocket_center


def test_compute_box_and_geometric_pocket_detection(tmp_path: Path) -> None:
    pts = np.array([[0.0, 0.0, 0.0], [4.0, 2.0, 6.0]])
    box = compute_box_from_coords(pts, padding_a=10.0, min_size_a=20.0, max_size_a=30.0)
    assert box["center"] == (2.0, 1.0, 3.0)
    assert box["size"] == (20.0, 20.0, 20.0)

    rec_pdb, pocket_center = _write_cup_receptor(tmp_path / "cup.pdb")
    chain_info = extract_chain_sequences(rec_pdb)
    pockets = detect_pockets_geometric(rec_pdb, chain_info=chain_info, top_k=2, grid_spacing_a=2.0, min_enclosure=12)
    assert len(pockets) >= 1
    dist_to_cup = float(np.linalg.norm(np.asarray(pockets[0]["center"]) - pocket_center))
    assert dist_to_cup < 5.5


def test_uniprot_alignment_handles_propeptide_offset_and_validates_poses(tmp_path: Path) -> None:
    # Simulate a cleaved 5-aa propeptide (MKLLL) in UniProt vs mature PDB chain starting at I16
    uni_seq = "MKLLLIVGGYTCGDSGKP"
    pdb_seq = "IVGGYTCGDSGKP"
    _, _, mapping = needleman_wunsch_align(pdb_seq, uni_seq)
    # UniProt position 14 ('D') must map to PDB seq_idx_1 = 9 ('D')
    assert mapping[14] == 9
    assert pdb_seq[mapping[14] - 1] == "D"

    lines = []
    for idx, aa in enumerate(pdb_seq, start=1):
        rname = {"I": "ILE", "V": "VAL", "G": "GLY", "Y": "TYR", "T": "THR", "C": "CYS", "D": "ASP", "S": "SER", "K": "LYS", "P": "PRO"}[aa]
        lines.append(_format_pdb_atom_line("ATOM", idx, "CA", rname, "A", 180 + idx, "", float(idx * 3.8), 0.0, 0.0, 1.0, 0.0, "C"))
    lines.extend(["TER", "END"])
    rec_pdb = tmp_path / "prot.pdb"
    rec_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    chain_info = extract_chain_sequences(rec_pdb)

    fake_entry = {
        "primaryAccession": "P99999",
        "proteinDescription": {"recommendedName": {"fullName": {"value": "Test Protease"}}},
        "sequence": {"value": uni_seq},
        "features": [
            {"type": "Binding site", "location": {"start": {"value": 14}, "end": {"value": 14}}, "description": "S1 Asp"},
            {"type": "Active site", "location": {"start": {"value": 15}, "end": {"value": 15}}, "description": "Catalytic Ser"},
        ],
    }
    sites = parse_uniprot_functional_sites(fake_entry)
    assert sites["pin_residues"] == [14, 15]

    pos_map = map_uniprot_to_pdb_residues(chain_info["A"], uni_seq)
    assert pos_map[14]["canonical_id"] == "A:ASP:189"
    assert pos_map[15]["canonical_id"] == "A:SER:190"

    # On-target binder right beside A:ASP:189 (x = 9 * 3.8 = 34.2)
    on_target = np.array([[34.2, 2.5, 0.0], [36.0, 2.5, 0.0]])
    rep_on = validate_pose_against_uniprot(on_target, chain_info, sites, pocket_mode="auto_pocket")
    assert rep_on["verdict"] == "Verified On-Target"
    assert rep_on["validation_regime"] == "Blind / Independent UniProt Validation"
    assert rep_on["pin_recall"] > 0.5
    assert "A:ASP:189" in rep_on["contacted_pin_ids"]

    # Off-target decoy far away
    off_target = np.array([[0.0, 40.0, 0.0]])
    rep_off = validate_pose_against_uniprot(off_target, chain_info, sites, pocket_mode="uniprot_auto")
    assert rep_off["verdict"] == "Off-Target / Allosteric Alert"
    assert rep_off["validation_regime"] == "UniProt-Guided (non-blind)"

    # Verify select_binding_site uniprot_auto mode builds box around Asp189/Ser190
    cfg = DockJobConfig(
        job_name="TestUni",
        uniprot_id="P99999",
        binder_type="small_molecule",
        engine="vina",
        ligand_resname="BEN",
        ligand_smiles="c1ccccc1",
        pocket=PocketConfig(mode="uniprot_auto"),
    )
    site = select_binding_site(cfg, rec_pdb, chain_info, tmp_path, uniprot_sites=sites)
    assert site["pocket_residues"] == ["A:ASP:189", "A:SER:190"]
    assert site["center"][0] == pytest.approx(36.1, abs=0.2)
