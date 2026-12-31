"""Hybrid 3D/2D figure: geometry checks run everywhere, the render only where PyMOL is installed."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import biobind_dock.hybrid_figure as hf


def _line(rec, i, name, resn, ch, resi, xyz, el):
    return f"{rec:<6}{i:>5}  {name:<3} {resn:>3} {ch}{resi:>4}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1:6.2f}{0:6.2f}          {el:>2}"


@pytest.fixture()
def complex_pdb(tmp_path: Path) -> Path:
    """Nine-residue ideal helix with an Asp carboxylate reaching a small flat ligand."""
    out, i = [], 1
    for k in range(9):
        resn = "ASP" if k == 4 else "ALA"
        for name, rad, dphi, dz, el in (("N", 1.55, -28, -0.9, "N"), ("CA", 2.28, 0, 0, "C"), ("C", 1.65, 26, 1.1, "C"), ("O", 1.95, 20, 2.3, "O")):
            a = np.radians(100 * k + dphi)
            out.append(_line("ATOM", i, name, resn, "A", 10 + k, (rad * np.cos(a), rad * np.sin(a), 1.5 * k + dz), el))
            i += 1
        a, z = np.radians(100 * k), 1.5 * k
        side = [("CB", 3.7, 0.3, "C")] + ([("CG", 5.1, 0.3, "C"), ("OD1", 6.1, 0.9, "O"), ("OD2", 5.9, -0.8, "O")] if k == 4 else [])
        for name, rad, dz, el in side:
            out.append(_line("ATOM", i, name, resn, "A", 10 + k, (rad * np.cos(a), rad * np.sin(a), z + dz), el))
            i += 1
    a = np.radians(400)
    u, v = np.array([np.cos(a), np.sin(a), 0]), np.array([0, 0, 1.0])
    base = 9.0 * u + 6.0 * v
    for name, d, el in (("N1", 0 * u, "N"), ("C1", 1.2 * u + 0.6 * v, "C"), ("C2", 2.4 * u, "C"), ("C3", 2.4 * u - 1.4 * v, "C"), ("C4", 1.2 * u - 2.0 * v, "C")):
        out.append(_line("HETATM", i, name, "BEN", "B", 1, base + d, el))
        i += 1
    p = tmp_path / "cx.pdb"
    p.write_text("\n".join(out + ["END"]) + "\n")
    return p


def test_camera_is_a_proper_rotation(complex_pdb):
    info = hf.analyze_atomic_interactions(complex_pdb, ["A"], ligand_resname="BEN")
    rot = hf._choose_camera(info, info["interactions"], n_views=80)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(rot), 1.0)  # a mirror image would invert chirality


def test_spread_keeps_order_and_gap():
    ys = hf._spread([1.0, 1.05, 1.1, 5.0], 0.8, 0.0, 6.0)
    assert np.all(np.diff(ys) >= 0.8 - 1e-9) and ys[0] >= 0 and ys[-1] <= 6


def test_selection_handles_insertion_codes_and_negative_numbers():
    rs = [{"chain": "A", "resnum": 184, "icode": "A"}, {"chain": "A", "resnum": -2, "icode": ""}]
    assert hf._sel(rs) == "(chain A and resi 184A+\\-2)"


def test_reports_missing_pymol_instead_of_faking_a_figure(complex_pdb, tmp_path, monkeypatch):
    monkeypatch.setattr(hf.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(hf.shutil, "which", lambda name: None)
    res = hf.plot_hybrid_binding_figure(complex_pdb, tmp_path, "T", ["A"], ligand_resname="BEN")
    assert res["png"] is None and "PyMOL not found" in res["error"]


@pytest.mark.skipif(importlib.util.find_spec("pymol2") is None, reason="PyMOL not installed")
def test_render(complex_pdb, tmp_path):
    res = hf.plot_hybrid_binding_figure(complex_pdb, tmp_path, "T", ["A"], ligand_resname="BEN", uniprot_pin_resnums=[14], render_px=200, dpi=60)
    assert res["png"] and Path(res["png"]).stat().st_size > 20000
