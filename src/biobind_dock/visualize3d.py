"""3D ray-traced PyMOL rendering, 2D LigPlot-style atomic interaction diagrams, and 3Dmol HTML export."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Polygon
import numpy as np

from biobind_dock.prep import AA3_TO_AA1, WATER_RESNAMES, _is_hydrogen

POLAR_ELEMENTS = {"N", "O", "S"}
ACIDIC_RES_ATOMS: dict[str, set[str]] = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}
BASIC_RES_ATOMS: dict[str, set[str]] = {
    "ARG": {"NE", "NH1", "NH2"},
    "LYS": {"NZ"},
    "HIS": {"ND1", "NE2"},
}
RES_CLASS_COLORS: dict[str, tuple[str, str]] = {
    "hydrophobic": ("#E0F2FE", "#0369A1"),
    "acidic": ("#FEE2E2", "#B91C1C"),
    "basic": ("#DBEAFE", "#1D4ED8"),
    "polar": ("#CCFBF1", "#0F766E"),
}
CPK_COLORS: dict[str, str] = {
    "C": "#334155",
    "N": "#2563EB",
    "O": "#DC2626",
    "S": "#D97706",
    "P": "#EA580C",
    "F": "#059669",
    "CL": "#059669",
    "BR": "#9A3412",
    "I": "#7E22CE",
}
KIND_PRIORITY = {"Salt Bridge": 0, "H-Bond": 1, "Hydrophobic / VdW": 2}
KIND_COLORS = {
    "Salt Bridge": "#D55E00",
    "H-Bond": "#009E73",
    "Hydrophobic / VdW": "#64748B",
}


def _residue_class(resname: str) -> str:
    rn = resname.upper()
    if rn in {"ASP", "GLU"}:
        return "acidic"
    if rn in {"ARG", "LYS", "HIS"}:
        return "basic"
    if rn in {"SER", "THR", "ASN", "GLN", "CYS", "TYR"}:
        return "polar"
    return "hydrophobic"


def _infer_element(atom_name: str, raw_elem: str) -> str:
    el = raw_elem.strip().upper()
    if el:
        return el
    letters = "".join(ch for ch in atom_name if ch.isalpha()).upper()
    if letters[:2] in {"CL", "BR", "MG", "ZN", "CA", "FE", "NA"}:
        return letters[:2]
    return letters[:1] or "C"


def _pretty_res(resname: str, resnum: int, icode: str = "") -> str:
    return f"{resname.capitalize()}{resnum}{icode}"


def _classify_atomic_contact(
    rec_resname: str,
    rec_atom_name: str,
    rec_elem: str,
    bind_resname: str,
    bind_atom_name: str,
    bind_elem: str,
    dist_a: float,
    binder_mode: str,
    hbond_cutoff_a: float,
    salt_bridge_cutoff_a: float,
) -> str:
    r_rn = rec_resname.upper()
    r_an = rec_atom_name.upper()
    b_rn = bind_resname.upper()
    b_an = bind_atom_name.upper()

    is_polar = (rec_elem.upper() in POLAR_ELEMENTS) and (bind_elem.upper() in POLAR_ELEMENTS)
    if is_polar and dist_a <= salt_bridge_cutoff_a:
        rec_acidic = r_an in ACIDIC_RES_ATOMS.get(r_rn, set())
        rec_basic = r_an in BASIC_RES_ATOMS.get(r_rn, set())
        if binder_mode == "small_molecule":
            if (rec_acidic and bind_elem.upper() == "N") or (rec_basic and bind_elem.upper() == "O"):
                return "Salt Bridge"
        else:
            bind_acidic = b_an in ACIDIC_RES_ATOMS.get(b_rn, set())
            bind_basic = b_an in BASIC_RES_ATOMS.get(b_rn, set())
            if (rec_acidic and bind_basic) or (rec_basic and bind_acidic):
                return "Salt Bridge"

    if is_polar and dist_a <= hbond_cutoff_a:
        return "H-Bond"

    return "Hydrophobic / VdW"


def _parse_complex_records(
    complex_pdb: str | Path,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
) -> dict[str, Any]:
    src = Path(complex_pdb)
    rec_set = {c.strip() for c in receptor_chains if c.strip()}
    bind_set = {c.strip() for c in (binder_chains or []) if c.strip()}
    lig_target = ligand_resname.strip().upper() if ligand_resname else None

    rec_order: list[tuple[str, int, str]] = []
    rec_map: dict[tuple[str, int, str], dict[str, Any]] = {}
    bind_res_order: list[tuple[str, int, str]] = []
    bind_res_map: dict[tuple[str, int, str], dict[str, Any]] = {}
    het_atoms_target: list[dict[str, Any]] = []
    het_atoms_any: list[dict[str, Any]] = []
    chain_b_atoms: list[dict[str, Any]] = []

    for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if rec not in {"ATOM", "HETATM"} or len(raw) < 54:
            continue
        alt = raw[16]
        if alt not in {" ", "A"}:
            continue
        atom_name = raw[12:16].strip()
        resname = raw[17:20].strip().upper()
        if resname in WATER_RESNAMES:
            continue
        chain = raw[21].strip() or "A"
        try:
            resnum = int(raw[22:26].strip())
        except ValueError:
            continue
        icode = raw[26].strip() if len(raw) > 26 else ""
        raw_elem = raw[76:78] if len(raw) >= 78 else ""
        if _is_hydrogen(atom_name, raw_elem):
            continue
        elem = _infer_element(atom_name, raw_elem)
        xyz = np.array([float(raw[30:38]), float(raw[38:46]), float(raw[46:54])], dtype=np.float64)

        atom_rec = {
            "name": atom_name,
            "elem": elem,
            "resname": resname,
            "chain": chain,
            "resnum": resnum,
            "icode": icode,
            "xyz": xyz,
        }

        if rec == "ATOM" and chain in rec_set:
            key = (chain, resnum, icode)
            if key not in rec_map:
                rec_order.append(key)
                rec_map[key] = {
                    "chain": chain,
                    "resname": resname,
                    "aa": AA3_TO_AA1.get(resname, "X"),
                    "resnum": resnum,
                    "icode": icode,
                    "canonical_id": f"{chain}:{resname}:{resnum}{icode}",
                    "atoms": [],
                    "backbone": {},
                    "ca_xyz": None,
                }
            rec_map[key]["atoms"].append(atom_rec)
            if atom_name in {"N", "CA", "C", "O"} and atom_name not in rec_map[key]["backbone"]:
                rec_map[key]["backbone"][atom_name] = xyz
            if atom_name == "CA" and rec_map[key]["ca_xyz"] is None:
                rec_map[key]["ca_xyz"] = xyz
        elif rec == "ATOM" and bind_set and chain in bind_set:
            key = (chain, resnum, icode)
            if key not in bind_res_map:
                bind_res_order.append(key)
                bind_res_map[key] = {
                    "chain": chain,
                    "resname": resname,
                    "aa": AA3_TO_AA1.get(resname, "X"),
                    "resnum": resnum,
                    "icode": icode,
                    "canonical_id": f"{chain}:{resname}:{resnum}{icode}",
                    "atoms": [],
                    "backbone": {},
                    "ca_xyz": None,
                }
            bind_res_map[key]["atoms"].append(atom_rec)
            if atom_name in {"N", "CA", "C", "O"} and atom_name not in bind_res_map[key]["backbone"]:
                bind_res_map[key]["backbone"][atom_name] = xyz
            if atom_name == "CA" and bind_res_map[key]["ca_xyz"] is None:
                bind_res_map[key]["ca_xyz"] = xyz
        elif rec == "HETATM":
            if lig_target and resname == lig_target:
                het_atoms_target.append(atom_rec)
            het_atoms_any.append(atom_rec)
        elif rec == "ATOM" and chain == "B" and chain not in rec_set:
            chain_b_atoms.append(atom_rec)

    receptor_residues: list[dict[str, Any]] = []
    for seq_idx_1, key in enumerate(rec_order, start=1):
        entry = rec_map[key]
        coords = np.asarray([a["xyz"] for a in entry["atoms"]], dtype=np.float64)
        entry["coords"] = coords
        entry["centroid"] = coords.mean(axis=0)
        entry["ca_xyz"] = entry["ca_xyz"] if entry["ca_xyz"] is not None else entry["centroid"]
        entry["seq_idx_1"] = seq_idx_1
        receptor_residues.append(entry)

    binder_residues: list[dict[str, Any]] = []
    binder_atoms: list[dict[str, Any]] = []
    binder_bonds: list[tuple[int, int]] = []

    if bind_res_order:
        binder_mode = "peptide"
        for b_idx, key in enumerate(bind_res_order):
            entry = bind_res_map[key]
            coords = np.asarray([a["xyz"] for a in entry["atoms"]], dtype=np.float64)
            entry["coords"] = coords
            entry["centroid"] = coords.mean(axis=0)
            entry["ca_xyz"] = entry["ca_xyz"] if entry["ca_xyz"] is not None else entry["centroid"]
            entry["binder_idx"] = b_idx
            binder_residues.append(entry)
            for a in entry["atoms"]:
                binder_atoms.append({**a, "binder_idx": b_idx})
    else:
        binder_mode = "small_molecule"
        raw_lig = het_atoms_target or het_atoms_any or chain_b_atoms
        seen_idx: dict[str, int] = {}
        for i, a in enumerate(raw_lig):
            name = a["name"]
            if not name or not any(ch.isdigit() for ch in name) or name in seen_idx:
                base = a["elem"].capitalize()
                k = 1
                while f"{base}{k}" in seen_idx:
                    k += 1
                name = f"{base}{k}"[:4]
            seen_idx[name] = i
            binder_atoms.append({**a, "name": name, "binder_idx": 0})
        if len(binder_atoms) >= 2:
            bcoords = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
            diff = bcoords[:, None, :] - bcoords[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=-1))
            n_b = len(binder_atoms)
            for i in range(n_b):
                for j in range(i + 1, n_b):
                    if 0.4 < dmat[i, j] <= 1.85:
                        binder_bonds.append((i, j))

    return {
        "binder_mode": binder_mode,
        "receptor_residues": receptor_residues,
        "binder_residues": binder_residues,
        "binder_atoms": binder_atoms,
        "binder_bonds": binder_bonds,
    }


def _dihedral_deg(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray
) -> float | None:
    """Compute signed IUPAC dihedral angle (degrees) in [-180, 180], or None if degenerate."""
    b0 = np.asarray(p0, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    b1 = np.asarray(p2, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    b2 = np.asarray(p3, dtype=np.float64) - np.asarray(p2, dtype=np.float64)
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return None
    b1_u = b1 / n1
    v = b0 - float(np.dot(b0, b1_u)) * b1_u
    w = b2 - float(np.dot(b2, b1_u)) * b1_u
    if float(np.linalg.norm(v)) < 1e-8 or float(np.linalg.norm(w)) < 1e-8:
        return None
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return math.degrees(math.atan2(y, x))


def _catmull_rom_nd(pts: np.ndarray, samples_per_seg: int = 6) -> np.ndarray:
    """Uniform Catmull-Rom spline interpolation for N-D polylines (safe for 0-2 points)."""
    arr = np.asarray(pts, dtype=np.float64)
    n = arr.shape[0]
    if n <= 1:
        return arr.copy()
    if n == 2:
        ts = np.linspace(0.0, 1.0, max(2, samples_per_seg))[:, None]
        return arr[0:1] * (1.0 - ts) + arr[1:2] * ts
    k = max(2, int(samples_per_seg))
    padded = np.vstack([2.0 * arr[0] - arr[1], arr, 2.0 * arr[-1] - arr[-2]])
    out: list[np.ndarray] = []
    for i in range(n - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        ts = np.linspace(0.0, 1.0, k, endpoint=(i == n - 2))
        for t in ts:
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    return np.asarray(out, dtype=np.float64)


def _catmull_rom_2d(pts: np.ndarray, samples_per_seg: int = 8) -> np.ndarray:
    """2D Catmull-Rom spline interpolation (pure NumPy)."""
    return _catmull_rom_nd(pts, samples_per_seg=samples_per_seg)


def _get_backbone_map(res: dict[str, Any]) -> dict[str, np.ndarray]:
    bb = res.get("backbone")
    if isinstance(bb, dict) and bb:
        return bb
    found: dict[str, np.ndarray] = {}
    for a in res.get("atoms", []):
        name = a.get("name", "")
        if name in {"N", "CA", "C", "O"} and name not in found:
            found[name] = np.asarray(a["xyz"], dtype=np.float64)
    return found


def assign_secondary_structure(receptor_residues: list[dict[str, Any]]) -> list[str]:
    """Pure-NumPy DSSP-like secondary structure assignment returning 'H', 'E', or 'C' per residue."""
    n = len(receptor_residues)
    if n < 3:
        return ["C"] * n

    bbs = [_get_backbone_map(r) for r in receptor_residues]
    chains = [str(r.get("chain", "A")) for r in receptor_residues]
    cas = [
        np.asarray(r["ca_xyz"], dtype=np.float64)
        if r.get("ca_xyz") is not None
        else np.asarray(r.get("centroid", [0.0, 0.0, 0.0]), dtype=np.float64)
        for r in receptor_residues
    ]

    # Peptide bond adjacency between consecutive entries on the same chain
    bonded_prev = [False] * n
    for i in range(1, n):
        if chains[i] != chains[i - 1]:
            continue
        if "C" in bbs[i - 1] and "N" in bbs[i]:
            if float(np.linalg.norm(bbs[i - 1]["C"] - bbs[i]["N"])) < 2.1:
                bonded_prev[i] = True
        elif float(np.linalg.norm(cas[i - 1] - cas[i])) < 4.5:
            bonded_prev[i] = True

    def _same_seg(a: int, b: int) -> bool:
        if a < 0 or b < 0 or a >= n or b >= n or chains[a] != chains[b]:
            return False
        lo, hi = (a, b) if a <= b else (b, a)
        return all(bonded_prev[k] for k in range(lo + 1, hi + 1))

    # Phi / Psi torsions
    phi: list[float | None] = [None] * n
    psi: list[float | None] = [None] * n
    for i in range(n):
        if i > 0 and bonded_prev[i] and "C" in bbs[i - 1] and all(k in bbs[i] for k in ("N", "CA", "C")):
            phi[i] = _dihedral_deg(bbs[i - 1]["C"], bbs[i]["N"], bbs[i]["CA"], bbs[i]["C"])
        if i + 1 < n and bonded_prev[i + 1] and "N" in bbs[i + 1] and all(k in bbs[i] for k in ("N", "CA", "C")):
            psi[i] = _dihedral_deg(bbs[i]["N"], bbs[i]["CA"], bbs[i]["C"], bbs[i + 1]["N"])

    # Idealized amide H coordinates (skip PRO and chain starts)
    h_coords: list[np.ndarray | None] = [None] * n
    for i in range(1, n):
        if not bonded_prev[i] or receptor_residues[i].get("resname", "").upper() == "PRO":
            continue
        if "C" in bbs[i - 1] and "N" in bbs[i] and "CA" in bbs[i]:
            v1 = bbs[i - 1]["C"] - bbs[i]["N"]
            v2 = bbs[i]["CA"] - bbs[i]["N"]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-6 and n2 > 1e-6:
                bis = (v1 / n1) + (v2 / n2)
                nb = float(np.linalg.norm(bis))
                if nb > 1e-6:
                    h_coords[i] = bbs[i]["N"] - 1.01 * (bis / nb)

    # Kabsch-Sander electrostatic backbone H-bonds: (donor i, acceptor j)
    hbonds: set[tuple[int, int]] = set()
    for i in range(n):
        hi = h_coords[i]
        if hi is None or "N" not in bbs[i]:
            continue
        ni = bbs[i]["N"]
        for j in range(n):
            if chains[i] == chains[j] and abs(i - j) < 3:
                continue
            if "C" not in bbs[j] or "O" not in bbs[j]:
                continue
            oj, cj = bbs[j]["O"], bbs[j]["C"]
            r_on = float(np.linalg.norm(oj - ni))
            if r_on >= 4.2 or r_on < 0.1:
                continue
            r_ch = float(np.linalg.norm(cj - hi))
            r_oh = float(np.linalg.norm(oj - hi))
            r_cn = float(np.linalg.norm(cj - ni))
            if min(r_ch, r_oh, r_cn) < 0.1:
                continue
            energy = 27.888 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)
            if energy < -0.5:
                hbonds.add((i, j))

    ss = ["C"] * n

    # 1. Helices from consecutive (i+4->i) or (i+3->i) H-bond turns
    n4 = [False] * n
    n3 = [False] * n
    for i in range(n):
        if i + 4 < n and _same_seg(i, i + 4) and (i + 4, i) in hbonds:
            n4[i] = True
        if i + 3 < n and _same_seg(i, i + 3) and (i + 3, i) in hbonds:
            n3[i] = True
    for i in range(n - 1):
        if n4[i] and n4[i + 1] and _same_seg(i, i + 4):
            for k in range(i + 1, min(i + 5, n)):
                ss[k] = "H"
    for i in range(n - 1):
        if n3[i] and n3[i + 1] and _same_seg(i, i + 3):
            for k in range(i + 1, min(i + 4, n)):
                if ss[k] == "C":
                    ss[k] = "H"

    # Supplement helices from contiguous alpha-helical phi/psi runs (>= 4 bonded residues)
    run: list[int] = []
    for i in range(n + 1):
        in_h = False
        if i < n and phi[i] is not None and psi[i] is not None:
            in_h = (-110.0 <= phi[i] <= -30.0) and (-75.0 <= psi[i] <= -5.0)
        if in_h and (not run or bonded_prev[i]):
            run.append(i)
        else:
            if len(run) >= 4:
                for k in run:
                    ss[k] = "H"
            run = [i] if in_h else []

    # 2. Beta-sheets from antiparallel and parallel H-bond bridges
    is_bridge = [False] * n
    for i in range(1, n - 1):
        if not (bonded_prev[i] and bonded_prev[i + 1]):
            continue
        for j in range(1, n - 1):
            if chains[i] == chains[j] and abs(i - j) < 3:
                continue
            if not (bonded_prev[j] and bonded_prev[j + 1]):
                continue
            anti = ((i - 1, j + 1) in hbonds and (j - 1, i + 1) in hbonds) or (
                (i, j) in hbonds and (j, i) in hbonds
            )
            para = ((i - 1, j) in hbonds and (j, i + 1) in hbonds) or (
                (j - 1, i) in hbonds and (i, j + 1) in hbonds
            )
            if anti or para:
                is_bridge[i] = True
                is_bridge[j] = True
    for i in range(n):
        if is_bridge[i] and ss[i] == "C":
            ss[i] = "E"

    # Supplement beta-strands from contiguous extended phi/psi runs (>= 3 bonded non-H residues)
    run = []
    for i in range(n + 1):
        in_e = False
        if i < n and ss[i] != "H" and phi[i] is not None and psi[i] is not None:
            in_e = (-175.0 <= phi[i] <= -60.0) and (
                (75.0 <= psi[i] <= 180.0) or (-180.0 <= psi[i] <= -155.0)
            )
        if in_e and (not run or bonded_prev[i]):
            run.append(i)
        else:
            if len(run) >= 3:
                for k in run:
                    if ss[k] == "C":
                        ss[k] = "E"
            run = [i] if in_e else []

    # 3. Smooth isolated 1-residue noise inside chain segments
    cleaned = list(ss)
    i = 0
    while i < n:
        code = ss[i]
        j = i + 1
        while j < n and ss[j] == code and bonded_prev[j]:
            j += 1
        length = j - i
        if code == "H" and length < 3:
            for k in range(i, j):
                cleaned[k] = "C"
        elif code == "E" and length < 2:
            for k in range(i, j):
                cleaned[k] = "C"
        i = j
    return cleaned


def analyze_atomic_interactions(
    complex_pdb: str | Path,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
    uniprot_pin_resnums: list[int] | set[int] | None = None,
    uniprot_pin_seq_indices: list[int] | set[int] | None = None,
    contact_cutoff_a: float = 4.5,
    hbond_cutoff_a: float = 3.5,
    salt_bridge_cutoff_a: float = 4.0,
) -> dict[str, Any]:
    """Extract residue-level and exact atom-pair interactions from a docked/co-folded PDB."""
    parsed = _parse_complex_records(
        complex_pdb,
        receptor_chains=receptor_chains,
        binder_chains=binder_chains,
        ligand_resname=ligand_resname,
    )
    pin_resnum_set = {int(x) for x in (uniprot_pin_resnums or [])}
    pin_seq_set = {int(x) for x in (uniprot_pin_seq_indices or [])}

    rec_res = parsed["receptor_residues"]
    bind_atoms = parsed["binder_atoms"]
    binder_mode = parsed["binder_mode"]
    ss_codes = assign_secondary_structure(rec_res)
    for idx_r, rr in enumerate(rec_res):
        rr["ss"] = ss_codes[idx_r]

    interactions: list[dict[str, Any]] = []
    polar_pairs: list[dict[str, Any]] = []

    if not rec_res or not bind_atoms:
        return {
            **parsed,
            "secondary_structure": ss_codes,
            "interactions": interactions,
            "polar_pairs": polar_pairs,
        }

    bind_xyz = np.asarray([a["xyz"] for a in bind_atoms], dtype=np.float64)

    for rec_idx, rr in enumerate(rec_res):
        rc = rr["coords"]
        diff = rc[:, None, :] - bind_xyz[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=-1))
        min_d = float(dmat.min())
        if min_d > contact_cutoff_a:
            continue

        is_pin = (int(rr["resnum"]) in pin_resnum_set) or (int(rr["seq_idx_1"]) in pin_seq_set)
        res_polar: list[dict[str, Any]] = []

        for r_i, ra in enumerate(rr["atoms"]):
            for b_i, ba in enumerate(bind_atoms):
                dist_a = float(dmat[r_i, b_i])
                if dist_a > salt_bridge_cutoff_a:
                    continue
                kind = _classify_atomic_contact(
                    rr["resname"], ra["name"], ra["elem"],
                    ba["resname"], ba["name"], ba["elem"],
                    dist_a, binder_mode,
                    hbond_cutoff_a=hbond_cutoff_a,
                    salt_bridge_cutoff_a=salt_bridge_cutoff_a,
                )
                if kind in {"Salt Bridge", "H-Bond"}:
                    res_polar.append(
                        {
                            "binder_atom_idx": b_i,
                            "binder_atom": ba["name"],
                            "binder_idx": int(ba["binder_idx"]),
                            "binder_resname": ba["resname"],
                            "binder_resnum": int(ba["resnum"]),
                            "binder_chain": ba["chain"],
                            "rec_canonical_id": rr["canonical_id"],
                            "rec_chain": rr["chain"],
                            "rec_resname": rr["resname"],
                            "rec_resnum": int(rr["resnum"]),
                            "rec_icode": rr["icode"],
                            "rec_seq_idx_1": int(rr["seq_idx_1"]),
                            "rec_atom": ra["name"],
                            "dist_a": round(dist_a, 2),
                            "kind": kind,
                            "is_uniprot_pin": is_pin,
                        }
                    )

        # Keep best polar contact per (binder_atom, rec_atom) pair for this residue
        res_polar.sort(key=lambda item: (KIND_PRIORITY[item["kind"]], item["dist_a"]))
        if res_polar:
            best_kind = res_polar[0]["kind"]
            best_pair_d = res_polar[0]["dist_a"]
            best_rec_atoms = list(dict.fromkeys(p["rec_atom"] for p in res_polar[:3]))
            best_binder_idx = res_polar[0]["binder_idx"]
            best_binder_atom_idx = res_polar[0]["binder_atom_idx"]
            # Deduplicate identical binder atom pairs inside this residue
            seen_rec_atom: set[str] = set()
            for p in res_polar:
                if p["rec_atom"] in seen_rec_atom and len(seen_rec_atom) >= 2:
                    continue
                seen_rec_atom.add(p["rec_atom"])
                polar_pairs.append(p)
                if len(seen_rec_atom) >= 2:
                    break
        else:
            r_best, b_best = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
            best_kind = "Hydrophobic / VdW"
            best_pair_d = round(min_d, 2)
            best_rec_atoms = [rr["atoms"][int(r_best)]["name"]]
            best_binder_idx = int(bind_atoms[int(b_best)]["binder_idx"])
            best_binder_atom_idx = int(b_best)

        best_ba = bind_atoms[best_binder_atom_idx]
        best_binder_atom = best_ba["name"]
        best_binder_reslabel = (
            f"{best_ba['resname'].capitalize()}{int(best_ba['resnum'])}"
            if binder_mode == "peptide"
            else best_ba["name"]
        )

        interactions.append(
            {
                "canonical_id": rr["canonical_id"],
                "chain": rr["chain"],
                "resname": rr["resname"],
                "resnum": int(rr["resnum"]),
                "icode": rr["icode"],
                "seq_idx_1": int(rr["seq_idx_1"]),
                "rec_index": rec_idx,
                "ss": rr["ss"],
                "atoms": rr["atoms"],
                "label": _pretty_res(rr["resname"], int(rr["resnum"]), rr["icode"]),
                "centroid": rr["centroid"],
                "ca_xyz": rr["ca_xyz"],
                "min_dist_a": round(min_d, 2),
                "display_dist_a": best_pair_d,
                "kind": best_kind,
                "rec_atoms": best_rec_atoms,
                "best_binder_idx": best_binder_idx,
                "best_binder_atom_idx": best_binder_atom_idx,
                "best_binder_atom": best_binder_atom,
                "best_binder_reslabel": best_binder_reslabel,
                "is_uniprot_pin": is_pin,
                "polar_contacts": res_polar[:2],
            }
        )

    interactions.sort(key=lambda item: (KIND_PRIORITY[item["kind"]], not item["is_uniprot_pin"], item["min_dist_a"]))
    polar_pairs.sort(key=lambda item: (KIND_PRIORITY[item["kind"]], item["dist_a"]))

    return {
        **parsed,
        "secondary_structure": ss_codes,
        "interactions": interactions,
        "polar_pairs": polar_pairs,
    }


def _project_svd_2d(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D coords onto top 2 SVD principal axes returning `(coords_2d, center, basis)`."""
    pts = np.asarray(coords, dtype=np.float64)
    center = pts.mean(axis=0)
    centered = pts - center
    if centered.shape[0] < 3:
        basis = np.eye(3, dtype=np.float64)[:, :2]
        return centered @ basis, center, basis
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T
    if basis.shape[1] < 2:
        basis = np.eye(3, dtype=np.float64)[:, :2]
    return centered @ basis, center, basis


def _separate_angles(angles: list[float], min_sep: float) -> list[float]:
    """Enforce minimum angular separation around a full circle to prevent overlapping labels."""
    n = len(angles)
    if n <= 1:
        return angles
    order = sorted(range(n), key=lambda idx: angles[idx])
    adj = [angles[i] for i in order]
    for _ in range(40):
        moved = False
        for i in range(n):
            j = (i + 1) % n
            gap = adj[j] - adj[i] if j > i else (adj[j] + 2.0 * math.pi) - adj[i]
            if gap < min_sep:
                delta = 0.5 * (min_sep - gap)
                adj[i] -= delta
                adj[j] += delta
                moved = True
        if not moved:
            break
    out = [0.0] * n
    for rank, orig_idx in enumerate(order):
        out[orig_idx] = adj[rank]
    return out


def _relax_x_positions(
    xs: list[float], min_sep: float, lo: float, hi: float
) -> list[float]:
    """Deterministic iterative 1D pairwise collision resolver preserving left-to-right order."""
    n = len(xs)
    if n == 0:
        return []
    if n == 1:
        return [float(np.clip(xs[0], lo, hi))]
    order = sorted(range(n), key=lambda idx: xs[idx])
    adj = [float(np.clip(xs[i], lo, hi)) for i in order]
    eff_sep = min(min_sep, (hi - lo) / max(n - 1, 1)) if n > 1 else min_sep
    for _ in range(60):
        moved = False
        for i in range(n - 1):
            gap = adj[i + 1] - adj[i]
            if gap < eff_sep:
                push = 0.5 * (eff_sep - gap)
                adj[i] -= push
                adj[i + 1] += push
                moved = True
        if adj[0] < lo:
            shift = lo - adj[0]
            adj = [v + shift for v in adj]
            moved = True
        if adj[-1] > hi:
            shift = adj[-1] - hi
            adj = [v - shift for v in adj]
            moved = True
        adj = [float(np.clip(v, lo, hi)) for v in adj]
        if not moved:
            break
    out = [0.0] * n
    for rank, orig_idx in enumerate(order):
        out[orig_idx] = adj[rank]
    return out


def _normalize_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        fn = float(np.linalg.norm(fallback))
        return fallback / fn if fn >= 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _interp_color_hex(c1: tuple[float, float, float], c2: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    tt = float(np.clip(t, 0.0, 1.0))
    return (c1[0] + (c2[0] - c1[0]) * tt, c1[1] + (c2[1] - c1[1]) * tt, c1[2] + (c2[2] - c1[2]) * tt)


def _box_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Overlap area between two axis-aligned boxes given as (x0, y0, x1, y1)."""
    ox = min(a[2], b[2]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    return float(ox * oy) if (ox > 0.0 and oy > 0.0) else 0.0


def _ss_summary_label(ss_codes: list[str]) -> str:
    has_h = "H" in ss_codes
    has_e = "E" in ss_codes
    has_c = "C" in ss_codes
    parts: list[str] = []
    if has_h:
        parts.append("α-Helix")
    if has_e:
        parts.append("β-Strand")
    if has_c and (len(parts) < 2 or not parts):
        parts.append("Loop")
    return " · ".join(parts) if parts else "Loop"


def _render_pymol_toon_architecture(
    complex_pdb: str | Path,
    out_png: str | Path,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
) -> Path | None:
    """Best-effort headless PyMOL cel-shaded toon render (`ray_trace_mode=3`) for the 3D inset."""
    pymol_bin = shutil.which("pymol")
    if pymol_bin is None:
        return None
    out_p = Path(out_png).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    drv_path = out_p.parent / f"._{out_p.stem}_pymol_toon.py"

    rec_ch_expr = " or ".join(f"chain {c}" for c in receptor_chains) if receptor_chains else "chain A"
    rec_sel = f"(arch and ({rec_ch_expr}) and polymer.protein)"
    is_peptide = bool(binder_chains)
    if is_peptide:
        b_ch_expr = " or ".join(f"chain {c}" for c in (binder_chains or ["B"]))
        binder_sel = f"(arch and ({b_ch_expr}))"
    elif ligand_resname:
        binder_sel = f"(arch and hetatm and resn {ligand_resname.upper()})"
    else:
        binder_sel = "(arch and not polymer.protein and not solvent)"

    payload = {
        "pdb": Path(complex_pdb).resolve().as_posix(),
        "out": out_p.as_posix(),
        "rec_sel": rec_sel,
        "binder_sel": binder_sel,
        "is_peptide": is_peptide,
    }
    script = (
        "import pymol\n"
        "try:\n"
        '    pymol.finish_launching(["pymol", "-cq"])\n'
        "except Exception:\n"
        "    pass\n"
        "from pymol import cmd, util\n"
        f"CFG = {payload!r}\n"
        "cmd.reinitialize()\n"
        'cmd.bg_color("white")\n'
        'cmd.set("ray_opaque_background", 1)\n'
        'cmd.set("ray_trace_mode", 3)\n'
        'cmd.set("ray_trace_gain", 0.06)\n'
        'cmd.set("ray_shadows", 0)\n'
        'cmd.set("antialias", 2)\n'
        'cmd.set("ambient", 0.55)\n'
        'cmd.set("specular", 0.15)\n'
        'cmd.set("depth_cue", 0)\n'
        'cmd.set("two_sided_lighting", 1)\n'
        'cmd.set("cartoon_fancy_helices", 1)\n'
        'cmd.set("cartoon_smooth_loops", 1)\n'
        'cmd.set("cartoon_loop_radius", 0.22)\n'
        'cmd.set("cartoon_oval_width", 0.24)\n'
        'cmd.set("cartoon_rect_width", 0.30)\n'
        'cmd.set_color("bb_toon_rec", [0.64, 0.77, 0.89])\n'
        'cmd.set_color("bb_toon_lig", [0.00, 0.62, 0.45])\n'
        'cmd.load(CFG["pdb"], "arch")\n'
        'if cmd.count_atoms("arch") == 0:\n'
        '    raise SystemExit("empty pdb")\n'
        'cmd.remove("solvent")\n'
        'cmd.select("rec_sel", CFG["rec_sel"])\n'
        'cmd.select("binder_sel", CFG["binder_sel"])\n'
        'cmd.hide("everything", "all")\n'
        'cmd.show("cartoon", "rec_sel")\n'
        'cmd.color("bb_toon_rec", "rec_sel")\n'
        'if CFG["is_peptide"]:\n'
        '    cmd.show("cartoon", "binder_sel")\n'
        '    cmd.set("cartoon_loop_radius", 0.18, "binder_sel")\n'
        'cmd.show("sticks", "binder_sel")\n'
        'cmd.set("stick_radius", 0.20, "binder_sel")\n'
        'cmd.color("bb_toon_lig", "binder_sel")\n'
        'util.cnc("binder_sel")\n'
        'cmd.hide("sticks", "hydro")\n'
        'cmd.orient("rec_sel")\n'
        'cmd.zoom("rec_sel", 1.2)\n'
        'cmd.png(CFG["out"], width=680, height=680, dpi=220, ray=1)\n'
        "cmd.quit()\n"
    )
    try:
        drv_path.write_text(script, encoding="utf-8")
        env = os.environ.copy()
        env.pop("PYOPENGL_PLATFORM", None)
        env_py = Path(pymol_bin).resolve().parent / "python"
        attempts: list[list[str]] = []
        if env_py.is_file():
            attempts.append([str(env_py), str(drv_path)])
        attempts.append([pymol_bin, "-cq", str(drv_path)])
        for cmd_list in attempts:
            try:
                subprocess.run(cmd_list, env=env, capture_output=True, text=True, timeout=45)
                if out_p.is_file() and out_p.stat().st_size > 4000:
                    break
            except Exception:
                continue
        if not (out_p.is_file() and out_p.stat().st_size > 4000):
            return None
        # Auto-crop excess white margin so protein fills the architecture card cleanly
        img = plt.imread(str(out_p))
        if img.ndim == 3 and img.shape[2] >= 3:
            rgb = img[..., :3]
            thr = 0.97 if np.issubdtype(rgb.dtype, np.floating) else 247
            non_white = np.min(rgb, axis=2) < thr
            if np.any(non_white):
                ys, xs = np.where(non_white)
                pad = 16
                y0 = max(0, int(ys.min()) - pad)
                y1 = min(img.shape[0], int(ys.max()) + pad + 1)
                x0 = max(0, int(xs.min()) - pad)
                x1 = min(img.shape[1], int(xs.max()) + pad + 1)
                plt.imsave(str(out_p), img[y0:y1, x0:x1])
        return out_p
    except Exception:
        return None
    finally:
        try:
            drv_path.unlink(missing_ok=True)
        except Exception:
            pass


def _draw_3d_complex_architecture_inset(ax: Any, info: dict[str, Any]) -> None:
    """Render a seamless cel-shaded 3D Full Complex Architecture cartoon from real PDB coordinates."""
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")

    rec_res = info.get("receptor_residues", [])
    bind_atoms = info.get("binder_atoms", [])
    if len(rec_res) < 2:
        ax.text(0.0, 0.0, "3D Complex\n(Minimal PDB)", ha="center", va="center", fontsize=8.0, color="#64748B")
        return

    ca_all = np.asarray([r["ca_xyz"] for r in rec_res], dtype=np.float64)
    bind_xyz = (
        np.asarray([a["xyz"] for a in bind_atoms], dtype=np.float64)
        if bind_atoms
        else np.empty((0, 3), dtype=np.float64)
    )
    c_rec = ca_all.mean(axis=0)
    c_bind = bind_xyz.mean(axis=0) if bind_xyz.size > 0 else c_rec + np.array([0.0, 0.0, 1.0])

    ez = _normalize_vec(c_bind - c_rec, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    ref_pts = bind_xyz if bind_xyz.shape[0] >= 3 else ca_all
    ref_c = ref_pts - ref_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(ref_c, full_matrices=False)
    ex_raw = vt[0]
    ex_proj = ex_raw - float(np.dot(ex_raw, ez)) * ez
    if float(np.linalg.norm(ex_proj)) < 1e-5:
        alt = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        ex_proj = alt - float(np.dot(alt, ez)) * ez
    ex = _normalize_vec(ex_proj, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    ey = _normalize_vec(np.cross(ez, ex), np.array([0.0, 1.0, 0.0], dtype=np.float64))
    basis = np.column_stack([ex, ey, ez])

    all_pts = np.vstack([ca_all, bind_xyz]) if bind_xyz.size > 0 else ca_all
    center = all_pts.mean(axis=0)
    ca_proj = (ca_all - center) @ basis
    b_proj = (bind_xyz - center) @ basis if bind_xyz.size > 0 else np.empty((0, 3), dtype=np.float64)

    xy_all = np.vstack([ca_proj[:, :2], b_proj[:, :2]]) if b_proj.size > 0 else ca_proj[:, :2]
    max_ext = max(float(np.max(np.abs(xy_all))), 1.0)
    scale = 0.88 / max_ext
    ca_proj[:, :2] *= scale
    if b_proj.size > 0:
        b_proj[:, :2] *= scale

    z_all = np.concatenate([ca_proj[:, 2], b_proj[:, 2]]) if b_proj.size > 0 else ca_proj[:, 2]
    z_min, z_max = float(np.min(z_all)), float(np.max(z_all))
    z_span = max(z_max - z_min, 1e-6)

    def _z_norm(zv: float) -> float:
        return (zv - z_min) / z_span

    def _compute_normals_2d(pts_xy: np.ndarray) -> np.ndarray:
        ns = pts_xy.shape[0]
        tang = np.zeros_like(pts_xy)
        tang[0] = pts_xy[1] - pts_xy[0]
        tang[-1] = pts_xy[-1] - pts_xy[-2]
        if ns > 2:
            tang[1:-1] = pts_xy[2:] - pts_xy[:-2]
        norms = np.zeros_like(pts_xy)
        for k in range(ns):
            ln = float(np.linalg.norm(tang[k]))
            norms[k] = np.array([-tang[k, 1], tang[k, 0]]) / ln if ln > 1e-6 else np.array([0.0, 1.0])
        return norms

    # Group receptor residues by chain
    chain_runs: list[list[int]] = []
    cur: list[int] = [0]
    for i in range(1, len(rec_res)):
        if rec_res[i]["chain"] == rec_res[i - 1]["chain"]:
            cur.append(i)
        else:
            chain_runs.append(cur)
            cur = [i]
    chain_runs.append(cur)

    # Painter's algorithm draw queue using continuous seam-free shapes per SS run
    queue: list[tuple[float, Any]] = []
    back_rgb = (0.56, 0.70, 0.83)
    front_rgb = (0.81, 0.90, 0.97)
    helix_back = (0.48, 0.63, 0.78)
    helix_front = (0.78, 0.88, 0.96)
    edge_col = "#334E68"

    for indices in chain_runs:
        if len(indices) < 2:
            continue
        pts_3d = ca_proj[indices]
        ss_ch = [str(rec_res[i].get("ss", "C")) for i in indices]
        sps = 4 if len(indices) <= 180 else 3
        sm = _catmull_rom_nd(pts_3d, samples_per_seg=sps)
        m = sm.shape[0]
        if m < 2:
            continue
        t_idx = np.linspace(0, len(indices) - 1, m)
        ss_sm = [ss_ch[int(round(t))] for t in t_idx]

        r_start = 0
        while r_start < m - 1:
            code = ss_sm[r_start]
            r_end = r_start + 1
            while r_end < m and ss_sm[r_end] == code:
                r_end += 1
            seg_hi = min(r_end, m - 1)
            seg = sm[r_start : seg_hi + 1]
            if seg.shape[0] < 2:
                r_start = seg_hi
                continue
            z_run = float(np.mean(seg[:, 2]))

            if code == "C":
                fill = _interp_color_hex(back_rgb, front_rgb, _z_norm(z_run))
                xy = seg[:, :2].copy()
                def _draw_coil(xy=xy, fill=fill) -> None:
                    ax.plot(xy[:, 0], xy[:, 1], color=edge_col, lw=3.4, solid_capstyle="round", solid_joinstyle="round", zorder=2)
                    ax.plot(xy[:, 0], xy[:, 1], color=fill, lw=2.05, solid_capstyle="round", solid_joinstyle="round", zorder=2)
                queue.append((z_run, _draw_coil))
            elif code == "E":
                xy = seg[:, :2]
                ns = xy.shape[0]
                norms = _compute_normals_2d(xy)
                half_w = 0.052
                fill = _interp_color_hex(back_rgb, front_rgb, _z_norm(z_run))
                cut = max(1, ns - max(2, ns // 4))
                body_xy = xy[: cut + 1]
                bn = norms[: cut + 1]
                top_edge = body_xy + bn * half_w
                bot_edge = body_xy - bn * half_w
                head_base = xy[cut]
                head_n = norms[cut]
                head_tip = xy[-1]
                poly = np.vstack([
                    top_edge,
                    (head_base + head_n * (half_w * 1.48))[None, :],
                    head_tip[None, :],
                    (head_base - head_n * (half_w * 1.48))[None, :],
                    bot_edge[::-1],
                ])
                def _draw_strand(poly=poly, fill=fill) -> None:
                    ax.add_patch(Polygon(poly, closed=True, facecolor=fill, edgecolor=edge_col, lw=0.82, joinstyle="round", zorder=2))
                queue.append((z_run, _draw_strand))
            else:
                # Continuous helical half-turns without internal brick borders
                xy = seg[:, :2]
                diffs = np.linalg.norm(np.diff(xy, axis=0), axis=1)
                arc = np.concatenate([[0.0], np.cumsum(diffs)])
                total_len = float(arc[-1])
                if total_len < 1e-4:
                    r_start = seg_hi
                    continue
                n_turns = max(1.3, total_len / 0.16)
                n_sample = max(18, int(n_turns * 16))
                u_grid = np.linspace(0.0, total_len, n_sample)
                cx = np.interp(u_grid, arc, xy[:, 0])
                cy = np.interp(u_grid, arc, xy[:, 1])
                cz = np.interp(u_grid, arc, seg[:, 2])
                dx, dy = np.gradient(cx), np.gradient(cy)
                dn = np.maximum(np.hypot(dx, dy), 1e-6)
                tx, ty = dx / dn, dy / dn
                nx, ny = -ty, tx
                theta = (u_grid / total_len) * (n_turns * 2.0 * math.pi)
                amp = 0.048
                hx = cx + nx * (amp * np.sin(theta))
                hy = cy + ny * (amp * np.sin(theta))
                depth = np.cos(theta)
                ribbon_hw = 0.032
                k = 0
                while k < n_sample - 1:
                    is_front = depth[k] >= 0.0
                    k_end = k + 1
                    while k_end < n_sample - 1 and (depth[k_end] >= 0.0) == is_front:
                        k_end += 1
                    sl = slice(k, min(k_end + 1, n_sample))
                    sx, sy = hx[sl], hy[sl]
                    if sx.size >= 2:
                        ox, oy = tx[sl] * ribbon_hw, ty[sl] * ribbon_hw
                        poly = np.vstack([
                            np.column_stack([sx + ox, sy + oy]),
                            np.column_stack([sx - ox, sy - oy])[::-1],
                        ])
                        z_h = float(np.mean(cz[sl]))
                        fill = _interp_color_hex(helix_back, helix_front, (0.40 + 0.60 * _z_norm(z_h)) if is_front else (0.12 + 0.32 * _z_norm(z_h)))
                        def _draw_hturn(poly=poly, fill=fill) -> None:
                            ax.add_patch(Polygon(poly, closed=True, facecolor=fill, edgecolor=edge_col, lw=0.68, joinstyle="round", zorder=2))
                        queue.append((z_h + (0.015 if is_front else -0.015), _draw_hturn))
                    k = k_end
            r_start = seg_hi

    # Add binder sticks & CPK heteroatoms interleaved at true 3D depth
    if b_proj.size > 0:
        if info["binder_mode"] == "peptide":
            b_res = info.get("binder_residues", [])
            for bi in range(len(b_res) - 1):
                m0 = np.asarray([a["binder_idx"] == bi for a in bind_atoms], dtype=bool)
                m1 = np.asarray([a["binder_idx"] == bi + 1 for a in bind_atoms], dtype=bool)
                if not (m0.any() and m1.any()):
                    continue
                p0 = b_proj[m0].mean(axis=0)
                p1 = b_proj[m1].mean(axis=0)
                z_m = 0.5 * (float(p0[2]) + float(p1[2]))
                def _draw_pep_bb(p0=p0, p1=p1) -> None:
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#0F172A", lw=2.8, solid_capstyle="round", zorder=3)
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#009E73", lw=1.6, solid_capstyle="round", zorder=3)
                queue.append((z_m + 0.05, _draw_pep_bb))
            for i, ba in enumerate(bind_atoms):
                pt = b_proj[i]
                el = ba["elem"].upper()
                fc = CPK_COLORS.get(el, "#009E73") if el in {"N", "O", "S"} else "#009E73"
                rad = 0.024 if el in {"N", "O", "S"} else 0.017
                def _draw_ba(pt=pt, fc=fc, rad=rad) -> None:
                    ax.add_patch(Circle((pt[0], pt[1]), rad, facecolor=fc, edgecolor="#0F172A", lw=0.35, zorder=3))
                queue.append((float(pt[2]) + 0.06, _draw_ba))
        else:
            for i, j in info.get("binder_bonds", []):
                p0, p1 = b_proj[i], b_proj[j]
                z_m = 0.5 * (float(p0[2]) + float(p1[2]))
                def _draw_lb(p0=p0, p1=p1) -> None:
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#065F46", lw=2.6, solid_capstyle="round", zorder=3)
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#009E73", lw=1.4, solid_capstyle="round", zorder=3)
                queue.append((z_m + 0.05, _draw_lb))
            for i, ba in enumerate(bind_atoms):
                pt = b_proj[i]
                el = ba["elem"].upper()
                fc = CPK_COLORS.get(el, "#009E73") if el in {"N", "O", "S", "F", "CL", "BR"} else "#009E73"
                rad = 0.036 if el != "C" else 0.024
                def _draw_la(pt=pt, fc=fc, rad=rad) -> None:
                    ax.add_patch(Circle((pt[0], pt[1]), rad, facecolor=fc, edgecolor="white", lw=0.45, zorder=3))
                queue.append((float(pt[2]) + 0.06, _draw_la))

    queue.sort(key=lambda item: item[0])
    for _, draw_fn in queue:
        draw_fn()


def _partition_pocket_upper_lower(
    info: dict[str, Any], inter: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Partition contacting pocket residues into Upper/Lower walls from their real 3D geometry."""
    bind_atoms = info.get("binder_atoms", [])
    bcoords = np.asarray([a["xyz"] for a in bind_atoms], dtype=np.float64)
    center = bcoords.mean(axis=0)
    b_res = info.get("binder_residues", [])

    if info["binder_mode"] == "peptide" and len(b_res) >= 2:
        ux = _normalize_vec(
            np.asarray(b_res[-1]["ca_xyz"], dtype=np.float64) - np.asarray(b_res[0]["ca_xyz"], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
        )
        vecs = np.asarray([np.asarray(it["centroid"], dtype=np.float64) - center for it in inter], dtype=np.float64)
        vecs_perp = vecs - np.outer(vecs @ ux, ux)
        if vecs_perp.shape[0] >= 2 and float(np.linalg.norm(vecs_perp)) > 1e-6:
            _, _, vt = np.linalg.svd(vecs_perp, full_matrices=False)
            uy = _normalize_vec(vt[0], np.array([0.0, 1.0, 0.0], dtype=np.float64))
        else:
            alt = np.array([0.0, 1.0, 0.0]) if abs(ux[1]) < 0.8 else np.array([0.0, 0.0, 1.0])
            uy = _normalize_vec(alt - float(np.dot(alt, ux)) * ux, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        uz = _normalize_vec(np.cross(ux, uy), np.array([0.0, 0.0, 1.0], dtype=np.float64))
    else:
        centered = bcoords - center
        if centered.shape[0] >= 3:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            ux = _normalize_vec(vt[0], np.array([1.0, 0.0, 0.0], dtype=np.float64))
            uy = _normalize_vec(vt[1], np.array([0.0, 1.0, 0.0], dtype=np.float64))
        else:
            ux = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            uy = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        uz = _normalize_vec(np.cross(ux, uy), np.array([0.0, 0.0, 1.0], dtype=np.float64))

    for it in inter:
        rel = np.asarray(it["centroid"], dtype=np.float64) - center
        it["_px"] = float(np.dot(rel, ux))
        it["_py"] = float(np.dot(rel, uy))

    sorted_seq = sorted(range(len(inter)), key=lambda idx: (inter[idx]["chain"], int(inter[idx]["rec_index"])))
    segs: list[list[int]] = []
    for idx in sorted_seq:
        if (
            segs
            and inter[idx]["chain"] == inter[segs[-1][-1]]["chain"]
            and abs(int(inter[idx]["rec_index"]) - int(inter[segs[-1][-1]]["rec_index"])) <= 6
        ):
            segs[-1].append(idx)
        else:
            segs.append([idx])

    upper_items: list[dict[str, Any]] = []
    lower_items: list[dict[str, Any]] = []
    for seg in segs:
        mean_py = float(np.mean([inter[i]["_py"] for i in seg]))
        if mean_py >= 0.0:
            upper_items.extend(inter[i] for i in seg)
        else:
            lower_items.extend(inter[i] for i in seg)

    if len(inter) >= 2 and (not upper_items or not lower_items):
        by_py = sorted(inter, key=lambda it: it["_py"], reverse=True)
        mid = max(1, len(by_py) // 2)
        upper_items = by_py[:mid]
        lower_items = by_py[mid:]

    return upper_items, lower_items, (center, ux, uy, uz)


def _layout_pocket_side(
    side_items: list[dict[str, Any]], target_x_fn: Any
) -> tuple[list[list[dict[str, Any]]], dict[str, float], float]:
    """Group contacting residues into strictly disjoint left-to-right sequence segments."""
    if not side_items:
        return [], {}, 1.56

    ordered = sorted(side_items, key=lambda it: (it["chain"], int(it["rec_index"])))
    segments: list[list[dict[str, Any]]] = []
    for it in ordered:
        if (
            segments
            and it["chain"] == segments[-1][-1]["chain"]
            and abs(int(it["rec_index"]) - int(segments[-1][-1]["rec_index"])) <= 6
        ):
            segments[-1].append(it)
        else:
            segments.append([it])

    # Sort segments left-to-right by mean binder partner X
    segments.sort(key=lambda seg: float(np.mean([target_x_fn(it) for it in seg])))

    # Allocate provisional evenly spaced X slots with extra inter-segment gap
    m = len(side_items)
    g = max(0, len(segments) - 1)
    base_step = 1.68
    base_gap = 0.56
    total_w = (m - 1) * base_step + g * base_gap
    max_w = 11.2
    scale_w = min(1.0, max_w / total_w) if total_w > 1e-6 else 1.0
    step = base_step * scale_w
    gap = base_gap * scale_w
    badge_w = min(1.50, max(1.12, step * 0.89))

    # Choose optimal monotonic N->C or C->N orientation within each segment
    placed_segs: list[list[dict[str, Any]]] = []
    x_positions: list[float] = []
    cur_x = 0.0
    for s_idx, seg in enumerate(segments):
        if s_idx > 0:
            cur_x += gap
        seg_xs = [cur_x + k * step for k in range(len(seg))]
        if len(seg) >= 2:
            t_asc = [float(target_x_fn(it)) for it in seg]
            t_desc = list(reversed(t_asc))
            cost_asc = sum(abs(sx - tx) for sx, tx in zip(seg_xs, t_asc))
            cost_desc = sum(abs(sx - tx) for sx, tx in zip(seg_xs, t_desc))
            seg_ord = seg if cost_asc <= cost_desc else list(reversed(seg))
        else:
            seg_ord = list(seg)
        placed_segs.append(seg_ord)
        x_positions.extend(seg_xs)
        cur_x = seg_xs[-1] + step

    # Center horizontally around target mean, clamped cleanly inside canvas
    if x_positions:
        mid_slot = 0.5 * (x_positions[0] + x_positions[-1])
        target_mean = float(np.mean([target_x_fn(it) for it in side_items]))
        half_span = 0.5 * (x_positions[-1] - x_positions[0])
        desired_mid = float(np.clip(0.35 * target_mean, -(5.70 - half_span), (5.70 - half_span))) if half_span < 5.70 else 0.0
        shift = desired_mid - mid_slot
        x_positions = [x + shift for x in x_positions]

    anchor_xs: dict[str, float] = {}
    ptr = 0
    for seg_ord in placed_segs:
        for it in seg_ord:
            anchor_xs[it["canonical_id"]] = x_positions[ptr]
            ptr += 1

    return placed_segs, anchor_xs, badge_w


WALL_PALETTES: dict[str, dict[str, str]] = {
    # Upper and lower pocket walls are hue-separated so the two halves of the
    # binding cleft stay distinguishable where they approach the binder.
    "upper": {
        "edge": "#334E68", "fill": "#BCD3E8", "shade": "#88A8C6",
        "hi": "#EDF6FF", "helix_front": "#C9DFF3", "helix_back": "#7FA1C2",
    },
    "lower": {
        "edge": "#2F5D5B", "fill": "#BBDCD5", "shade": "#8ABAB2",
        "hi": "#EAF8F4", "helix_front": "#C8E7E0", "helix_back": "#82B3AB",
    },
}


def _draw_ribbon_segment(
    ax: Any,
    pts_2d: np.ndarray,
    ss_vals: list[str],
    side: int,
    palette: dict[str, str] | None = None,
    z_base: float = 0.0,
) -> None:
    """Draw smooth, seam-free sculpted secondary-structure ribbons (α-helix, β-strand, loop)."""
    n = pts_2d.shape[0]
    if n < 2:
        return
    sm = _catmull_rom_2d(pts_2d, samples_per_seg=9)
    m = sm.shape[0]
    if m < 2:
        return
    t_idx = np.linspace(0, n - 1, m)
    ss_sm = [ss_vals[int(round(t))] for t in t_idx]

    pal = palette or WALL_PALETTES["upper"]
    edge_col = pal["edge"]
    loop_fill = pal["fill"]
    loop_hi = pal["hi"]
    strand_fill = pal["fill"]
    strand_shade = pal["shade"]
    strand_hi = pal["hi"]
    helix_front = pal["helix_front"]
    helix_back = pal["helix_back"]
    helix_hi = pal["hi"]

    r_start = 0
    while r_start < m - 1:
        code = ss_sm[r_start]
        r_end = r_start + 1
        while r_end < m and ss_sm[r_end] == code:
            r_end += 1
        seg_hi = min(r_end, m - 1)
        seg = sm[r_start : seg_hi + 1]
        if seg.shape[0] < 2:
            r_start = seg_hi
            continue

        if code == "C":
            ax.plot(seg[:, 0], seg[:, 1], color=edge_col, lw=7.0, solid_capstyle="round", solid_joinstyle="round", zorder=2.2 + z_base)
            ax.plot(seg[:, 0], seg[:, 1], color=loop_fill, lw=5.0, solid_capstyle="round", solid_joinstyle="round", zorder=2.3 + z_base)
            ax.plot(seg[:, 0], seg[:, 1] + 0.030, color=loop_hi, lw=1.7, alpha=0.88, solid_capstyle="round", zorder=2.4 + z_base)
        elif code == "E":
            ns = seg.shape[0]
            half_w = 0.195
            tang = np.zeros_like(seg)
            tang[0] = seg[1] - seg[0]
            tang[-1] = seg[-1] - seg[-2]
            if ns > 2:
                tang[1:-1] = seg[2:] - seg[:-2]
            norms = np.zeros_like(seg)
            for k in range(ns):
                ln = float(np.linalg.norm(tang[k]))
                norms[k] = np.array([-tang[k, 1], tang[k, 0]]) / ln if ln > 1e-6 else np.array([0.0, 1.0])

            arrow_cut = max(1, ns - max(3, min(int(round(ns * 0.18)), 10)))
            body = seg[: arrow_cut + 1]
            bn = norms[: arrow_cut + 1]
            top_edge = body + bn * half_w
            bot_edge = body - bn * half_w
            head_base = seg[arrow_cut]
            head_tip = seg[-1]
            hd = head_tip - head_base
            if float(np.linalg.norm(hd)) < 0.30:
                hd = _normalize_vec(tang[arrow_cut], np.array([1.0, 0.0])) * 0.36
                head_tip = head_base + hd
            # The flare must be square to the head axis itself; using the base tangent
            # inverts the arrowhead wherever the backbone turns sharply at a strand end.
            hd_u = _normalize_vec(hd, np.array([1.0, 0.0]))
            head_n = np.array([-hd_u[1], hd_u[0]], dtype=np.float64)
            if float(np.dot(head_n, norms[arrow_cut])) < 0.0:
                head_n = -head_n
            # Single seamless closed polygon combining body + tapered arrowhead
            outer_poly = np.vstack([
                top_edge,
                (head_base + head_n * (half_w * 1.56))[None, :],
                head_tip[None, :],
                (head_base - head_n * (half_w * 1.56))[None, :],
                bot_edge[::-1],
            ])
            ax.add_patch(Polygon(outer_poly, closed=True, facecolor=strand_fill, edgecolor=edge_col, lw=1.25, joinstyle="round", zorder=2.5 + z_base))
            # Soft lower bevel shadow
            shade_top = body - bn * (half_w * 0.22)
            shade_poly = np.vstack([shade_top, bot_edge[::-1]])
            ax.add_patch(Polygon(shade_poly, closed=True, facecolor=strand_shade, edgecolor="none", alpha=0.52, zorder=2.6 + z_base))
            # Glossy top highlight edge
            hi_line = body + bn * (half_w * 0.56)
            ax.plot(hi_line[:, 0], hi_line[:, 1], color=strand_hi, lw=1.1, alpha=0.88, solid_capstyle="round", zorder=2.65 + z_base)
        else:
            # Wide sculptural 3D coiled alpha-helix ribbon (~3.6 residues per turn)
            diffs = np.linalg.norm(np.diff(seg, axis=0), axis=1)
            arc = np.concatenate([[0.0], np.cumsum(diffs)])
            total_len = max(float(arc[-1]), 0.7)
            n_turns = max(1.8, total_len / 0.85)
            n_sample = max(28, int(n_turns * 24))
            u_grid = np.linspace(0.0, total_len, n_sample)
            cx = np.interp(u_grid, arc, seg[:, 0])
            cy = np.interp(u_grid, arc, seg[:, 1])
            dx, dy = np.gradient(cx), np.gradient(cy)
            dn = np.maximum(np.hypot(dx, dy), 1e-6)
            tx, ty = dx / dn, dy / dn
            nx, ny = -ty, tx
            theta = (u_grid / total_len) * (n_turns * 2.0 * math.pi)
            amp = 0.34
            hx = cx + nx * (amp * np.sin(theta))
            hy = cy + ny * (amp * np.sin(theta))
            ribbon_hw = 0.185
            depth = np.cos(theta)
            for want_front in (False, True):
                k = 0
                while k < n_sample - 1:
                    is_front = depth[k] >= 0.0
                    if is_front != want_front:
                        k += 1
                        continue
                    k_end = k + 1
                    while k_end < n_sample - 1 and (depth[k_end] >= 0.0) == want_front:
                        k_end += 1
                    sl = slice(k, min(k_end + 1, n_sample))
                    sx, sy = hx[sl], hy[sl]
                    if sx.size >= 2:
                        ox, oy = tx[sl] * ribbon_hw, ty[sl] * ribbon_hw
                        poly = np.vstack([
                            np.column_stack([sx + ox, sy + oy]),
                            np.column_stack([sx - ox, sy - oy])[::-1],
                        ])
                        fc = helix_front if want_front else helix_back
                        zo = (2.75 if want_front else 2.15) + z_base
                        ax.add_patch(Polygon(poly, closed=True, facecolor=fc, edgecolor=edge_col, lw=1.1, joinstyle="round", zorder=zo))
                        if want_front:
                            ax.plot(sx + ox * 0.25, sy + oy * 0.25, color=helix_hi, lw=1.8, alpha=0.88, solid_capstyle="round", zorder=2.8 + z_base)
                    k = k_end

        r_start = seg_hi


def _draw_pocket_backbone_ribbon(
    ax: Any,
    rec_res: list[dict[str, Any]],
    placed_segments: list[list[dict[str, Any]]],
    side: int,
    y_inner: float,
    center: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    x_lo: float = -6.25,
    x_hi: float = 6.25,
    band_h: float = 1.15,
    target_x: dict[str, float] | None = None,
) -> tuple[dict[str, tuple[float, float]], str, list[tuple[str, float]], float]:
    """Draw one pocket wall unrolled from the real backbone, viewed face-on.

    Each contacting stretch is expanded into a contiguous backbone run and projected
    onto the wall's own principal plane, which views it face-on. The wall is then
    unrolled left to right along *projected* arc length, so the step between
    consecutive CA atoms is their true separation in that view and a stretch running
    into the page compresses exactly as it does there. The jump between two sequence
    segments is their real projected separation, clamped to 2.5-13 A so one distant
    segment cannot swallow the panel. Vertical position is the real perpendicular
    offset from the binder. Secondary structure, residue order and strand direction
    all come from the coordinates, and runs are drawn back to front by mean depth.

    Two things are deliberately not preserved, because a ~20x15 A wall cannot be
    rendered face-on inside an 11:1 strip: the wall's global curvature (it is
    unrolled), and the vertical scale, which is compressed relative to the
    horizontal. The returned float is that compression ratio, for reporting.
    """
    if not placed_segments:
        return {}, "Loop", [], 1.0

    n_rec = len(rec_res)

    # ---- 1. Expand each contacting stretch into a real contiguous backbone run ----
    runs: list[dict[str, Any]] = []
    for seg_ord in placed_segments:
        if not seg_ord:
            continue
        ch = seg_ord[0]["chain"]
        idxs = [int(it["rec_index"]) for it in seg_ord]
        lo, hi = min(idxs), max(idxs)
        for _ in range(3):
            if lo - 1 >= 0 and rec_res[lo - 1]["chain"] == ch:
                lo -= 1
            else:
                break
        for _ in range(3):
            if hi + 1 < n_rec and rec_res[hi + 1]["chain"] == ch:
                hi += 1
            else:
                break
        runs.append({"ch": ch, "lo": lo, "hi": hi, "items": list(seg_ord)})

    runs.sort(key=lambda r: (r["ch"], r["lo"]))
    merged: list[dict[str, Any]] = []
    for r in runs:
        if merged and merged[-1]["ch"] == r["ch"] and r["lo"] <= merged[-1]["hi"] + 2:
            m = merged[-1]
            m["hi"] = max(m["hi"], r["hi"])
            m["items"].extend(r["items"])
        else:
            merged.append(dict(r))
    if not merged:
        return {}, "Loop", [], 1.0

    # ---- 2. Face-on view frame from the wall's own geometry ----
    # The binder's principal axes are the wrong camera: a small ligand says nothing
    # about how its pocket wall is laid out, and the wall ends up projected edge-on
    # as an unreadable knot. Taking the wall's own principal axes views it face-on,
    # which is exactly the view a structural biologist would choose for a pocket.
    c_vec = np.asarray(center, dtype=np.float64)
    all_ss: list[str] = []
    kept: list[dict[str, Any]] = []
    for r in merged:
        seq = [k for k in range(r["lo"], r["hi"] + 1) if rec_res[k]["chain"] == r["ch"]]
        if not seq:
            continue
        r["seq"] = seq
        r["ss"] = [str(rec_res[k].get("ss", "C")) for k in seq]
        r["cas"] = np.asarray([rec_res[k]["ca_xyz"] for k in seq], dtype=np.float64)
        all_ss.extend(r["ss"])
        kept.append(r)
    if not kept:
        return {}, "Loop", [], 1.0

    cas_all = np.vstack([r["cas"] for r in kept])
    w_center = cas_all.mean(axis=0)
    X = cas_all - w_center
    if X.shape[0] >= 3:
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        v1 = _normalize_vec(vt[0], np.asarray(ux, dtype=np.float64))
        v2 = _normalize_vec(vt[1], np.asarray(uy, dtype=np.float64))
    else:
        v1 = _normalize_vec(np.asarray(ux, dtype=np.float64), np.array([1.0, 0.0, 0.0]))
        v2 = _normalize_vec(np.asarray(uy, dtype=np.float64), np.array([0.0, 1.0, 0.0]))
    v2 = _normalize_vec(v2 - float(np.dot(v2, v1)) * v1, np.array([0.0, 1.0, 0.0]))
    v3 = _normalize_vec(np.cross(v1, v2), np.array([0.0, 0.0, 1.0]))

    # +v2 must point away from the binder, so the ligand-facing surface lands on the
    # inner edge of the band and side chains hang toward the binder.
    if float(np.dot(c_vec - w_center, v2)) > 0.0:
        v2 = -v2
        v3 = -v3

    # Run the chain left-to-right where the backbone allows it.
    seq_rank = np.arange(X.shape[0], dtype=np.float64)
    a_probe = X @ v1
    if X.shape[0] >= 2 and float(np.corrcoef(seq_rank, a_probe)[0, 1] if np.std(a_probe) > 1e-9 else 0.0) < 0.0:
        v1 = -v1
        v3 = -v3

    for r in kept:
        rel = r["cas"] - w_center
        r["a"] = rel @ v1
        r["b"] = rel @ v2
        r["depth"] = float(np.mean(rel @ v3))

    # ---- 3. Unroll along true arc length in the face-on view ----
    # A pocket wall is a ~20x15 A sheet; rendered face-on it cannot fit an 11:1
    # strip. Unrolling along the chain keeps every spacing real -- step lengths
    # inside a run are the true projected Ca-Ca distances and the jump between two
    # sequence segments is their real separation -- while guaranteeing a readable
    # left-to-right band.
    kept.sort(key=lambda r: (r["ch"], r["lo"]))
    cursor = 0.0
    for i, r in enumerate(kept):
        pts = np.column_stack([r["a"], r["b"]])
        if pts.shape[0] >= 2:
            steps = np.concatenate([[0.0], np.linalg.norm(np.diff(pts, axis=0), axis=1)])
        else:
            steps = np.zeros(pts.shape[0], dtype=np.float64)
        r["t"] = cursor + np.cumsum(steps)
        cursor = float(r["t"][-1]) if r["t"].size else cursor
        if i + 1 < len(kept):
            nxt = kept[i + 1]
            jump = float(np.linalg.norm(
                np.array([nxt["a"][0], nxt["b"][0]]) - np.array([r["a"][-1], r["b"][-1]])
            ))
            cursor += float(np.clip(jump, 2.5, 13.0))
    total_t = max(cursor, 1e-6)

    # Which face of the wall we look from is free to choose. Pick the side that puts
    # each residue nearest the binder atom it actually touches, weighting the bold
    # polar contacts above the faint hydrophobic ones -- those are the lines a reader
    # follows. This mirrors the view; it does not distort the geometry.
    if target_x:
        pairs: list[tuple[float, float, float]] = []
        for r in kept:
            pos = {r["seq"][j]: float(r["t"][j]) for j in range(len(r["seq"]))}
            for it in r["items"]:
                tx = target_x.get(it["canonical_id"])
                if tx is not None and int(it["rec_index"]) in pos:
                    w = 3.0 if it["kind"] in {"Salt Bridge", "H-Bond"} else 1.0
                    pairs.append((pos[int(it["rec_index"])], float(tx), w))
        if pairs:
            s_probe = max(x_hi - x_lo, 1e-6) / total_t
            keep_cost = sum(w * abs(x_lo + t * s_probe - tx) for t, tx, w in pairs)
            flip_cost = sum(w * abs(x_lo + (total_t - t) * s_probe - tx) for t, tx, w in pairs)
            if flip_cost < keep_cost:
                for r in kept:
                    r["t"] = total_t - r["t"]

    b_all = np.concatenate([r["b"] for r in kept])
    b_min = float(b_all.min())
    ext_b = max(float(b_all.max()) - b_min, 1e-6)

    width = max(x_hi - x_lo, 1e-6)
    s_x = width / total_t
    s_y = min(s_x, band_h / ext_b)
    squash = float(s_x / s_y) if s_y > 1e-9 else 1.0

    # ---- 4. Draw back to front so real overlaps read as genuine depth ----
    ribbon_xy: dict[str, tuple[float, float]] = {}
    badge_anchors: list[tuple[str, float]] = []
    for rank, r in enumerate(sorted(kept, key=lambda q: q["depth"])):
        xs = np.clip(x_lo + r["t"] * s_x, x_lo, x_hi)
        ys = y_inner + float(side) * (r["b"] - b_min) * s_y

        _draw_ribbon_segment(
            ax, np.column_stack([xs, ys]), r["ss"], side=side,
            palette=WALL_PALETTES["upper" if side > 0 else "lower"],
            z_base=0.22 * rank,
        )

        idx_to_xy = {r["seq"][j]: (float(xs[j]), float(ys[j])) for j in range(len(r["seq"]))}
        fallback = (0.0, float(y_inner))
        for it in r["items"]:
            xy = idx_to_xy.get(int(it["rec_index"]), fallback)
            ribbon_xy[it["canonical_id"]] = xy
            badge_anchors.append((it["canonical_id"], xy[0]))

    badge_anchors.sort(key=lambda kv: kv[1])
    return ribbon_xy, _ss_summary_label(all_ss), badge_anchors, squash


def _draw_residue_sidechain_skeleton(
    ax: Any,
    item: dict[str, Any],
    stem_xy: tuple[float, float],
    target_xy: tuple[float, float],
    side: int,
    max_radius: float = 0.68,
) -> tuple[float, float]:
    """Draw a crisp chemical motif (backbone C=O / N, Cα joint, or flat aromatic/aliphatic side-chain)."""
    sx, sy = float(stem_xy[0]), float(stem_xy[1])
    atoms = item.get("atoms", [])
    inter_name = (item["rec_atoms"][0] if item.get("rec_atoms") else "CA").upper()
    rn = item.get("resname", "").upper()

    # Clamp inward direction within ±42° of pure vertical (-side) to prevent sideways overlap
    dx_t = float(target_xy[0]) - sx
    dy_t = float(target_xy[1]) - sy
    base_ang = -0.5 * math.pi if side > 0 else 0.5 * math.pi
    raw_ang = math.atan2(dy_t, dx_t)
    delta_ang = math.atan2(math.sin(raw_ang - base_ang), math.cos(raw_ang - base_ang))
    clamped_ang = base_ang + float(np.clip(delta_ang, -math.radians(42.0), math.radians(42.0)))
    dir_x, dir_y = math.cos(clamped_ang), math.sin(clamped_ang)
    perp_x, perp_y = -dir_y, dir_x

    # Case A: Backbone carbonyl O contact -> clean CA—C=O stick
    if inter_name == "O":
        cx, cy = sx + dir_x * 0.22, sy + dir_y * 0.22
        ox, oy = sx + dir_x * 0.44, sy + dir_y * 0.44
        ax.plot([sx, cx], [sy, cy], color="#334E68", lw=2.8, solid_capstyle="round", zorder=3.1)
        ax.plot([sx, cx], [sy, cy], color="#CBD8E6", lw=1.3, solid_capstyle="round", zorder=3.2)
        ax.plot([cx + perp_x * 0.035, ox + perp_x * 0.035], [cy + perp_y * 0.035, oy + perp_y * 0.035], color="#334E68", lw=2.0, solid_capstyle="round", zorder=3.15)
        ax.plot([cx - perp_x * 0.035, ox - perp_x * 0.035], [cy - perp_y * 0.035, oy - perp_y * 0.035], color="#334E68", lw=2.0, solid_capstyle="round", zorder=3.15)
        ax.add_patch(Circle((ox, oy), 0.075, facecolor="#DC2626", edgecolor="white", lw=0.75, zorder=3.5))
        ax.text(ox + (0.16 if dir_x >= 0 else -0.16), oy, "O", fontsize=6.2, fontweight="bold", color="#B91C1C",
                ha="left" if dir_x >= 0 else "right", va="center",
                bbox=dict(boxstyle="round,pad=0.05", facecolor="#F8FAFC", edgecolor="none", alpha=0.85), zorder=5.5)
        return ox, oy

    # Case B: Backbone amide N contact -> clean CA—N stick
    if inter_name == "N":
        nx, ny = sx + dir_x * 0.36, sy + dir_y * 0.36
        ax.plot([sx, nx], [sy, ny], color="#334E68", lw=2.8, solid_capstyle="round", zorder=3.1)
        ax.plot([sx, nx], [sy, ny], color="#CBD8E6", lw=1.3, solid_capstyle="round", zorder=3.2)
        ax.add_patch(Circle((nx, ny), 0.075, facecolor="#2563EB", edgecolor="white", lw=0.75, zorder=3.5))
        ax.text(nx + (0.16 if dir_x >= 0 else -0.16), ny, "N", fontsize=6.2, fontweight="bold", color="#1D4ED8",
                ha="left" if dir_x >= 0 else "right", va="center",
                bbox=dict(boxstyle="round,pad=0.05", facecolor="#F8FAFC", edgecolor="none", alpha=0.85), zorder=5.5)
        return nx, ny

    # Case C: Backbone CA / C contact or GLY -> crisp joint node
    if inter_name in {"CA", "C"} or rn == "GLY" or not atoms:
        ax.add_patch(Circle((sx, sy), 0.070, facecolor="#475569", edgecolor="white", lw=0.75, zorder=3.5))
        lbl = "CA" if inter_name == "CA" or rn == "GLY" else inter_name
        ax.text(sx + 0.16, sy - 0.05 * side, lbl, fontsize=5.9, fontweight="bold", color="#334E68",
                ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.05", facecolor="#F8FAFC", edgecolor="none", alpha=0.82), zorder=5.5)
        return sx, sy

    # Case D: True side-chain contact -> exclude backbone N, C, O, OXT
    sub_atoms = [a for a in atoms if a["name"].upper() not in {"N", "C", "O", "OXT"}]
    ca_sub = next((i for i, a in enumerate(sub_atoms) if a["name"].upper() == "CA"), None)
    int_sub = next((i for i, a in enumerate(sub_atoms) if a["name"].upper() == inter_name), None)
    if ca_sub is None or int_sub is None or len(sub_atoms) < 2:
        ax.add_patch(Circle((sx, sy), 0.070, facecolor="#475569", edgecolor="white", lw=0.75, zorder=3.5))
        return sx, sy

    coords = np.asarray([a["xyz"] for a in sub_atoms], dtype=np.float64)
    rel = coords - coords[ca_sub]

    # For aromatic residues, project onto the ring plane so rings are ALWAYS flat and crisp
    ring_names = {"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "ND1", "NE2", "CE3", "CZ2", "CZ3", "CH2", "NE1"}
    basis_2d: np.ndarray | None = None
    if rn in {"PHE", "TYR", "TRP", "HIS"}:
        r_idx_list = [i for i, a in enumerate(sub_atoms) if a["name"].upper() in ring_names]
        if len(r_idx_list) >= 3:
            r_coords = coords[r_idx_list]
            r_rel = r_coords - r_coords.mean(axis=0)
            _, _, vt_r = np.linalg.svd(r_rel, full_matrices=False)
            basis_2d = vt_r[:2].T
    if basis_2d is None:
        if rel.shape[0] >= 3:
            _, _, vt = np.linalg.svd(rel, full_matrices=False)
            basis_2d = vt[:2].T
        elif rel.shape[0] == 2:
            pts2 = np.array([[0.0, 0.0], [float(np.linalg.norm(rel[1])), 0.0]], dtype=np.float64)
            basis_2d = None
        else:
            pts2 = np.zeros((rel.shape[0], 2), dtype=np.float64)
    if basis_2d is not None:
        pts2 = rel @ basis_2d
    pts2 = pts2 - pts2[ca_sub]

    # Uniform bond-length scaling capped cleanly at max_radius
    dists = np.linalg.norm(pts2, axis=1)
    max_d = float(np.max(dists)) if dists.size > 0 else 0.0
    if max_d > 1e-4:
        sc = min(0.175, max_radius / max_d)
        pts2 = pts2 * sc

    # Rotate so CA -> interacting_atom points inward along clamped_ang
    v_int = pts2[int_sub]
    if float(np.linalg.norm(v_int)) > 1e-4:
        cur_ang = math.atan2(float(v_int[1]), float(v_int[0]))
        rot_ang = clamped_ang - cur_ang
        ca_r, sa_r = math.cos(rot_ang), math.sin(rot_ang)
        pts2 = pts2 @ np.array([[ca_r, -sa_r], [sa_r, ca_r]], dtype=np.float64).T

    pts2[:, 0] += sx
    pts2[:, 1] += sy

    # Soft translucent fill for flat aromatic rings
    if rn in {"PHE", "TYR", "TRP", "HIS"}:
        r_pts = [pts2[k] for k, a in enumerate(sub_atoms) if a["name"].upper() in ring_names]
        if len(r_pts) >= 5:
            r_arr = np.asarray(r_pts, dtype=np.float64)
            rc = r_arr.mean(axis=0)
            angs = np.arctan2(r_arr[:, 1] - rc[1], r_arr[:, 0] - rc[0])
            r_arr = r_arr[np.argsort(angs)]
            ax.add_patch(Polygon(r_arr, closed=True, facecolor="#DCEAF7", edgecolor="none", alpha=0.72, zorder=3.0))

    # Crisp cel-shaded covalent sticks
    n_sub = len(sub_atoms)
    diff = coords[:, None, :] - coords[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    for i in range(n_sub):
        for j in range(i + 1, n_sub):
            if 0.4 < dmat[i, j] <= 1.85:
                ax.plot([pts2[i, 0], pts2[j, 0]], [pts2[i, 1], pts2[j, 1]], color="#334E68", lw=2.8, solid_capstyle="round", zorder=3.1)
                ax.plot([pts2[i, 0], pts2[j, 0]], [pts2[i, 1], pts2[j, 1]], color="#DCE8F4", lw=1.35, solid_capstyle="round", zorder=3.2)

    for k, a in enumerate(sub_atoms):
        el = a["elem"].upper()
        if el == "C" and k != int_sub:
            continue
        col = CPK_COLORS.get(el, "#64748B")
        rad = 0.072 if el != "C" else 0.052
        ax.add_patch(Circle((pts2[k, 0], pts2[k, 1]), rad, facecolor=col, edgecolor="white", lw=0.7, zorder=3.5))

    ix, iy = float(pts2[int_sub, 0]), float(pts2[int_sub, 1])
    lbl_side = 1.0 if ix >= sx else -1.0
    ax.text(
        ix + lbl_side * 0.17, iy - 0.04 * side, inter_name,
        fontsize=6.0, fontweight="bold", color="#334E68",
        ha="left" if lbl_side > 0 else "right", va="center",
        bbox=dict(boxstyle="round,pad=0.05", facecolor="#F8FAFC", edgecolor="none", alpha=0.86),
        zorder=5.5,
    )
    return ix, iy


def _parse_metrics_from_subtitle(job_name: str, subtitle: str | None) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = [("Complex", job_name)]
    if not subtitle:
        return rows
    tokens = [t.strip() for t in subtitle.replace("•", "|").split("|") if t.strip()]
    for tok in tokens:
        if ":" in tok:
            k, v = tok.split(":", 1)
            k_clean = "Status" if "UniProt" in k else k.strip()
            if "UniProt" in k:
                up_id = k.replace("UniProt", "").strip()
                if up_id:
                    rows.append(("UniProt", up_id))
            rows.append((k_clean, v.strip()))
        else:
            parts = tok.split(None, 1)
            if len(parts) == 2:
                rows.append((parts[0].strip(), parts[1].strip()))
    return rows[:6]


def plot_2d_atomic_interaction_diagram(
    complex_pdb: str | Path,
    out_dir: str | Path,
    job_name: str,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
    uniprot_pin_resnums: list[int] | set[int] | None = None,
    uniprot_pin_seq_indices: list[int] | set[int] | None = None,
    subtitle: str | None = None,
    max_residues: int = 12,
    stem: str | None = None,
    metrics: dict[str, Any] | None = None,
    architecture_png: str | Path | None = None,
) -> Path:
    """Render a 300-DPI Protein Backbone Skeleton & Atomic Interaction Map from real 3D PDB coordinates."""
    info = analyze_atomic_interactions(
        complex_pdb,
        receptor_chains=receptor_chains,
        binder_chains=binder_chains,
        ligand_resname=ligand_resname,
        uniprot_pin_resnums=uniprot_pin_resnums,
        uniprot_pin_seq_indices=uniprot_pin_seq_indices,
    )
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{stem or f'{job_name}_2d_interactions'}.png"

    fig = plt.figure(figsize=(15.6, 8.8), facecolor="#F8FAFC")

    fig.text(
        0.5, 0.956, f"{job_name} | Protein Backbone Skeleton & Atomic Interaction Map",
        fontsize=17.5, fontweight="bold", color="#0F172A", ha="center", va="center",
    )
    if subtitle:
        sub_clean = subtitle.replace("|", "•")
        sub_line = f"{sub_clean}  •  Real 3D pocket secondary structure & atomic contacts"
    else:
        sub_line = "Real 3D pocket secondary structure, backbone ribbons & atomic contacts"
    fig.text(0.5, 0.916, sub_line, fontsize=9.8, color="#475569", ha="center", va="center")

    inter = info["interactions"][: max(1, int(max_residues))]
    binder_mode = info["binder_mode"]
    bind_atoms = info["binder_atoms"]

    def _add_card(rect: tuple[float, float, float, float], facecolor: str = "white", edgecolor: str = "#CBD5E1") -> Any:
        ax_c = fig.add_axes([rect[0], rect[1], rect[2], rect[3]], facecolor="none")
        ax_c.set_xlim(0, 1)
        ax_c.set_ylim(0, 1)
        ax_c.axis("off")
        ax_c.add_patch(
            FancyBboxPatch(
                (0.012, 0.012), 0.976, 0.976,
                boxstyle="round,pad=0.008,rounding_size=0.045",
                facecolor=facecolor, edgecolor=edgecolor, linewidth=1.1, zorder=0,
            )
        )
        return ax_c

    # ---- Left Column: 3D Full Complex Architecture (PyMOL toon if available, seamless fallback) ----
    ax_arch_card = _add_card((0.014, 0.492, 0.162, 0.378))
    ax_arch_card.text(
        0.5, 0.925, "3D Full Complex Architecture",
        fontsize=8.6, fontweight="bold", color="#0F172A", ha="center", va="center",
    )
    ax_arch = fig.add_axes([0.022, 0.506, 0.146, 0.312], facecolor="none")
    temp_arch_png: Path | None = None
    try:
        arch_src: Path | None = None
        if architecture_png and Path(architecture_png).is_file():
            arch_src = Path(architecture_png)
        else:
            temp_arch_png = _render_pymol_toon_architecture(
                complex_pdb, odir / f"._{job_name}_arch_toon.png",
                receptor_chains=receptor_chains, binder_chains=binder_chains, ligand_resname=ligand_resname,
            )
            arch_src = temp_arch_png
        if arch_src is not None and arch_src.is_file():
            ax_arch.imshow(plt.imread(str(arch_src)))
            ax_arch.axis("off")
        else:
            _draw_3d_complex_architecture_inset(ax_arch, info)
    finally:
        if temp_arch_png is not None:
            try:
                temp_arch_png.unlink(missing_ok=True)
            except Exception:
                pass

    # Bottom metrics card
    ax_met = _add_card((0.014, 0.095, 0.162, 0.215))
    ax_met.text(0.5, 0.87, "Complex Metrics", fontsize=8.8, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax_met.plot([0.09, 0.91], [0.77, 0.77], color="#E2E8F0", lw=1.0)
    if metrics:
        met_rows = [(str(k), str(v)) for k, v in metrics.items()][:6]
    else:
        met_rows = _parse_metrics_from_subtitle(job_name, subtitle)
    if len(met_rows) < 6 and inter:
        met_rows.append(("Contacts", f"{len(inter)} res"))
    ys_m = np.linspace(0.66, 0.14, max(len(met_rows), 1))
    for y_m, (mk, mv) in zip(ys_m, met_rows):
        mv_short = mv if len(mv) <= 19 else mv[:18] + "…"
        ax_met.text(0.08, float(y_m), f"{mk}:", fontsize=7.0, color="#475569", ha="left", va="center")
        ax_met.text(0.92, float(y_m), mv_short, fontsize=7.0, fontweight="bold", color="#0F172A", ha="right", va="center")

    # ---- Center Main Canvas (Strict Airy Multi-Tier Vertical Hierarchy) ----
    ax = fig.add_axes([0.184, 0.088, 0.624, 0.788], facecolor="#F8FAFC")
    ax.set_xlim(-6.8, 6.8)
    ax.set_ylim(-4.85, 4.85)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    if not inter or not bind_atoms:
        ax.text(0.0, 0.0, "No receptor–binder contacts detected within 4.5 Å.", ha="center", va="center", fontsize=12, color="#475569")
        fig.savefig(out, dpi=300, facecolor="#F8FAFC", bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        return out

    upper_items, lower_items, (p_center, p_ux, uy, p_uz) = _partition_pocket_upper_lower(info, inter)

    # ---- Central Binder ----
    atom_xy: dict[int, tuple[float, float]] = {}
    res_xy: dict[int, tuple[float, float]] = {}
    displayed_binder_indices: list[int] = []

    if binder_mode == "small_molecule":
        bcoords = np.asarray([a["xyz"] for a in bind_atoms], dtype=np.float64)
        b2d, _, _ = _project_svd_2d(bcoords)
        radii = np.linalg.norm(b2d, axis=1)
        scale = 1.08 / max(float(np.max(radii)), 0.72)
        b2d_s = b2d * scale
        for i in range(len(bind_atoms)):
            atom_xy[i] = (float(b2d_s[i, 0]), float(b2d_s[i, 1]))
        dmat_b = np.sqrt(np.sum((bcoords[:, None, :] - bcoords[None, :, :]) ** 2, axis=-1))
        for i, j in info["binder_bonds"]:
            p1 = np.array(atom_xy[i], dtype=np.float64)
            p2 = np.array(atom_xy[j], dtype=np.float64)
            dv = p2 - p1
            dn = float(np.linalg.norm(dv))
            if dmat_b[i, j] <= 1.39 and dn > 1e-4:
                nrm = np.array([-dv[1], dv[0]]) / dn * 0.052
                ax.plot([p1[0] + nrm[0], p2[0] + nrm[0]], [p1[1] + nrm[1], p2[1] + nrm[1]], color="#1E293B", lw=2.3, solid_capstyle="round", zorder=5.0)
                ax.plot([p1[0] - nrm[0], p2[0] - nrm[0]], [p1[1] - nrm[1], p2[1] - nrm[1]], color="#1E293B", lw=2.3, solid_capstyle="round", zorder=5.0)
            else:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#1E293B", lw=2.9, solid_capstyle="round", zorder=5.0)
        for i, ba in enumerate(bind_atoms):
            x, y = atom_xy[i]
            el = ba["elem"].upper()
            if el == "C":
                ax.add_patch(Circle((x, y), 0.082, facecolor="#334155", edgecolor="white", lw=0.8, zorder=6.0))
            else:
                col = CPK_COLORS.get(el, "#334155")
                ax.add_patch(Circle((x, y), 0.235, facecolor=col, edgecolor="white", lw=1.3, zorder=6.1))
                ax.text(x, y, ba["name"], color="white", fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=6.5)
    else:
        b_res = info["binder_residues"]
        n_pep_total = len(b_res)
        if n_pep_total > 12:
            touched = sorted({int(it["best_binder_idx"]) for it in inter})
            displayed_binder_indices = touched[:10] if len(touched) > 10 else touched
        else:
            displayed_binder_indices = list(range(n_pep_total))

        n_disp = len(displayed_binder_indices)
        xs_pep = np.linspace(-3.95, 3.95, n_disp) if n_disp > 1 else np.array([0.0])
        if n_disp > 1:
            ax.text(float(xs_pep[0]) - 1.15, 0.0, "N-terminus (N)", fontsize=7.6, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=6.0)
            ax.text(float(xs_pep[-1]) + 1.15, 0.0, "C-terminus (C)", fontsize=7.6, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=6.0)

        for pos in range(n_disp - 1):
            b_curr = displayed_binder_indices[pos]
            b_next = displayed_binder_indices[pos + 1]
            x1, x2 = float(xs_pep[pos]), float(xs_pep[pos + 1])
            xm = 0.5 * (x1 + x2)
            if b_next - b_curr > 1:
                ax.plot([x1, x2], [0.0, 0.0], color="#64748B", lw=2.0, ls=":", zorder=4.2)
                ax.text(xm, 0.0, "…", fontsize=11, fontweight="bold", color="#475569", ha="center", va="center",
                        bbox=dict(boxstyle="square,pad=0.05", facecolor="#F8FAFC", edgecolor="none"), zorder=4.6)
            else:
                ax.plot([x1, x2], [0.0, 0.0], color="#475569", lw=2.8, zorder=4.2)
                sgn = 1.0 if pos % 2 == 0 else -1.0
                ax.plot([xm - 0.11, xm - 0.11], [0.0, sgn * 0.34], color="#475569", lw=1.6, zorder=4.3)
                ax.plot([xm - 0.04, xm - 0.04], [0.0, sgn * 0.34], color="#475569", lw=1.6, zorder=4.3)
                ax.add_patch(Circle((xm - 0.075, sgn * 0.37), 0.075, facecolor="#DC2626", edgecolor="white", lw=0.6, zorder=4.8))
                ax.text(xm - 0.075, sgn * 0.54, "O", fontsize=5.8, fontweight="bold", color="#B91C1C", ha="center", va="center", zorder=4.9)
                ax.text(xm + 0.16, -sgn * 0.02, "N", fontsize=6.4, fontweight="bold", color="#1D4ED8", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.08", facecolor="#F8FAFC", edgecolor="none"), zorder=4.8)

        med_r = min(0.39, 3.05 / max(n_disp, 1)) if n_disp > 1 else 0.42
        for pos, b_idx in enumerate(displayed_binder_indices):
            br = b_res[b_idx]
            px = float(xs_pep[pos])
            res_xy[b_idx] = (px, 0.0)
            rc = _residue_class(br["resname"])
            if rc == "acidic":
                fc, ec = "#D96B6B", "#991B1B"
            elif rc == "polar":
                fc, ec = "#3EB489", "#065F46"
            elif rc == "basic":
                fc, ec = "#4F6EC1", "#1E3A8A"
            else:
                fc, ec = "#4B86B4", "#1E4B6E"
            ax.add_patch(Circle((px, 0.0), med_r, facecolor=fc, edgecolor=ec, lw=1.7, zorder=6.0))
            ax.text(px, 0.09, br["resname"].capitalize(), fontsize=7.6, fontweight="bold", color="white", ha="center", va="center", zorder=6.5)
            ax.text(px, -0.14, str(br["resnum"]), fontsize=6.8, fontweight="bold", color="#F1F5F9", ha="center", va="center", zorder=6.5)

        for b_idx in range(n_pep_total):
            if b_idx not in res_xy:
                nearest = min(displayed_binder_indices, key=lambda d: abs(d - b_idx))
                res_xy[b_idx] = res_xy[nearest]

    def _binder_target_xy(item: dict[str, Any]) -> tuple[float, float]:
        if binder_mode == "small_molecule":
            return atom_xy.get(int(item["best_binder_atom_idx"]), (0.0, 0.0))
        return res_xy.get(int(item["best_binder_idx"]), (0.0, 0.0))

    # Strict multi-tier vertical bands (zero overlap between ribbons, badges, sidechains & contacts)
    # Vertical budget: the wall occupies a real projected band whose inner edge sits
    # just clear of the badge tier; everything below hangs into the open pocket.
    y_inner = 3.02
    band_h = 1.34
    y_badge = 2.48
    y_stem = 2.12
    sidechain_rad = 0.68 if binder_mode == "peptide" else 0.66

    # Group contacts into sequence-contiguous stretches (ordering only -- the actual
    # horizontal placement now comes from the real projected backbone below).
    upper_segs, _, upper_bw = _layout_pocket_side(upper_items, lambda it: _binder_target_xy(it)[0])
    lower_segs, _, lower_bw = _layout_pocket_side(lower_items, lambda it: _binder_target_xy(it)[0])

    rec_res = info["receptor_residues"]
    tgt_x = {it["canonical_id"]: _binder_target_xy(it)[0] for it in inter}
    upper_ribbon_xy, upper_ss, upper_anchors, upper_squash = _draw_pocket_backbone_ribbon(
        ax, rec_res, upper_segs, side=+1, y_inner=y_inner, band_h=band_h,
        center=p_center, ux=p_ux, uy=uy, uz=p_uz, target_x=tgt_x,
    )
    lower_ribbon_xy, lower_ss, lower_anchors, lower_squash = _draw_pocket_backbone_ribbon(
        ax, rec_res, lower_segs, side=-1, y_inner=-y_inner, band_h=band_h,
        center=p_center, ux=p_ux, uy=uy, uz=p_uz, target_x=tgt_x,
    )

    def _badge_slots(anchors: list[tuple[str, float]], badge_w: float) -> dict[str, float]:
        """Park each badge under its own residue on the wall, then de-overlap in place."""
        if not anchors:
            return {}
        xs = _relax_x_positions(
            [a_x for _, a_x in anchors], min_sep=badge_w + 0.10,
            lo=-6.30 + badge_w / 2.0, hi=6.30 - badge_w / 2.0,
        )
        return {cid: float(x) for (cid, _), x in zip(anchors, xs)}

    upper_xs = _badge_slots(upper_anchors, upper_bw)
    lower_xs = _badge_slots(lower_anchors, lower_bw)

    ax.text(0.0, 4.72, f"RECEPTOR BACKBONE SKELETON — UPPER POCKET ({upper_ss})",
            fontsize=8.6, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=9.0)
    ax.text(0.0, -4.72, f"RECEPTOR BACKBONE SKELETON — LOWER POCKET ({lower_ss})",
            fontsize=8.6, fontweight="bold", color="#1E293B", ha="center", va="center", zorder=9.0)

    # ---- Left Column: Pocket & Ligand Architecture card ----
    ax_arc2 = _add_card((0.014, 0.318, 0.162, 0.166))
    ax_arc2.text(0.5, 0.855, "Pocket & Ligand Architecture", fontsize=7.9, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax_arc2.plot([0.09, 0.91], [0.73, 0.73], color="#E2E8F0", lw=1.0)
    if binder_mode == "peptide":
        n_bres = len(info["binder_residues"])
        arc_rows = [("Binder", f"Peptide · {n_bres} res"), ("Backbone", "N → C skeleton")]
    else:
        lig_nm = str(bind_atoms[0].get("resname", "LIG")).upper() if bind_atoms else "LIG"
        arc_rows = [("Binder", f"Small molecule · {lig_nm}"), ("Heavy atoms", f"{len(bind_atoms)}")]
    arc_rows += [("Upper wall", upper_ss), ("Lower wall", lower_ss)]
    # State the one liberty the wall view takes, rather than leaving it implicit.
    wall_squash = max(float(upper_squash), float(lower_squash))
    arc_rows.append(("Wall view", f"Unrolled · {wall_squash:.1f}:1"))
    ys_a = np.linspace(0.58, 0.12, len(arc_rows))
    for y_a, (ak, av) in zip(ys_a, arc_rows):
        av_short = av if len(av) <= 21 else av[:20] + "…"
        ax_arc2.text(0.08, float(y_a), f"{ak}:", fontsize=6.6, color="#475569", ha="left", va="center")
        ax_arc2.text(0.92, float(y_a), av_short, fontsize=6.6, fontweight="bold", color="#0F172A", ha="right", va="center")

    polar_items = [it for it in inter if it["kind"] in {"Salt Bridge", "H-Bond"}]
    tightest_id = min(polar_items, key=lambda it: it["display_dist_a"])["canonical_id"] if polar_items else None

    # Occupancy map used to keep distance callouts off the ligand and off each other.
    label_boxes: list[tuple[float, float, float, float]] = []
    for _lx, _ly in atom_xy.values():
        label_boxes.append((_lx - 0.27, _ly - 0.27, _lx + 0.27, _ly + 0.27))
    for _rx, _ry in res_xy.values():
        label_boxes.append((_rx - 0.46, _ry - 0.46, _rx + 0.46, _ry + 0.46))

    def _place_dist_label(
        p0: tuple[float, float],
        p1: tuple[float, float],
        text: str,
        col: str,
        bold: bool,
        edge_lw: float,
    ) -> tuple[float, float]:
        """Slide the callout along its contact line to the first collision-free slot."""
        w = 0.078 * len(text) + 0.20
        h = 0.30
        best: tuple[float, float, float, tuple[float, float, float, float]] | None = None
        for frac in (0.46, 0.38, 0.54, 0.31, 0.62, 0.24, 0.70, 0.17, 0.77):
            mx = p0[0] + (p1[0] - p0[0]) * frac
            my = p0[1] + (p1[1] - p0[1]) * frac
            box = (mx - w / 2.0, my - h / 2.0, mx + w / 2.0, my + h / 2.0)
            ov = sum(_box_overlap(box, b) for b in label_boxes)
            if best is None or ov < best[0]:
                best = (ov, mx, my, box)
            if ov <= 0.0:
                break
        assert best is not None
        _, mx, my, box = best
        label_boxes.append(box)
        ax.text(
            mx, my, text,
            fontsize=6.5, fontweight="bold" if bold else "normal", color=col, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor=col, lw=edge_lw, alpha=0.96),
            zorder=7.2,
        )
        return mx, my

    def _draw_side_contacts(
        placed_segs: list[list[dict[str, Any]]],
        slot_xs: dict[str, float],
        ribbon_xy: dict[str, tuple[float, float]],
        badge_w: float,
        side: int,
    ) -> None:
        if not placed_segs:
            return
        by_y = side * y_badge
        st_y = side * y_stem
        badge_h = 0.56
        rank_counter = 0

        for seg_ord in placed_segs:
            # Thin continuous Cα stem wire linking residues within this contiguous segment
            if len(seg_ord) >= 2:
                sx_list = [slot_xs[it["canonical_id"]] for it in seg_ord]
                ax.plot(sx_list, [st_y] * len(sx_list), color="#64748B", lw=1.2, alpha=0.65, solid_capstyle="round", zorder=2.9)

            for it in seg_ord:
                cid = it["canonical_id"]
                bx_p = slot_xs[cid]
                rx_rib, ry_rib = ribbon_xy.get(cid, (bx_p, side * y_inner))
                tx_raw, ty_raw = _binder_target_xy(it)

                # Vertical leader connecting ribbon -> badge -> Cα stem dot
                ax.plot([rx_rib, bx_p], [ry_rib, by_y + side * (badge_h * 0.5)], color="#94A3B8", lw=1.0, zorder=3.0)
                ax.plot([bx_p, bx_p], [by_y - side * (badge_h * 0.5), st_y], color="#64748B", lw=1.0, zorder=3.0)
                ax.add_patch(Circle((bx_p, st_y), 0.048, facecolor="#475569", edgecolor="white", lw=0.6, zorder=3.35))

                # Crisp chemical side-chain / backbone motif hanging inward into pure open space
                tip_x, tip_y = _draw_residue_sidechain_skeleton(
                    ax, it, (bx_p, st_y), (tx_raw, ty_raw), side=side, max_radius=sidechain_rad
                )

                # Dashed atomic contact line(s)
                pairs_to_draw = it["polar_contacts"][:2] if (binder_mode == "small_molecule" and it["polar_contacts"]) else []
                if pairs_to_draw:
                    for k, p in enumerate(pairs_to_draw):
                        bx_end, by_end = atom_xy.get(int(p["binder_atom_idx"]), (tx_raw, ty_raw))
                        col = KIND_COLORS[p["kind"]]
                        lw = 2.0 if p["kind"] == "Salt Bridge" else 1.85
                        ax.plot([tip_x, bx_end], [tip_y, by_end], linestyle="--", color=col, lw=lw, zorder=3.8)
                        _place_dist_label(
                            (tip_x, tip_y), (bx_end, by_end), f"{p['dist_a']:.2f} Å",
                            col=col, bold=True, edge_lw=0.65,
                        )
                else:
                    col = KIND_COLORS[it["kind"]]
                    ls = "--" if it["kind"] in {"Salt Bridge", "H-Bond"} else ":"
                    lw = 2.0 if it["kind"] == "Salt Bridge" else (1.85 if it["kind"] == "H-Bond" else 1.35)
                    if binder_mode == "peptide":
                        end_x, end_y = tx_raw, ty_raw + side * 0.40
                    else:
                        end_x, end_y = tx_raw, ty_raw
                    ax.plot([tip_x, end_x], [tip_y, end_y], linestyle=ls, color=col, lw=lw, zorder=3.8)
                    is_polar = it["kind"] != "Hydrophobic / VdW"
                    d_txt = f"{it['display_dist_a']:.2f} Å" if is_polar else f"{it['display_dist_a']:.1f} Å"
                    mx, my = _place_dist_label(
                        (tip_x, tip_y), (end_x, end_y), d_txt,
                        col=col, bold=is_polar, edge_lw=0.6 if is_polar else 0.45,
                    )
                    if cid == tightest_id:
                        tw, th = 1.00, 0.24
                        t_dy = -0.26 * (1 if side > 0 else -1)
                        t_box = (mx - tw / 2.0, my + t_dy - th / 2.0, mx + tw / 2.0, my + t_dy + th / 2.0)
                        for cand_dy in (t_dy, -t_dy, 1.8 * t_dy, -1.8 * t_dy):
                            cand = (mx - tw / 2.0, my + cand_dy - th / 2.0, mx + tw / 2.0, my + cand_dy + th / 2.0)
                            if sum(_box_overlap(cand, b) for b in label_boxes) <= 0.0:
                                t_dy, t_box = cand_dy, cand
                                break
                        label_boxes.append(t_box)
                        ax.text(
                            mx, my + t_dy, "Tightest contact",
                            fontsize=5.5, fontweight="bold", color="#065F46", ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.05", facecolor="#ECFDF5", edgecolor="none", alpha=0.90),
                            zorder=7.3,
                        )

                # Non-overlapping residue badge parked in its dedicated tier
                is_pin = bool(it["is_uniprot_pin"])
                fc = "#FEF3C7" if is_pin else "white"
                ec = "#D97706" if is_pin else "#3B6E9C"
                lw_b = 1.85 if is_pin else 1.2
                ax.add_patch(
                    FancyBboxPatch(
                        (bx_p - badge_w / 2.0, by_y - badge_h / 2.0), badge_w, badge_h,
                        boxstyle="round,pad=0.03,rounding_size=0.13",
                        facecolor=fc, edgecolor=ec, lw=lw_b, zorder=8.0,
                    )
                )
                title_lbl = f"★ {it['label']}" if is_pin else it["label"]
                atom_sub = ", ".join(it["rec_atoms"][:2])
                ax.text(bx_p, by_y + 0.10, title_lbl, fontsize=7.6, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=8.5)
                ax.text(bx_p, by_y - 0.12, f"{it['kind'].split()[0]} · {atom_sub}", fontsize=5.8, color="#475569", ha="center", va="center", zorder=8.5)
                rank_counter += 1

    _draw_side_contacts(upper_segs, upper_xs, upper_ribbon_xy, upper_bw, side=+1)
    _draw_side_contacts(lower_segs, lower_xs, lower_ribbon_xy, lower_bw, side=-1)

    # ---- Right Column: Atomic Contact Distance Spectrum ----
    ax_spec = _add_card((0.816, 0.095, 0.170, 0.775))
    ax_spec.text(0.5, 0.945, "Atomic Contact\nDistance Spectrum", fontsize=9.1, fontweight="bold", color="#0F172A", ha="center", va="center", linespacing=1.25)
    ax_spec.plot([0.08, 0.92], [0.892, 0.892], color="#E2E8F0", lw=1.0)

    spec_items = sorted(inter, key=lambda it: (it["display_dist_a"], KIND_PRIORITY[it["kind"]]))[:12]
    ys_s = np.linspace(0.840, 0.075, max(len(spec_items), 1))
    for y_s, it in zip(ys_s, spec_items):
        short_k = "Salt Br." if it["kind"] == "Salt Bridge" else ("H-Bond" if it["kind"] == "H-Bond" else "Hydrophobic")
        d_val = float(it["display_dist_a"])
        d_str = f"{d_val:.2f} Å" if it["kind"] != "Hydrophobic / VdW" else f"{d_val:.1f} Å"
        left_txt = f"{it['label']} — {it['best_binder_reslabel']} [{short_k}]:"
        ax_spec.text(0.06, float(y_s) + 0.017, left_txt, fontsize=6.1, color="#334155", ha="left", va="center")
        ax_spec.text(0.94, float(y_s) + 0.017, d_str, fontsize=6.4, fontweight="bold", color="#0F172A", ha="right", va="center")
        bar_w = float(np.clip((4.7 - d_val) / 2.4, 0.22, 1.0)) * 0.88
        ax_spec.add_patch(FancyBboxPatch((0.06, float(y_s) - 0.018), 0.88, 0.017, boxstyle="round,pad=0.0,rounding_size=0.008", facecolor="#E2E8F0", edgecolor="none", zorder=1))
        bar_col = KIND_COLORS[it["kind"]] if it["kind"] != "Hydrophobic / VdW" else "#7F99B2"
        ax_spec.add_patch(FancyBboxPatch((0.06, float(y_s) - 0.018), bar_w, 0.017, boxstyle="round,pad=0.0,rounding_size=0.008", facecolor=bar_col, edgecolor="none", alpha=0.86, zorder=2))

    # ---- Bottom Legend & Interaction Summary Strip ----
    ax_foot = fig.add_axes([0.014, 0.010, 0.972, 0.066], facecolor="none")
    ax_foot.set_xlim(0, 1)
    ax_foot.set_ylim(0, 1)
    ax_foot.axis("off")
    ax_foot.plot([0.0, 1.0], [0.92, 0.92], color="#CBD5E1", lw=1.0)

    n_sb = sum(1 for it in inter if it["kind"] == "Salt Bridge")
    n_hb = sum(1 for it in inter if it["kind"] == "H-Bond")
    n_hy = sum(1 for it in inter if it["kind"] == "Hydrophobic / VdW")
    sum_parts: list[str] = []
    if n_sb:
        sum_parts.append(f"{n_sb} Salt Bridge{'s' if n_sb != 1 else ''}")
    sum_parts.append(f"{n_hb} Hydrogen Bond{'s' if n_hb != 1 else ''}")
    sum_parts.append(f"{n_hy} Hydrophobic Contact{'s' if n_hy != 1 else ''}")
    summary_text = "Interaction Summary: " + "  •  ".join(sum_parts)

    legend_handles = [
        Line2D([0], [0], color="#D55E00", lw=2.1, ls="--", label="Salt Bridge (≤ 4.0 Å)"),
        Line2D([0], [0], color="#009E73", lw=1.9, ls="--", label="H-Bond (≤ 3.5 Å)"),
        Line2D([0], [0], color="#64748B", lw=1.4, ls=":", label="Hydrophobic / VdW (≤ 4.5 Å)"),
        Patch(facecolor="#FEF3C7", edgecolor="#D97706", lw=1.6, label="★ UniProt Pin"),
        Patch(facecolor=WALL_PALETTES["upper"]["fill"], edgecolor=WALL_PALETTES["upper"]["edge"], lw=1.1,
              label="Upper Wall (real 3D SS)"),
        Patch(facecolor=WALL_PALETTES["lower"]["fill"], edgecolor=WALL_PALETTES["lower"]["edge"], lw=1.1,
              label="Lower Wall (real 3D SS)"),
        Patch(facecolor="#4B86B4" if binder_mode == "peptide" else "#009E73", edgecolor="#1E293B", lw=1.0,
              label="Peptide Ligand (N→C)" if binder_mode == "peptide" else "Small-Molecule Ligand"),
    ]
    ax_foot.legend(
        handles=legend_handles, loc="center left", bbox_to_anchor=(0.0, 0.42),
        ncol=7, frameon=False, fontsize=6.8, handlelength=1.8, columnspacing=0.95,
    )
    ax_foot.text(0.998, 0.42, summary_text, fontsize=7.3, fontweight="bold", color="#1E293B", ha="right", va="center")

    fig.savefig(out, dpi=300, facecolor="#F8FAFC", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out


def _pml_path(p: str | Path) -> str:
    s = Path(p).resolve().as_posix()
    return f'"{s}"' if (" " in s or "," in s) else s


def write_pymol_render_script(
    complex_pdb: str | Path,
    out_pml: str | Path,
    global_png: str | Path,
    closeup_png: str | Path,
    session_pse: str | Path,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
    ref_ligand_pdb: str | Path | None = None,
    ref_complex_pdb: str | Path | None = None,
    interactions: dict[str, Any] | None = None,
    uniprot_pin_resnums: list[int] | set[int] | None = None,
) -> Path:
    """Write a self-contained headless PyMOL `.pml` script for global + atomic close-up rendering."""
    c_path = _pml_path(complex_pdb)
    g_png = _pml_path(global_png)
    z_png = _pml_path(closeup_png)
    pse = _pml_path(session_pse)
    pml_path = Path(out_pml).resolve()
    pml_path.parent.mkdir(parents=True, exist_ok=True)

    rec_ch_expr = " or ".join(f"chain {c}" for c in receptor_chains) if receptor_chains else "chain A"
    rec_sel = f"(docked and ({rec_ch_expr}) and polymer.protein)"
    is_peptide = bool(binder_chains)
    if is_peptide:
        b_ch_expr = " or ".join(f"chain {c}" for c in (binder_chains or ["B"]))
        binder_sel = f"(docked and ({b_ch_expr}))"
    elif ligand_resname:
        binder_sel = f"(docked and hetatm and resn {ligand_resname.upper()})"
    else:
        binder_sel = "(docked and not polymer.protein and not solvent)"

    inter_list = (interactions or {}).get("interactions", [])
    polar_pairs = (interactions or {}).get("polar_pairs", [])
    pin_set = {int(x) for x in (uniprot_pin_resnums or [])}
    pin_expr = "+".join(str(r) for r in sorted(pin_set))

    top_pocket = [it for it in inter_list if float(it["min_dist_a"]) <= 4.2][:10]
    if not top_pocket:
        top_pocket = inter_list[:8]

    pocket_terms = [f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in top_pocket]
    pocket_sel_expr = f"docked and ({' or '.join(pocket_terms)})" if pocket_terms else f"byres ({rec_sel} within 4.0 of {binder_sel})"

    lines: list[str] = [
        "# Auto-generated by biobind-dock.visualize3d",
        "reinitialize",
        "bg_color white",
        "set ray_opaque_background, 1",
        "set ray_trace_mode, 1",
        "set ray_shadows, 0",
        "set antialias, 2",
        "set ambient, 0.45",
        "set specular, 0.25",
        "set cartoon_fancy_helices, 1",
        "set cartoon_smooth_loops, 1",
        "set depth_cue, 0",
        "set two_sided_lighting, 1",
        "set label_font_id, 7",
        "set label_size, 13",
        "set label_color, black",
        "set label_bg_color, white",
        "set label_bg_transparency, 0.08",
        "set label_outline_color, white",
        "set label_distance_digits, 1",
        # Float labels toward the camera and draw leader lines so residue names
        # never sit on top of the sticks or on each other.
        "set label_position, (0, 0, 3.0)",
        "set label_connector, 1",
        "set label_connector_color, gray60",
        "set label_connector_width, 1",
        "set_color bb_emerald, [0.00, 0.62, 0.45]",
        "set_color bb_gold,    [0.90, 0.62, 0.00]",
        "set_color bb_sky,     [0.34, 0.71, 0.91]",
        "set_color bb_orange,  [0.84, 0.37, 0.00]",
        "set_color bb_silver,  [0.62, 0.66, 0.72]",
        f"load {c_path}, docked",
        "remove solvent",
        f"select rec_sel, {rec_sel}",
        f"select binder_sel, {binder_sel}",
        f"select pocket_sel, {pocket_sel_expr}",
        "hide everything, all",
        "show cartoon, rec_sel",
        "color gray85, rec_sel",
        "show surface, rec_sel",
        "set surface_color, white, rec_sel",
        "set transparency, 0.72, rec_sel",
    ]
    if pin_expr:
        lines.extend(
            [
                f"select uniprot_pins, rec_sel and resi {pin_expr}",
                "show sticks, uniprot_pins",
                "set stick_radius, 0.16, uniprot_pins",
                "color bb_gold, uniprot_pins and elem C",
                'util.cnc("uniprot_pins")',
            ]
        )

    if is_peptide:
        lines.extend(
            [
                "show cartoon, binder_sel",
                "show sticks, binder_sel",
                "set stick_radius, 0.17, binder_sel",
                "color bb_emerald, binder_sel",
                'util.cnc("binder_sel")',
            ]
        )
    else:
        lines.extend(
            [
                "show sticks, binder_sel",
                "set stick_radius, 0.24, binder_sel",
                "color bb_emerald, binder_sel and elem C",
                'util.cnc("binder_sel")',
            ]
        )

    lines.extend(
        [
            "hide sticks, hydro",
            "orient rec_sel",
            "zoom rec_sel, 1.0",
            f"png {g_png}, width=1400, height=1100, dpi=300, ray=1",
            "",
            "# ---- Panel (b): Atomic Close-Up + Crystal Reference Overlay ----",
            "hide surface, rec_sel",
            "set cartoon_transparency, 0.68, rec_sel",
        ]
    )
    if pin_expr:
        lines.append("hide sticks, uniprot_pins")

    if ref_ligand_pdb and Path(ref_ligand_pdb).is_file():
        rl_path = _pml_path(ref_ligand_pdb)
        lines.extend(
            [
                f"load {rl_path}, ref_lig",
                "show sticks, ref_lig",
                "set stick_radius, 0.14, ref_lig",
                "set stick_transparency, 0.35, ref_lig",
                "color bb_silver, ref_lig and elem C",
                'util.cnc("ref_lig")',
            ]
        )
    elif ref_complex_pdb and Path(ref_complex_pdb).is_file() and is_peptide:
        rc_path = _pml_path(ref_complex_pdb)
        first_rec_ch = receptor_chains[0] if receptor_chains else "A"
        b_ch_ref = " or ".join(f"chain {c}" for c in (binder_chains or ["B"]))
        lines.extend(
            [
                f"load {rc_path}, ref_cplx",
                "remove solvent",
                f"align (ref_cplx and chain {first_rec_ch} and name CA), (docked and chain {first_rec_ch} and name CA)",
                "hide everything, ref_cplx",
                f"select ref_binder, ref_cplx and ({b_ch_ref})",
                "show cartoon, ref_binder",
                "set cartoon_transparency, 0.35, ref_binder",
                "color bb_silver, ref_binder",
            ]
        )

    pin_pocket = [it for it in top_pocket if it["is_uniprot_pin"]]
    nonpin_pocket = [it for it in top_pocket if not it["is_uniprot_pin"]]
    lines.append("show sticks, pocket_sel")
    lines.append("set stick_radius, 0.15, pocket_sel")
    if nonpin_pocket:
        np_expr = " or ".join(f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in nonpin_pocket)
        lines.append(f"color bb_sky, (docked and ({np_expr})) and elem C")
    if pin_pocket:
        pp_expr = " or ".join(f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in pin_pocket)
        lines.append(f"color bb_gold, (docked and ({pp_expr})) and elem C")
    lines.append('util.cnc("pocket_sel")')
    lines.append("hide sticks, hydro")

    if polar_pairs:
        for k, p in enumerate(polar_pairs[:8], start=1):
            b_sel = (
                f"binder_sel and chain {p['binder_chain']} and resi {p['binder_resnum']} and name {p['binder_atom']}"
                if is_peptide
                else f"binder_sel and name {p['binder_atom']}"
            )
            r_sel = f"docked and chain {p['rec_chain']} and resi {p['rec_resnum']}{p['rec_icode']} and name {p['rec_atom']}"
            lines.append(f"distance d_{k}, ({b_sel}), ({r_sel})")
        lines.extend(
            [
                "set dash_color, bb_orange",
                "set dash_gap, 0.32",
                "set dash_radius, 0.065",
            ]
        )
    else:
        lines.extend(
            [
                "distance polar_contacts, binder_sel, pocket_sel, cutoff=3.5, mode=2",
                "set dash_color, bb_orange",
                "set dash_gap, 0.32",
                "set dash_radius, 0.065",
            ]
        )

    label_items = (pin_pocket + nonpin_pocket)[:6]
    if label_items:
        lbl_expr = " or ".join(f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in label_items)
        lines.append(f"select pocket_ca, docked and ({lbl_expr}) and name CA")
        lines.append('label pocket_ca, "%s%s" % (resn.capitalize(), resi)')

    lines.extend(
        [
            "orient binder_sel | pocket_sel",
            "zoom binder_sel | pocket_sel, 3.8",
            f"png {z_png}, width=1600, height=1100, dpi=300, ray=1",
            f"save {pse}",
            "quit",
        ]
    )
    pml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pml_path


def _write_pymol_python_driver(
    complex_pdb: str | Path,
    out_py: str | Path,
    global_png: str | Path,
    closeup_png: str | Path,
    session_pse: str | Path,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
    ref_ligand_pdb: str | Path | None = None,
    ref_complex_pdb: str | Path | None = None,
    interactions: dict[str, Any] | None = None,
    uniprot_pin_resnums: list[int] | set[int] | None = None,
) -> Path:
    """Write a pure-Python PyMOL driver (immune to `.pml` quoting issues on headless Linux)."""
    py_path = Path(out_py).resolve()
    py_path.parent.mkdir(parents=True, exist_ok=True)
    rec_ch_expr = " or ".join(f"chain {c}" for c in receptor_chains) if receptor_chains else "chain A"
    rec_sel = f"(docked and ({rec_ch_expr}) and polymer.protein)"
    is_peptide = bool(binder_chains)
    if is_peptide:
        b_ch_expr = " or ".join(f"chain {c}" for c in (binder_chains or ["B"]))
        binder_sel = f"(docked and ({b_ch_expr}))"
    elif ligand_resname:
        binder_sel = f"(docked and hetatm and resn {ligand_resname.upper()})"
    else:
        binder_sel = "(docked and not polymer.protein and not solvent)"

    inter_list = (interactions or {}).get("interactions", [])
    polar_pairs = (interactions or {}).get("polar_pairs", [])
    pin_set = {int(x) for x in (uniprot_pin_resnums or [])}
    pin_expr = "+".join(str(r) for r in sorted(pin_set))

    top_pocket = [it for it in inter_list if float(it["min_dist_a"]) <= 4.2][:10] or inter_list[:8]
    pocket_terms = [f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in top_pocket]
    pocket_sel_expr = f"docked and ({' or '.join(pocket_terms)})" if pocket_terms else f"byres ({rec_sel} within 4.0 of {binder_sel})"
    pin_pocket = [it for it in top_pocket if it["is_uniprot_pin"]]
    nonpin_pocket = [it for it in top_pocket if not it["is_uniprot_pin"]]
    label_items = (pin_pocket + nonpin_pocket)[:6]

    payload = {
        "complex_pdb": Path(complex_pdb).resolve().as_posix(),
        "global_png": Path(global_png).resolve().as_posix(),
        "closeup_png": Path(closeup_png).resolve().as_posix(),
        "session_pse": Path(session_pse).resolve().as_posix(),
        "rec_sel": rec_sel,
        "binder_sel": binder_sel,
        "pocket_sel": pocket_sel_expr,
        "is_peptide": is_peptide,
        "pin_expr": pin_expr,
        "ref_ligand_pdb": Path(ref_ligand_pdb).resolve().as_posix() if ref_ligand_pdb and Path(ref_ligand_pdb).is_file() else None,
        "ref_complex_pdb": Path(ref_complex_pdb).resolve().as_posix() if ref_complex_pdb and Path(ref_complex_pdb).is_file() else None,
        "first_rec_ch": receptor_chains[0] if receptor_chains else "A",
        "b_ch_ref": " or ".join(f"chain {c}" for c in (binder_chains or ["B"])),
        "nonpin_expr": " or ".join(f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in nonpin_pocket),
        "pin_expr_pocket": " or ".join(f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in pin_pocket),
        "label_expr": " or ".join(f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in label_items),
        "polar_pairs": polar_pairs[:8],
    }

    script = (
        "import pymol\n"
        'pymol.finish_launching(["pymol", "-cq"])\n'
        "from pymol import cmd, util\n\n"
        f"CFG = {payload!r}\n\n"
        'cmd.reinitialize()\n'
        'cmd.bg_color("white")\n'
        'cmd.set("ray_opaque_background", 1)\n'
        'cmd.set("ray_trace_mode", 1)\n'
        'cmd.set("ray_shadows", 0)\n'
        'cmd.set("antialias", 2)\n'
        'cmd.set("ambient", 0.45)\n'
        'cmd.set("specular", 0.25)\n'
        'cmd.set("cartoon_fancy_helices", 1)\n'
        'cmd.set("cartoon_smooth_loops", 1)\n'
        'cmd.set("depth_cue", 0)\n'
        'cmd.set("two_sided_lighting", 1)\n'
        'cmd.set("label_font_id", 7)\n'
        'cmd.set("label_size", 13)\n'
        'cmd.set("label_color", "black")\n'
        'cmd.set("label_bg_color", "white")\n'
        'cmd.set("label_bg_transparency", 0.08)\n'
        '# Float labels toward the camera with leader lines (newer PyMOL only).\n'
        'for _k, _v in (("label_outline_color", "white"), ("label_distance_digits", 1),\n'
        '               ("label_position", "(0, 0, 3.0)"), ("label_connector", 1),\n'
        '               ("label_connector_color", "gray60"), ("label_connector_width", 1)):\n'
        '    try:\n'
        '        cmd.set(_k, _v)\n'
        '    except Exception:\n'
        '        pass\n'
        'cmd.set_color("bb_emerald", [0.00, 0.62, 0.45])\n'
        'cmd.set_color("bb_gold",    [0.90, 0.62, 0.00])\n'
        'cmd.set_color("bb_sky",     [0.34, 0.71, 0.91])\n'
        'cmd.set_color("bb_orange",  [0.84, 0.37, 0.00])\n'
        'cmd.set_color("bb_silver",  [0.62, 0.66, 0.72])\n'
        'cmd.load(CFG["complex_pdb"], "docked")\n'
        'if cmd.count_atoms("docked") == 0:\n'
        '    cmd.quit()\n'
        '    raise SystemExit("Loaded 0 atoms from docked complex PDB")\n'
        'cmd.remove("solvent")\n'
        'cmd.select("rec_sel", CFG["rec_sel"])\n'
        'cmd.select("binder_sel", CFG["binder_sel"])\n'
        'cmd.select("pocket_sel", CFG["pocket_sel"])\n'
        'cmd.hide("everything", "all")\n'
        'cmd.show("cartoon", "rec_sel")\n'
        'cmd.color("gray85", "rec_sel")\n'
        'cmd.show("surface", "rec_sel")\n'
        'cmd.set("surface_color", "white", "rec_sel")\n'
        'cmd.set("transparency", 0.72, "rec_sel")\n'
        'if CFG["pin_expr"]:\n'
        '    cmd.select("uniprot_pins", f\'rec_sel and resi {CFG["pin_expr"]}\')\n'
        '    cmd.show("sticks", "uniprot_pins")\n'
        '    cmd.set("stick_radius", 0.16, "uniprot_pins")\n'
        '    cmd.color("bb_gold", "uniprot_pins and elem C")\n'
        '    util.cnc("uniprot_pins")\n'
        'if CFG["is_peptide"]:\n'
        '    cmd.show("cartoon", "binder_sel")\n'
        '    cmd.show("sticks", "binder_sel")\n'
        '    cmd.set("stick_radius", 0.17, "binder_sel")\n'
        '    cmd.color("bb_emerald", "binder_sel")\n'
        '    util.cnc("binder_sel")\n'
        'else:\n'
        '    cmd.show("sticks", "binder_sel")\n'
        '    cmd.set("stick_radius", 0.24, "binder_sel")\n'
        '    cmd.color("bb_emerald", "binder_sel and elem C")\n'
        '    util.cnc("binder_sel")\n'
        'cmd.hide("sticks", "hydro")\n'
        'cmd.orient("rec_sel")\n'
        'cmd.zoom("rec_sel", 1.0)\n'
        'cmd.png(CFG["global_png"], width=1400, height=1100, dpi=300, ray=1)\n'
        'cmd.hide("surface", "rec_sel")\n'
        'cmd.set("cartoon_transparency", 0.68, "rec_sel")\n'
        'if CFG["pin_expr"]:\n'
        '    cmd.hide("sticks", "uniprot_pins")\n'
        'if CFG["ref_ligand_pdb"]:\n'
        '    cmd.load(CFG["ref_ligand_pdb"], "ref_lig")\n'
        '    cmd.show("sticks", "ref_lig")\n'
        '    cmd.set("stick_radius", 0.14, "ref_lig")\n'
        '    cmd.set("stick_transparency", 0.35, "ref_lig")\n'
        '    cmd.color("bb_silver", "ref_lig and elem C")\n'
        '    util.cnc("ref_lig")\n'
        'elif CFG["ref_complex_pdb"] and CFG["is_peptide"]:\n'
        '    cmd.load(CFG["ref_complex_pdb"], "ref_cplx")\n'
        '    cmd.remove("solvent")\n'
        '    cmd.align(f\'(ref_cplx and chain {CFG["first_rec_ch"]} and name CA)\', f\'(docked and chain {CFG["first_rec_ch"]} and name CA)\')\n'
        '    cmd.hide("everything", "ref_cplx")\n'
        '    cmd.select("ref_binder", f\'ref_cplx and ({CFG["b_ch_ref"]})\')\n'
        '    cmd.show("cartoon", "ref_binder")\n'
        '    cmd.set("cartoon_transparency", 0.35, "ref_binder")\n'
        '    cmd.color("bb_silver", "ref_binder")\n'
        'cmd.show("sticks", "pocket_sel")\n'
        'cmd.set("stick_radius", 0.15, "pocket_sel")\n'
        'if CFG["nonpin_expr"]:\n'
        '    cmd.color("bb_sky", f\'(docked and ({CFG["nonpin_expr"]})) and elem C\')\n'
        'if CFG["pin_expr_pocket"]:\n'
        '    cmd.color("bb_gold", f\'(docked and ({CFG["pin_expr_pocket"]})) and elem C\')\n'
        'util.cnc("pocket_sel")\n'
        'cmd.hide("sticks", "hydro")\n'
        'if CFG["polar_pairs"]:\n'
        '    for k, p in enumerate(CFG["polar_pairs"], start=1):\n'
        '        if CFG["is_peptide"]:\n'
        '            bs = f\'binder_sel and chain {p["binder_chain"]} and resi {p["binder_resnum"]} and name {p["binder_atom"]}\'\n'
        '        else:\n'
        '            bs = f\'binder_sel and name {p["binder_atom"]}\'\n'
        '        rs = f\'docked and chain {p["rec_chain"]} and resi {p["rec_resnum"]}{p["rec_icode"]} and name {p["rec_atom"]}\'\n'
        '        cmd.distance(f"d_{k}", f"({bs})", f"({rs})")\n'
        'else:\n'
        '    cmd.distance("polar_contacts", "binder_sel", "pocket_sel", cutoff=3.5, mode=2)\n'
        'cmd.set("dash_color", "bb_orange")\n'
        'cmd.set("dash_gap", 0.32)\n'
        'cmd.set("dash_radius", 0.065)\n'
        'if CFG["label_expr"]:\n'
        '    cmd.select("pocket_ca", f\'docked and ({CFG["label_expr"]}) and name CA\')\n'
        '    cmd.label("pocket_ca", \'"%s%s" % (resn.capitalize(), resi)\')\n'
        'cmd.orient("binder_sel | pocket_sel")\n'
        'cmd.zoom("binder_sel | pocket_sel", 3.8)\n'
        'cmd.png(CFG["closeup_png"], width=1600, height=1100, dpi=300, ray=1)\n'
        'cmd.save(CFG["session_pse"])\n'
        'cmd.quit()\n'
    )
    py_path.write_text(script, encoding="utf-8")
    return py_path


def _render_matplotlib_3d_fallback(
    interactions: dict[str, Any],
    out_png: Path,
    job_name: str,
    subtitle: str | None = None,
) -> Path:
    """Pure-Python 3D binding-pocket fallback render used when PyMOL is unavailable."""
    fig = plt.figure(figsize=(11.6, 5.4), facecolor="white")
    ax_g = fig.add_subplot(1, 2, 1, projection="3d")
    ax_z = fig.add_subplot(1, 2, 2, projection="3d")

    rec_res = interactions.get("receptor_residues", [])
    bind_atoms = interactions.get("binder_atoms", [])
    inter_list = interactions.get("interactions", [])[:10]
    polar_pairs = interactions.get("polar_pairs", [])[:8]

    ca_pts = np.asarray([r["ca_xyz"] for r in rec_res], dtype=np.float64) if rec_res else np.empty((0, 3))
    b_pts = np.asarray([a["xyz"] for a in bind_atoms], dtype=np.float64) if bind_atoms else np.empty((0, 3))

    if ca_pts.size > 0:
        ax_g.plot(ca_pts[:, 0], ca_pts[:, 1], ca_pts[:, 2], color="#CBD5E1", lw=1.6, alpha=0.8)
    pin_pts = np.asarray([it["ca_xyz"] for it in inter_list if it["is_uniprot_pin"]], dtype=np.float64) if any(it["is_uniprot_pin"] for it in inter_list) else np.empty((0, 3))
    if pin_pts.size > 0:
        ax_g.scatter(pin_pts[:, 0], pin_pts[:, 1], pin_pts[:, 2], s=75, color="#E69F00", edgecolor="#1E293B", lw=0.6)
    if b_pts.size > 0:
        ax_g.scatter(b_pts[:, 0], b_pts[:, 1], b_pts[:, 2], s=48, color="#009E73", edgecolor="#0F172A", lw=0.5)
    ax_g.set_title("(a) Global Binding Cavity & UniProt Site", fontsize=10.5, fontweight="bold", pad=8)

    # Panel (b) zoomed pocket
    for i, j in interactions.get("binder_bonds", []):
        p1, p2 = bind_atoms[i]["xyz"], bind_atoms[j]["xyz"]
        ax_z.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#009E73", lw=2.8)
    if b_pts.size > 0:
        ax_z.scatter(b_pts[:, 0], b_pts[:, 1], b_pts[:, 2], s=55, color="#009E73", edgecolor="white", lw=0.6)

    for it in inter_list:
        c = it["ca_xyz"]
        p = it["centroid"]
        col = "#E69F00" if it["is_uniprot_pin"] else "#56B4E9"
        ax_z.plot([c[0], p[0]], [c[1], p[1]], [c[2], p[2]], color=col, lw=2.0)
        ax_z.scatter([p[0]], [p[1]], [p[2]], s=36, color=col, edgecolor="#1E293B", lw=0.5)
        ax_z.text(p[0], p[1], p[2], f" {it['label']}", fontsize=7.0, color="#0F172A")

    atom_lookup = {a["name"]: a["xyz"] for a in bind_atoms}
    rec_lookup = {(r["chain"], r["resnum"]): {a["name"]: a["xyz"] for a in r["atoms"]} for r in rec_res}
    for pp in polar_pairs:
        bp = bind_atoms[int(pp["binder_atom_idx"])]["xyz"] if int(pp["binder_atom_idx"]) < len(bind_atoms) else atom_lookup.get(pp["binder_atom"])
        rp = rec_lookup.get((pp["rec_chain"], pp["rec_resnum"]), {}).get(pp["rec_atom"])
        if bp is not None and rp is not None:
            ax_z.plot([bp[0], rp[0]], [bp[1], rp[1]], [bp[2], rp[2]], linestyle="--", color="#D55E00", lw=1.6)

    if b_pts.size > 0:
        ctr = b_pts.mean(axis=0)
        span = 6.5
        ax_z.set_xlim(ctr[0] - span, ctr[0] + span)
        ax_z.set_ylim(ctr[1] - span, ctr[1] + span)
        ax_z.set_zlim(ctr[2] - span, ctr[2] + span)
    ax_z.set_title("(b) Atomic Close-Up & Polar Contacts", fontsize=10.5, fontweight="bold", pad=8)

    for ax in (ax_g, ax_z):
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.set_xlabel("X (Å)", fontsize=8)
        ax.set_ylabel("Y (Å)", fontsize=8)
        ax.set_zlabel("Z (Å)", fontsize=8)
        ax.tick_params(labelsize=7)

    sup = f"{job_name} | 3D Binding Pocket Overview"
    if subtitle:
        sup = f"{sup}\n{subtitle}"
    fig.suptitle(sup, fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_png


def render_pymol_binding_site(
    complex_pdb: str | Path,
    out_dir: str | Path,
    job_name: str,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
    ref_ligand_pdb: str | Path | None = None,
    ref_complex_pdb: str | Path | None = None,
    uniprot_pin_resnums: list[int] | set[int] | None = None,
    uniprot_pin_seq_indices: list[int] | set[int] | None = None,
    subtitle: str | None = None,
    stem: str | None = None,
) -> dict[str, Any]:
    """Generate a 2-panel 300-DPI ray-traced PyMOL binding-site figure (+ `.pml` / `.pse` session)."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    base = stem or f"{job_name}_3d_binding_site"
    composite_png = odir / f"{base}.png"
    global_png = odir / f"{base}_panel_global.png"
    closeup_png = odir / f"{base}_panel_closeup.png"
    pml_path = odir / f"{job_name}_render_pocket.pml"
    py_driver = odir / f"{job_name}_render_pocket.py"
    pse_path = odir / f"{job_name}_binding_site.pse"

    interactions = analyze_atomic_interactions(
        complex_pdb,
        receptor_chains=receptor_chains,
        binder_chains=binder_chains,
        ligand_resname=ligand_resname,
        uniprot_pin_resnums=uniprot_pin_resnums,
        uniprot_pin_seq_indices=uniprot_pin_seq_indices,
    )
    write_pymol_render_script(
        complex_pdb=complex_pdb,
        out_pml=pml_path,
        global_png=global_png,
        closeup_png=closeup_png,
        session_pse=pse_path,
        receptor_chains=receptor_chains,
        binder_chains=binder_chains,
        ligand_resname=ligand_resname,
        ref_ligand_pdb=ref_ligand_pdb,
        ref_complex_pdb=ref_complex_pdb,
        interactions=interactions,
        uniprot_pin_resnums=uniprot_pin_resnums,
    )
    _write_pymol_python_driver(
        complex_pdb=complex_pdb,
        out_py=py_driver,
        global_png=global_png,
        closeup_png=closeup_png,
        session_pse=pse_path,
        receptor_chains=receptor_chains,
        binder_chains=binder_chains,
        ligand_resname=ligand_resname,
        ref_ligand_pdb=ref_ligand_pdb,
        ref_complex_pdb=ref_complex_pdb,
        interactions=interactions,
        uniprot_pin_resnums=uniprot_pin_resnums,
    )

    def _pngs_ready() -> bool:
        return (
            global_png.is_file()
            and global_png.stat().st_size > 5000
            and closeup_png.is_file()
            and closeup_png.stat().st_size > 5000
        )

    pymol_bin = shutil.which("pymol")
    pymol_stderr = ""
    if pymol_bin is not None:
        env = os.environ.copy()
        env.pop("PYOPENGL_PLATFORM", None)
        diag_parts: list[str] = []
        env_py = Path(pymol_bin).resolve().parent / "python"
        attempts: list[list[str]] = []
        if env_py.is_file():
            attempts.append([str(env_py), str(py_driver)])
        attempts.append([pymol_bin, "-cq", str(pml_path)])

        for cmd_list in attempts:
            try:
                proc = subprocess.run(
                    cmd_list,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if _pngs_ready():
                    break
                combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                if combined:
                    diag_parts.append(f"[{Path(cmd_list[0]).name} rc={proc.returncode}] {combined[-600:]}")
            except Exception as exc:
                diag_parts.append(f"[{Path(cmd_list[0]).name} exc] {exc}")
        if not _pngs_ready() and diag_parts:
            pymol_stderr = " | ".join(diag_parts)[-1000:]

    if _pngs_ready():
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.8), facecolor="white")
        ax_l.imshow(plt.imread(str(global_png)))
        ax_l.set_title("(a) Global Binding Cavity & UniProt Site", fontsize=11.0, fontweight="bold", pad=8)
        ax_l.axis("off")

        ax_r.imshow(plt.imread(str(closeup_png)))
        ax_r.set_title("(b) Atomic Pose Overlay & Polar Contacts", fontsize=11.0, fontweight="bold", pad=8)
        ax_r.axis("off")

        legend_handles = [
            Patch(facecolor="#009E73", edgecolor="#0F172A", lw=0.6, label="Docked / Co-Folded Pose"),
            Patch(facecolor="#9EA8B8", edgecolor="#475569", lw=0.6, label="Crystal Reference Overlay"),
            Patch(facecolor="#E69F00", edgecolor="#78350F", lw=0.6, label="UniProt Functional Pin"),
            Patch(facecolor="#56B4E9", edgecolor="#0369A1", lw=0.6, label="Pocket Residue"),
            Line2D([0], [0], color="#D55E00", lw=2.0, ls="--", label="Polar Contact (Å)"),
        ]
        sup = f"{job_name} | 3D Ray-Traced Binding Pocket & Atomic Overlay"
        if subtitle:
            sup = f"{sup}\n{subtitle}"
        fig.suptitle(sup, fontsize=12.6, fontweight="bold", y=0.99)
        fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=False, fontsize=8.4, bbox_to_anchor=(0.5, 0.01))
        fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.92))
        fig.savefig(composite_png, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        return {
            "png": composite_png,
            "pml": pml_path,
            "pse": pse_path if pse_path.is_file() else None,
            "renderer": "pymol_raytraced",
            "n_polar_contacts": len(interactions.get("polar_pairs", [])),
        }

    _render_matplotlib_3d_fallback(interactions, composite_png, job_name, subtitle=subtitle)
    out_info: dict[str, Any] = {
        "png": composite_png,
        "pml": pml_path,
        "pse": None,
        "renderer": "matplotlib_3d_fallback",
        "n_polar_contacts": len(interactions.get("polar_pairs", [])),
    }
    if pymol_stderr:
        out_info["pymol_stderr"] = pymol_stderr
    return out_info


def write_interactive_3dmol_html(
    complex_pdb: str | Path,
    out_html: str | Path,
    job_name: str,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
    ref_ligand_pdb: str | Path | None = None,
    uniprot_pin_resnums: list[int] | set[int] | None = None,
    subtitle: str | None = None,
) -> Path:
    """Write a compact self-contained HTML viewer powered by 3Dmol.js."""
    pdb_text = Path(complex_pdb).read_text(encoding="utf-8", errors="replace")
    ref_text = (
        Path(ref_ligand_pdb).read_text(encoding="utf-8", errors="replace")
        if ref_ligand_pdb and Path(ref_ligand_pdb).is_file()
        else ""
    )
    pin_list = sorted({int(x) for x in (uniprot_pin_resnums or [])})
    is_peptide = bool(binder_chains)
    rec_sel = {"chain": receptor_chains[0] if receptor_chains else "A"}
    if is_peptide:
        bind_sel = {"chain": binder_chains[0]}
    elif ligand_resname:
        bind_sel = {"resn": ligand_resname.upper()}
    else:
        bind_sel = {"hetflag": True}

    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub_html = f"<div style='color:#475569;font-size:13px;margin-top:2px;'>{subtitle}</div>" if subtitle else ""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{job_name} | Interactive 3D Binding Site</title>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
</head>
<body style="margin:0;padding:12px;font-family:system-ui,-apple-system,sans-serif;background:#ffffff;color:#0f172a;">
  <div style="margin-bottom:8px;">
    <strong style="font-size:15px;">{job_name} — Interactive 3D Binding Site</strong>
    {sub_html}
  </div>
  <div id="viewer" style="width:100%;height:520px;position:relative;border:1px solid #cbd5e1;border-radius:8px;"></div>
  <script>
    const viewer = $3Dmol.createViewer("viewer", {{ backgroundColor: "white" }});
    const pdbData = {json.dumps(pdb_text)};
    const refData = {json.dumps(ref_text)};
    const recSel = {json.dumps(rec_sel)};
    const bindSel = {json.dumps(bind_sel)};
    const pinRes = {json.dumps(pin_list)};
    const m = viewer.addModel(pdbData, "pdb");
    viewer.setStyle(recSel, {{ cartoon: {{ color: "#cbd5e1", opacity: 0.9 }} }});
    viewer.addSurface($3Dmol.SurfaceType.VDW, {{ opacity: 0.22, color: "white" }}, recSel);
    if (pinRes.length > 0) {{
      viewer.addStyle({{ chain: recSel.chain, resi: pinRes }}, {{ stick: {{ colorscheme: "yellowCarbon", radius: 0.16 }} }});
    }}
    viewer.setStyle(bindSel, {{ stick: {{ colorscheme: "greenCarbon", radius: 0.24 }}, cartoon: {{ color: "#009E73" }} }});
    if (refData) {{
      const rm = viewer.addModel(refData, "pdb");
      viewer.setStyle({{ model: rm }}, {{ stick: {{ color: "#94a3b8", radius: 0.13, opacity: 0.75 }} }});
    }}
    viewer.zoomTo(bindSel, 600);
    viewer.render();
  </script>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")
    return out
