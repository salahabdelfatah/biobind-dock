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
from matplotlib.patches import Circle, FancyBboxPatch, Patch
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
                    "ca_xyz": None,
                }
            rec_map[key]["atoms"].append(atom_rec)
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
                    "ca_xyz": None,
                }
            bind_res_map[key]["atoms"].append(atom_rec)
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

    interactions: list[dict[str, Any]] = []
    polar_pairs: list[dict[str, Any]] = []

    if not rec_res or not bind_atoms:
        return {
            **parsed,
            "interactions": interactions,
            "polar_pairs": polar_pairs,
        }

    bind_xyz = np.asarray([a["xyz"] for a in bind_atoms], dtype=np.float64)

    for rr in rec_res:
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

        interactions.append(
            {
                "canonical_id": rr["canonical_id"],
                "chain": rr["chain"],
                "resname": rr["resname"],
                "resnum": int(rr["resnum"]),
                "icode": rr["icode"],
                "seq_idx_1": int(rr["seq_idx_1"]),
                "label": _pretty_res(rr["resname"], int(rr["resnum"]), rr["icode"]),
                "centroid": rr["centroid"],
                "ca_xyz": rr["ca_xyz"],
                "min_dist_a": round(min_d, 2),
                "display_dist_a": best_pair_d,
                "kind": best_kind,
                "rec_atoms": best_rec_atoms,
                "best_binder_idx": best_binder_idx,
                "best_binder_atom_idx": best_binder_atom_idx,
                "is_uniprot_pin": is_pin,
                "polar_contacts": res_polar[:2],
            }
        )

    interactions.sort(key=lambda item: (KIND_PRIORITY[item["kind"]], not item["is_uniprot_pin"], item["min_dist_a"]))
    polar_pairs.sort(key=lambda item: (KIND_PRIORITY[item["kind"]], item["dist_a"]))

    return {
        **parsed,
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
) -> Path:
    """Render a 300-DPI LigPlot-style 2D atomic/residue binding interaction schematic."""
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

    fig, ax = plt.subplots(figsize=(10.5, 7.6), facecolor="white")
    ax.set_xlim(-6.2, 6.2)
    ax.set_ylim(-4.6, 4.7)
    ax.set_aspect("equal")
    ax.axis("off")

    inter = info["interactions"][: max(1, int(max_residues))]
    binder_mode = info["binder_mode"]
    bind_atoms = info["binder_atoms"]

    if not inter or not bind_atoms:
        ax.text(0.0, 0.0, "No receptor–binder contacts detected within 4.5 Å.", ha="center", va="center", fontsize=12, color="#475569")
        fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        return out

    # Track 2D anchor points for connector lines
    atom_xy: dict[int, tuple[float, float]] = {}
    res_xy: dict[int, tuple[float, float]] = {}
    badge_positions: dict[int, tuple[float, float]] = {}

    if binder_mode == "small_molecule":
        bcoords = np.asarray([a["xyz"] for a in bind_atoms], dtype=np.float64)
        b2d, lig_center, basis = _project_svd_2d(bcoords)
        radii = np.linalg.norm(b2d, axis=1)
        scale = 1.95 / max(float(np.max(radii)), 0.8)
        b2d_s = b2d * scale

        for i in range(len(bind_atoms)):
            atom_xy[i] = (float(b2d_s[i, 0]), float(b2d_s[i, 1]))

        # Compute outer receptor ring angles from projected residue centroids
        raw_angles: list[float] = []
        for item in inter:
            proj = (np.asarray(item["centroid"], dtype=np.float64) - lig_center) @ basis
            raw_angles.append(math.atan2(float(proj[1]), float(proj[0])))
        min_sep = (2.0 * math.pi) / max(len(inter), 8)
        sep_angles = _separate_angles(raw_angles, min_sep=min_sep * 0.95)
        rx, ry = 4.65, 3.35
        for idx, ang in enumerate(sep_angles):
            badge_positions[idx] = (rx * math.cos(ang), ry * math.sin(ang))

        # Draw connectors first (underneath ligand atoms and badges)
        for idx, item in enumerate(inter):
            bx_badge, by_badge = badge_positions[idx]
            pairs_to_draw = item["polar_contacts"][:2] if item["polar_contacts"] else []
            if pairs_to_draw:
                for k, p in enumerate(pairs_to_draw):
                    ax_p, ay_p = atom_xy[int(p["binder_atom_idx"])]
                    col = KIND_COLORS[p["kind"]]
                    lw = 2.1 if p["kind"] == "Salt Bridge" else 1.9
                    offset = (-0.18 + 0.36 * k) if len(pairs_to_draw) == 2 else 0.0
                    tx = bx_badge * 0.82 + offset * 0.35
                    ty = by_badge * 0.82
                    ax.plot([ax_p, tx], [ay_p, ty], linestyle="--", color=col, lw=lw, zorder=1)
                    frac = 0.48 + 0.14 * k
                    mx = ax_p + (tx - ax_p) * frac
                    my = ay_p + (ty - ay_p) * frac
                    ax.text(
                        mx, my, f"{p['dist_a']:.2f} Å",
                        fontsize=7.2, fontweight="bold", color=col, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=col, lw=0.6, alpha=0.95),
                        zorder=4,
                    )
            else:
                ax_p, ay_p = atom_xy[int(item["best_binder_atom_idx"])]
                tx, ty = bx_badge * 0.82, by_badge * 0.82
                ax.plot([ax_p, tx], [ay_p, ty], linestyle=":", color="#64748B", lw=1.25, zorder=1)
                mx = ax_p + (tx - ax_p) * 0.52
                my = ay_p + (ty - ay_p) * 0.52
                ax.text(
                    mx, my, f"{item['display_dist_a']:.1f} Å",
                    fontsize=6.8, color="#475569", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="#CBD5E1", lw=0.5, alpha=0.9),
                    zorder=3,
                )

        # Draw covalent ligand bonds & CPK atoms
        for i, j in info["binder_bonds"]:
            x1, y1 = atom_xy[i]
            x2, y2 = atom_xy[j]
            ax.plot([x1, x2], [y1, y2], color="#1E293B", lw=3.0, solid_capstyle="round", zorder=5)

        for i, ba in enumerate(bind_atoms):
            x, y = atom_xy[i]
            el = ba["elem"].upper()
            col = CPK_COLORS.get(el, "#334155")
            rad = 0.28 if el != "C" else 0.22
            circ = Circle((x, y), rad, facecolor=col, edgecolor="white", linewidth=1.2, zorder=6)
            ax.add_patch(circ)
            lbl = ba["name"] if el != "C" else el
            ax.text(
                x, y, lbl, color="white",
                fontsize=7.3 if el != "C" else 6.3, fontweight="bold",
                ha="center", va="center", zorder=7,
            )

    else:
        # Peptide / protein linear horizontal layout
        b_res = info["binder_residues"]
        n_pep = len(b_res)
        xs = np.linspace(-3.3, 3.3, n_pep) if n_pep > 1 else np.array([0.0])
        if n_pep > 1:
            ax.plot([float(xs[0]), float(xs[-1])], [0.0, 0.0], color="#475569", lw=2.6, zorder=3)
            ax.text(float(xs[0]) - 0.62, 0.0, "N", fontsize=8.5, fontweight="bold", color="#334155", ha="center", va="center")
            ax.text(float(xs[-1]) + 0.62, 0.0, "C", fontsize=8.5, fontweight="bold", color="#334155", ha="center", va="center")

        pill_w = min(0.95, 5.4 / max(n_pep, 1))
        for i, br in enumerate(b_res):
            px = float(xs[i])
            res_xy[i] = (px, 0.0)
            fc, ec = RES_CLASS_COLORS[_residue_class(br["resname"])]
            pill = FancyBboxPatch(
                (px - pill_w / 2.0, -0.38), pill_w, 0.76,
                boxstyle="round,pad=0.06,rounding_size=0.18",
                facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=5,
            )
            ax.add_patch(pill)
            ax.text(px, 0.07, br["resname"].capitalize(), fontsize=7.6, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=6)
            ax.text(px, -0.18, str(br["resnum"]), fontsize=6.8, color="#334155", ha="center", va="center", zorder=6)

        # Split receptor residues into top and bottom rows ordered left-to-right
        inter_sorted = sorted(inter, key=lambda item: float(res_xy.get(int(item["best_binder_idx"]), (0.0, 0.0))[0]))
        top_items = [item for k, item in enumerate(inter_sorted) if k % 2 == 0]
        bot_items = [item for k, item in enumerate(inter_sorted) if k % 2 == 1]

        top_xs = np.linspace(-4.6, 4.6, len(top_items)) if len(top_items) > 1 else np.array([0.0])
        bot_xs = np.linspace(-4.4, 4.4, len(bot_items)) if len(bot_items) > 1 else np.array([0.0])

        placed: list[tuple[dict[str, Any], float, float]] = []
        for tx, item in zip(top_xs, top_items):
            placed.append((item, float(tx), 2.65))
        for bx, item in zip(bot_xs, bot_items):
            placed.append((item, float(bx), -2.65))

        inter = [p[0] for p in placed]
        for idx, (item, rx_p, ry_p) in enumerate(placed):
            badge_positions[idx] = (rx_p, ry_p)
            bx_p, by_p = res_xy.get(int(item["best_binder_idx"]), (0.0, 0.0))
            sign = 1.0 if ry_p > 0 else -1.0
            sy = by_p + sign * 0.44
            ey = ry_p - sign * 0.48
            col = KIND_COLORS[item["kind"]]
            ls = "--" if item["kind"] in {"Salt Bridge", "H-Bond"} else ":"
            lw = 2.0 if item["kind"] == "Salt Bridge" else (1.8 if item["kind"] == "H-Bond" else 1.2)
            ax.plot([bx_p, rx_p], [sy, ey], linestyle=ls, color=col, lw=lw, zorder=2)
            mx = bx_p + (rx_p - bx_p) * 0.56
            my = sy + (ey - sy) * 0.56
            d_txt = f"{item['display_dist_a']:.2f} Å" if item["kind"] != "Hydrophobic / VdW" else f"{item['display_dist_a']:.1f} Å"
            ax.text(
                mx, my, d_txt,
                fontsize=6.8, fontweight="bold" if item["kind"] != "Hydrophobic / VdW" else "normal",
                color=col, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=col, lw=0.5, alpha=0.94),
                zorder=4,
            )

    # Draw outer receptor residue badges
    for idx, item in enumerate(inter):
        x, y = badge_positions[idx]
        is_pin = bool(item["is_uniprot_pin"])
        fc = "#FEF3C7" if is_pin else "#EFF6FF"
        ec = "#D97706" if is_pin else "#0072B2"
        lw = 2.2 if is_pin else 1.4
        bw, bh = 1.56, 0.78
        patch = FancyBboxPatch(
            (x - bw / 2.0, y - bh / 2.0), bw, bh,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=6,
        )
        ax.add_patch(patch)
        title_lbl = f"★ {item['label']}" if is_pin else item["label"]
        atom_sub = ", ".join(item["rec_atoms"][:2])
        ax.text(x, y + 0.14, title_lbl, fontsize=8.3, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=7)
        ax.text(x, y - 0.17, f"{item['kind'].split()[0]} · {atom_sub}", fontsize=6.6, color="#475569", ha="center", va="center", zorder=7)

    # Header & legend
    ax.text(0.0, 4.38, f"{job_name} | 2D Atomic & Residue Interaction Map", fontsize=13.5, fontweight="bold", color="#0F172A", ha="center", va="center")
    if subtitle:
        ax.text(0.0, 4.02, subtitle, fontsize=9.2, color="#475569", ha="center", va="center")

    legend_handles = [
        Line2D([0], [0], color="#D55E00", lw=2.1, ls="--", label="Salt Bridge (<= 4.0 Å)"),
        Line2D([0], [0], color="#009E73", lw=1.9, ls="--", label="H-Bond (<= 3.5 Å)"),
        Line2D([0], [0], color="#64748B", lw=1.3, ls=":", label="Hydrophobic / VdW (<= 4.5 Å)"),
        Patch(facecolor="#FEF3C7", edgecolor="#D97706", lw=1.8, label="★ UniProt Functional Pin"),
        Patch(facecolor="#EFF6FF", edgecolor="#0072B2", lw=1.3, label="Pocket Residue"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=5, frameon=False, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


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
    c_path = Path(complex_pdb).resolve().as_posix()
    g_png = Path(global_png).resolve().as_posix()
    z_png = Path(closeup_png).resolve().as_posix()
    pse = Path(session_pse).resolve().as_posix()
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
        "set label_size, 16",
        "set label_color, black",
        "set label_bg_color, white",
        "set label_bg_transparency, 0.20",
        "set_color bb_emerald, [0.00, 0.62, 0.45]",
        "set_color bb_gold,    [0.90, 0.62, 0.00]",
        "set_color bb_sky,     [0.34, 0.71, 0.91]",
        "set_color bb_orange,  [0.84, 0.37, 0.00]",
        "set_color bb_silver,  [0.62, 0.66, 0.72]",
        f'load "{c_path}", docked',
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
                "util.cnc uniprot_pins",
            ]
        )

    if is_peptide:
        lines.extend(
            [
                "show cartoon, binder_sel",
                "show sticks, binder_sel",
                "set stick_radius, 0.17, binder_sel",
                "color bb_emerald, binder_sel",
                "util.cnc binder_sel",
            ]
        )
    else:
        lines.extend(
            [
                "show sticks, binder_sel",
                "set stick_radius, 0.24, binder_sel",
                "color bb_emerald, binder_sel and elem C",
                "util.cnc binder_sel",
            ]
        )

    lines.extend(
        [
            "hide sticks, hydro",
            "orient rec_sel",
            "zoom rec_sel, 2.0",
            f'png "{g_png}", width=1400, height=1100, dpi=300, ray=1',
            "",
            "# ---- Panel (b): Atomic Close-Up + Crystal Reference Overlay ----",
            "hide surface, rec_sel",
            "set cartoon_transparency, 0.68, rec_sel",
        ]
    )
    if pin_expr:
        lines.append("hide sticks, uniprot_pins")

    if ref_ligand_pdb and Path(ref_ligand_pdb).is_file():
        rl_path = Path(ref_ligand_pdb).resolve().as_posix()
        lines.extend(
            [
                f'load "{rl_path}", ref_lig',
                "show sticks, ref_lig",
                "set stick_radius, 0.14, ref_lig",
                "set stick_transparency, 0.35, ref_lig",
                "color bb_silver, ref_lig and elem C",
                "util.cnc ref_lig",
            ]
        )
    elif ref_complex_pdb and Path(ref_complex_pdb).is_file() and is_peptide:
        rc_path = Path(ref_complex_pdb).resolve().as_posix()
        first_rec_ch = receptor_chains[0] if receptor_chains else "A"
        b_ch_ref = " or ".join(f"chain {c}" for c in (binder_chains or ["B"]))
        lines.extend(
            [
                f'load "{rc_path}", ref_cplx',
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
    lines.append("util.cnc pocket_sel")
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

    label_items = (pin_pocket + nonpin_pocket)[:7]
    if label_items:
        lbl_expr = " or ".join(f"(chain {it['chain']} and resi {it['resnum']}{it['icode']})" for it in label_items)
        lines.append(f"select pocket_ca, docked and ({lbl_expr}) and name CA")
        lines.append('label pocket_ca, "%s%s" % (resn.capitalize(), resi)')

    lines.extend(
        [
            "orient binder_sel | pocket_sel",
            "zoom binder_sel | pocket_sel, 3.2",
            f'png "{z_png}", width=1600, height=1100, dpi=300, ray=1',
            f'save "{pse}"',
            "quit",
        ]
    )
    pml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pml_path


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

    pymol_bin = shutil.which("pymol")
    pymol_stderr = ""
    if pymol_bin is not None:
        env = os.environ.copy()
        env.setdefault("PYOPENGL_PLATFORM", "osmesa")
        try:
            proc = subprocess.run(
                [pymol_bin, "-cq", str(pml_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            pymol_stderr = (proc.stderr or "")[-800:]
        except Exception as exc:
            pymol_stderr = str(exc)

    if (
        global_png.is_file()
        and global_png.stat().st_size > 5000
        and closeup_png.is_file()
        and closeup_png.stat().st_size > 5000
    ):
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
