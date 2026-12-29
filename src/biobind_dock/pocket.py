"""Unified 5-mode binding-site selection: blind, fpocket/geometric, UniProt, hotspots, reference."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np

from biobind_dock.config import DockJobConfig
from biobind_dock.prep import load_heavy_atoms_from_pdb
from biobind_dock.uniprot_site import map_uniprot_to_pdb_residues


def compute_box_from_coords(
    coords_a: np.ndarray,
    padding_a: float = 10.0,
    min_size_a: float = 20.0,
    max_size_a: float = 36.0,
) -> dict[str, tuple[float, float, float]]:
    """Compute a padded, clipped 3D docking box `(center, size)` around atomic coordinates."""
    pts = np.asarray(coords_a, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 3:
        raise ValueError("coords_a must have shape (N>=1, 3).")
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    raw_size = (hi - lo) + float(padding_a)
    clipped = np.clip(raw_size, float(min_size_a), float(max_size_a))
    return {
        "center": (round(float(center[0]), 3), round(float(center[1]), 3), round(float(center[2]), 3)),
        "size": (round(float(clipped[0]), 3), round(float(clipped[1]), 3), round(float(clipped[2]), 3)),
    }


def _unit_ray_directions_26() -> np.ndarray:
    dirs = [
        (dx, dy, dz)
        for dx in (-1.0, 0.0, 1.0)
        for dy in (-1.0, 0.0, 1.0)
        for dz in (-1.0, 0.0, 1.0)
        if not (dx == 0.0 and dy == 0.0 and dz == 0.0)
    ]
    arr = np.asarray(dirs, dtype=np.float64)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def detect_pockets_geometric(
    receptor_pdb: str | Path,
    chain_info: dict[str, dict[str, Any]] | None = None,
    top_k: int = 3,
    grid_spacing_a: float = 1.5,
    min_enclosure: int = 14,
    cluster_radius_a: float = 6.0,
    min_cluster_voxels: int = 6,
) -> list[dict[str, Any]]:
    """Pure-NumPy 3D buried-concavity cavity detector (fallback when `fpocket` is unavailable)."""
    heavy_xyz, _ = load_heavy_atoms_from_pdb(receptor_pdb, include_hetatm=False)
    if heavy_xyz.shape[0] < 10:
        raise ValueError(f"Insufficient receptor heavy atoms ({heavy_xyz.shape[0]}) for cavity detection.")

    lo = heavy_xyz.min(axis=0) - 2.0
    hi = heavy_xyz.max(axis=0) + 2.0
    xs = np.arange(lo[0], hi[0] + 0.5 * grid_spacing_a, grid_spacing_a)
    ys = np.arange(lo[1], hi[1] + 0.5 * grid_spacing_a, grid_spacing_a)
    zs = np.arange(lo[2], hi[2] + 0.5 * grid_spacing_a, grid_spacing_a)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Filter grid points to the solvent-accessible shell (2.7..5.5 A from protein surface)
    keep_mask = np.zeros(len(grid_pts), dtype=bool)
    chunk = 512
    for start in range(0, len(grid_pts), chunk):
        pts_c = grid_pts[start : start + chunk]
        diff = pts_c[:, None, :] - heavy_xyz[None, :, :]
        d2_min = np.min(np.sum(diff * diff, axis=-1), axis=1)
        keep_mask[start : start + chunk] = (d2_min >= 2.7**2) & (d2_min <= 5.5**2)

    shell_pts = grid_pts[keep_mask]
    if shell_pts.shape[0] == 0:
        box = compute_box_from_coords(heavy_xyz)
        return [
            {
                "pocket_id": 1,
                "source": "geometric_fallback_global",
                "score": 0.0,
                "n_voxels": 0,
                "mean_enclosure": 0.0,
                "center": box["center"],
                "size": box["size"],
                "pocket_residues": [],
            }
        ]

    # Score directional enclosure using 26 cube-sphere rays
    rays = _unit_ray_directions_26()  # (26, 3)
    enclosure = np.zeros(shell_pts.shape[0], dtype=np.int32)
    tube_r2 = 2.5**2

    for idx, pt in enumerate(shell_pts):
        rel = heavy_xyz - pt  # (N_atoms, 3)
        r2 = np.sum(rel * rel, axis=1)
        near = rel[(r2 >= 1.5**2) & (r2 <= 11.5**2)]
        if near.shape[0] == 0:
            continue
        proj = near @ rays.T  # (N_near, 26)
        near_r2 = np.sum(near * near, axis=1)[:, None]
        perp2 = near_r2 - proj * proj
        hit_any = np.any((proj >= 2.0) & (proj <= 11.0) & (perp2 <= tube_r2), axis=0)
        enclosure[idx] = int(np.sum(hit_any))

    buried_idx = np.flatnonzero(enclosure >= int(min_enclosure))
    if buried_idx.size < min_cluster_voxels:
        # Relax enclosure cutoff automatically for shallow grooves/clefts
        cutoff = max(8, int(np.percentile(enclosure, 85)))
        buried_idx = np.flatnonzero(enclosure >= cutoff)

    buried_pts = shell_pts[buried_idx]
    buried_enc = enclosure[buried_idx]

    # Greedy descending-enclosure clustering
    order = np.argsort(-buried_enc)
    assigned = np.zeros(len(buried_pts), dtype=bool)
    clusters: list[tuple[np.ndarray, np.ndarray]] = []
    rad2 = float(cluster_radius_a) ** 2

    for seed_i in order:
        if assigned[seed_i]:
            continue
        d2 = np.sum((buried_pts - buried_pts[seed_i]) ** 2, axis=1)
        members = (~assigned) & (d2 <= rad2)
        assigned[members] = True
        if int(np.sum(members)) >= min_cluster_voxels or not clusters:
            clusters.append((buried_pts[members], buried_enc[members]))

    pockets: list[dict[str, Any]] = []
    for c_pts, c_enc in clusters:
        mean_enc = float(np.mean(c_enc))
        n_vox = int(len(c_pts))
        score = n_vox * (mean_enc / 26.0) ** 2
        box = compute_box_from_coords(c_pts, padding_a=12.0, min_size_a=20.0, max_size_a=30.0)
        lining: list[str] = []
        if chain_info:
            for ch_data in chain_info.values():
                for res in ch_data["residues"]:
                    rc = np.asarray(res["heavy_coords"], dtype=np.float64)
                    diff = rc[:, None, :] - c_pts[None, :, :]
                    if float(np.sqrt(np.min(np.sum(diff * diff, axis=-1)))) <= 5.0:
                        lining.append(res["canonical_id"])
        pockets.append(
            {
                "source": "geometric_concavity",
                "score": round(score, 3),
                "n_voxels": n_vox,
                "mean_enclosure": round(mean_enc, 2),
                "center": box["center"],
                "size": box["size"],
                "pocket_residues": sorted(set(lining)),
            }
        )

    pockets.sort(key=lambda item: float(item["score"]), reverse=True)
    top_pockets = pockets[: max(1, int(top_k))]
    for rank_i, pkt in enumerate(top_pockets, start=1):
        pkt["pocket_id"] = rank_i
    return top_pockets


def detect_pockets_fpocket(
    receptor_pdb: str | Path,
    work_dir: str | Path,
    chain_info: dict[str, dict[str, Any]] | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Run `fpocket` when installed, falling back seamlessly to `detect_pockets_geometric`."""
    fp_bin = shutil.which("fpocket")
    if fp_bin is None:
        return detect_pockets_geometric(receptor_pdb, chain_info=chain_info, top_k=top_k)

    rec = Path(receptor_pdb).resolve()
    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    local_rec = wdir / rec.name
    if rec != local_rec.resolve():
        shutil.copy2(rec, local_rec)

    proc = subprocess.run([fp_bin, "-f", local_rec.name], cwd=str(wdir), capture_output=True, text=True)
    out_dir = wdir / f"{local_rec.stem}_out"
    info_txt = out_dir / f"{local_rec.stem}_info.txt"
    pockets_dir = out_dir / "pockets"

    if proc.returncode != 0 or not pockets_dir.is_dir():
        return detect_pockets_geometric(receptor_pdb, chain_info=chain_info, top_k=top_k)

    fp_scores: dict[int, float] = {}
    drug_scores: dict[int, float] = {}
    if info_txt.is_file():
        cur_id: int | None = None
        for ln in info_txt.read_text(encoding="utf-8", errors="replace").splitlines():
            m_id = re.match(r"Pocket\s+(\d+)\s*:", ln.strip())
            if m_id:
                cur_id = int(m_id.group(1))
                continue
            if cur_id is not None:
                m_sc = re.match(r"^Score\s*:\s*(-?\d+(?:\.\d+)?)", ln.strip())
                if m_sc:
                    fp_scores[cur_id] = float(m_sc.group(1))
                elif "Druggability Score" in ln:
                    try:
                        drug_scores[cur_id] = float(ln.split(":")[-1].strip())
                    except ValueError:
                        pass

    parsed: list[dict[str, Any]] = []
    for atm_pdb in sorted(pockets_dir.glob("pocket*_atm.pdb")):
        m = re.search(r"pocket(\d+)_atm\.pdb", atm_pdb.name)
        if not m:
            continue
        pid = int(m.group(1))
        coords, _ = load_heavy_atoms_from_pdb(atm_pdb, include_hetatm=True)
        if coords.shape[0] == 0:
            continue
        lining: list[str] = []
        for raw in atm_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
            if raw[:6].strip() in {"ATOM", "HETATM"} and len(raw) >= 26:
                resname = raw[17:20].strip().upper()
                ch = raw[21].strip() or "A"
                rnum = raw[22:26].strip()
                icode = raw[26].strip() if len(raw) > 26 else ""
                lining.append(f"{ch}:{resname}:{rnum}{icode}")
        box = compute_box_from_coords(coords, padding_a=10.0, min_size_a=20.0, max_size_a=32.0)
        parsed.append(
            {
                "pocket_id": pid,
                "source": "fpocket",
                "score": round(fp_scores.get(pid, drug_scores.get(pid, 0.0)), 4),
                "druggability_score": round(drug_scores.get(pid, 0.0), 4),
                "n_voxels": int(coords.shape[0]),
                "mean_enclosure": None,
                "center": box["center"],
                "size": box["size"],
                "pocket_residues": sorted(set(lining)),
            }
        )

    if not parsed:
        return detect_pockets_geometric(receptor_pdb, chain_info=chain_info, top_k=top_k)

    parsed.sort(
        key=lambda item: (float(item["score"]), float(item.get("druggability_score", 0.0)), -int(item["pocket_id"])),
        reverse=True,
    )
    return parsed[: max(1, int(top_k))]


def _parse_hotspot_token(token: str) -> tuple[str | None, str | None, int, str]:
    parts = [p.strip() for p in token.strip().split(":") if p.strip()]
    chain: str | None = None
    resname: str | None = None
    if len(parts) == 3:
        chain, resname, rstr = parts
    elif len(parts) == 2:
        if len(parts[0]) == 1 and parts[0].isalpha():
            chain, rstr = parts
        else:
            resname, rstr = parts
    else:
        rstr = parts[0]
    m = re.match(r"^(-?\d+)([A-Za-z]?)$", rstr)
    if not m:
        raise ValueError(f"Unrecognized hotspot residue identifier: {token!r}")
    return chain, (resname.upper() if resname else None), int(m.group(1)), m.group(2).upper()


def _match_residues(
    chain_info: dict[str, dict[str, Any]],
    tokens: list[str],
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tok in tokens:
        ch_t, rn_t, num_t, ic_t = _parse_hotspot_token(tok)
        for ch, cdata in chain_info.items():
            if ch_t and ch != ch_t:
                continue
            for res in cdata["residues"]:
                if int(res["resnum"]) != num_t:
                    continue
                if rn_t and str(res["resname"]).upper() != rn_t:
                    continue
                if ic_t and str(res["icode"]).upper() != ic_t:
                    continue
                cid = res["canonical_id"]
                if cid not in seen:
                    seen.add(cid)
                    matched.append(res)
    return matched


def select_binding_site(
    cfg: DockJobConfig,
    receptor_pdb: str | Path,
    chain_info: dict[str, dict[str, Any]],
    work_dir: str | Path,
    ref_binder_pdb: str | Path | None = None,
    uniprot_sites: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified dispatcher implementing all 5 binding-site selection modes."""
    mode = cfg.pocket.mode
    pad = cfg.pocket.padding_a
    lo_s = cfg.pocket.min_box_size_a
    hi_s = cfg.pocket.max_box_size_a

    if mode == "blind_cofold":
        return {
            "mode": "blind_cofold",
            "center": None,
            "size": None,
            "pocket_residues": [],
            "boltz_contacts": [],
            "candidate_pockets": [],
        }

    if mode == "auto_pocket":
        pockets = detect_pockets_fpocket(
            receptor_pdb,
            work_dir=Path(work_dir) / "pockets",
            chain_info=chain_info,
            top_k=cfg.pocket.top_k_pockets,
        )
        top = pockets[0]
        boltz_contacts: list[list[Any]] = []
        if top["pocket_residues"]:
            matched = _match_residues(chain_info, top["pocket_residues"][:12])
            boltz_contacts = [[r["chain"], int(r["seq_idx_1"])] for r in matched]
        return {
            "mode": "auto_pocket",
            "center": top["center"],
            "size": top["size"],
            "pocket_residues": top["pocket_residues"],
            "boltz_contacts": boltz_contacts,
            "candidate_pockets": pockets,
        }

    if mode == "hotspot_residues":
        matched = _match_residues(chain_info, cfg.pocket.hotspot_residues)
        if not matched:
            raise ValueError(f"None of pocket.hotspot_residues matched receptor {receptor_pdb}: {cfg.pocket.hotspot_residues}")
        coords = np.vstack([r["heavy_coords"] for r in matched])
        box = compute_box_from_coords(coords, padding_a=pad, min_size_a=lo_s, max_size_a=hi_s)
        return {
            "mode": "hotspot_residues",
            "center": cfg.pocket.explicit_center or box["center"],
            "size": cfg.pocket.explicit_size or box["size"],
            "pocket_residues": [r["canonical_id"] for r in matched],
            "boltz_contacts": [[r["chain"], int(r["seq_idx_1"])] for r in matched],
            "candidate_pockets": [],
        }

    if mode == "uniprot_auto":
        if not uniprot_sites:
            raise ValueError("pocket.mode='uniprot_auto' requires uniprot_sites metadata.")
        uni_seq = str(uniprot_sites.get("sequence", ""))
        pin_positions = [int(p) for p in uniprot_sites.get("pin_residues", [])]
        matched: list[dict[str, Any]] = []
        for ch_data in chain_info.values():
            pos_map = map_uniprot_to_pdb_residues(ch_data, uni_seq)
            for upos in pin_positions:
                if upos in pos_map:
                    matched.append(pos_map[upos])
        if not matched:
            # Fall back to annotated interaction regions if no single-residue pins exist
            for reg in uniprot_sites.get("regions", []):
                for ch_data in chain_info.values():
                    pos_map = map_uniprot_to_pdb_residues(ch_data, uni_seq)
                    for upos in range(int(reg["start"]), int(reg["end"]) + 1):
                        if upos in pos_map:
                            matched.append(pos_map[upos])
                if matched:
                    break
        if not matched:
            raise ValueError("No UniProt functional residues could be mapped onto the receptor PDB.")
        coords = np.vstack([r["heavy_coords"] for r in matched])
        box = compute_box_from_coords(coords, padding_a=pad, min_size_a=lo_s, max_size_a=hi_s)
        return {
            "mode": "uniprot_auto",
            "center": cfg.pocket.explicit_center or box["center"],
            "size": cfg.pocket.explicit_size or box["size"],
            "pocket_residues": [r["canonical_id"] for r in matched],
            "boltz_contacts": [[r["chain"], int(r["seq_idx_1"])] for r in matched[:16]],
            "candidate_pockets": [],
        }

    if mode == "reference_ligand":
        if ref_binder_pdb is None or not Path(ref_binder_pdb).is_file():
            raise ValueError("pocket.mode='reference_ligand' requires a reference binder/ligand PDB path.")
        ref_coords, _ = load_heavy_atoms_from_pdb(ref_binder_pdb, include_hetatm=True)
        if ref_coords.shape[0] == 0:
            raise ValueError(f"No heavy atoms found in reference binder {ref_binder_pdb}.")
        box = compute_box_from_coords(ref_coords, padding_a=pad, min_size_a=lo_s, max_size_a=hi_s)
        near_res: list[dict[str, Any]] = []
        for ch_data in chain_info.values():
            for res in ch_data["residues"]:
                rc = np.asarray(res["heavy_coords"], dtype=np.float64)
                diff = rc[:, None, :] - ref_coords[None, :, :]
                if float(np.sqrt(np.min(np.sum(diff * diff, axis=-1)))) <= 5.0:
                    near_res.append(res)
        return {
            "mode": "reference_ligand",
            "center": cfg.pocket.explicit_center or box["center"],
            "size": cfg.pocket.explicit_size or box["size"],
            "pocket_residues": [r["canonical_id"] for r in near_res],
            "boltz_contacts": [[r["chain"], int(r["seq_idx_1"])] for r in near_res[:16]],
            "candidate_pockets": [],
        }

    raise ValueError(f"Unsupported pocket.mode={mode!r}")
