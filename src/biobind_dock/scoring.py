"""CAPRI/DockQ scoring, symmetry-aware small-molecule RMSD, clash QC, and pose ranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from biobind_dock.config import DockJobConfig
from biobind_dock.prep import extract_chain_sequences, load_heavy_atoms_from_pdb
from biobind_dock.uniprot_site import validate_pose_against_uniprot


def kabsch_superpose(
    mobile_coords: np.ndarray,
    target_coords: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Optimal rigid-body superposition `(mobile @ R.T) + t -> target` returning `(rmsd, R, t)`."""
    mob = np.asarray(mobile_coords, dtype=np.float64)
    tgt = np.asarray(target_coords, dtype=np.float64)
    if mob.shape != tgt.shape or mob.ndim != 2 or mob.shape[1] != 3 or mob.shape[0] < 3:
        raise ValueError("mobile_coords and target_coords must share shape (N>=3, 3).")

    mob_c = mob.mean(axis=0)
    tgt_c = tgt.mean(axis=0)
    cov = (mob - mob_c).T @ (tgt - tgt_c)
    u_mat, _, vt_mat = np.linalg.svd(cov)
    d_sign = 1.0 if np.linalg.det(vt_mat.T @ u_mat.T) >= 0.0 else -1.0
    rot = vt_mat.T @ np.diag([1.0, 1.0, d_sign]) @ u_mat.T
    trans = tgt_c - mob_c @ rot.T
    aligned = mob @ rot.T + trans
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - tgt) ** 2, axis=1))))
    return rmsd, rot, trans


def compute_symmetry_aware_ligand_rmsd(
    pred_coords: np.ndarray,
    pred_elements: list[str],
    ref_coords: np.ndarray,
    ref_elements: list[str],
    pred_sdf: str | Path | None = None,
    ref_sdf: str | Path | None = None,
) -> float:
    """Compute heavy-atom ligand RMSD invariant to atom ordering and molecular symmetry.

    Uses RDKit graph-automorphism matching when SDF files and RDKit are available;
    otherwise solves exact per-element minimum-distance Hungarian assignment so
    reordered atoms or symmetric ring flips yield the true physical RMSD.
    """
    if pred_sdf and ref_sdf and Path(pred_sdf).is_file() and Path(ref_sdf).is_file():
        try:
            from rdkit import Chem

            pm = next(Chem.SDMolSupplier(str(pred_sdf), removeHs=True), None)
            rm = next(Chem.SDMolSupplier(str(ref_sdf), removeHs=True), None)
            if pm is not None and rm is not None and pm.GetNumAtoms() == rm.GetNumAtoms():
                matches = pm.GetSubstructMatches(rm, uniquify=False)
                if matches:
                    p_pos = pm.GetConformer().GetPositions()
                    r_pos = rm.GetConformer().GetPositions()
                    best = float("inf")
                    for m in matches:
                        diff = p_pos[list(m)] - r_pos
                        val = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
                        if val < best:
                            best = val
                    return best
        except Exception:
            pass

    p_xyz = np.asarray(pred_coords, dtype=np.float64)
    r_xyz = np.asarray(ref_coords, dtype=np.float64)
    p_el = [e.strip().upper() for e in pred_elements]
    r_el = [e.strip().upper() for e in ref_elements]
    if p_xyz.shape != r_xyz.shape or len(p_el) != p_xyz.shape[0] or sorted(p_el) != sorted(r_el):
        raise ValueError("Predicted and reference ligands must have matching heavy-atom counts and elements.")

    sq_dists: list[float] = []
    for elem in sorted(set(r_el)):
        pi = [i for i, e in enumerate(p_el) if e == elem]
        ri = [i for i, e in enumerate(r_el) if e == elem]
        cost = np.sum((p_xyz[pi, None, :] - r_xyz[None, ri, :]) ** 2, axis=-1)
        row_ind, col_ind = linear_sum_assignment(cost)
        sq_dists.extend(float(cost[r, c]) for r, c in zip(row_ind, col_ind))
    return float(np.sqrt(np.mean(sq_dists)))


def classify_capri_dockq(dockq: float) -> str:
    """Assign standard CAPRI quality tier from DockQ score."""
    if dockq >= 0.80:
        return "High"
    if dockq >= 0.49:
        return "Medium"
    if dockq >= 0.23:
        return "Acceptable"
    return "Incorrect"


def _backbone_coords_for_residues(residues: list[dict[str, Any]]) -> np.ndarray:
    pts: list[np.ndarray] = []
    for res in residues:
        bb = res.get("bb_coords", {})
        if all(k in bb for k in ("N", "CA", "C", "O")):
            pts.extend([bb["N"], bb["CA"], bb["C"], bb["O"]])
        else:
            pts.append(res["ca_xyz"])
    return np.asarray(pts, dtype=np.float64)


def compute_dockq_metrics(
    pred_complex_pdb: str | Path,
    ref_complex_pdb: str | Path,
    receptor_chains: list[str],
    binder_chains: list[str],
    contact_cutoff_a: float = 5.0,
    interface_cutoff_a: float = 10.0,
) -> dict[str, Any]:
    """Compute receptor-aligned L-RMSD, interface i-RMSD, fnat, DockQ, and CAPRI class."""
    ref_info = extract_chain_sequences(ref_complex_pdb)
    pred_info = extract_chain_sequences(pred_complex_pdb)

    def _collect_chains(info: dict[str, Any], chain_list: list[str], fallback_order: int = 0) -> list[dict[str, Any]]:
        res_all: list[dict[str, Any]] = []
        for ch in chain_list:
            if ch in info:
                res_all.extend(info[ch]["residues"])
        if not res_all and len(info) > fallback_order:
            ch_fb = sorted(info.keys())[fallback_order]
            res_all = list(info[ch_fb]["residues"])
        return res_all

    ref_rec = _collect_chains(ref_info, receptor_chains, 0)
    ref_lig = _collect_chains(ref_info, binder_chains, 1)
    pred_rec = _collect_chains(pred_info, receptor_chains, 0)
    pred_lig = _collect_chains(pred_info, binder_chains, 1)

    n_rec = min(len(ref_rec), len(pred_rec))
    n_lig = min(len(ref_lig), len(pred_lig))
    if n_rec < 3 or n_lig < 1:
        raise ValueError("Insufficient matched receptor/binder residues to compute DockQ.")
    ref_rec, pred_rec = ref_rec[:n_rec], pred_rec[:n_rec]
    ref_lig, pred_lig = ref_lig[:n_lig], pred_lig[:n_lig]

    # 1. Native contacts (fnat) at 5.0 A heavy-atom cutoff
    def _contact_set(r_list: list[dict[str, Any]], l_list: list[dict[str, Any]]) -> set[tuple[int, int]]:
        contacts: set[tuple[int, int]] = set()
        for ri, rr in enumerate(r_list):
            rc = rr["heavy_coords"]
            for li, lr in enumerate(l_list):
                lc = lr["heavy_coords"]
                diff = rc[:, None, :] - lc[None, :, :]
                if float(np.sqrt(np.min(np.sum(diff * diff, axis=-1)))) <= contact_cutoff_a:
                    contacts.add((ri, li))
        return contacts

    nat_contacts = _contact_set(ref_rec, ref_lig)
    pred_contacts = _contact_set(pred_rec, pred_lig)
    fnat = (len(nat_contacts & pred_contacts) / len(nat_contacts)) if nat_contacts else 0.0

    # 2. Receptor-aligned Ligand RMSD (L-RMSD)
    ref_rec_ca = np.asarray([r["ca_xyz"] for r in ref_rec], dtype=np.float64)
    pred_rec_ca = np.asarray([r["ca_xyz"] for r in pred_rec], dtype=np.float64)
    _, rot, trans = kabsch_superpose(pred_rec_ca, ref_rec_ca)

    ref_lig_bb = _backbone_coords_for_residues(ref_lig)
    pred_lig_bb = _backbone_coords_for_residues(pred_lig)
    if ref_lig_bb.shape == pred_lig_bb.shape:
        pred_lig_aln = pred_lig_bb @ rot.T + trans
        l_rmsd = float(np.sqrt(np.mean(np.sum((pred_lig_aln - ref_lig_bb) ** 2, axis=1))))
    else:
        ref_lig_ca = np.asarray([r["ca_xyz"] for r in ref_lig], dtype=np.float64)
        pred_lig_ca = np.asarray([r["ca_xyz"] for r in pred_lig], dtype=np.float64)
        pred_lig_aln = pred_lig_ca @ rot.T + trans
        l_rmsd = float(np.sqrt(np.mean(np.sum((pred_lig_aln - ref_lig_ca) ** 2, axis=1))))

    # 3. Interface backbone RMSD (i-RMSD) at 10.0 A cutoff
    iface_r: set[int] = set()
    iface_l: set[int] = set()
    for ri, rr in enumerate(ref_rec):
        rc = rr["heavy_coords"]
        for li, lr in enumerate(ref_lig):
            lc = lr["heavy_coords"]
            diff = rc[:, None, :] - lc[None, :, :]
            if float(np.sqrt(np.min(np.sum(diff * diff, axis=-1)))) <= interface_cutoff_a:
                iface_r.add(ri)
                iface_l.add(li)

    ref_iface = [ref_rec[i] for i in sorted(iface_r)] + [ref_lig[i] for i in sorted(iface_l)]
    pred_iface = [pred_rec[i] for i in sorted(iface_r)] + [pred_lig[i] for i in sorted(iface_l)]
    if len(ref_iface) >= 3:
        r_bb = _backbone_coords_for_residues(ref_iface)
        p_bb = _backbone_coords_for_residues(pred_iface)
        if r_bb.shape == p_bb.shape and r_bb.shape[0] >= 3:
            i_rmsd, _, _ = kabsch_superpose(p_bb, r_bb)
        else:
            r_ca = np.asarray([r["ca_xyz"] for r in ref_iface], dtype=np.float64)
            p_ca = np.asarray([r["ca_xyz"] for r in pred_iface], dtype=np.float64)
            i_rmsd, _, _ = kabsch_superpose(p_ca, r_ca)
    else:
        i_rmsd = l_rmsd

    # Exact Basu & Wallner (2016) DockQ formula
    dockq = (
        fnat
        + 1.0 / (1.0 + (i_rmsd / 1.5) ** 2)
        + 1.0 / (1.0 + (l_rmsd / 8.5) ** 2)
    ) / 3.0

    return {
        "fnat": round(float(fnat), 4),
        "L_RMSD_A": round(float(l_rmsd), 3),
        "i_RMSD_A": round(float(i_rmsd), 3),
        "DockQ": round(float(dockq), 4),
        "CAPRI_class": classify_capri_dockq(float(dockq)),
    }


def compute_steric_clashes(
    rec_heavy_xyz: np.ndarray,
    lig_heavy_xyz: np.ndarray,
    clash_cutoff_a: float = 2.0,
    contact_cutoff_a: float = 4.5,
) -> dict[str, Any]:
    """Count severe heavy-atom steric clashes and favorable interface contacts."""
    r = np.asarray(rec_heavy_xyz, dtype=np.float64)
    l = np.asarray(lig_heavy_xyz, dtype=np.float64)
    if r.size == 0 or l.size == 0:
        return {"n_clashes_2A": 0, "n_contacts_4p5A": 0, "min_inter_dist_A": None}
    diff = r[:, None, :] - l[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    return {
        "n_clashes_2A": int(np.sum(dists < clash_cutoff_a)),
        "n_contacts_4p5A": int(np.sum(dists <= contact_cutoff_a)),
        "min_inter_dist_A": round(float(dists.min()), 3),
    }


def rank_and_evaluate_poses(
    poses: list[dict[str, Any]],
    cfg: DockJobConfig,
    receptor_pdb: str | Path,
    chain_info: dict[str, dict[str, Any]],
    ref_complex_pdb: str | Path | None = None,
    ref_ligand_pdb: str | Path | None = None,
    ref_ligand_sdf: str | Path | None = None,
    uniprot_sites: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate all poses (confidence, clashes, UniProt validation, optional ground truth) and rank."""
    rec_heavy_xyz, _ = load_heavy_atoms_from_pdb(receptor_pdb, include_hetatm=False)
    rows: list[dict[str, Any]] = []
    uniprot_by_pose: dict[str, dict[str, Any]] = {}

    ref_lig_xyz = np.empty((0, 3), dtype=np.float64)
    ref_lig_el: list[str] = []
    if cfg.binder_type == "small_molecule" and ref_ligand_pdb and Path(ref_ligand_pdb).is_file():
        ref_lig_xyz, ref_lig_el = load_heavy_atoms_from_pdb(ref_ligand_pdb, include_hetatm=True)

    for pose in poses:
        lig_src = pose["ligand_pdb"] if pose.get("ligand_pdb") else pose["complex_pdb"]
        lig_chains = None if pose.get("ligand_pdb") else (cfg.binder_chains or ["B"])
        lig_xyz, lig_el = load_heavy_atoms_from_pdb(lig_src, chains=lig_chains, include_hetatm=True)
        pose_rec_xyz = rec_heavy_xyz
        pose_chain_info = chain_info
        if not pose.get("ligand_pdb") and pose.get("complex_pdb"):
            r_pred, _ = load_heavy_atoms_from_pdb(pose["complex_pdb"], chains=cfg.receptor_chains, include_hetatm=False)
            if r_pred.size > 0:
                pose_rec_xyz = r_pred
            pred_info = extract_chain_sequences(pose["complex_pdb"])
            filtered = {ch: pred_info[ch] for ch in cfg.receptor_chains if ch in pred_info}
            if not filtered and pred_info:
                first_ch = sorted(pred_info.keys())[0]
                filtered = {first_ch: pred_info[first_ch]}
            if filtered:
                pose_chain_info = filtered

        clash = compute_steric_clashes(pose_rec_xyz, lig_xyz)
        centroid = lig_xyz.mean(axis=0).tolist() if lig_xyz.shape[0] > 0 else [None, None, None]

        row: dict[str, Any] = {
            "pose_id": pose["pose_id"],
            "engine": pose["engine"],
            "iptm": pose.get("iptm"),
            "ptm": pose.get("ptm"),
            "plddt": pose.get("plddt"),
            "vina_kcal_mol": pose.get("vina_kcal_mol"),
            "n_contacts_4p5A": clash["n_contacts_4p5A"],
            "n_clashes_2A": clash["n_clashes_2A"],
            "min_inter_dist_A": clash["min_inter_dist_A"],
            "centroid_x": round(centroid[0], 3) if centroid[0] is not None else None,
            "centroid_y": round(centroid[1], 3) if centroid[1] is not None else None,
            "centroid_z": round(centroid[2], 3) if centroid[2] is not None else None,
            "uniprot_verdict": None,
            "uniprot_regime": None,
            "uniprot_pin_recall": None,
            "uniprot_min_dist_A": None,
            "ligand_rmsd_A": None,
            "DockQ": None,
            "i_RMSD_A": None,
            "L_RMSD_A": None,
            "fnat": None,
            "CAPRI_class": None,
        }

        # UniProt independent functional-site validation
        if uniprot_sites is not None and cfg.validate_uniprot:
            u_rep = validate_pose_against_uniprot(
                lig_xyz,
                pose_chain_info,
                uniprot_sites,
                pocket_mode=cfg.pocket.mode,
            )
            u_rep["pose_id"] = pose["pose_id"]
            uniprot_by_pose[pose["pose_id"]] = u_rep
            row["uniprot_verdict"] = u_rep["verdict"]
            row["uniprot_regime"] = u_rep["validation_regime"]
            row["uniprot_pin_recall"] = u_rep["pin_recall"]
            row["uniprot_min_dist_A"] = u_rep["min_distance_to_pin_a"]

        # Optional ground-truth benchmark scoring
        if cfg.binder_type == "small_molecule" and ref_lig_xyz.shape[0] > 0 and lig_xyz.shape == ref_lig_xyz.shape:
            try:
                lrmsd = compute_symmetry_aware_ligand_rmsd(
                    lig_xyz, lig_el, ref_lig_xyz, ref_lig_el,
                    pred_sdf=pose.get("ligand_sdf"), ref_sdf=ref_ligand_sdf,
                )
                row["ligand_rmsd_A"] = round(lrmsd, 3)
            except ValueError:
                pass
        elif cfg.binder_type in {"peptide", "protein"} and ref_complex_pdb and Path(ref_complex_pdb).is_file():
            try:
                dq = compute_dockq_metrics(
                    pose["complex_pdb"], ref_complex_pdb,
                    receptor_chains=cfg.receptor_chains,
                    binder_chains=cfg.binder_chains or ["B"],
                )
                row.update(dq)
            except ValueError:
                pass

        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df, []

    if cfg.engine == "vina":
        df = df.sort_values(
            by=["n_clashes_2A", "vina_kcal_mol"],
            ascending=[True, True],
            na_position="last",
        ).reset_index(drop=True)
    else:
        df = df.sort_values(
            by=["n_clashes_2A", "iptm", "plddt"],
            ascending=[True, False, False],
            na_position="last",
        ).reset_index(drop=True)

    df.insert(0, "rank", np.arange(1, len(df) + 1))
    ordered_reports = [uniprot_by_pose[pid] for pid in df["pose_id"] if pid in uniprot_by_pose]
    return df, ordered_reports
