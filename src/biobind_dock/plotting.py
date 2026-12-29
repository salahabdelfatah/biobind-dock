"""Colorblind-safe 300-DPI benchmark and UniProt validation plotting suite for biobind-dock."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
VERDICT_COLORS = {
    "Verified On-Target": "#009E73",
    "Borderline / Proximal": "#E69F00",
    "Off-Target / Allosteric Alert": "#D55E00",
    "Unannotated Target (Rely on ipTM/MD)": "#56B4E9",
}


def _polish(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, out_dir: str | Path, stem: str, dpi: int = 300) -> Path:
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{stem}.png"
    fig.savefig(out, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out


def plot_pose_leaderboard(
    ranked_df: pd.DataFrame,
    out_dir: str | Path,
    job_name: str,
    stem: str | None = None,
) -> Path:
    """2-panel pose ranking summary: engine score (left) and DockQ/RMSD/UniProt distance (right)."""
    df = ranked_df.head(10).copy()
    labels = df["pose_id"].astype(str).tolist()
    y = np.arange(len(df))[::-1]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, max(4.2, 0.45 * len(df) + 1.8)), sharey=True)
    _polish(ax_l, "x")
    _polish(ax_r, "x")

    if df["vina_kcal_mol"].notna().any():
        vals = df["vina_kcal_mol"].fillna(0.0).to_numpy(float)
        ax_l.barh(y, vals, color=PALETTE[0], height=0.62, alpha=0.9)
        ax_l.set_xlabel("AutoDock Vina Affinity (kcal/mol; lower is better)")
        ax_l.set_title("(a) Docking Energy Ranking", loc="left", pad=8)
    else:
        vals = df["iptm"].fillna(0.0).to_numpy(float)
        ax_l.barh(y, vals, color=PALETTE[0], height=0.62, alpha=0.9)
        ax_l.axvline(0.65, color="#D55E00", linestyle="--", lw=1.1, label="ipTM 0.65 gate")
        ax_l.set_xlim(0.0, 1.05)
        ax_l.set_xlabel("Interface Confidence (ipTM)")
        ax_l.set_title("(a) Co-Folding Confidence", loc="left", pad=8)
        ax_l.legend(frameon=False, loc="lower right")
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(labels)

    if df["DockQ"].notna().any():
        rvals = df["DockQ"].fillna(0.0).to_numpy(float)
        colors = [PALETTE[2] if v >= 0.49 else (PALETTE[4] if v >= 0.23 else PALETTE[1]) for v in rvals]
        ax_r.barh(y, rvals, color=colors, height=0.62, alpha=0.9)
        ax_r.axvline(0.23, color="#64748B", linestyle=":", lw=1.0, label="Acceptable (0.23)")
        ax_r.axvline(0.49, color="#009E73", linestyle="--", lw=1.0, label="Medium (0.49)")
        ax_r.axvline(0.80, color="#0072B2", linestyle="-", lw=1.0, label="High (0.80)")
        ax_r.set_xlim(0.0, 1.05)
        ax_r.set_xlabel("DockQ Score vs. Crystal Complex")
        ax_r.set_title("(b) CAPRI / DockQ Accuracy", loc="left", pad=8)
        ax_r.legend(frameon=False, fontsize=8.5, loc="lower right")
    elif df["ligand_rmsd_A"].notna().any():
        rvals = df["ligand_rmsd_A"].fillna(0.0).to_numpy(float)
        colors = [PALETTE[2] if v <= 2.0 else (PALETTE[4] if v <= 4.0 else PALETTE[1]) for v in rvals]
        ax_r.barh(y, rvals, color=colors, height=0.62, alpha=0.9)
        ax_r.axvline(2.0, color="#009E73", linestyle="--", lw=1.2, label="Success (<= 2.0 Å)")
        ax_r.set_xlabel("Symmetry-Aware Ligand RMSD (Å)")
        ax_r.set_title("(b) Heavy-Atom Pose Accuracy", loc="left", pad=8)
        ax_r.legend(frameon=False, loc="lower right")
    else:
        rvals = df["uniprot_min_dist_A"].fillna(0.0).to_numpy(float)
        colors = [VERDICT_COLORS.get(str(v), PALETTE[5]) for v in df["uniprot_verdict"]]
        ax_r.barh(y, rvals, color=colors, height=0.62, alpha=0.9)
        ax_r.axvline(5.0, color="#009E73", linestyle="--", lw=1.2, label="On-Target (<= 5 Å)")
        ax_r.set_xlabel("Min Distance to UniProt Functional Site (Å)")
        ax_r.set_title("(b) UniProt Site Proximity", loc="left", pad=8)
        ax_r.legend(frameon=False, loc="lower right")

    fig.suptitle(f"{job_name} | Ranked Docking / Co-Folding Leaderboard", fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out_dir, stem or f"{job_name}_pose_leaderboard")


def plot_docking_funnel(
    ranked_df: pd.DataFrame,
    out_dir: str | Path,
    job_name: str,
    stem: str | None = None,
) -> Path:
    """Plot score vs. RMSD / DockQ / UniProt distance funnel colored by UniProt verdict."""
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    _polish(ax, "both")

    if ranked_df["ligand_rmsd_A"].notna().any():
        x_col, x_lbl = "ligand_rmsd_A", "Symmetry-Aware Ligand RMSD (Å)"
        ref_x = 2.0
    elif ranked_df["DockQ"].notna().any():
        x_col, x_lbl = "DockQ", "DockQ Score vs. Reference"
        ref_x = 0.49
    elif ranked_df["uniprot_min_dist_A"].notna().any():
        x_col, x_lbl = "uniprot_min_dist_A", "Min Distance to UniProt Site (Å)"
        ref_x = 5.0
    else:
        x_col, x_lbl = "n_contacts_4p5A", "Interface Contacts (<= 4.5 Å)"
        ref_x = None

    if ranked_df["vina_kcal_mol"].notna().any():
        y_col, y_lbl = "vina_kcal_mol", "AutoDock Vina Affinity (kcal/mol)"
    elif ranked_df["iptm"].notna().any():
        y_col, y_lbl = "iptm", "Interface Confidence (ipTM)"
    else:
        y_col, y_lbl = "n_contacts_4p5A", "Interface Contacts (<= 4.5 Å)"

    verdicts = ranked_df["uniprot_verdict"].fillna("Unannotated Target (Rely on ipTM/MD)").astype(str)
    for verd in dict.fromkeys(verdicts):
        sub = ranked_df[verdicts == verd]
        xv = sub[x_col].astype(float)
        yv = sub[y_col].astype(float)
        ax.scatter(xv, yv, s=78, color=VERDICT_COLORS.get(verd, PALETTE[0]), edgecolor="#1E293B", linewidth=0.7, label=verd, alpha=0.92)

    if ref_x is not None:
        ax.axvline(ref_x, color="#009E73", linestyle="--", lw=1.1, alpha=0.8)
    ax.set_xlabel(x_lbl)
    ax.set_ylabel(y_lbl)
    ax.set_title(f"{job_name} | Binding Funnel & UniProt Verification", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, loc="best")
    fig.tight_layout()
    return _save(fig, out_dir, stem or f"{job_name}_binding_funnel")


def plot_pocket_and_pose_3d_projection(
    receptor_ca_xyz: np.ndarray,
    out_dir: str | Path,
    job_name: str,
    pocket_centers: list[tuple[float, float, float]] | None = None,
    pose_centroids: np.ndarray | None = None,
    uniprot_pin_xyz: np.ndarray | None = None,
    stem: str | None = None,
) -> Path:
    """2-panel orthogonal XY / XZ structural cross-section showing pockets, UniProt pins, and poses."""
    ca = np.asarray(receptor_ca_xyz, dtype=np.float64)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.0))

    for ax, (i, j), (li, lj) in (
        (ax1, (0, 1), ("X (Å)", "Y (Å)")),
        (ax2, (0, 2), ("X (Å)", "Z (Å)")),
    ):
        _polish(ax, "both")
        if ca.ndim == 2 and ca.shape[0] > 0:
            ax.plot(ca[:, i], ca[:, j], color="#CBD5E1", lw=1.4, zorder=1)
            ax.scatter(ca[:, i], ca[:, j], s=14, color="#94A3B8", alpha=0.55, label="Receptor Cα", zorder=2)
        if uniprot_pin_xyz is not None and len(uniprot_pin_xyz) > 0:
            up = np.asarray(uniprot_pin_xyz, dtype=np.float64)
            ax.scatter(up[:, i], up[:, j], s=110, marker="*", color="#F59E0B", edgecolor="#1E293B", lw=0.7, label="UniProt Site Pins", zorder=5)
        if pocket_centers:
            pk = np.asarray(pocket_centers, dtype=np.float64)
            ax.scatter(pk[:, i], pk[:, j], s=130, marker="s", facecolors="none", edgecolor="#0072B2", lw=2.0, label="Detected Pocket", zorder=4)
        if pose_centroids is not None and len(pose_centroids) > 0:
            pc = np.asarray(pose_centroids, dtype=np.float64)
            ax.scatter(pc[:, i], pc[:, j], s=55, color="#009E73", edgecolor="#0F172A", lw=0.6, label="Docked Poses", zorder=6)
        ax.set_xlabel(li)
        ax.set_ylabel(lj)
        ax.set_aspect("equal", adjustable="datalim")

    ax1.set_title("(a) XY Projection", loc="left", pad=8)
    ax2.set_title("(b) XZ Projection", loc="left", pad=8)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0, loc="best")
    fig.suptitle(f"{job_name} | Receptor Cavity, UniProt Site & Docked Pose Geometry", fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out_dir, stem or f"{job_name}_pocket_pose_map")


def plot_uniprot_contact_map(
    residue_numbers: list[int],
    contact_frequencies: list[float],
    uniprot_pin_resnums: list[int],
    out_dir: str | Path,
    job_name: str,
    stem: str | None = None,
) -> Path:
    """Plot per-residue contact occupancy along the receptor sequence highlighting UniProt pins."""
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    _polish(ax, "y")

    rnums = np.asarray(residue_numbers, dtype=int)
    freqs = np.asarray(contact_frequencies, dtype=float)
    pin_set = set(int(p) for p in uniprot_pin_resnums)

    colors = [PALETTE[1] if int(r) in pin_set else PALETTE[0] for r in rnums]
    if len(rnums) > 0:
        ax.bar(rnums, freqs, width=0.9, color=colors, alpha=0.9)
    for p in sorted(pin_set):
        ax.axvline(p, color=PALETTE[1], linestyle=":", lw=0.7, alpha=0.55)

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=PALETTE[0], label="Receptor Contact Frequency"),
        Patch(facecolor=PALETTE[1], label="UniProt Functional Pin Residue"),
    ]
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("PDB Receptor Residue Number")
    ax.set_ylabel("Pose Contact Fraction")
    ax.set_title(f"{job_name} | Binder–Receptor Contacts vs. UniProt Functional Sites", loc="left", pad=8)
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    return _save(fig, out_dir, stem or f"{job_name}_uniprot_contact_overlap")
