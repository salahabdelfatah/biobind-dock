"""Hybrid 3D/2D "molecular lens" figure.

The protein in this figure is never drawn by hand. PyMOL ray-traces the run's own complex PDB
twice through one camera orientation -- the whole receptor, and a magnified binding site -- and
matplotlib adds the flat layer on top: residue cards, contact lines, distances and a 2D binder
footprint. The camera is orthographic and set explicitly, so every 2D mark is placed by projecting
the atom it refers to with the same matrix PyMOL used.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from biobind_dock.visualize3d import analyze_atomic_interactions

INK, MUTED, FAINT = "#0F172A", "#526077", "#CBD5E1"
BINDER, PIN, POCKET = "#07966F", "#E08A00", "#4B6491"
KIND_STYLE: dict[str, tuple[str, str]] = {
    "Salt Bridge": ("#D9480F", "Salt bridge"),
    "H-Bond": ("#0B7FAB", "H-bond"),
    "Hydrophobic / VdW": ("#7C8799", "vdW contact"),
}
ELEM_COLORS = {"N": "#2A5CDE", "O": "#E02B2B", "S": "#D9A514", "P": "#E8590C", "F": "#2F9E44", "CL": "#2F9E44"}
FOV_DEG = 20.0
FONTS = ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"]


# --------------------------------------------------------------------------- camera
def _choose_camera(info: dict[str, Any], items: list[dict[str, Any]], n_views: int = 700) -> np.ndarray:
    """Pick the viewing direction that shows this particular pocket best.

    Scores evenly spread directions on: binder seen face-on, contacts seen at full length, contact
    residues separated on the page, nearby helices/strands lying in the page, and as little protein
    as possible in front of the binder. Returns rows (right, up, toward-viewer).
    """
    lig = np.asarray([a["xyz"] for a in info["binder_atoms"]], dtype=float)
    res = info["receptor_residues"]
    rec = np.asarray([a["xyz"] for r in res for a in r["atoms"]], dtype=float)
    c = lig.mean(axis=0)
    lig_c = lig - c
    near = rec[np.linalg.norm(rec - c, axis=1) < 22.0] - c
    pairs = np.asarray([_contact_vector(it, info) for it in items], dtype=float).reshape(-1, 3)
    cen = np.asarray([it["centroid"] for it in items], dtype=float).reshape(-1, 3)
    segs = [
        np.asarray(res[k + 3]["ca_xyz"], float) - np.asarray(res[k]["ca_xyz"], float)
        for k in range(len(res) - 3)
        if res[k]["ss"] in "HE" and res[k + 3]["ss"] == res[k]["ss"]
        and np.linalg.norm(np.asarray(res[k]["ca_xyz"], float) - c) < 15.0
    ]
    seg = np.asarray(segs, dtype=float).reshape(-1, 3)

    def in_plane(v: np.ndarray, d: np.ndarray) -> float:
        n = np.linalg.norm(v, axis=1)
        ok = n > 1e-6
        if not ok.any():
            return 0.0
        return float(np.mean(np.linalg.norm(v - np.outer(v @ d, d), axis=1)[ok] / n[ok]))

    ev3 = np.sort(np.linalg.eigvalsh(lig_c.T @ lig_c))
    full_area = float(np.sqrt(max(ev3[-1] * ev3[-2], 1e-9)))
    i = np.arange(n_views) + 0.5
    phi, theta = np.arccos(1 - 2 * i / n_views), np.pi * (1 + 5**0.5) * i
    dirs = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    best, best_d = -np.inf, dirs[0]
    for d in dirs:
        lz = lig_c @ d
        flat = lig_c - np.outer(lz, d)
        ev = np.sort(np.linalg.eigvalsh(flat.T @ flat))
        area = float(np.sqrt(max(ev[-1] * ev[-2], 0.0))) / full_area
        z = near @ d
        proj = near - np.outer(z, d)
        gap = np.linalg.norm(proj[:, None] - flat[None], axis=-1)
        blocked = ((gap < 2.4) & (z[:, None] > lz[None] + 1.0)).any(axis=1)
        hidden = float(np.exp(-np.clip(z[blocked], 0, None) / 8.0).sum())
        sep = 1.0
        if len(cen) > 1:
            q = cen - np.outer(cen @ d, d)
            dd = np.linalg.norm(q[:, None] - q[None], axis=-1) + np.eye(len(q)) * 99.0
            sep = float(np.clip(dd.min(axis=1), 0, 4.0).mean() / 4.0)
        score = 2.0 * area + 1.3 * in_plane(pairs, d) + 1.2 * sep + 1.5 * in_plane(seg, d) - 0.10 * hidden
        if score > best:
            best, best_d = score, d

    flat = lig_c - np.outer(lig_c @ best_d, best_d)
    x = np.linalg.svd(flat, full_matrices=False)[2][0]
    x = x - (x @ best_d) * best_d
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(best_d, [0.0, 0.0, 1.0] if abs(best_d[2]) < 0.9 else [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    if (lig[-1] - lig[0]) @ x < 0:
        x = -x
    return np.asarray([x, np.cross(best_d, x), best_d])


def _contact_atoms(it: dict[str, Any], info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    name = it["rec_atoms"][0]
    ra = next(a["xyz"] for a in it["atoms"] if a["name"] == name)
    return np.asarray(ra, float), np.asarray(info["binder_atoms"][it["best_binder_atom_idx"]]["xyz"], float)


def _contact_vector(it: dict[str, Any], info: dict[str, Any]) -> np.ndarray:
    a, b = _contact_atoms(it, info)
    return a - b


def _view(rot: np.ndarray, origin: np.ndarray, half: float, near: float, far: float) -> list[float]:
    dist = half / np.tan(np.radians(FOV_DEG / 2.0))
    return [*rot.T.ravel(), 0.0, 0.0, -dist, *origin, dist - near, dist + far, 1.0]


# --------------------------------------------------------------------------- PyMOL side
_DRIVER = r'''
import json, sys
import pymol2
spec = json.load(open(sys.argv[-1]))
with pymol2.PyMOL() as p:
    c = p.cmd
    def st(k, v, *a):
        try: c.set(k, v, *a)
        except Exception: pass
    c.load(spec["pdb"], "cx"); c.remove("solvent or hydro")
    rec, lig = spec["rec"], spec["lig"]
    for ss, sel in spec["ss"]: c.alter(sel, "ss='%s'" % ss)
    c.rebuild()
    for k, v in spec["colors"].items(): c.set_color(k, v)
    for k, v in spec["settings"].items(): st(k, v)
    c.bg_color("white"); c.hide("everything")
    c.color("bb_loop", rec); c.color("bb_helix", "(%s) and ss H" % rec); c.color("bb_strand", "(%s) and ss S" % rec)
    c.show("cartoon", rec)
    for sel in spec["front"]: c.hide("cartoon", "cx and (%s)" % sel)
    # side chains live in their own object so CPK colours cannot be overridden by the ribbon's
    for k, (sel, col) in enumerate(spec["sticks"]):
        o = "sc%d" % k
        c.create(o, "cx and (%s)" % sel, zoom=0); c.hide("everything", o); c.show("sticks", o)
        c.color(col, o)
        for e, n in (("N", "bb_n"), ("O", "bb_o"), ("S", "bb_s")): c.color(n, "%s and elem %s" % (o, e))
    rec, lig = "cx and (%s)" % rec, "cx and (%s)" % lig
    c.color("bb_binder", "(%s) and elem C" % lig)
    for e, n in (("N", "bb_n"), ("O", "bb_o"), ("S", "bb_s")): c.color(n, "(%s) and elem %s" % (lig, e))
    c.show("sticks", lig); c.set_bond("stick_radius", spec["binder_radius"], lig)
    c.set_view(spec["lens_view"])
    c.png(spec["lens_png"], spec["px"], spec["px"], ray=1)
    if spec.get("pse"): c.save(spec["pse"])
    # back wall of the pocket only: clipped at the binder's own depth, so it reads as a cavity
    c.hide("everything"); st("ray_trace_mode", 0); st("surface_color", "bb_wall")
    # its own object: a surface made beside the binder would have a hole where the two touch
    c.create("shell", rec, zoom=0); c.hide("everything", "shell")
    c.show("surface", "shell and byres (shell within 7 of (%s))" % lig)
    c.set_view(spec["wall_view"])
    c.png(spec["wall_png"], spec["px"] // 2, spec["px"] // 2, ray=1)
    # whole receptor: glassy surface with the fold visible inside it
    c.hide("everything"); st("fog_start", 0.35)
    c.show("surface", "shell"); st("surface_color", "bb_shell"); st("two_sided_lighting", 1)
    st("transparency_mode", 2); st("transparency", 0.45)
    c.show("spheres", lig); c.show("cartoon", rec)
    c.set_view(spec["whole_view"])
    c.png(spec["whole_png"], spec["px"], spec["px"], ray=1)
'''

_SETTINGS: dict[str, Any] = {
    "field_of_view": FOV_DEG, "orthoscopic": 1, "ray_opaque_background": 0, "antialias": 2,
    "cartoon_fancy_helices": 1, "cartoon_fancy_sheets": 1, "cartoon_flat_sheets": 0,
    "cartoon_smooth_loops": 0, "cartoon_side_chain_helper": 0, "cartoon_discrete_colors": 1,
    "cartoon_highlight_color": "bb_edge", "cartoon_oval_length": 1.25, "cartoon_oval_width": 0.22,
    "cartoon_rect_length": 1.3, "cartoon_rect_width": 0.32, "cartoon_loop_radius": 0.27,
    "cartoon_sampling": 14, "surface_quality": 0, "light_count": 4, "ray_shadows": 0,
    "stick_radius": 0.17, "spec_reflect": 0.35, "spec_power": 120, "ambient": 0.40, "direct": 0.30, "reflect": 0.42,
    "depth_cue": 1, "fog_start": 0.42, "ray_trace_fog": 1, "hash_max": 200, "valence": 0,
    "ray_trace_mode": 1, "ray_trace_gain": 0.06, "ray_trace_disco_factor": 0.05, "ray_trace_slope_factor": 0.6, "ray_trace_depth_factor": 0.1,
}
_COLORS: dict[str, list[float]] = {
    "bb_helix": [0.58, 0.55, 0.90], "bb_strand": [0.40, 0.69, 0.92], "bb_loop": [0.80, 0.85, 0.92],
    "bb_edge": [0.86, 0.90, 0.95], "bb_pocket": [0.33, 0.45, 0.66], "bb_pin": [0.96, 0.62, 0.10],
    "bb_binder": [0.03, 0.68, 0.50], "bb_n": [0.16, 0.36, 0.87], "bb_o": [0.88, 0.17, 0.17],
    "bb_s": [0.92, 0.76, 0.15], "bb_wall": [0.86, 0.91, 0.97], "bb_shell": [0.78, 0.86, 0.95],
}


def _sel(residues: list[dict[str, Any]]) -> str:
    """PyMOL selection naming each residue explicitly, insertion codes included."""
    parts = []
    for ch in dict.fromkeys(r["chain"] for r in residues):
        ids = "+".join(f"{r['resnum']}{r['icode'].strip()}".replace("-", "\\-") for r in residues if r["chain"] == ch)
        parts.append(f"(chain {ch} and resi {ids})")
    return " or ".join(parts)


def _render_ss(residues: list[dict[str, Any]]) -> list[str]:
    """Secondary structure for the ribbon; helix/strand runs under 3 residues render as loop."""
    ss = [r["ss"] for r in residues]
    i0 = 0
    for i1 in range(1, len(ss) + 1):
        if i1 == len(ss) or ss[i1] != ss[i0] or residues[i1]["chain"] != residues[i0]["chain"]:
            if i1 - i0 < 3:
                ss[i0:i1] = ["C"] * (i1 - i0)
            i0 = i1
    return ss


def _run_pymol(spec: dict[str, Any], work: Path, outputs: list[Path], timeout_s: int) -> str | None:
    """Run the driver with whichever PyMOL is installed. Returns None on success, else diagnostics."""
    drv, sp = work / "driver.py", work / "spec.json"
    drv.write_text(_DRIVER, encoding="utf-8")
    sp.write_text(json.dumps(spec), encoding="utf-8")
    interpreters: list[str] = []
    if importlib.util.find_spec("pymol2") is not None:
        interpreters.append(sys.executable)
    pm = shutil.which("pymol")
    if pm:
        for cand in (Path(pm).parent / "python", Path(pm).resolve().parent / "python"):
            if cand.is_file():
                interpreters.append(str(cand))
    if not interpreters:
        return "PyMOL not found (install `pymol-open-source` with conda, or `pip install pymol-open-source-whl`)"
    env = {k: v for k, v in os.environ.items() if k != "PYOPENGL_PLATFORM"}
    notes: list[str] = []
    for exe in dict.fromkeys(interpreters):
        try:
            r = subprocess.run([exe, str(drv), str(sp)], capture_output=True, text=True, timeout=timeout_s, env=env)
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            notes.append(f"[{exe}] {exc}")
            continue
        if all(o.is_file() and o.stat().st_size > 500 for o in outputs):
            return None
        notes.append(f"[{exe} rc={r.returncode}] {(r.stderr or r.stdout)[-500:]}")
    return " | ".join(notes)


# --------------------------------------------------------------------------- 2D layer
def _halo(w: float = 2.6, color: str = "white") -> list[Any]:
    return [pe.withStroke(linewidth=w, foreground=color)]


def _spread(vals: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Closest positions to ``vals`` (sorted ascending) that keep ``gap`` and stay in range."""
    n = len(vals)
    if n == 0:
        return []
    gap = min(gap, (hi - lo) / max(n - 1, 1))
    y = np.asarray(vals, float) - gap * np.arange(n)
    blocks: list[list[float]] = []  # pooled-adjacent-violators
    for v in y:
        blocks.append([v, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b = blocks.pop()
            a = blocks.pop()
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]])
    fit = np.concatenate([np.full(int(k), v) for v, k in blocks])
    return list(np.clip(fit, lo, hi - gap * (n - 1)) + gap * np.arange(n))


def _draw_footprint(ax: Any, info: dict[str, Any], rot: np.ndarray, box: tuple[float, float, float, float]) -> None:
    """Flat 2D drawing of the binder; halo area = number of receptor residues within 4.5 A."""
    x0, y0, w, h = box
    lig = info["binder_atoms"]
    xyz = np.asarray([a["xyz"] for a in lig], float)
    near = np.zeros((len(info["receptor_residues"]), len(lig)), bool)
    for k, r in enumerate(info["receptor_residues"]):
        rc = np.asarray(r["coords"], float)
        near[k] = (np.linalg.norm(rc[:, None] - xyz[None], axis=-1) <= 4.5).any(axis=0)

    if info["binder_mode"] == "peptide":
        order = list(dict.fromkeys(int(a["binder_idx"]) for a in lig))
        n = len(order)
        step = min(w / max(n, 1), 0.78)
        xs = x0 + w / 2 + (np.arange(n) - (n - 1) / 2) * step
        cy = y0 + h * 0.52
        ax.plot([xs[0], xs[-1]], [cy, cy], color=BINDER, lw=3.2, solid_capstyle="round", zorder=5)
        for x, bi in zip(xs, order):
            idx = [i for i, a in enumerate(lig) if int(a["binder_idx"]) == bi]
            cnt = int(near[:, idx].any(axis=1).sum())
            ax.add_patch(Circle((x, cy), min(0.10 + 0.075 * np.sqrt(cnt), 0.40), fc=BINDER, ec="none", alpha=0.20, zorder=4))
            r_dot = min(0.21, step * 0.36)
            ax.add_patch(Circle((x, cy), r_dot, fc="white", ec=BINDER, lw=1.8, zorder=6))
            fs = min(7.4, 17 * step)
            ax.text(x, cy, lig[idx[0]]["resname"].capitalize(), ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=7)
            ax.text(x, cy - 0.40, str(lig[idx[0]]["resnum"]), ha="center", va="center", fontsize=6.6, color=MUTED, zorder=7)
            ax.text(x, cy + 0.42, str(cnt), ha="center", va="center", fontsize=7.4, fontweight="bold", color=BINDER, zorder=7)
        ax.text(xs[0] - 0.34, cy, "N", ha="center", va="center", fontsize=7.5, color=MUTED)
        ax.text(xs[-1] + 0.34, cy, "C", ha="center", va="center", fontsize=7.5, color=MUTED)
        return

    q = xyz - xyz.mean(axis=0)
    axes = np.linalg.svd(q, full_matrices=False)[2]
    flat = q @ axes[:2].T
    if (flat[:, 0] @ (q @ rot[0])) < 0:
        flat[:, 0] *= -1
    if (flat[:, 1] @ (q @ rot[1])) < 0:
        flat[:, 1] *= -1
    span = np.maximum(np.ptp(flat, axis=0), 1.0)
    s = min((w - 0.7) / span[0], (h - 0.55) / span[1], 0.42)
    pts = (flat - (flat.max(axis=0) + flat.min(axis=0)) / 2) * s + [x0 + w / 2, y0 + h / 2]
    cnt = near.sum(axis=0)
    for p, k in zip(pts, cnt):
        ax.add_patch(Circle(p, (0.055 * np.sqrt(k)) * min(s / 0.38, 1.25), fc=BINDER, ec="none", alpha=0.17, zorder=4))
    for i, j in info["binder_bonds"]:
        ax.plot(*zip(pts[i], pts[j]), color=INK, lw=2.0, solid_capstyle="round", zorder=5)
    for p, a in zip(pts, lig):
        el = a["elem"].upper()
        if el != "C":
            ax.text(*p, a["name"], ha="center", va="center", fontsize=8.2, fontweight="bold", color=ELEM_COLORS.get(el, INK),
                    path_effects=_halo(4.5), zorder=7)


def plot_hybrid_binding_figure(
    complex_pdb: str | Path,
    out_dir: str | Path,
    job_name: str,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
    uniprot_pin_resnums: list[int] | set[int] | None = None,
    uniprot_pin_seq_indices: list[int] | set[int] | None = None,
    title: str | None = None,
    metrics: dict[str, Any] | None = None,
    binder_label: str | None = None,
    max_residues: int = 12,
    render_px: int = 1900,
    dpi: int = 300,
    timeout_s: int = 900,
    save_session: bool = True,
) -> dict[str, Any]:
    """Render the hybrid 3D/2D binding-site figure for one complex.

    Returns ``{"png", "pse", "renderer", "camera"}``. Without a working PyMOL nothing is drawn:
    ``png`` is ``None`` and ``error`` says why, since a stand-in would not be the real structure.
    """
    info = analyze_atomic_interactions(
        complex_pdb, receptor_chains=receptor_chains, binder_chains=binder_chains, ligand_resname=ligand_resname,
        uniprot_pin_resnums=uniprot_pin_resnums, uniprot_pin_seq_indices=uniprot_pin_seq_indices,
    )
    items = info["interactions"][:max_residues]
    if not items:
        return {"png": None, "pse": None, "renderer": None, "error": "no receptor residue within contact distance of the binder"}
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{job_name}_hybrid_3d2d.png"
    pse = odir / f"{job_name}_hybrid_3d2d.pse"

    lig = np.asarray([a["xyz"] for a in info["binder_atoms"]], float)
    res = info["receptor_residues"]
    rec = np.asarray([a["xyz"] for r in res for a in r["atoms"]], float)
    rot = _choose_camera(info, items)

    # Lens framing: binder plus every labelled residue, then centred on both.
    key = np.vstack([lig] + [np.asarray([a["xyz"] for a in it["atoms"]], float) for it in items])
    kp = key @ rot.T
    mid = (kp[:, :2].max(axis=0) + kp[:, :2].min(axis=0)) / 2
    origin = rot.T @ np.array([mid[0], mid[1], float((lig @ rot[2]).mean())])
    half = float(np.clip(np.linalg.norm(kp[:, :2] - mid, axis=1).max() + 0.8, 8.0, 19.0))
    kz = (key - origin) @ rot[2]
    lz = (lig - origin) @ rot[2]
    w_origin = rec.mean(axis=0)
    w_xy = (np.vstack([rec, lig]) - w_origin) @ rot[:2].T
    w_half = float(np.abs(w_xy).max() + 2.5)
    rz = (rec - w_origin) @ rot[2]
    w_near = max(float(rz.max()), float(((lig - w_origin) @ rot[2]).max())) + 4.0

    sticks: list[tuple[str, str]] = []
    for it in items:
        base = _sel([it])
        atoms = "sidechain or name CA"
        if any(n in {"N", "C", "O", "CA"} for n in it["rec_atoms"][:2]):
            atoms = "sidechain or name CA+N+C+O"
        sticks.append((f"{base} and ({atoms})", "bb_pin" if it["is_uniprot_pin"] else "bb_pocket"))
    ribbon = _render_ss(res)
    ss_sel = [
        (pym, _sel([r for r, v in zip(res, ribbon) if v == code]))
        for code, pym in (("C", "L"), ("H", "H"), ("E", "S")) if code in ribbon
    ]
    # Leave out whole residues that hang between viewer and pocket; a clip plane would slice
    # ribbons open and expose their unlit insides.
    limit, keep_ids = float(kz.max()) + 1.5, {it["canonical_id"] for it in items}
    seen = [
        r["canonical_id"] in keep_ids or float((np.asarray(r["ca_xyz"], float) - origin) @ rot[2]) <= limit for r in res
    ]
    i0 = 0
    for i1 in range(1, len(res) + 1):  # drop stubs shorter than 4 residues
        if i1 == len(res) or seen[i1] != seen[i0] or res[i1]["chain"] != res[i0]["chain"]:
            if seen[i0] and i1 - i0 < 4 and not any(r["canonical_id"] in keep_ids for r in res[i0:i1]):
                seen[i0:i1] = [False] * (i1 - i0)
            i0 = i1
    hidden = [r for r, v in zip(res, seen) if not v]
    front = [_sel(hidden)] if hidden else []
    rec_sel = "polymer and (" + " or ".join(f"chain {c}" for c in receptor_chains) + ")"
    if info["binder_mode"] == "peptide":
        lig_sel = " or ".join(f"chain {c}" for c in dict.fromkeys(a["chain"] for a in info["binder_atoms"]))
    else:
        b0 = info["binder_atoms"][0]
        lig_sel = f"resn {b0['resname']} and chain {b0['chain']}" if str(b0["chain"]).strip() else f"resn {b0['resname']}"

    l_near = max(float(rz.max() + (w_origin - origin) @ rot[2]), float(kz.max())) + 4.0
    l_far = max(18.0, -float(kz.min()) + 10.0)
    fog = (l_near - float(lz.min()) + 1.0) / (l_near + l_far)   # haze starts just behind the binder

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        lens_png, wall_png, whole_png = work / "lens.png", work / "wall.png", work / "whole.png"
        spec = {
            "pdb": str(Path(complex_pdb).resolve()), "rec": rec_sel, "lig": lig_sel, "ss": ss_sel, "sticks": sticks, "front": front,
            "colors": _COLORS, "settings": {**_SETTINGS, "fog_start": round(float(np.clip(fog, 0.05, 0.95)), 3)}, "px": int(render_px),
            "binder_radius": 0.27 if info["binder_mode"] == "peptide" else 0.30,
            "lens_view": _view(rot, origin, half, l_near, l_far),
            "wall_view": _view(rot, origin, half, float(lz.mean()), 14.0),
            "whole_view": _view(rot, w_origin, w_half, w_near, -float(rz.min()) + 12.0),
            "lens_png": str(lens_png), "wall_png": str(wall_png), "whole_png": str(whole_png),
            "pse": str(pse.resolve()) if save_session else None,
        }
        err = _run_pymol(spec, work, [lens_png, wall_png, whole_png], timeout_s)
        if err:
            return {"png": None, "pse": None, "renderer": None, "error": err}
        lens_img, wall_img, whole_img = (plt.imread(str(p)) for p in (lens_png, wall_png, whole_png))

    have = {f.name for f in fm.fontManager.ttflist}
    with plt.rc_context({"font.family": [f for f in FONTS if f in have] or ["DejaVu Sans"]}):
        _compose(info, items, rot, origin, half, w_origin, w_half, lens_img, wall_img, whole_img,
                 out, title or job_name.replace("_", " "), metrics or {}, binder_label, dpi)
    return {"png": out, "pse": pse if pse.is_file() else None, "renderer": "pymol_raytraced",
            "camera": {"rotation": rot.tolist(), "origin": origin.tolist(), "half_width_A": half}}


def _compose(
    info: dict[str, Any], items: list[dict[str, Any]], rot: np.ndarray, origin: np.ndarray, half: float,
    w_origin: np.ndarray, w_half: float, lens_img: np.ndarray, wall_img: np.ndarray, whole_img: np.ndarray,
    out: Path, title: str, metrics: dict[str, Any], binder_label: str | None, dpi: int,
) -> None:
    W, H = 17.0, 9.6
    if wall_img.shape[-1] == 4:  # keep the cavity's relief but not its near-black clipped faces
        lum = wall_img[..., :3].mean(axis=-1, keepdims=True) ** 0.8
        wall_img = np.concatenate([(1 - lum) * np.array([0.66, 0.75, 0.87]) + lum * np.array([0.97, 0.985, 1.0]), wall_img[..., 3:]], axis=-1)
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    LC, LR = np.array([10.52, 4.72]), 3.72          # lens centre / radius, inches
    PC, PR = np.array([2.28, 5.10]), 1.98           # whole-protein centre / half-width

    def to_lens(xyz: np.ndarray) -> np.ndarray:
        return LC + ((np.asarray(xyz, float) - origin) @ rot[:2].T) / half * LR

    def to_whole(xyz: np.ndarray) -> np.ndarray:
        return PC + ((np.asarray(xyz, float) - w_origin) @ rot[:2].T) / w_half * PR

    # ---- zoom: circle on the whole protein, tangent lines to the lens
    sc, sr = to_whole(origin), half / w_half * PR
    d = LC - sc
    L, th = float(np.hypot(*d)), float(np.arctan2(d[1], d[0]))
    al = np.arccos(np.clip((sr - LR) / L, -1, 1))
    tang = [(sc + sr * np.array([np.cos(th + s * al), np.sin(th + s * al)]),
             LC + LR * np.array([np.cos(th + s * al), np.sin(th + s * al)])) for s in (1, -1)]
    ax.add_patch(Polygon([tang[0][0], tang[0][1], tang[1][1], tang[1][0]], closed=True, fc="#DCE9F7", ec="none", alpha=0.45, zorder=0.5))
    for a, b in tang:
        ax.plot(*zip(a, b), color="#9DB7D5", lw=1.0, zorder=0.6)

    ax.imshow(whole_img, extent=(PC[0] - PR, PC[0] + PR, PC[1] - PR, PC[1] + PR), zorder=1.5, interpolation="lanczos")
    ax.add_patch(Circle(sc, sr, fc="none", ec="white", lw=4.2, zorder=2))
    ax.add_patch(Circle(sc, sr, fc="none", ec=INK, lw=1.7, zorder=2.1))

    ax.add_patch(Circle(sc, sr, fc="white", ec="none", zorder=0.8))

    # ---- lens
    for k in range(9):
        ax.add_patch(Circle(LC + [0.03, -0.06], LR + 0.05 + 0.028 * k, fc="#1E3A5F", ec="none", alpha=0.018, zorder=2.2))
    disc = Circle(LC, LR, transform=ax.transData)
    ext = (LC[0] - LR, LC[0] + LR, LC[1] - LR, LC[1] + LR)
    g = np.hypot(*np.meshgrid(np.linspace(-1, 1, 400), np.linspace(-1, 1, 400)))[..., None]
    t = np.clip(g, 0, 1) ** 2.2
    bg = (1 - t) * np.array([1.0, 1.0, 1.0]) + t * np.array([0.885, 0.93, 0.975])
    for img, z, alpha in ((bg, 2.5, 1.0), (wall_img, 2.6, 0.62), (lens_img, 2.7, 1.0)):
        im = ax.imshow(img, extent=ext, zorder=z, alpha=alpha, interpolation="lanczos")
        im.set_clip_path(disc)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.add_patch(Circle(LC, LR + 0.035, fc="none", ec="white", lw=5.0, zorder=5.0))
    ax.add_patch(Circle(LC, LR + 0.065, fc="none", ec="#8FA9C6", lw=1.6, zorder=5.1))

    # ---- contacts, projected from the real atom coordinates
    label_boxes: list[tuple[float, float]] = []
    lig_p = to_lens(np.asarray([a["xyz"] for a in info["binder_atoms"]], float))
    shown: set[str] = {it["canonical_id"] for it in items}
    atom_xyz = {(r["canonical_id"], a["name"]): a["xyz"] for r in info["receptor_residues"] for a in r["atoms"]}
    polar = [p for p in info["polar_pairs"] if p["rec_canonical_id"] in shown]
    for it in items:
        if it["kind"] == "Hydrophobic / VdW":
            a, b = (to_lens(v) for v in _contact_atoms(it, info))
            ax.plot(*zip(a, b), color=KIND_STYLE[it["kind"]][0], lw=1.25, ls=(0, (1, 2.2)), dash_capstyle="round",
                    zorder=3.0, path_effects=_halo(2.6))
    labelled: set[str] = set()
    lines = [(to_lens(atom_xyz[(p["rec_canonical_id"], p["rec_atom"])]), lig_p[p["binder_atom_idx"]], p["rec_canonical_id"]) for p in polar]
    for p in sorted(polar, key=lambda q: q["dist_a"]):
        a = to_lens(atom_xyz[(p["rec_canonical_id"], p["rec_atom"])])
        b = lig_p[p["binder_atom_idx"]]
        col = KIND_STYLE[p["kind"]][0]
        ax.plot(*zip(a, b), color=col, lw=2.5, ls=(0, (2.4, 1.5)), zorder=3.3, path_effects=_halo(4.4))
        if p["rec_canonical_id"] in labelled:   # one distance per residue; every contact line stays
            continue
        labelled.add(p["rec_canonical_id"])
        best, best_cost = 0.5 * (a + b), np.inf
        n = np.array([-(b - a)[1], (b - a)[0]])
        n = n / max(float(np.hypot(*n)), 1e-6)
        for f in (0.5, 0.35, 0.65, 0.22):
            for off in (0.0, 0.2, -0.2, 0.34, -0.34):
                q = a + f * (b - a) + off * n
                cost = 0.5 * abs(off) + (0.6 if off == 0.0 and np.hypot(*(b - a)) < 0.75 else 0.0) + sum(max(0.0, 1 - abs(q[0] - u[0]) / 0.52) * max(0.0, 1 - abs(q[1] - u[1]) / 0.24) * 6 for u in label_boxes)
                for c0, c1, rid in lines:       # never read as belonging to a neighbour's line
                    if rid != p["rec_canonical_id"]:
                        u = np.clip((q - c0) @ (c1 - c0) / max(float((c1 - c0) @ (c1 - c0)), 1e-9), 0, 1)
                        cost += 1.6 * max(0.0, 0.26 - float(np.hypot(*(q - c0 - u * (c1 - c0))))) / 0.26
                cost += sum(max(0.0, 0.26 - float(np.hypot(*(q - v)))) * 5 for v in lig_p)
                if cost < best_cost:
                    best, best_cost = q, cost
        label_boxes.append((float(best[0]), float(best[1])))
        ax.text(*best, f"{p['dist_a']:.2f}", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=6.0,
                bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc=col, ec="white", lw=1.0))

    # ---- residue cards
    anchors = {it["canonical_id"]: to_lens(_contact_atoms(it, info)[0]) for it in items}
    by_x = sorted(items, key=lambda it: anchors[it["canonical_id"]][0])
    nl = int(np.clip(sum(anchors[it["canonical_id"]][0] < LC[0] for it in items), len(items) // 2 - 1, (len(items) + 1) // 2 + 1))
    cw, ch = 1.78, 0.66
    for side, group in ((-1, by_x[:nl]), (1, by_x[nl:])):
        group = sorted(group, key=lambda it: anchors[it["canonical_id"]][1])
        ys = _spread([float(anchors[it["canonical_id"]][1]) for it in group], ch + 0.20, 1.55, 7.95)
        for it, y in zip(group, ys):
            col, kind = KIND_STYLE[it["kind"]]
            a = anchors[it["canonical_id"]]
            dy = np.clip(y - LC[1], -LR * 0.985, LR * 0.985)
            rim = np.array([LC[0] + side * np.sqrt((LR + 0.05) ** 2 - dy**2), LC[1] + dy])
            cx = LC[0] + side * (LR + 0.62)
            # Cards hug the lens where it curves away, but stay in one tidy column.
            ax.plot([a[0], rim[0]], [a[1], rim[1]], color="#475569", lw=0.8, alpha=0.85, zorder=2.95, path_effects=_halo(2.2))
            ax.plot([rim[0], cx], [rim[1], y], color=col, lw=1.4, zorder=5.2)
            ax.add_patch(Circle(a, 0.062, fc=col, ec="white", lw=1.0, zorder=4.2))
            ax.add_patch(Circle(rim, 0.075, fc=col, ec="white", lw=1.3, zorder=5.4))
            x0 = cx if side > 0 else cx - cw
            ax.add_patch(FancyBboxPatch((x0 + 0.02, y - ch / 2 - 0.03), cw, ch, boxstyle="round,pad=0,rounding_size=0.11", fc="#1E3A5F", ec="none", alpha=0.08, zorder=5.5))
            ax.add_patch(FancyBboxPatch((x0, y - ch / 2), cw, ch, boxstyle="round,pad=0,rounding_size=0.11", fc="white",
                                        ec=PIN if it["is_uniprot_pin"] else FAINT, lw=1.8 if it["is_uniprot_pin"] else 1.0, zorder=5.6))
            star = "★ " if it["is_uniprot_pin"] else ""
            ax.text(x0 + 0.13, y + 0.135, f"{star}{it['label']}", fontsize=10.6, fontweight="bold", color="#9A5B00" if star else INK, ha="left", va="center", zorder=6)
            ax.text(x0 + cw - 0.12, y + 0.135, f"{it['display_dist_a']:.2f} Å", fontsize=9.6, fontweight="bold", color=col, ha="right", va="center", zorder=6)
            ax.text(x0 + 0.13, y - 0.155, f"{kind}  {it['rec_atoms'][0]}···{it['best_binder_reslabel']}", fontsize=7.4, color=MUTED, ha="left", va="center", zorder=6)

    # ---- left column text
    ax.text(0.42, H - 0.55, title, fontsize=21, fontweight="bold", color=INK, ha="left", va="center")
    names = {"peptide": "peptide", "small_molecule": "ligand"}
    blab = binder_label or (info["binder_atoms"][0]["resname"] if info["binder_mode"] != "peptide" else "Peptide")
    ax.text(0.42, H - 0.98, "Ray-traced from the complex coordinates, contacts measured atom to atom", fontsize=10.5, color=MUTED, ha="left", va="center")
    mx = 0.42
    for k, v in metrics.items():
        ax.text(mx, H - 1.50, str(k), fontsize=7.8, color=MUTED, ha="left", va="center")
        tv = ax.text(mx, H - 1.80, str(v), fontsize=12.4, fontweight="bold", color=INK, ha="left", va="center")
        fig.canvas.draw()
        wv = tv.get_window_extent().width / fig.dpi
        mx += max(wv, 0.078 * len(str(k))) + 0.38
    ax.text(PC[0], PC[1] - PR - 0.02, "Whole receptor, same orientation", fontsize=8.8, color=MUTED, ha="center", va="center")
    ax.plot([0.42, 4.02], [2.55, 2.55], color="#E2E8F0", lw=1.0)
    ax.text(0.42, 2.30, f"2D {names[info['binder_mode']]} footprint", fontsize=10.2, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(0.42, 0.42, "Halo area: receptor residues within 4.5 Å" + (" (count above)" if info["binder_mode"] == "peptide" else " of each atom"),
            fontsize=7.8, color=MUTED, ha="left", va="center")
    _draw_footprint(ax, info, rot, (0.42, 0.60, 3.6, 1.55))

    # ---- legend
    present = {it["kind"] for it in items}
    handles: list[Any] = [Line2D([], [], color=BINDER, lw=6, solid_capstyle="round", label=blab)]
    handles += [Line2D([], [], color=POCKET, lw=4, solid_capstyle="round", label="Pocket residue")]
    if any(it["is_uniprot_pin"] for it in items):
        handles.append(Line2D([], [], color="#F59E1A", lw=4, solid_capstyle="round", label="★ UniProt site"))
    ss = set(_render_ss(info["receptor_residues"]))
    if "H" in ss:
        handles.append(Line2D([], [], color="#948CE6", lw=6, label="α-helix"))
    if "E" in ss:
        handles.append(Line2D([], [], color="#66B0EB", lw=6, label="β-strand"))
    for k, (col, lab) in KIND_STYLE.items():
        if k in present:
            handles.append(Line2D([], [], color=col, lw=2.2, ls=(0, (1, 1.8)) if k.startswith("Hyd") else (0, (2.2, 1.3)), label=lab))
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(LC[0] / W, 0.42 / H), ncol=len(handles), frameon=False,
              fontsize=9.0, handlelength=1.7, columnspacing=1.5, handletextpad=0.6, labelcolor=INK)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
