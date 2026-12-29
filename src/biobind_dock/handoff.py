"""1-command export of top-ranked docked/co-folded poses straight into biobind-md YAML + files."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import pandas as pd
import yaml

from biobind_dock.config import DockJobConfig


def export_to_biobind_md(
    ranked_df: pd.DataFrame,
    poses: list[dict[str, Any]],
    cfg: DockJobConfig,
    receptor_pdb: str | Path,
    out_dir: str | Path,
    uniprot_reports: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Export top-N ranked poses into `biobind-md`-compatible directories and YAML configs."""
    if ranked_df.empty:
        return []

    pose_map = {p["pose_id"]: p for p in poses}
    report_map: dict[str, dict[str, Any]] = {}
    for i, rep in enumerate(uniprot_reports or []):
        key = str(rep["pose_id"]) if "pose_id" in rep else (poses[i]["pose_id"] if i < len(poses) else None)
        if key is not None:
            report_map[key] = rep
    top_n = min(int(cfg.handoff.export_top_n), len(ranked_df))
    root = Path(out_dir) / "biobind_md_handoff"
    root.mkdir(parents=True, exist_ok=True)

    ff_name = cfg.resolved_force_field()
    prod_ns = float(cfg.handoff.production_ns)
    equil_ns = round(0.2 * prod_ns, 2)
    duration_ns = prod_ns - equil_ns
    block_len = round(duration_ns / 8.0, 2)

    exported: list[dict[str, Any]] = []
    for _, row in ranked_df.head(top_n).iterrows():
        pid = str(row["pose_id"])
        pose = pose_map[pid]
        model_name = f"{cfg.job_name}_{pid}"
        pdir = root / model_name
        pdir.mkdir(parents=True, exist_ok=True)

        dst_complex = pdir / f"{model_name}_complex.pdb"
        shutil.copy2(pose["complex_pdb"], dst_complex)

        dst_rec = pdir / f"{model_name}_receptor.pdb"
        shutil.copy2(receptor_pdb, dst_rec)

        dst_lig_pdb: Path | None = None
        dst_lig_sdf: Path | None = None
        if cfg.binder_type == "small_molecule":
            res_tag = (cfg.ligand_resname or "LIG").upper()
            if pose.get("ligand_pdb") and Path(pose["ligand_pdb"]).is_file():
                dst_lig_pdb = pdir / f"{res_tag}.pdb"
                shutil.copy2(pose["ligand_pdb"], dst_lig_pdb)
            if pose.get("ligand_sdf") and Path(pose["ligand_sdf"]).is_file():
                dst_lig_sdf = pdir / f"{res_tag}_withH.sdf"
                shutil.copy2(pose["ligand_sdf"], dst_lig_sdf)

        # Populate expected_hotspots from UniProt pins engaged by this pose
        u_rep = report_map.get(pid, {})
        expected_hotspots = list(u_rep.get("contacted_pin_ids") or u_rep.get("mapped_pin_ids") or [])[:6]

        lig_type = cfg.binder_type
        if lig_type == "small_molecule":
            resname = (cfg.ligand_resname or "LIG").upper()
            md_cfg: dict[str, Any] = {
                "model_name": model_name,
                "pdb_id": cfg.pdb_id,
                "ligand_type": "small_molecule",
                "ligand_resname": resname,
                "ligand_charge": int(cfg.ligand_charge),
                "ligand_ff": "gaff2",
                "receptor_chains": list(cfg.receptor_chains),
                "ligand_chains": [],
                "receptor_molecules": [f"Protein_chain_{ch}" for ch in cfg.receptor_chains],
                "ligand_molecules": [resname],
                "cofactor_resnames": [],
                "trim_regions": {},
            }
        else:
            b_chains = list(cfg.binder_chains or ["B"])
            md_cfg = {
                "model_name": model_name,
                "pdb_id": cfg.pdb_id,
                "ligand_type": lig_type,
                "receptor_chains": list(cfg.receptor_chains),
                "ligand_chains": b_chains,
                "receptor_molecules": [f"Protein_chain_{ch}" for ch in cfg.receptor_chains],
                "ligand_molecules": [f"Protein_chain_{ch}" for ch in b_chains],
                "cofactor_resnames": [],
                "trim_regions": {},
            }

        md_cfg["md"] = {
            "force_field": ff_name,
            "water_model": "tip3p" if ff_name != "oplsaa" else "spce",
            "temperature_k": 300.0,
            "ionic_strength_m": 0.15,
            "cation": "K",
            "anion": "CL",
            "box_padding_nm": 1.2,
            "box_type": "cubic",
            "production_ns": prod_ns,
            "dt_ps": 0.002,
            "save_interval_ps": 10.0,
            "random_seed": int(cfg.seed),
        }
        md_cfg["analysis"] = {
            "equil_discard_ns": equil_ns,
            "analysis_begin_ns": equil_ns,
            "analysis_end_ns": prod_ns,
            "interaction_spacing_ns": round(duration_ns / 80.0, 3),
            "mmpbsa_spacing_ns": round(duration_ns / 40.0, 3),
            "mmpbsa_sensitivity_spacing_ns": round(duration_ns / 20.0, 3),
            "block_length_ns": block_len,
            "bootstrap_resamples": 2000,
            "random_seed": 20260801,
            "gb_model": 5,
            "gb_radii": 3,
            "internal_dielectric": 1.0,
            "external_dielectric": 78.5,
            "surface_tension": 0.0072,
            "surface_offset": 0.0,
            "run_pb_sensitivity": True,
            "pb_grid_scale": 2.0,
            "pb_fill_ratio": 4.0,
            "contact_cutoff_a": 4.5,
            "expected_hotspots": expected_hotspots,
        }

        yaml_path = pdir / f"{model_name}_biobind_md.yaml"
        yaml_path.write_text(yaml.safe_dump(md_cfg, sort_keys=False), encoding="utf-8")

        manifest = {
            "model_name": model_name,
            "rank": int(row["rank"]),
            "source_engine": str(row["engine"]),
            "complex_pdb": str(dst_complex),
            "receptor_pdb": str(dst_rec),
            "ligand_pdb": str(dst_lig_pdb) if dst_lig_pdb else None,
            "ligand_sdf": str(dst_lig_sdf) if dst_lig_sdf else None,
            "biobind_md_yaml": str(yaml_path),
            "uniprot_verdict": u_rep.get("verdict"),
            "next_step_cli": f"biobind-md validate-config {yaml_path.name}",
        }
        (pdir / "handoff_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        exported.append(manifest)

    return exported
