"""Unified docking & AI co-folding adapters for Boltz-2, Chai-1, and AutoDock Vina."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np
import yaml

from biobind_dock.prep import _format_pdb_atom_line, cif_to_pdb, extract_mean_bfactor_plddt


def _run_checked(cmd: list[str], cwd: Path | None = None, log_path: Path | None = None) -> str:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{combined[-2000:]}")
    return combined


# ---------------------------------------------------------------------------
# Boltz-2 Adapter
# ---------------------------------------------------------------------------
def write_boltz_yaml(
    out_yaml: str | Path,
    receptor_seqs: dict[str, str],
    binder_type: str,
    binder_seq_or_smiles: str,
    binder_chain_id: str = "B",
    pocket_contacts: list[list[Any]] | None = None,
    max_distance_a: float = 6.0,
) -> Path:
    """Write a Boltz-2 YAML input specification with optional pocket constraints."""
    sequences: list[dict[str, Any]] = []
    for chain_id, seq in receptor_seqs.items():
        sequences.append({"protein": {"id": str(chain_id), "sequence": str(seq).strip().upper()}})

    if binder_type == "small_molecule":
        sequences.append({"ligand": {"id": str(binder_chain_id), "smiles": str(binder_seq_or_smiles).strip()}})
    else:
        sequences.append({"protein": {"id": str(binder_chain_id), "sequence": str(binder_seq_or_smiles).strip().upper()}})

    payload: dict[str, Any] = {"version": 1, "sequences": sequences}
    if pocket_contacts:
        payload["constraints"] = [
            {
                "pocket": {
                    "binder": str(binder_chain_id),
                    "contacts": [[str(ch), int(idx)] for ch, idx in pocket_contacts],
                    "max_distance": float(max_distance_a),
                }
            }
        ]

    out = Path(out_yaml)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out


def run_boltz_predict(
    yaml_path: str | Path,
    out_dir: str | Path,
    num_poses: int = 5,
    seed: int = 202601,
    use_msa_server: bool = True,
    no_kernels: bool = False,
) -> Path:
    """Invoke `boltz predict` CLI on a prepared Boltz-2 YAML input."""
    boltz_bin = shutil.which("boltz")
    if boltz_bin is None:
        raise FileNotFoundError("`boltz` executable not found on PATH. Install with `pip install boltz`.")
    yaml_resolved = Path(yaml_path).resolve()
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    cmd = [
        boltz_bin, "predict", str(yaml_resolved),
        "--out_dir", str(odir),
        "--output_format", "mmcif",
        "--diffusion_samples", str(int(num_poses)),
        "--seed", str(int(seed)),
    ]
    if use_msa_server:
        cmd.append("--use_msa_server")
    if no_kernels:
        cmd.append("--no_kernels")
    print(f"Running Boltz-2 ({num_poses} samples, no_kernels={no_kernels})...", flush=True)
    try:
        _run_checked(cmd, log_path=odir / "boltz_predict.log")
    except RuntimeError as exc:
        err_low = str(exc).lower()
        kernel_markers = ("kernel", "cuequivariance", "trifast", "no_kernels", "capability")
        if not no_kernels and any(tok in err_low for tok in kernel_markers):
            print("Boltz-2 CUDA kernel issue detected; retrying with --no_kernels...", flush=True)
            _run_checked([*cmd, "--no_kernels"], log_path=odir / "boltz_predict_nokernels.log")
        else:
            raise
    return odir


def collect_boltz_poses(out_dir: str | Path, binder_chains: list[str] | None = None) -> list[dict[str, Any]]:
    """Collect ranked Boltz-2 predicted mmCIF structures, convert to PDB, and read confidences."""
    root = Path(out_dir)
    cif_files = sorted(root.rglob("*_model_*.cif"))
    poses: list[dict[str, Any]] = []
    pdb_out_dir = root / "poses_pdb"
    pdb_out_dir.mkdir(parents=True, exist_ok=True)

    for cif in cif_files:
        m = re.search(r"_model_(\d+)\.cif$", cif.name)
        idx = int(m.group(1)) if m else len(poses)
        pdb_path = pdb_out_dir / f"boltz_model_{idx}.pdb"
        cif_to_pdb(cif, pdb_path)

        conf_path = cif.parent / f"confidence_{cif.stem}.json"
        if not conf_path.is_file():
            stem_base = re.sub(r"_model_\d+$", "", cif.stem)
            alt_conf = cif.parent / f"confidence_{stem_base}.json"
            conf_path = alt_conf if alt_conf.is_file() else conf_path

        iptm = ptm = conf_score = complex_plddt = None
        if conf_path.is_file():
            cdata = json.loads(conf_path.read_text(encoding="utf-8"))
            iptm = cdata.get("iptm")
            ptm = cdata.get("ptm")
            conf_score = cdata.get("confidence_score")
            complex_plddt = cdata.get("complex_plddt")
            if complex_plddt is not None and float(complex_plddt) <= 1.05:
                complex_plddt = float(complex_plddt) * 100.0

        plddt_val = (
            float(complex_plddt)
            if complex_plddt is not None
            else extract_mean_bfactor_plddt(pdb_path, chain_ids=binder_chains)
        )
        poses.append(
            {
                "pose_id": f"boltz_model_{idx}",
                "engine": "boltz2",
                "pose_index": idx,
                "complex_pdb": pdb_path,
                "ligand_pdb": None,
                "ligand_sdf": None,
                "source_cif": cif,
                "iptm": float(iptm) if iptm is not None else None,
                "ptm": float(ptm) if ptm is not None else None,
                "plddt": float(plddt_val) if np.isfinite(plddt_val) else None,
                "confidence_score": float(conf_score) if conf_score is not None else None,
                "vina_kcal_mol": None,
            }
        )

    poses.sort(key=lambda item: (item["pose_index"]))
    return poses


# ---------------------------------------------------------------------------
# Chai-1 Adapter
# ---------------------------------------------------------------------------
def write_chai_inputs(
    out_dir: str | Path,
    receptor_seqs: dict[str, str],
    binder_type: str,
    binder_seq_or_smiles: str,
    binder_chain_id: str = "B",
    pocket_contacts: list[list[Any]] | None = None,
    chain_info: dict[str, dict[str, Any]] | None = None,
    max_distance_a: float = 8.0,
) -> dict[str, Path | None]:
    """Write Chai-1 multi-entity FASTA and optional 10-column restraints CSV."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    fasta_lines: list[str] = []
    for chain_id, seq in receptor_seqs.items():
        fasta_lines.append(f">protein|name=chain_{chain_id}")
        fasta_lines.append(str(seq).strip().upper())

    if binder_type == "small_molecule":
        fasta_lines.append(f">ligand|name=lig_{binder_chain_id}")
        fasta_lines.append(str(binder_seq_or_smiles).strip())
    else:
        fasta_lines.append(f">protein|name=chain_{binder_chain_id}")
        fasta_lines.append(str(binder_seq_or_smiles).strip().upper())

    fasta_path = odir / "complex.fasta"
    fasta_path.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

    restraint_path: Path | None = None
    if pocket_contacts:
        restraint_path = odir / "restraints.csv"
        headers = [
            "restraint_id", "chainA", "res_idxA", "chainB", "res_idxB",
            "connection_type", "confidence", "min_distance_angstrom", "max_distance_angstrom", "comment",
        ]
        with restraint_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            for idx, (ch, seq_idx_1) in enumerate(pocket_contacts):
                aa_letter = "X"
                if chain_info and ch in chain_info:
                    res_list = chain_info[ch]["residues"]
                    if 1 <= int(seq_idx_1) <= len(res_list):
                        aa_letter = res_list[int(seq_idx_1) - 1]["aa"]
                writer.writerow(
                    [
                        f"pocket_{idx}",
                        str(ch),
                        f"{aa_letter}{int(seq_idx_1)}",
                        str(binder_chain_id),
                        "",
                        "pocket",
                        1.0,
                        0.0,
                        float(max_distance_a),
                        "biobind-dock pocket restraint",
                    ]
                )

    return {"fasta_path": fasta_path, "constraint_path": restraint_path}


def run_chai_predict(
    fasta_path: str | Path,
    out_dir: str | Path,
    constraint_path: str | Path | None = None,
    num_poses: int = 5,
    seed: int = 202601,
) -> Path:
    """Run Chai-1 inference via `chai_lab.chai1.run_inference` or `chai-lab fold` CLI."""
    fasta_resolved = Path(fasta_path).resolve()
    odir = Path(out_dir).resolve()
    cons_resolved = Path(constraint_path).resolve() if constraint_path else None
    odir.mkdir(parents=True, exist_ok=True)
    try:
        from chai_lab.chai1 import run_inference

        run_inference(
            fasta_file=fasta_resolved,
            output_dir=odir,
            constraint_path=cons_resolved,
            num_trunk_recycles=3,
            num_diffn_timesteps=200,
            num_diffn_samples=int(num_poses),
            seed=int(seed),
        )
        return odir
    except ImportError:
        chai_bin = shutil.which("chai-lab")
        if chai_bin is None:
            raise FileNotFoundError("Neither `chai_lab` Python package nor `chai-lab` CLI found.")
        cmd = [chai_bin, "fold", str(fasta_resolved), str(odir)]
        if cons_resolved:
            cmd.extend(["--constraint", str(cons_resolved)])
        _run_checked(cmd, log_path=odir / "chai_predict.log")
        return odir


def collect_chai_poses(out_dir: str | Path, binder_chains: list[str] | None = None) -> list[dict[str, Any]]:
    """Collect Chai-1 `pred.model_idx_*.cif` models and `scores.model_idx_*.npz` metrics."""
    root = Path(out_dir)
    pdb_out_dir = root / "poses_pdb"
    pdb_out_dir.mkdir(parents=True, exist_ok=True)
    poses: list[dict[str, Any]] = []

    for cif in sorted(root.rglob("pred.model_idx_*.cif")):
        m = re.search(r"pred\.model_idx_(\d+)\.cif$", cif.name)
        idx = int(m.group(1)) if m else len(poses)
        pdb_path = pdb_out_dir / f"chai_model_{idx}.pdb"
        cif_to_pdb(cif, pdb_path)

        score_npz = cif.parent / f"scores.model_idx_{idx}.npz"
        iptm = ptm = agg = None
        if score_npz.is_file():
            data = np.load(score_npz, allow_pickle=True)
            if "iptm" in data:
                iptm = float(np.asarray(data["iptm"]).ravel()[0])
            if "ptm" in data:
                ptm = float(np.asarray(data["ptm"]).ravel()[0])
            if "aggregate_score" in data:
                agg = float(np.asarray(data["aggregate_score"]).ravel()[0])

        plddt_val = extract_mean_bfactor_plddt(pdb_path, chain_ids=binder_chains)
        poses.append(
            {
                "pose_id": f"chai_model_{idx}",
                "engine": "chai1",
                "pose_index": idx,
                "complex_pdb": pdb_path,
                "ligand_pdb": None,
                "ligand_sdf": None,
                "source_cif": cif,
                "iptm": iptm,
                "ptm": ptm,
                "plddt": float(plddt_val) if np.isfinite(plddt_val) else None,
                "confidence_score": agg,
                "vina_kcal_mol": None,
            }
        )
    poses.sort(key=lambda item: item["pose_index"])
    return poses


# ---------------------------------------------------------------------------
# AutoDock Vina Adapter
# ---------------------------------------------------------------------------
def _randomize_sdf_coordinates(sdf_path: Path, seed: int = 202601) -> None:
    """Apply random rigid-body rotation and translation to prevent crystal coordinate leakage."""
    rng = np.random.default_rng(seed)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    shift = rng.uniform(-25.0, 25.0, size=3)

    lines = sdf_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 5:
        return
    try:
        n_atoms = int(lines[3][:3].strip())
    except ValueError:
        return

    coords = []
    for idx in range(4, 4 + n_atoms):
        if idx >= len(lines):
            return
        coords.append([float(lines[idx][0:10]), float(lines[idx][10:20]), float(lines[idx][20:30])])
    arr = np.asarray(coords, dtype=np.float64)
    arr = (arr - arr.mean(axis=0)) @ q_mat.T + shift
    for k in range(n_atoms):
        ln = lines[4 + k]
        lines[4 + k] = f"{arr[k, 0]:10.4f}{arr[k, 1]:10.4f}{arr[k, 2]:10.4f}" + ln[30:]
    sdf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_RIGID_RECEPTOR_STRIP_PREFIXES = ("ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF", "MODEL", "ENDMDL")


def _sanitize_rigid_receptor_pdbqt(pdbqt_path: Path) -> None:
    """Strip any ligand torsion/model tags that OpenBabel may emit in rigid receptor PDBQTs."""
    lines = pdbqt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    cleaned = [
        ln for ln in lines
        if not ln.lstrip().startswith(_RIGID_RECEPTOR_STRIP_PREFIXES)
    ]
    pdbqt_path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")


def prepare_vina_receptor(receptor_pdb: str | Path, out_pdbqt: str | Path) -> Path:
    """Convert a clean receptor PDB to rigid Vina PDBQT (`obabel -xr -p 7.4`)."""
    obabel = shutil.which("obabel")
    if obabel is None:
        raise FileNotFoundError("`obabel` executable not found on PATH.")
    rec_resolved = Path(receptor_pdb).resolve()
    out = Path(out_pdbqt).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_checked([obabel, "-ipdb", str(rec_resolved), "-opdbqt", "-O", str(out), "-xr", "-p", "7.4"])
    if out.is_file() and out.stat().st_size > 0:
        _sanitize_rigid_receptor_pdbqt(out)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"OpenBabel produced empty receptor PDBQT: {out}")
    return out


def prepare_vina_ligand(
    out_dir: str | Path,
    smiles: str | None = None,
    input_file: str | Path | None = None,
    resname: str = "LIG",
    randomize_pose: bool = True,
    seed: int = 202601,
) -> dict[str, Path]:
    """Generate a physiological (`pH 7.4`) 3D ligand SDF and flexible Vina PDBQT."""
    obabel = shutil.which("obabel")
    if obabel is None:
        raise FileNotFoundError("`obabel` executable not found on PATH.")
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    sdf_path = odir / f"{resname}_prep.sdf"
    pdbqt_path = odir / f"{resname}_prep.pdbqt"

    if smiles:
        _run_checked([obabel, f"-:{smiles}", "--gen3d", "-p", "7.4", "-O", str(sdf_path)])
    elif input_file is not None:
        src = Path(input_file).resolve()
        fmt = "pdb" if src.suffix.lower() == ".pdb" else "sdf"
        _run_checked([obabel, f"-i{fmt}", str(src), "-osdf", "-p", "7.4", "-O", str(sdf_path)])
    else:
        raise ValueError("prepare_vina_ligand requires either `smiles` or `input_file`.")

    if randomize_pose and sdf_path.is_file():
        _randomize_sdf_coordinates(sdf_path, seed=seed)

    _run_checked([obabel, "-isdf", str(sdf_path), "-opdbqt", "-O", str(pdbqt_path)])
    if not pdbqt_path.is_file() or pdbqt_path.stat().st_size == 0:
        raise RuntimeError(f"OpenBabel produced empty ligand PDBQT: {pdbqt_path}")
    return {"sdf": sdf_path, "pdbqt": pdbqt_path}


def _pdbqt_block_to_pdb(block_lines: list[str], out_pdb: Path, resname: str = "LIG", chain_id: str = "B") -> Path:
    serial = 0
    used_names: set[str] = set()
    elem_counts: dict[str, int] = {}
    out_lines: list[str] = []
    for raw in block_lines:
        rec = raw[:6].strip().upper()
        if rec not in {"ATOM", "HETATM"} or len(raw) < 54:
            continue
        atom_name = raw[12:16].strip()
        ad_type = raw[77:].strip() if len(raw) >= 78 else ""
        elem_map = {"HD": "H", "OA": "O", "NA": "N", "SA": "S", "CL": "CL", "BR": "BR", "A": "C"}
        elem = elem_map.get(ad_type.upper(), re.sub(r"[^A-Za-z]", "", ad_type)[:2].upper())
        if not elem:
            elem = re.sub(r"[^A-Za-z]", "", atom_name)[:1].upper() or "C"
        if elem == "H":
            continue
        if not atom_name or not any(ch.isdigit() for ch in atom_name) or atom_name in used_names:
            count = elem_counts.get(elem, 0) + 1
            candidate = f"{elem}{count}"[:4]
            while candidate in used_names:
                count += 1
                candidate = f"{elem}{count}"[:4]
            elem_counts[elem] = count
            atom_name = candidate
        used_names.add(atom_name)
        x = float(raw[30:38])
        y = float(raw[38:46])
        z = float(raw[46:54])
        serial += 1
        out_lines.append(_format_pdb_atom_line("HETATM", serial, atom_name, resname, chain_id, 1, "", x, y, z, 1.0, 0.0, elem))
    out_lines.append("END")
    out_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return out_pdb


def parse_vina_pdbqt_models(
    docked_pdbqt: str | Path,
    out_dir: str | Path,
    resname: str = "LIG",
    chain_id: str = "B",
    receptor_pdb: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Split a multi-model AutoDock Vina PDBQT into per-pose scores, PDBQT, PDB, and optional complex."""
    src = Path(docked_pdbqt)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    obabel = shutil.which("obabel")

    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: list[list[str]] = []
    cur: list[str] = []
    in_model = False

    for ln in lines:
        if ln.startswith("MODEL"):
            in_model = True
            cur = []
            continue
        if ln.startswith("ENDMDL"):
            if cur:
                blocks.append(cur)
            cur = []
            in_model = False
            continue
        if in_model:
            cur.append(ln)
    if cur:
        blocks.append(cur)
    if not blocks and any(ln.startswith(("ATOM", "HETATM")) for ln in lines):
        blocks = [lines]

    poses: list[dict[str, Any]] = []
    for k, blk in enumerate(blocks, start=1):
        score = None
        for ln in blk:
            m = re.search(r"REMARK\s+VINA\s+RESULT:\s*(-?\d+(?:\.\d+)?)", ln)
            if m:
                score = float(m.group(1))
                break

        pose_pdbqt = odir / f"vina_pose_{k}.pdbqt"
        pose_pdb = odir / f"vina_pose_{k}_ligand.pdb"
        pose_sdf = odir / f"vina_pose_{k}_ligand.sdf"
        pose_pdbqt.write_text("\n".join(blk) + "\n", encoding="utf-8")
        _pdbqt_block_to_pdb(blk, pose_pdb, resname=resname, chain_id=chain_id)

        sdf_out: Path | None = None
        if obabel is not None:
            proc = subprocess.run([obabel, "-ipdbqt", str(pose_pdbqt), "-osdf", "-O", str(pose_sdf)], capture_output=True)
            if proc.returncode == 0 and pose_sdf.is_file() and pose_sdf.stat().st_size > 0:
                sdf_out = pose_sdf

        complex_pdb: Path | None = None
        if receptor_pdb is not None:
            complex_pdb = odir / f"vina_pose_{k}_complex.pdb"
            merge_receptor_and_ligand_pdb(receptor_pdb, pose_pdb, complex_pdb)

        poses.append(
            {
                "pose_id": f"vina_pose_{k}",
                "engine": "vina",
                "pose_index": k - 1,
                "complex_pdb": complex_pdb or pose_pdb,
                "ligand_pdb": pose_pdb,
                "ligand_sdf": sdf_out,
                "source_cif": None,
                "iptm": None,
                "ptm": None,
                "plddt": None,
                "confidence_score": None,
                "vina_kcal_mol": score,
            }
        )
    return poses


def merge_receptor_and_ligand_pdb(
    receptor_pdb: str | Path,
    ligand_pdb: str | Path,
    out_complex_pdb: str | Path,
) -> Path:
    """Merge clean receptor PDB and docked small-molecule ligand PDB with proper TER/END."""
    rec_lines = [
        ln for ln in Path(receptor_pdb).read_text(encoding="utf-8").splitlines()
        if ln[:6].strip() in {"ATOM", "TER"}
    ]
    if rec_lines and not rec_lines[-1].startswith("TER"):
        rec_lines.append("TER")
    lig_lines = [
        ln for ln in Path(ligand_pdb).read_text(encoding="utf-8").splitlines()
        if ln[:6].strip() in {"ATOM", "HETATM"}
    ]
    out = Path(out_complex_pdb)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join([*rec_lines, *lig_lines, "TER", "END"]) + "\n", encoding="utf-8")
    return out


def run_vina_docking(
    receptor_pdb: str | Path,
    out_dir: str | Path,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    smiles: str | None = None,
    ligand_file: str | Path | None = None,
    resname: str = "LIG",
    num_poses: int = 9,
    exhaustiveness: int = 16,
    randomize_pose: bool = True,
    seed: int = 202601,
) -> list[dict[str, Any]]:
    """Run end-to-end AutoDock Vina docking and return standardized pose records."""
    vina_bin = shutil.which("vina")
    if vina_bin is None:
        raise FileNotFoundError("`vina` executable not found on PATH. Install via conda-forge `vina`.")

    rec_resolved = Path(receptor_pdb).resolve()
    odir = Path(out_dir).resolve()
    lig_resolved = Path(ligand_file).resolve() if ligand_file is not None else None
    odir.mkdir(parents=True, exist_ok=True)
    rec_pdbqt = prepare_vina_receptor(rec_resolved, odir / "receptor.pdbqt")
    lig = prepare_vina_ligand(
        odir / "ligand_prep",
        smiles=smiles,
        input_file=lig_resolved,
        resname=resname,
        randomize_pose=randomize_pose,
        seed=seed,
    )
    docked_pdbqt = odir / "docked_poses.pdbqt"
    cmd = [
        vina_bin,
        "--receptor", str(rec_pdbqt),
        "--ligand", str(lig["pdbqt"]),
        "--center_x", f"{center[0]:.3f}",
        "--center_y", f"{center[1]:.3f}",
        "--center_z", f"{center[2]:.3f}",
        "--size_x", f"{size[0]:.3f}",
        "--size_y", f"{size[1]:.3f}",
        "--size_z", f"{size[2]:.3f}",
        "--exhaustiveness", str(int(exhaustiveness)),
        "--num_modes", str(int(num_poses)),
        "--seed", str(int(seed)),
        "--out", str(docked_pdbqt),
    ]
    _run_checked(cmd, cwd=odir, log_path=odir / "vina.log")
    return parse_vina_pdbqt_models(
        docked_pdbqt,
        out_dir=odir / "poses",
        resname=resname,
        chain_id="B",
        receptor_pdb=rec_resolved,
    )
