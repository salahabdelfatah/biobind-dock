"""Sequence-aligned UniProtKB functional site retrieval and pose validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np

PIN_FEATURE_TYPES = {"Active site", "Binding site", "Site", "Metal binding", "Mutagenesis"}
REGION_FEATURE_TYPES = {"Domain", "Region", "Motif"}


def needleman_wunsch_align(
    seq_a: str,
    seq_b: str,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
) -> tuple[str, str, dict[int, int]]:
    """Semi-global alignment with zero terminal-gap penalty.

    Designed for PDB-chain (`seq_a`) vs. canonical UniProt (`seq_b`) alignment so
    cleaved signal peptides, propeptides, or expression tags align cleanly without
    shifting internal residue numbers. Returns `(aligned_a, aligned_b, map_b1_to_a1)`.
    """
    a = seq_a.strip().upper()
    b = seq_b.strip().upper()
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return a, b, {}

    # DP score matrix and traceback (0=diag, 1=up [gap in b], 2=left [gap in a])
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    tb = np.zeros((m + 1, n + 1), dtype=np.int8)

    # Zero-cost leading gaps on either sequence (semi-global)
    for i in range(1, m + 1):
        tb[i, 0] = 1
    for j in range(1, n + 1):
        tb[0, j] = 2

    for i in range(1, m + 1):
        ai = a[i - 1]
        for j in range(1, n + 1):
            sub = match if ai == b[j - 1] else mismatch
            s_diag = dp[i - 1, j - 1] + sub
            # Free trailing gap when already at end of the other sequence
            s_up = dp[i - 1, j] + (0 if j == n else gap)
            s_left = dp[i, j - 1] + (0 if i == m else gap)

            if s_diag >= s_up and s_diag >= s_left:
                dp[i, j] = s_diag
                tb[i, j] = 0
            elif s_up >= s_left:
                dp[i, j] = s_up
                tb[i, j] = 1
            else:
                dp[i, j] = s_left
                tb[i, j] = 2

    i, j = m, n
    aln_a: list[str] = []
    aln_b: list[str] = []
    map_b1_to_a1: dict[int, int] = {}

    while i > 0 or j > 0:
        move = int(tb[i, j])
        if i > 0 and j > 0 and move == 0:
            aln_a.append(a[i - 1])
            aln_b.append(b[j - 1])
            if a[i - 1] == b[j - 1]:
                map_b1_to_a1[j] = i
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            aln_a.append(a[i - 1])
            aln_b.append("-")
            i -= 1
        else:
            aln_a.append("-")
            aln_b.append(b[j - 1])
            j -= 1

    aln_a.reverse()
    aln_b.reverse()
    return "".join(aln_a), "".join(aln_b), map_b1_to_a1


def map_uniprot_to_pdb_residues(
    pdb_chain_info: dict[str, Any],
    uniprot_sequence: str,
) -> dict[int, dict[str, Any]]:
    """Map 1-based UniProt positions onto exact PDB chain residue records via sequence alignment."""
    pdb_seq = str(pdb_chain_info["sequence"])
    residues = pdb_chain_info["residues"]
    _, _, map_b1_to_a1 = needleman_wunsch_align(pdb_seq, uniprot_sequence)

    mapped: dict[int, dict[str, Any]] = {}
    for uni_pos, pdb_idx_1 in map_b1_to_a1.items():
        if 1 <= pdb_idx_1 <= len(residues):
            res = residues[pdb_idx_1 - 1]
            mapped[int(uni_pos)] = res
    return mapped


def resolve_uniprot_accession_from_pdb(pdb_id: str, chain_id: str = "A") -> str | None:
    """Resolve a UniProtKB accession from an RCSB PDB ID + chain via PDBe SIFTS mapping API."""
    code = pdb_id.strip().lower()
    url = f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{code}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "biobind-dock/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

    uniprot_map = data.get(code, {}).get("UniProt", {})
    for acc, info in uniprot_map.items():
        for seg in info.get("mappings", []):
            if str(seg.get("chain_id", "")).upper() == chain_id.upper():
                return str(acc).upper()
    return next(iter(uniprot_map.keys()), None)


def fetch_uniprot_entry(accession: str, cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Fetch a UniProtKB entry JSON (with optional disk cache)."""
    acc = accession.strip().upper()
    if not acc:
        raise ValueError("UniProt accession must be non-empty.")

    if cache_dir is not None:
        cpath = Path(cache_dir) / f"uniprot_{acc}.json"
        if cpath.is_file():
            return json.loads(cpath.read_text(encoding="utf-8"))

    url = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "biobind-dock/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        entry = json.loads(resp.read().decode("utf-8"))

    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / f"uniprot_{acc}.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    return entry


def parse_uniprot_functional_sites(entry_json: dict[str, Any]) -> dict[str, Any]:
    """Extract curated UniProt residue-level pins and broader domain/region annotations."""
    acc = str(entry_json.get("primaryAccession", ""))
    seq = str(entry_json.get("sequence", {}).get("value", "")).upper()

    prot_desc = entry_json.get("proteinDescription", {})
    rec_name = prot_desc.get("recommendedName", {}).get("fullName", {}).get("value")
    if not rec_name:
        sub_names = prot_desc.get("submissionNames", [])
        rec_name = sub_names[0].get("fullName", {}).get("value", acc) if sub_names else acc

    pin_set: set[int] = set()
    pin_details: list[dict[str, Any]] = []
    regions: list[dict[str, Any]] = []

    for feat in entry_json.get("features", []):
        ftype = str(feat.get("type", ""))
        loc = feat.get("location", {})
        s_val = loc.get("start", {}).get("value")
        e_val = loc.get("end", {}).get("value")
        if s_val is None or e_val is None:
            continue
        start, end = int(s_val), int(e_val)
        desc = str(feat.get("description", "")).strip()
        if not desc and ftype == "Binding site":
            ligand_name = feat.get("ligand", {}).get("name", "")
            desc = str(ligand_name).strip()

        if ftype in PIN_FEATURE_TYPES and (end - start) <= 5:
            for pos in range(start, end + 1):
                pin_set.add(pos)
            pin_details.append({"type": ftype, "start": start, "end": end, "description": desc})
        elif ftype in REGION_FEATURE_TYPES or (ftype == "Binding site" and (end - start) > 5):
            regions.append({"type": ftype, "start": start, "end": end, "description": desc})

    return {
        "accession": acc,
        "protein_name": str(rec_name),
        "sequence": seq,
        "pin_residues": sorted(pin_set),
        "pin_details": pin_details,
        "regions": regions,
    }


def validate_pose_against_uniprot(
    binder_heavy_coords: np.ndarray,
    receptor_chain_map: dict[str, dict[str, Any]],
    uniprot_sites: dict[str, Any],
    pocket_mode: str,
    contact_cutoff_a: float = 4.5,
) -> dict[str, Any]:
    """Independently score whether a docked/co-folded binder engages UniProt functional sites."""
    regime = (
        "UniProt-Guided (non-blind)"
        if pocket_mode == "uniprot_auto"
        else "Blind / Independent UniProt Validation"
    )
    uni_seq = str(uniprot_sites.get("sequence", ""))
    pin_positions = [int(p) for p in uniprot_sites.get("pin_residues", [])]
    regions = list(uniprot_sites.get("regions", []))

    mapped_pins: list[dict[str, Any]] = []
    mapped_region_labels: list[tuple[str, list[dict[str, Any]]]] = []
    for _, ch_info in receptor_chain_map.items():
        pos_map = map_uniprot_to_pdb_residues(ch_info, uni_seq)
        for upos in pin_positions:
            if upos in pos_map:
                mapped_pins.append({"uniprot_pos": upos, **pos_map[upos]})
        for reg in regions:
            reg_res = [
                pos_map[p] for p in range(int(reg["start"]), int(reg["end"]) + 1) if p in pos_map
            ]
            if reg_res:
                label = f"{reg['type']}:{reg['start']}-{reg['end']}"
                if reg.get("description"):
                    label += f" ({reg['description'][:40]})"
                mapped_region_labels.append((label, reg_res))

    if mapped_pins:
        tier = "residue_level"
    elif mapped_region_labels:
        tier = "region_level"
    else:
        tier = "unannotated"

    lig_xyz = np.asarray(binder_heavy_coords, dtype=np.float64)
    if lig_xyz.ndim != 2 or lig_xyz.shape[0] == 0:
        return {
            "uniprot_accession": uniprot_sites.get("accession", ""),
            "validation_regime": regime,
            "annotation_tier": tier,
            "mapped_pin_ids": [p["canonical_id"] for p in mapped_pins],
            "contacted_pin_ids": [],
            "pin_recall": 0.0,
            "min_distance_to_pin_a": None,
            "in_annotated_region": False,
            "matched_regions": [],
            "region_contact_fraction": 0.0,
            "verdict": "Unannotated Target (Rely on ipTM/MD)" if tier == "unannotated" else "No Binder Coords",
        }

    contacted_pins: list[str] = []
    pin_dists: list[float] = []
    for p in mapped_pins:
        rc = np.asarray(p["heavy_coords"], dtype=np.float64)
        diff = rc[:, None, :] - lig_xyz[None, :, :]
        d_min = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
        pin_dists.append(d_min)
        if d_min <= contact_cutoff_a:
            contacted_pins.append(p["canonical_id"])

    min_pin_dist = float(min(pin_dists)) if pin_dists else None
    pin_recall = (len(contacted_pins) / len(mapped_pins)) if mapped_pins else 0.0

    matched_regions: list[str] = []
    reg_hits = 0
    reg_total = 0
    for label, reg_res in mapped_region_labels:
        hit_count = 0
        for rr in reg_res:
            rc = np.asarray(rr["heavy_coords"], dtype=np.float64)
            diff = rc[:, None, :] - lig_xyz[None, :, :]
            if float(np.sqrt(np.min(np.sum(diff * diff, axis=-1)))) <= contact_cutoff_a:
                hit_count += 1
        reg_total += 1
        if hit_count > 0:
            matched_regions.append(label)
            reg_hits += 1

    in_region = bool(matched_regions)
    reg_frac = (reg_hits / reg_total) if reg_total else 0.0

    if tier == "residue_level" and min_pin_dist is not None:
        if min_pin_dist <= 5.0 or len(contacted_pins) > 0:
            verdict = "Verified On-Target"
        elif min_pin_dist <= 12.0:
            verdict = "Borderline / Proximal"
        else:
            verdict = "Off-Target / Allosteric Alert"
    elif tier == "region_level":
        verdict = "Verified On-Target" if in_region else "Off-Target / Allosteric Alert"
    else:
        verdict = "Unannotated Target (Rely on ipTM/MD)"

    return {
        "uniprot_accession": uniprot_sites.get("accession", ""),
        "validation_regime": regime,
        "annotation_tier": tier,
        "mapped_pin_ids": [p["canonical_id"] for p in mapped_pins],
        "mapped_pin_uniprot_pos": [p["uniprot_pos"] for p in mapped_pins],
        "contacted_pin_ids": contacted_pins,
        "pin_recall": round(pin_recall, 4),
        "min_distance_to_pin_a": round(min_pin_dist, 3) if min_pin_dist is not None else None,
        "in_annotated_region": in_region,
        "matched_regions": matched_regions,
        "region_contact_fraction": round(reg_frac, 4),
        "verdict": verdict,
    }
