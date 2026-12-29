"""Structure fetching, pure-Python mmCIF->PDB conversion, cleaning, and sequence extraction."""

from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any
import urllib.error
import urllib.request

import numpy as np

AA3_TO_AA1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Common modified/protonation-state residue names
    "MSE": "M", "SEC": "U", "PYL": "O",
    "HSD": "H", "HSE": "H", "HSP": "H", "HID": "H", "HIE": "H", "HIP": "H",
    "CYX": "C", "ASH": "D", "GLH": "E", "LYN": "K",
}

WATER_RESNAMES = {"HOH", "WAT", "TIP3", "TIP3P", "SOL", "DOD"}


def _is_hydrogen(atom_name: str, element: str) -> bool:
    el = element.strip().upper()
    if el in {"H", "D"}:
        return True
    name = atom_name.strip().upper()
    return name.startswith("H") or (len(name) >= 2 and name[0].isdigit() and name[1] == "H")


def _format_pdb_atom_line(
    rec: str,
    serial: int,
    atom_name: str,
    resname: str,
    chain: str,
    resnum: int,
    icode: str,
    x: float,
    y: float,
    z: float,
    occ: float = 1.0,
    bfac: float = 0.0,
    element: str = "",
) -> str:
    atom_clean = atom_name.strip()
    if len(atom_clean) < 4 and len(element.strip()) <= 1:
        atom_fmt = f" {atom_clean:<3}"
    else:
        atom_fmt = f"{atom_clean:<4}"[:4]
    chain_fmt = (chain.strip() or "A")[0]
    icode_fmt = (icode.strip() or " ")[0] if icode not in {".", "?"} else " "
    elem_fmt = (element.strip() or atom_clean[:1]).upper()[:2]
    res_fmt = resname.strip().upper()[:3]
    serial_wrapped = ((serial - 1) % 99999) + 1
    resnum_wrapped = resnum % 10000 if resnum >= 0 else resnum
    return (
        f"{rec:<6}{serial_wrapped:5d} {atom_fmt} {res_fmt:>3} {chain_fmt}{resnum_wrapped:4d}{icode_fmt}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}          {elem_fmt:>2}"
    )


def cif_to_pdb(cif_path: str | Path, out_pdb: str | Path, model_num: int = 1) -> Path:
    """Convert an mmCIF `_atom_site` table into a clean fixed-width PDB file (pure Python)."""
    src = Path(cif_path)
    out = Path(out_pdb)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
    col_names: list[str] = []
    rows: list[list[str]] = []

    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped == "loop_":
            i += 1
            headers: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            if headers and headers[0].startswith("_atom_site."):
                col_names = [h.split(".", 1)[1] for h in headers]
                while i < n:
                    cur = lines[i].strip()
                    if not cur or cur.startswith("#"):
                        if cur.startswith("#"):
                            i += 1
                            break
                        i += 1
                        continue
                    if cur.startswith("loop_") or cur.startswith("data_") or cur.startswith("_"):
                        break
                    try:
                        tokens = shlex.split(cur)
                    except ValueError:
                        tokens = cur.split()
                    if len(tokens) >= len(col_names):
                        rows.append(tokens[: len(col_names)])
                    i += 1
                break
            continue
        i += 1

    if not col_names or not rows:
        raise ValueError(f"No _atom_site loop records found in mmCIF file: {src}")

    idx = {name: pos for pos, name in enumerate(col_names)}

    def _val(row: list[str], primary: str, fallback: str | None = None, default: str = "") -> str:
        if primary in idx:
            v = row[idx[primary]]
            if v not in {".", "?"}:
                return v
        if fallback and fallback in idx:
            v = row[idx[fallback]]
            if v not in {".", "?"}:
                return v
        return default

    pdb_lines: list[str] = []
    serial = 0
    prev_chain: str | None = None
    prev_rec: str | None = None
    seen_atoms: set[tuple[str, int, str, str]] = set()

    for row in rows:
        m_str = _val(row, "pdbx_PDB_model_num", default="1")
        try:
            if int(float(m_str)) != model_num:
                continue
        except ValueError:
            pass

        rec = _val(row, "group_PDB", default="ATOM").upper()
        if rec not in {"ATOM", "HETATM"}:
            continue
        alt = _val(row, "label_alt_id", default="")
        if alt not in {"", "A"}:
            continue

        chain = _val(row, "auth_asym_id", "label_asym_id", "A")
        resname = _val(row, "auth_comp_id", "label_comp_id", "UNK")
        resnum_raw = _val(row, "auth_seq_id", "label_seq_id", "1")
        try:
            resnum = int(float(resnum_raw))
        except ValueError:
            resnum = 1
        icode = _val(row, "pdbx_PDB_ins_code", default="")
        atom_name = _val(row, "auth_atom_id", "label_atom_id", "X")
        element = _val(row, "type_symbol", default="")
        x = float(_val(row, "Cartn_x", default="0.0"))
        y = float(_val(row, "Cartn_y", default="0.0"))
        z = float(_val(row, "Cartn_z", default="0.0"))
        occ = float(_val(row, "occupancy", default="1.0"))
        bfac = float(_val(row, "B_iso_or_equiv", default="0.0"))

        key = (chain, resnum, icode, atom_name.strip())
        if key in seen_atoms:
            continue
        seen_atoms.add(key)

        if prev_chain is not None and (chain != prev_chain or rec != prev_rec):
            pdb_lines.append("TER")
        prev_chain = chain
        prev_rec = rec
        serial += 1
        pdb_lines.append(
            _format_pdb_atom_line(rec, serial, atom_name, resname, chain, resnum, icode, x, y, z, occ, bfac, element)
        )

    if not pdb_lines:
        raise ValueError(f"No valid ATOM/HETATM lines parsed from {src}.")
    pdb_lines.append("TER")
    pdb_lines.append("END")
    out.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")
    return out


def fetch_rcsb_structure(pdb_id: str, out_dir: str | Path) -> Path:
    """Download an experimental PDB file from RCSB, falling back to mmCIF conversion if needed."""
    code = pdb_id.strip().upper()
    if len(code) != 4 or not code.isalnum():
        raise ValueError(f"Invalid 4-character RCSB PDB ID: {pdb_id!r}")
    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = dest_dir / f"{code}.pdb"
    if pdb_path.is_file() and pdb_path.stat().st_size > 0:
        return pdb_path

    try:
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{code}.pdb", pdb_path)
        if pdb_path.is_file() and pdb_path.stat().st_size > 0:
            return pdb_path
    except urllib.error.URLError:
        pdb_path.unlink(missing_ok=True)

    cif_path = dest_dir / f"{code}.cif"
    urllib.request.urlretrieve(f"https://files.rcsb.org/download/{code}.cif", cif_path)
    return cif_to_pdb(cif_path, pdb_path)


def split_and_clean_structure(
    pdb_path: str | Path,
    out_dir: str | Path,
    job_name: str,
    receptor_chains: list[str],
    binder_chains: list[str] | None = None,
    ligand_resname: str | None = None,
) -> dict[str, Path | None]:
    """Split a PDB/mmCIF into clean receptor, reference binder, and/or reference ligand PDBs.

    Reference binder/ligand files are strictly reserved for post-docking benchmark scoring
    and are never passed as coordinate priors during blind docking or co-folding.
    """
    src = Path(pdb_path)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    if src.suffix.lower() in {".cif", ".mmcif"}:
        converted = odir / f"{src.stem}_converted.pdb"
        cif_to_pdb(src, converted)
        lines = converted.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        lines = src.read_text(encoding="utf-8", errors="replace").splitlines()

    rec_set = set(receptor_chains)
    bind_set = set(binder_chains or [])
    lig_target = ligand_resname.strip().upper() if ligand_resname else None

    rec_lines: list[str] = []
    bind_lines: list[str] = []
    lig_lines: list[str] = []
    seen_rec: set[tuple[str, int, str, str]] = set()
    seen_bind: set[tuple[str, int, str, str]] = set()
    seen_lig: set[tuple[str, int, str]] = set()
    first_lig_instance: tuple[str, int] | None = None
    last_rec_ch: str | None = None
    last_bind_ch: str | None = None

    for raw in lines:
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if rec not in {"ATOM", "HETATM"} or len(raw) < 54:
            continue
        atom_name = raw[12:16]
        alt = raw[16]
        if alt not in {" ", "A"}:
            continue
        resname = raw[17:20].strip().upper()
        chain = raw[21].strip() or "A"
        try:
            resnum = int(raw[22:26].strip())
        except ValueError:
            continue
        icode = raw[26] if len(raw) > 26 else " "
        elem = raw[76:78] if len(raw) >= 78 else ""
        if resname in WATER_RESNAMES or _is_hydrogen(atom_name, elem):
            continue

        norm = raw[:16] + " " + raw[17:]
        if rec == "ATOM" and chain in rec_set:
            key = (chain, resnum, icode, atom_name.strip())
            if key in seen_rec:
                continue
            seen_rec.add(key)
            if last_rec_ch is not None and chain != last_rec_ch:
                rec_lines.append("TER")
            last_rec_ch = chain
            rec_lines.append(norm)
        elif rec == "ATOM" and chain in bind_set:
            key = (chain, resnum, icode, atom_name.strip())
            if key in seen_bind:
                continue
            seen_bind.add(key)
            if last_bind_ch is not None and chain != last_bind_ch:
                bind_lines.append("TER")
            last_bind_ch = chain
            bind_lines.append(norm)
        elif rec == "HETATM" and lig_target and resname == lig_target:
            if first_lig_instance is None:
                first_lig_instance = (chain, resnum)
            elif (chain, resnum) != first_lig_instance:
                continue
            lkey = (chain, resnum, atom_name.strip())
            if lkey in seen_lig:
                continue
            seen_lig.add(lkey)
            lig_lines.append(norm)

    if not rec_lines:
        raise ValueError(f"No receptor ATOM records found for chains {sorted(rec_set)} in {src}.")

    rec_pdb = odir / f"{job_name}_receptor_clean.pdb"
    rec_pdb.write_text("\n".join([*rec_lines, "TER", "END"]) + "\n", encoding="utf-8")

    bind_pdb: Path | None = None
    if bind_lines:
        bind_pdb = odir / f"{job_name}_reference_binder.pdb"
        bind_pdb.write_text("\n".join([*bind_lines, "TER", "END"]) + "\n", encoding="utf-8")

    lig_pdb: Path | None = None
    if lig_lines:
        lig_pdb = odir / f"{job_name}_reference_ligand.pdb"
        lig_pdb.write_text("\n".join([*lig_lines, "END"]) + "\n", encoding="utf-8")

    return {
        "receptor_pdb": rec_pdb,
        "reference_binder_pdb": bind_pdb,
        "reference_ligand_pdb": lig_pdb,
    }


def extract_chain_sequences(pdb_path: str | Path) -> dict[str, dict[str, Any]]:
    """Extract per-chain 1-letter sequences, residue metadata, and heavy/CA coordinates."""
    src = Path(pdb_path)
    if src.suffix.lower() in {".cif", ".mmcif"}:
        tmp = src.with_suffix(".tmp_seq.pdb")
        cif_to_pdb(src, tmp)
        lines = tmp.read_text(encoding="utf-8", errors="replace").splitlines()
        tmp.unlink(missing_ok=True)
    else:
        lines = src.read_text(encoding="utf-8", errors="replace").splitlines()

    chain_res_order: dict[str, list[tuple[int, str]]] = {}
    chain_res_data: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}

    for raw in lines:
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if rec != "ATOM" or len(raw) < 54:
            continue
        alt = raw[16]
        if alt not in {" ", "A"}:
            continue
        atom_name = raw[12:16].strip()
        resname = raw[17:20].strip().upper()
        chain = raw[21].strip() or "A"
        try:
            resnum = int(raw[22:26].strip())
        except ValueError:
            continue
        icode = (raw[26].strip() if len(raw) > 26 else "")
        elem = raw[76:78] if len(raw) >= 78 else ""
        if _is_hydrogen(atom_name, elem):
            continue
        xyz = np.array([float(raw[30:38]), float(raw[38:46]), float(raw[46:54])], dtype=np.float64)

        rkey = (resnum, icode)
        cmap = chain_res_data.setdefault(chain, {})
        if rkey not in cmap:
            chain_res_order.setdefault(chain, []).append(rkey)
            cmap[rkey] = {
                "chain": chain,
                "resname": resname,
                "aa": AA3_TO_AA1.get(resname, "X"),
                "resnum": resnum,
                "icode": icode,
                "canonical_id": f"{chain}:{resname}:{resnum}{icode}",
                "ca_xyz": None,
                "bb_coords": {},
                "heavy_list": [],
            }
        entry = cmap[rkey]
        entry["heavy_list"].append(xyz)
        if atom_name == "CA" and entry["ca_xyz"] is None:
            entry["ca_xyz"] = xyz
        if atom_name in {"N", "CA", "C", "O"} and atom_name not in entry["bb_coords"]:
            entry["bb_coords"][atom_name] = xyz

    result: dict[str, dict[str, Any]] = {}
    for chain, order in chain_res_order.items():
        residues: list[dict[str, Any]] = []
        seq_chars: list[str] = []
        for seq_idx_1, rkey in enumerate(order, start=1):
            item = chain_res_data[chain][rkey]
            heavy_coords = np.asarray(item.pop("heavy_list"), dtype=np.float64)
            ca_xyz = item["ca_xyz"] if item["ca_xyz"] is not None else heavy_coords.mean(axis=0)
            item["ca_xyz"] = ca_xyz
            item["heavy_coords"] = heavy_coords
            item["seq_idx_1"] = seq_idx_1
            residues.append(item)
            seq_chars.append(item["aa"])
        result[chain] = {
            "sequence": "".join(seq_chars),
            "residues": residues,
        }
    return result


def load_heavy_atoms_from_pdb(
    pdb_path: str | Path,
    chains: list[str] | set[str] | None = None,
    include_hetatm: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Load heavy-atom 3D coordinates and uppercase element symbols from a PDB file."""
    cfilter = set(chains) if chains is not None else None
    coords: list[list[float]] = []
    elements: list[str] = []

    for raw in Path(pdb_path).read_text(encoding="utf-8", errors="replace").splitlines():
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if rec == "ATOM":
            pass
        elif rec == "HETATM" and include_hetatm:
            pass
        else:
            continue
        if len(raw) < 54:
            continue
        resname = raw[17:20].strip().upper()
        if resname in WATER_RESNAMES:
            continue
        chain = raw[21].strip() or "A"
        if cfilter is not None and chain not in cfilter:
            continue
        alt = raw[16]
        if alt not in {" ", "A"}:
            continue
        atom_name = raw[12:16].strip()
        elem = (raw[76:78].strip() if len(raw) >= 78 else "").upper()
        if _is_hydrogen(atom_name, elem):
            continue
        if not elem:
            letters = "".join(ch for ch in atom_name if ch.isalpha())
            elem = (letters[:2] if letters[:2] in {"CL", "BR", "MG", "ZN", "CA", "FE", "NA"} else letters[:1]).upper() or "C"
        coords.append([float(raw[30:38]), float(raw[38:46]), float(raw[46:54])])
        elements.append(elem)

    if not coords:
        return np.empty((0, 3), dtype=np.float64), []
    return np.asarray(coords, dtype=np.float64), elements


def extract_mean_bfactor_plddt(
    pdb_or_cif_path: str | Path,
    chain_ids: list[str] | set[str] | None = None,
) -> float:
    """Compute mean B-factor/pLDDT (scaled to 0-100 if stored in 0-1) from a PDB or mmCIF."""
    src = Path(pdb_or_cif_path)
    if src.suffix.lower() in {".cif", ".mmcif"}:
        tmp = src.with_suffix(".tmp_bfac.pdb")
        cif_to_pdb(src, tmp)
        lines = tmp.read_text(encoding="utf-8", errors="replace").splitlines()
        tmp.unlink(missing_ok=True)
    else:
        lines = src.read_text(encoding="utf-8", errors="replace").splitlines()

    cfilter = set(chain_ids) if chain_ids is not None else None
    vals: list[float] = []
    for raw in lines:
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if rec not in {"ATOM", "HETATM"} or len(raw) < 66:
            continue
        chain = raw[21].strip() or "A"
        if cfilter is not None and chain not in cfilter:
            continue
        try:
            vals.append(float(raw[60:66]))
        except ValueError:
            continue
    if not vals:
        return float("nan")
    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(arr))
    return mean_v * 100.0 if float(np.max(arr)) <= 1.05 else mean_v
