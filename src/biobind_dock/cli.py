"""Command-line interface (`biobind-dock`) for config checks, pocket finding, UniProt, and handoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from biobind_dock.config import load_dock_config
from biobind_dock.engines import write_boltz_yaml, write_chai_inputs
from biobind_dock.pocket import select_binding_site
from biobind_dock.prep import extract_chain_sequences, fetch_rcsb_structure, split_and_clean_structure
from biobind_dock.uniprot_site import (
    fetch_uniprot_entry,
    map_uniprot_to_pdb_residues,
    parse_uniprot_functional_sites,
    resolve_uniprot_accession_from_pdb,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="biobind-dock",
        description="Multi-engine docking/co-folding with UniProt functional site validation and biobind-md handoff.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-config", help="Validate a YAML docking job configuration.")
    p_val.add_argument("config", type=Path)

    p_pkt = sub.add_parser("detect-pockets", help="Run binding-site selection / pocket detection on a PDB.")
    p_pkt.add_argument("config", type=Path)
    p_pkt.add_argument("--out", type=Path, default=Path("work/pockets"))

    p_uni = sub.add_parser("uniprot-check", help="Align UniProtKB functional sites onto a PDB receptor.")
    p_uni.add_argument("--pdb", required=True, help="4-character RCSB PDB ID")
    p_uni.add_argument("--chain", default="A", help="Receptor chain ID")
    p_uni.add_argument("--uniprot", default=None, help="Optional explicit UniProt accession")
    p_uni.add_argument("--out", type=Path, default=Path("work/uniprot"))

    p_prep = sub.add_parser("prepare-inputs", help="Generate leak-free Boltz-2 YAML or Chai-1 FASTA/restraints.")
    p_prep.add_argument("config", type=Path)
    p_prep.add_argument("--out", type=Path, default=Path("work/inputs"))

    args = parser.parse_args(argv)

    if args.command == "validate-config":
        cfg = load_dock_config(args.config)
        print(f"OK: {cfg.job_name} | engine={cfg.engine} | binder={cfg.binder_type} | pocket={cfg.pocket.mode}")
        return 0

    if args.command == "detect-pockets":
        cfg = load_dock_config(args.config)
        args.out.mkdir(parents=True, exist_ok=True)
        src_pdb = Path(cfg.receptor_pdb) if cfg.receptor_pdb else fetch_rcsb_structure(cfg.pdb_id or "", args.out)
        split = split_and_clean_structure(
            src_pdb, args.out / "prepared", cfg.job_name, cfg.receptor_chains, cfg.binder_chains, cfg.ligand_resname
        )
        chain_info = extract_chain_sequences(split["receptor_pdb"])
        uni_sites = None
        if cfg.pocket.mode == "uniprot_auto":
            acc = cfg.uniprot_id or resolve_uniprot_accession_from_pdb(cfg.pdb_id or "", cfg.receptor_chains[0])
            if acc:
                uni_sites = parse_uniprot_functional_sites(fetch_uniprot_entry(acc, cache_dir=args.out / "cache"))
        site = select_binding_site(
            cfg, split["receptor_pdb"], chain_info, args.out,
            ref_binder_pdb=split["reference_ligand_pdb"] or split["reference_binder_pdb"],
            uniprot_sites=uni_sites,
        )
        print(json.dumps(site, indent=2))
        return 0

    if args.command == "uniprot-check":
        args.out.mkdir(parents=True, exist_ok=True)
        pdb_path = fetch_rcsb_structure(args.pdb, args.out)
        split = split_and_clean_structure(pdb_path, args.out / "prepared", args.pdb.upper(), [args.chain])
        chain_info = extract_chain_sequences(split["receptor_pdb"])
        acc = args.uniprot or resolve_uniprot_accession_from_pdb(args.pdb, args.chain)
        if not acc:
            raise RuntimeError(f"Could not resolve UniProt accession for {args.pdb} chain {args.chain}.")
        sites = parse_uniprot_functional_sites(fetch_uniprot_entry(acc, cache_dir=args.out / "cache"))
        pos_map = map_uniprot_to_pdb_residues(chain_info[args.chain], sites["sequence"])
        mapped_pins = [
            {"uniprot_pos": up, "pdb_id": pos_map[up]["canonical_id"], "seq_idx_1": pos_map[up]["seq_idx_1"]}
            for up in sites["pin_residues"] if up in pos_map
        ]
        print(json.dumps({"accession": acc, "protein_name": sites["protein_name"], "mapped_pins": mapped_pins, "regions": sites["regions"][:10]}, indent=2))
        return 0

    if args.command == "prepare-inputs":
        cfg = load_dock_config(args.config)
        args.out.mkdir(parents=True, exist_ok=True)
        src_pdb = Path(cfg.receptor_pdb) if cfg.receptor_pdb else fetch_rcsb_structure(cfg.pdb_id or "", args.out)
        split = split_and_clean_structure(
            src_pdb, args.out / "prepared", cfg.job_name, cfg.receptor_chains, cfg.binder_chains, cfg.ligand_resname
        )
        rec_info = extract_chain_sequences(split["receptor_pdb"])
        rec_seqs = {ch: rec_info[ch]["sequence"] for ch in cfg.receptor_chains if ch in rec_info}

        if cfg.binder_type == "small_molecule":
            binder_input = cfg.ligand_smiles or ""
            binder_ch = cfg.ligand_resname or "LIG"
        elif cfg.binder_sequence:
            binder_input = cfg.binder_sequence
            binder_ch = (cfg.binder_chains[0] if cfg.binder_chains else "B")
        else:
            b_info = extract_chain_sequences(split["reference_binder_pdb"])
            b_ch = cfg.binder_chains[0] if cfg.binder_chains else sorted(b_info.keys())[0]
            binder_input = b_info[b_ch]["sequence"]
            binder_ch = b_ch

        uni_sites = None
        if cfg.pocket.mode == "uniprot_auto":
            acc = cfg.uniprot_id or resolve_uniprot_accession_from_pdb(cfg.pdb_id or "", cfg.receptor_chains[0])
            if acc:
                uni_sites = parse_uniprot_functional_sites(fetch_uniprot_entry(acc, cache_dir=args.out / "cache"))
        site = select_binding_site(
            cfg, split["receptor_pdb"], rec_info, args.out,
            ref_binder_pdb=split["reference_ligand_pdb"] or split["reference_binder_pdb"],
            uniprot_sites=uni_sites,
        )
        if cfg.engine == "boltz2":
            yp = write_boltz_yaml(
                args.out / f"{cfg.job_name}_boltz.yaml", rec_seqs, cfg.binder_type, binder_input,
                binder_chain_id=binder_ch, pocket_contacts=site["boltz_contacts"] or None,
                max_distance_a=cfg.pocket.max_distance_a,
            )
            print("Wrote Boltz-2 YAML:", yp)
        elif cfg.engine == "chai1":
            out_files = write_chai_inputs(
                args.out / "chai_inputs", rec_seqs, cfg.binder_type, binder_input,
                binder_chain_id=binder_ch, pocket_contacts=site["boltz_contacts"] or None,
                chain_info=rec_info, max_distance_a=max(8.0, cfg.pocket.max_distance_a),
            )
            print("Wrote Chai-1 inputs:", out_files)
        else:
            print(json.dumps({"pocket": site}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
