"""Offline tests for YAML config validation, mmCIF->PDB conversion, and sequence extraction."""

from pathlib import Path
import pytest

from biobind_dock.config import DockJobConfig, PocketConfig, load_dock_config
from biobind_dock.prep import (
    cif_to_pdb,
    extract_chain_sequences,
    extract_mean_bfactor_plddt,
    split_and_clean_structure,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_both_benchmark_configs() -> None:
    pep = load_dock_config(REPO_ROOT / "configs" / "benchmark_9f6s_pdlim5_aak1.yaml")
    assert pep.pdb_id == "9F6S"
    assert pep.uniprot_id == "Q96HC4"
    assert pep.engine == "boltz2"
    assert pep.pocket.mode == "blind_cofold"
    assert pep.resolved_force_field() == "charmm36m"

    lig = load_dock_config(REPO_ROOT / "configs" / "benchmark_3ptb_trypsin_ben.yaml")
    assert lig.pdb_id == "3PTB"
    assert lig.uniprot_id == "P00760"
    assert lig.engine == "vina"
    assert lig.pocket.mode == "auto_pocket"
    assert lig.ligand_resname == "BEN"
    assert lig.resolved_force_field() == "amber99sb-ildn"


def test_config_rejects_invalid_combinations() -> None:
    with pytest.raises(ValueError, match="blind_cofold"):
        DockJobConfig(
            job_name="BadVina",
            binder_type="small_molecule",
            engine="vina",
            ligand_resname="BEN",
            ligand_smiles="c1ccccc1",
            pocket=PocketConfig(mode="blind_cofold"),
        ).validate()

    with pytest.raises(ValueError, match="hotspot_residues"):
        DockJobConfig(
            job_name="EmptyHotspots",
            pocket=PocketConfig(mode="hotspot_residues", hotspot_residues=[]),
        ).validate()

    with pytest.raises(ValueError, match="uniprot_id"):
        DockJobConfig(
            job_name="MissingUniProt",
            pocket=PocketConfig(mode="uniprot_auto"),
        ).validate()


def test_cif_to_pdb_and_sequence_extraction(tmp_path: Path) -> None:
    cif = tmp_path / "mini.cif"
    cif.write_text(
        "data_mini\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 C CA . ALA A 1 ? 0.000 0.000 0.000 1.00 0.92 10 A 1\n"
        "ATOM 2 C CA . ASP A 2 ? 3.800 0.000 0.000 1.00 0.88 11 A 1\n"
        "ATOM 3 C CA . SER A 3 ? 7.600 0.000 0.000 1.00 0.90 12 A 1\n"
        "ATOM 4 C CA . VAL B 1 ? 2.000 4.000 0.000 1.00 0.84 1 B 1\n"
        "#\n",
        encoding="utf-8",
    )
    out_pdb = cif_to_pdb(cif, tmp_path / "mini.pdb")
    assert out_pdb.is_file()

    # B-factors in [0, 1] should auto-scale to pLDDT in [0, 100]
    plddt = extract_mean_bfactor_plddt(out_pdb, chain_ids=["A"])
    assert plddt == pytest.approx(90.0, abs=0.5)

    split = split_and_clean_structure(out_pdb, tmp_path / "split", "TEST", ["A"], ["B"])
    assert split["receptor_pdb"] is not None and split["receptor_pdb"].is_file()
    assert split["reference_binder_pdb"] is not None and split["reference_binder_pdb"].is_file()

    info = extract_chain_sequences(split["receptor_pdb"])
    assert info["A"]["sequence"] == "ADS"
    assert [r["resnum"] for r in info["A"]["residues"]] == [10, 11, 12]
    assert [r["seq_idx_1"] for r in info["A"]["residues"]] == [1, 2, 3]
