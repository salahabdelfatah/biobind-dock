"""Typed YAML configuration schema and cross-engine validation for biobind-dock."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import yaml

VALID_POCKET_MODES = {
    "blind_cofold",
    "auto_pocket",
    "uniprot_auto",
    "hotspot_residues",
    "reference_ligand",
}
VALID_BINDER_TYPES = {"peptide", "protein", "small_molecule"}
VALID_ENGINES = {"boltz2", "chai1", "vina"}
VALID_FORCE_FIELDS = {"charmm36m", "amber99sb-ildn", "oplsaa"}


@dataclass
class PocketConfig:
    """Binding-site selection and search-box/restraint configuration."""

    mode: str = "blind_cofold"
    hotspot_residues: list[str] = field(default_factory=list)
    padding_a: float = 10.0
    min_box_size_a: float = 20.0
    max_box_size_a: float = 36.0
    top_k_pockets: int = 1
    max_distance_a: float = 6.0
    explicit_center: tuple[float, float, float] | None = None
    explicit_size: tuple[float, float, float] | None = None


@dataclass
class HandoffConfig:
    """Configuration for 1-command export into biobind-md."""

    export_top_n: int = 1
    production_ns: float = 20.0
    force_field: str | None = None


@dataclass
class DockJobConfig:
    """Complete docking / co-folding benchmark or discovery job specification."""

    job_name: str
    binder_type: str = "peptide"
    engine: str = "boltz2"
    pdb_id: str | None = None
    uniprot_id: str | None = None
    receptor_pdb: str | None = None
    receptor_chains: list[str] = field(default_factory=lambda: ["A"])
    binder_chains: list[str] = field(default_factory=lambda: ["B"])
    binder_sequence: str | None = None
    ligand_resname: str | None = None
    ligand_smiles: str | None = None
    ligand_sdf: str | None = None
    ligand_charge: int = 0
    num_poses: int = 5
    exhaustiveness: int = 16
    seed: int = 202601
    randomize_input_pose: bool = True
    validate_uniprot: bool = True
    pocket: PocketConfig = field(default_factory=PocketConfig)
    handoff: HandoffConfig = field(default_factory=HandoffConfig)

    def resolved_force_field(self) -> str:
        """Return explicit handoff force field or sensible modality default."""
        if self.handoff.force_field:
            return self.handoff.force_field
        return "amber99sb-ildn" if self.binder_type == "small_molecule" else "charmm36m"

    def validate(self) -> list[str]:
        """Validate configuration strictly; return non-fatal advisory warnings."""
        warnings: list[str] = []

        if not self.job_name or not re.fullmatch(r"[A-Za-z0-9._-]+", self.job_name):
            raise ValueError(
                f"job_name={self.job_name!r} must be non-empty and filesystem-safe (alphanumeric, ., _, -)."
            )
        if self.binder_type not in VALID_BINDER_TYPES:
            raise ValueError(
                f"Unsupported binder_type={self.binder_type!r}; choose from {sorted(VALID_BINDER_TYPES)}."
            )
        if self.engine not in VALID_ENGINES:
            raise ValueError(
                f"Unsupported engine={self.engine!r}; choose from {sorted(VALID_ENGINES)}."
            )
        if self.pocket.mode not in VALID_POCKET_MODES:
            raise ValueError(
                f"Unsupported pocket.mode={self.pocket.mode!r}; choose from {sorted(VALID_POCKET_MODES)}."
            )
        if not self.receptor_chains:
            raise ValueError("receptor_chains must contain at least one chain identifier.")
        if set(self.receptor_chains) & set(self.binder_chains):
            raise ValueError("receptor_chains and binder_chains must be disjoint.")

        if self.engine == "vina" and self.pocket.mode == "blind_cofold":
            raise ValueError(
                "AutoDock Vina requires a 3D binding-site box and cannot use pocket.mode='blind_cofold'. "
                "Select 'auto_pocket', 'uniprot_auto', 'hotspot_residues', or 'reference_ligand'."
            )
        if self.engine == "vina" and self.binder_type != "small_molecule":
            warnings.append(
                f"engine='vina' with binder_type={self.binder_type!r} is best suited for small molecules; "
                "prefer 'boltz2' or 'chai1' for peptides and PPIs."
            )
        if self.binder_type == "small_molecule":
            if not self.ligand_resname or not re.fullmatch(r"[A-Za-z0-9]{1,5}", self.ligand_resname):
                raise ValueError("small_molecule jobs require a valid ligand_resname (1-5 alphanumeric chars).")
            if not (self.ligand_smiles or self.ligand_sdf or self.pdb_id):
                raise ValueError(
                    "small_molecule jobs require at least one of ligand_smiles, ligand_sdf, or pdb_id."
                )
        if self.pocket.mode == "hotspot_residues" and not self.pocket.hotspot_residues:
            raise ValueError("pocket.mode='hotspot_residues' requires a non-empty pocket.hotspot_residues list.")
        if self.pocket.mode == "uniprot_auto" and not (self.uniprot_id or self.pdb_id):
            raise ValueError("pocket.mode='uniprot_auto' requires uniprot_id or pdb_id to resolve functional sites.")
        if self.pocket.min_box_size_a <= 0 or self.pocket.max_box_size_a < self.pocket.min_box_size_a:
            raise ValueError("Invalid pocket box size bounds: require 0 < min_box_size_a <= max_box_size_a.")
        if self.pocket.top_k_pockets < 1:
            raise ValueError("pocket.top_k_pockets must be >= 1.")
        if self.num_poses < 1:
            raise ValueError("num_poses must be >= 1.")
        if self.handoff.export_top_n < 1:
            raise ValueError("handoff.export_top_n must be >= 1.")
        if self.handoff.production_ns <= 0:
            raise ValueError("handoff.production_ns must be > 0.")
        if self.handoff.force_field is not None and self.handoff.force_field not in VALID_FORCE_FIELDS:
            raise ValueError(
                f"Unsupported handoff.force_field={self.handoff.force_field!r}; choose from {sorted(VALID_FORCE_FIELDS)}."
            )

        return warnings


def _to_vec3(raw: Any) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    if len(raw) != 3:
        raise ValueError(f"Expected 3-element coordinate tuple, got {raw!r}.")
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def load_dock_config(path: str | Path) -> DockJobConfig:
    """Load and validate a DockJobConfig from a YAML file."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML configuration must be a mapping: {cfg_path}")

    p_raw = data.get("pocket") or {}
    pocket = PocketConfig(
        mode=str(p_raw.get("mode", "blind_cofold")),
        hotspot_residues=[str(x) for x in p_raw.get("hotspot_residues", [])],
        padding_a=float(p_raw.get("padding_a", 10.0)),
        min_box_size_a=float(p_raw.get("min_box_size_a", 20.0)),
        max_box_size_a=float(p_raw.get("max_box_size_a", 36.0)),
        top_k_pockets=int(p_raw.get("top_k_pockets", 1)),
        max_distance_a=float(p_raw.get("max_distance_a", 6.0)),
        explicit_center=_to_vec3(p_raw.get("explicit_center")),
        explicit_size=_to_vec3(p_raw.get("explicit_size")),
    )

    h_raw = data.get("handoff") or {}
    handoff = HandoffConfig(
        export_top_n=int(h_raw.get("export_top_n", 1)),
        production_ns=float(h_raw.get("production_ns", 20.0)),
        force_field=str(h_raw["force_field"]) if h_raw.get("force_field") else None,
    )

    cfg = DockJobConfig(
        job_name=str(data.get("job_name", "")),
        binder_type=str(data.get("binder_type", "peptide")),
        engine=str(data.get("engine", "boltz2")),
        pdb_id=str(data["pdb_id"]).upper() if data.get("pdb_id") else None,
        uniprot_id=str(data["uniprot_id"]).upper() if data.get("uniprot_id") else None,
        receptor_pdb=str(data["receptor_pdb"]) if data.get("receptor_pdb") else None,
        receptor_chains=[str(c) for c in data.get("receptor_chains", ["A"])],
        binder_chains=[str(c) for c in data.get("binder_chains", [])],
        binder_sequence=str(data["binder_sequence"]) if data.get("binder_sequence") else None,
        ligand_resname=str(data["ligand_resname"]).upper() if data.get("ligand_resname") else None,
        ligand_smiles=str(data["ligand_smiles"]) if data.get("ligand_smiles") else None,
        ligand_sdf=str(data["ligand_sdf"]) if data.get("ligand_sdf") else None,
        ligand_charge=int(data.get("ligand_charge", 0)),
        num_poses=int(data.get("num_poses", 5)),
        exhaustiveness=int(data.get("exhaustiveness", 16)),
        seed=int(data.get("seed", 202601)),
        randomize_input_pose=bool(data.get("randomize_input_pose", True)),
        validate_uniprot=bool(data.get("validate_uniprot", True)),
        pocket=pocket,
        handoff=handoff,
    )
    cfg.validate()
    return cfg
