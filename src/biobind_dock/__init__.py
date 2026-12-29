"""biobind-dock: Multi-engine co-folding & docking with UniProt site validation and biobind-md handoff."""

from biobind_dock.config import DockJobConfig, HandoffConfig, PocketConfig, load_dock_config
from biobind_dock.handoff import export_to_biobind_md
from biobind_dock.pocket import select_binding_site
from biobind_dock.scoring import (
    compute_dockq_metrics,
    compute_symmetry_aware_ligand_rmsd,
    rank_and_evaluate_poses,
)
from biobind_dock.uniprot_site import (
    map_uniprot_to_pdb_residues,
    needleman_wunsch_align,
    parse_uniprot_functional_sites,
    validate_pose_against_uniprot,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DockJobConfig",
    "PocketConfig",
    "HandoffConfig",
    "load_dock_config",
    "select_binding_site",
    "needleman_wunsch_align",
    "map_uniprot_to_pdb_residues",
    "parse_uniprot_functional_sites",
    "validate_pose_against_uniprot",
    "compute_dockq_metrics",
    "compute_symmetry_aware_ligand_rmsd",
    "rank_and_evaluate_poses",
    "export_to_biobind_md",
]
