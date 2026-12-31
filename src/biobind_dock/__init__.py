"""biobind-dock: Multi-engine co-folding & docking with UniProt site validation and biobind-md handoff."""

from biobind_dock.config import DockJobConfig, HandoffConfig, PocketConfig, load_dock_config
from biobind_dock.handoff import export_to_biobind_md
from biobind_dock.hybrid_figure import plot_hybrid_binding_figure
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
from biobind_dock.visualize3d import (
    analyze_atomic_interactions,
    assign_secondary_structure,
    plot_2d_atomic_interaction_diagram,
    render_pymol_binding_site,
    write_interactive_3dmol_html,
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
    "analyze_atomic_interactions",
    "assign_secondary_structure",
    "plot_2d_atomic_interaction_diagram",
    "render_pymol_binding_site",
    "plot_hybrid_binding_figure",
    "write_interactive_3dmol_html",
]
