# `biobind-dock`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/salahabdelfatah/biobind-dock/actions/workflows/ci.yml/badge.svg)](https://github.com/salahabdelfatah/biobind-dock/actions/workflows/ci.yml)

Multi-engine **AI Co-Folding & Molecular Docking** toolkit (**`Boltz-2`**, **`Chai-1`**, **`AutoDock Vina`**) featuring **5 explicit binding-site modes**, **sequence-aligned UniProtKB functional site validation**, **CAPRI/DockQ & symmetry-aware small-molecule RMSD scoring**, **publication-grade hybrid 3D/2D binding-site figures**, and **1-command handoff directly into [`biobind-md`](https://github.com/salahabdelfatah/biobind-md)**.


![Trypsin–benzamidine binding site](docs/figures/3PTB/3PTB_Trypsin_BEN_hybrid_3d2d.png)

<sub>**Hybrid 3D/2D binding-site figure, generated automatically by every run.** The pocket is ray-traced in PyMOL from the run's own complex coordinates; residue cards and contact distances are placed by projecting each real atom through the same camera. The viewing angle is chosen per target by scoring 700 candidate orientations, so the figure adapts to the pocket rather than using a fixed template. Residues between the camera and the pocket are omitted from the magnifier for clarity.</sub>

---

## End-to-End Pipeline (`biobind-dock` → `biobind-md`)

```mermaid
flowchart LR
    A[PDB / mmCIF / UniProt / SMILES] --> B[pocket.py: 5 Binding-Site Modes]
    B --> C[engines.py: Boltz-2 / Chai-1 / AutoDock Vina]
    C --> D[uniprot_site.py: Seq-Aligned UniProt Validator]
    C --> E[scoring.py: DockQ / Symmetry-Aware RMSD / Clash QC]
    D --> F[handoff.py: Top Pose + YAML -> biobind-md 20 ns GPU MD]
    E --> F
```

---

## 5 Explicit Binding-Site Selection Modes (`pocket.mode`)

| Mode | Research Use Case | How It Finds / Passes the Site |
| :--- | :--- | :--- |
| **`blind_cofold`** | Global peptide & PPI discovery (zero pocket prior) | Full-surface all-atom diffusion co-folding via **`Boltz-2`** / **`Chai-1`** |
| **`auto_pocket`** | Blind small-molecule docking on apo targets | Runs **`fpocket`** (with built-in pure-NumPy 26-ray concavity fallback) to rank surface clefts |
| **`uniprot_auto`** | Hands-free targeted docking from a UniProt ID | Semi-global aligns UniProtKB `Active site` / `Binding site` / `Mutagenesis` onto 3D PDB coords |
| **`hotspot_residues`** | Targeted epitope / binder design | Places `Vina` box or `Boltz-2`/`Chai-1` pocket restraints on specified residues |
| **`reference_ligand`** | Redocking & lead optimization | Auto-sizes box/pocket around a co-crystal binder (stripped before docking) |

---

## Sequence-Aligned UniProtKB Functional Site Validator

Crystal PDB residue numbering rarely matches canonical UniProt numbering due to cleaved signal peptides, propeptides, or tags (e.g., **Trypsin `PDB 3PTB` `Asp189` ↔ UniProt `P00760` `Asp194`**). `biobind-dock` solves this with a pure-Python/NumPy **semi-global Needleman–Wunsch aligner** (`uniprot_site.py`), mapping curated UniProt features directly onto exact 3D PDB atoms and reporting:
* **`validation_regime`:** Clearly distinguishes **`Blind / Independent UniProt Validation`** from **`UniProt-Guided (non-blind)`** to prevent circular reporting.
* **`pin_recall` & `min_distance_to_pin_a`:** Classifies every pose as **`Verified On-Target`** (`≤ 5 Å`), **`Borderline / Proximal`** (`5–12 Å`), **`Off-Target / Allosteric Alert`** (`> 12 Å`), or **`Unannotated Target (Rely on ipTM/MD)`**.

---

## Public Benchmarks & One-Click Colab Notebooks

| Benchmark | Modality & Engine | Ground Truth & UniProt Check | Colab Launcher |
| :--- | :--- | :--- | :--- |
| **`PDB 3PTB`** (Trypsin–Benzamidine) | Small Molecule · Blind `auto_pocket` + **`AutoDock Vina`** (`randomized input`) | Symmetry-aware RMSD vs. crystal `BEN` + live **UniProt `P00760`** (`Asp194 → Asp189`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-dock/blob/main/notebooks/workflow_small_molecule_vina_3PTB.ipynb) |
| **`PDB 9F6S`** (PDLIM5 PDZ–AAK1, `1.00 Å` post-cutoff) | Protein–Peptide · Blind **`Boltz-2`** (`sequence-only`) | Exact **`DockQ` / `L-RMSD` / `iRMSD` / `fnat`** + live **UniProt `Q96HC4`** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-dock/blob/main/notebooks/workflow_peptide_cofold_9F6S.ipynb) |
| **UniProt-Guided Template** | Multi-Engine (`Vina` / `Boltz-2` / `Chai-1`) | Demonstrates `uniprot_auto` & `hotspot_residues` restraint export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-dock/blob/main/notebooks/workflow_uniprot_guided_docking.ipynb) |

---

## Verified Benchmark Results

Every number below is read directly from the run's own `summary/*_ranked_poses.csv` and `summary/*_uniprot_validation.json`. Both benchmarks are **blind**: no pocket, template or reference ligand is supplied to the engine, and the UniProt check runs independently afterwards. `AutoDock Vina` is stochastic, so re-running reproduces these values to roughly ±0.01 kcal/mol rather than exactly.

### `PDB 3PTB` — Trypsin · Benzamidine (small molecule, blind `auto_pocket` + `AutoDock Vina`)

| Metric | Rank #1 (`vina_pose_1`) |
| :--- | :--- |
| Vina score | **−6.101 kcal/mol** |
| Symmetry-aware pose RMSD vs. crystal `BEN` | **0.370 Å** |
| Contacts ≤ 4.5 Å / steric clashes < 2 Å | `104` / **`0`** |
| Closest receptor–ligand heavy-atom distance | `2.902 Å` |
| UniProt `P00760` verdict (blind) | **`Verified On-Target`** |
| Functional-site residues contacted | `4 / 11` (`Asp189`, `Ser190`, `Gln192`, `Ser195`), closest `2.927 Å` |
| Annotated region | `Peptidase S1` domain (`24–244`), `100%` of contacts inside |

Ranks #1 and #2 agree to `0.004 kcal/mol` and both land under `0.4 Å` RMSD, so the blind funnel converges on the crystallographic S1 pose.

### `PDB 9F6S` — PDLIM5 PDZ · AAK1 peptide (protein–peptide, blind `Boltz-2` co-folding, post-cutoff target)

![PDLIM5 PDZ–AAK1 peptide binding site](docs/figures/9F6S/9F6S_PDLIM5_AAK1_hybrid_3d2d.png)

| Metric | Rank #1 (`boltz_model_3`) |
| :--- | :--- |
| `DockQ` / CAPRI class | **`0.8481`** / **`High`** |
| Interface RMSD / ligand RMSD / `fnat` | `1.010 Å` / `2.687 Å` / `0.9474` |
| `ipTM` / `pTM` / `pLDDT` | `0.9686` / `0.9768` / `97.07` |
| Contacts ≤ 4.5 Å / steric clashes < 2 Å | `184` / **`0`** |
| Closest receptor–peptide heavy-atom distance | `2.650 Å` |
| UniProt `Q96HC4` verdict (blind) | **`Verified On-Target`** |
| Annotated region | `PDZ` domain (`2–85`), `100%` of contacts inside |

**All 5 of 5 returned models reach CAPRI `High`** (`DockQ` `0.8351`–`0.8481`, every one with `0` clashes) from sequence alone, with no pocket prior. `Q96HC4` carries region-level rather than residue-level annotation, so validation is reported as domain containment; no residue-level recall is claimed.

### Diagnostic plots

| | `3PTB` | `9F6S` |
| :--- | :--- | :--- |
| Pose leaderboard | ![](docs/figures/3PTB/3PTB_Trypsin_BEN_pose_leaderboard.png) | ![](docs/figures/9F6S/9F6S_PDLIM5_AAK1_pose_leaderboard.png) |
| UniProt contact overlap | ![](docs/figures/3PTB/3PTB_Trypsin_BEN_uniprot_contact_overlap.png) | ![](docs/figures/9F6S/9F6S_PDLIM5_AAK1_uniprot_contact_overlap.png) |
| Binding funnel | ![](docs/figures/3PTB/3PTB_Trypsin_BEN_binding_funnel.png) | ![](docs/figures/9F6S/9F6S_PDLIM5_AAK1_binding_funnel.png) |
| Pocket / pose map | ![](docs/figures/3PTB/3PTB_Trypsin_BEN_pocket_pose_map.png) | ![](docs/figures/9F6S/9F6S_PDLIM5_AAK1_pocket_pose_map.png) |

Each run also writes an interactive `3Dmol.js` viewer and a PyMOL `.pse` session, so any figure can be re-angled by hand.

---

## Quickstart

### Local Installation & Offline Test Suite

```bash
git clone https://github.com/salahabdelfatah/biobind-dock.git
cd biobind-dock
pip install -e ".[dev]"
pytest -v
```

### CLI Commands

```bash
# Validate a benchmark or custom config
biobind-dock validate-config configs/benchmark_9f6s_pdlim5_aak1.yaml

# Map UniProtKB functional sites onto PDB coordinates (handles propeptide offsets!)
biobind-dock uniprot-check --pdb 3PTB --chain A --uniprot P00760

# Run blind pocket detection or UniProt-guided box placement
biobind-dock detect-pockets configs/benchmark_3ptb_trypsin_ben.yaml --out work/3PTB

# Generate leak-free Boltz-2 YAML or Chai-1 FASTA + restraints CSV
biobind-dock prepare-inputs configs/benchmark_9f6s_pdlim5_aak1.yaml --out work/9F6S
```

---

## Companion Repository

Exported top-ranked poses and YAML configs plug straight into **[`salahabdelfatah/biobind-md`](https://github.com/salahabdelfatah/biobind-md)** for `20 ns` GPU GROMACS MD, KDE 2D PCA free-energy landscapes, `gmx dssp`, `DCCM`, `ProLIF`, and block-bootstrapped MM/GBSA energetics.

## License

Released under the [MIT License](LICENSE).
