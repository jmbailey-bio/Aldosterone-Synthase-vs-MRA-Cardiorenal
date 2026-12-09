# Aldosterone Synthase Inhibition Versus Mineralocorticoid Receptor Antagonism: Cardiorenal Transcriptomics, FAERS Safety, and Dual-Axis Selectivity

Passed internal AI review (2026-12-07).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24937747.svg)](https://doi.org/10.5281/zenodo.24937747)
[![Verified Reproducible](https://github.com/jmbailey-bio/Aldosterone-Synthase-vs-MRA-Cardiorenal/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/Aldosterone-Synthase-vs-MRA-Cardiorenal/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Jacob M. Bailey (`Independent Researcher`, ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772), `jacob.michael.bailey@gmail.com`)  
**Date:** December 7, 2026  
**Preprint DOI:** [https://doi.org/10.5281/zenodo.24937747](https://doi.org/10.5281/zenodo.24937747)  
**Preprint:** [Aldosterone_Synthase_vs_MRA_Cardiorenal_Preprint.pdf](Aldosterone_Synthase_vs_MRA_Cardiorenal_Preprint.pdf) | [Aldosterone_Synthase_vs_MRA_Cardiorenal_Preprint.md](Aldosterone_Synthase_vs_MRA_Cardiorenal_Preprint.md)

## Overview

This repository provides a fully reproducible, four-pillar translational pharmacology benchmark comparing **selective aldosterone synthase (`CYP11B2`) inhibition** (FDA-approved May 15, 2026 **baxdrostat / BAXFENDY** versus Cushing dual `CYP11B1`/`CYP11B2` pharmacodynamic benchmark **osilodrostat / ISTURISA**) against **mineralocorticoid receptor (`NR3C2`) antagonism** (**finerenone / KERENDIA** across all three FDA indications [T2DM CKD, HF LVEF ≥ 40%, T1DM CKD], **spironolactone / ALDACTONE**, **eplerenone / INSPRA**, and **balcinrenone / AZD9977**).

## Four Reproducible Analytical Pillars

1. **Pillar 1 — Target Genetics, Clinical Trials, Mendelian Variants & Zero-Overlap Human Transcriptomics (`geo_aldosterone_cardiorenal_atlas.py`)**
   - Fully paginated Open Targets Platform v4 scores across 12 targets and six verified MONDO cardiorenal/endocrine disease IDs plus gnomAD `LOEUF` constraint.
   - Live ClinicalTrials.gov API v2 audit of 25 pivotal trials (including `FINE-ONE NCT05901831`, `MIRO-CKD`, and `FIONA`) separating `ACTUAL` versus `ESTIMATED` enrollments.
   - 21 UniProt/ClinVar/hg38-verified Mendelian coding variants (`CYP11B2`, `CYP11B1`, `NR3C2` incl. Geller `S810L`) with embedded multiallelic unit tests.
   - Zero-overlap multi-organ human GEO atlas (`554` GSMs, `513` unique donors across `GSE142025`, `GSE96804`, donor-collapsed `GSE30122`, `GSE66494`, plus independent `GSE57338` heart failure LV and `GSE60042` paired primary aldosteronism adrenal cortex), with `3-cohort strict DKD`, compartment (`Glom`/`Tub`), and scale-invariant `Hedges' g` sensitivity checks.
   - **Outputs:** `aldosterone_genetics_trials_summary.csv`, `aldosterone_human_variants.csv`, `geo_cardiorenal_cohort_audit.csv`, `geo_cardiorenal_expression_results.csv`.

2. **Pillar 2 — 2026 DailyMed SPL XML, Drugs@FDA & Official 5-Quarter FDA FAERS Forensics (`faers_aldosterone_cardiorenal_analysis.py`)**
   - Section-scoped 2026 DailyMed SPL XML (Section 5 subsection headings) and live FDA Drugs@FDA approval-date verification across `BAXFENDY` (`2026-05-15`), `KERENDIA` (`2021-07-09` / HF `2025-07-11` / T1DM `2026-09-16`), `ALDACTONE` (`1960-01-21`), `INSPRA` (`2002-09-27`), and `ISTURISA` (`2020-03-06`).
   - Official 2025Q3–2026Q3 FDA FAERS Quarterly ASCII forensics (`N = 1,899,130` deduplicated cases; `24,011` DELETE IDs, `5,541` matched, `6,015` DEMO rows removed; `2,698` mutually exclusive PS cases), auto-downloading official archives from `https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip` when absent, with embedded production unit tests, strictly converged binomial IRLS GLMs, and within-arm Global + Cardiorenal negative-control co-medication calibration.
   - **Outputs:** `fda_aldosterone_label_comparison.csv`, `faers_aldosterone_cohort_audit.csv`, `faers_aldosterone_results.csv`, `faers_aldosterone_combo_benchmark.csv`, `faers_aldosterone_multivariable_audit.csv`, `faers_aldosterone_durations.csv`.

3. **Pillar 3 — Thirteen-Structure Dual-Axis 160-Point Shrake–Rupley SASA Ablation (`pdb_aldosterone_selectivity_sasa.py`)**
   - Exact unrescaled single-region leave-one-out SASA ablation across seven `CYP11B2`/`CYP11B1` complexes (`4DVQ`, `6XZ9`, `6XZ8`, `7M8V`, `7M8I`, `7E7F`, `6M7X`) and six `NR3C2` complexes (`9GC7` Feb 18, 2026 `1.46 Å`, `5MWP`, `6L88`, `5MWY`, `2AB2`, `2AA2`), plus FDX1/coactivator/multimer ablation, pairwise pocket Jaccard overlap, and Mendelian variant 3D proximity.
   - **Outputs:** `pdb_aldosterone_sasa_summary.csv`, `pdb_aldosterone_atom_sasa.csv`, `pdb_aldosterone_pocket_contacts.csv`, `pdb_aldosterone_variants_distance.csv`.

4. **Pillar 4 — CCD 3D-Stereo Verification & Rigid-Crystal 3D Analog Design (`validate_aldosterone_analogs_rdkit.py`)**
   - 100% chiral graph isomorphism verification and InChIKey archiving of seven crystallized ligands (documenting the `A1IJ6` CCD cumulene artifact vs. true benzenoid) plus DailyMed Section 11 / PubChem verification of `(8R)`-baxdrostat and `(4S)`-finerenone with enantiomer-rejection unit tests.
   - Core-pinned 3D rigid-crystal clearance screening of cavity-resculpting `NR3C2-OPT-1..3` (on rigid `9GC7`, plus 4 logged rejected steric probes) and `Gln404`/`Tyr485`-preserving `CYP11B2-OPT-4..6` (on rigid `6XZ9`).
   - **Output:** `aldosterone_analog_candidates.csv`.

## Quick Reproduction

```bash
python3 -m venv .cache/venv
.cache/venv/bin/pip install numpy pandas scipy statsmodels matplotlib biopython rdkit requests markdown pillow pymupdf

.cache/venv/bin/python geo_aldosterone_cardiorenal_atlas.py
.cache/venv/bin/python faers_aldosterone_cardiorenal_analysis.py
.cache/venv/bin/python pdb_aldosterone_selectivity_sasa.py
.cache/venv/bin/python validate_aldosterone_analogs_rdkit.py
.cache/venv/bin/python make_aldosterone_figures.py
.cache/venv/bin/python build_pdf.py
```

## License

Released under the [MIT License](LICENSE).
