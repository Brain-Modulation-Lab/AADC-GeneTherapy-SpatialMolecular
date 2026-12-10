# Spatial and Molecular Determinants of Intracerebral Gene Therapy in AADC Deficiency

[![Code license: MIT](https://img.shields.io/badge/Code%20license-MIT-blue.svg)](https://opensource.org/license/mit)
[![Data: restricted use](https://img.shields.io/badge/Data-restricted%20use-lightgrey.svg)](data/DATA_USE.md)

Code, de-identified derived data, and figures/tables supporting the manuscript:

> Neudorfer C, Pearson T, Barz-Snell L, Samaranch L, Gupta N, Lonser R, Elder JB,
> Zabek M, Maus E, Heathcock JC, Horn A, Richardson RM, Bankiewicz K.
> **Spatial and Molecular Determinants of Intracerebral Gene Therapy in AADC
> Deficiency.**

## Overview

Forty-five patients with aromatic L-amino acid decarboxylase (AADC)
deficiency underwent bilateral midbrain convection-enhanced delivery of
AAV2-hAADC gene therapy. This repository reproduces the quantitative
analyses and figures in the manuscript: (1) biochemical and clinical
response over 24 months, (2) anatomical determinants of dopaminergic
restoration (SNc/VTA effective dose, isobole modeling of their joint
contribution), (3) endogenous DDC gene-expression alignment with treatment
response, and (4) a mediation model and downstream clinical-outcome
analyses linking delivery, biochemical restoration, and motor recovery,
including threshold/nonlinear dynamics for select adverse events.

## Repository structure

```
code/
  figure1/                figure1.py            Cohort demographics, dosing,
                                                 and longitudinal CSF
                                                 metabolite trajectories
                           figure1_panel_d_composite.py
                                                 Assembles Figure 1 panel d
  figure2/                figure2.py            SNc/VTA effective-dose vs.
                                                 HVA-change correlations,
                                                 other-nuclei specificity,
                                                 SNc-VTA isobole / dose-
                                                 surface modeling + LOOCV,
                                                 age-split plots
  figure3/                figure3.py            AHBA transcriptomic analysis:
                                                 DDC expression alignment with
                                                 HVA change, genome-wide
                                                 specificity
  figure4/                figure4.py            GMFM/HVA trajectories,
                                                 dose->HVA->GMFM mediation,
                                                 6-month-HVA mixed-effects
                                                 model, LOOCV GMFM
                                                 prediction, independent-
                                                 sitting models, threshold
                                                 dynamics for OGC
                                                 resolution/insomnia/
                                                 dyskinesia
                           figure4_composite.py  Assembles the individual
                                                 Figure 4 panels into one
                                                 composite image
  supplementary/          dose_vs_coverage.py    Disentangles total vector
                                                 dose from anatomical
                                                 (SNc/VTA) coverage;
                                                 predictor comparison
                           by_month.py           Recomputes the Figure 2-4
                                                 analyses at each
                                                 individual follow-up
                                                 timepoint instead of the
                                                 mean-of-follow-up value
                           figure4_supplement.py Secondary-outcome
                                                 mediation grid
                           supplement_tables.py  Renders analysis CSVs as
                                                 publication-style table
                                                 images; also builds the
                                                 cohort demographics table
data/
  raw/                    De-identified subject-level raw inputs (see
                           "Input data format")
  processed/              De-identified, analysis-ready derived datasets,
                           written by the scripts (some are read by later
                           scripts)
  DATA_USE.md             Terms of use for everything in data/, figures/,
                           and tables/
figures/                  Output figure panels, organized by figure number
                           (figures/supplementary/ for Supplementary Figures)
tables/                   Supplementary table images/CSVs
```

### Script-to-manuscript map

| Manuscript item | Script | Output |
|---|---|---|
| Figure 1 | `figure1/figure1.py`, `figure1/figure1_panel_d_composite.py` | `figures/figure1/` |
| Figure 2 | `figure2/figure2.py` | `figures/figure2/` |
| Figure 3 | `figure3/figure3.py` | `figures/figure3/` |
| Figure 4 | `figure4/figure4.py`, `figure4/figure4_composite.py` | `figures/figure4/` |
| Supp. Fig. 2 | `figure2/figure2.py` | `figures/supplementary/suppfig2_*` |
| Supp. Fig. 3 | `figure2/figure2.py` | `figures/supplementary/suppfig3_*` |
| Supp. Fig. 4 | `supplementary/dose_vs_coverage.py` | `figures/supplementary/suppfig4_*` |
| Supp. Fig. 5 | `figure3/figure3.py` | `figures/supplementary/suppfig5_*` |
| Supp. Fig. 6 | `supplementary/figure4_supplement.py` | `figures/supplementary/suppfig6_*` |
| Supp. Tables 1, 3, 8 | `supplementary/supplement_tables.py` | `tables/supptable1_*`, `supptable3_*`, `supptable8_*` |
| Supp. Tables 2, 6 | `supplementary/dose_vs_coverage.py` | `tables/supptable2_*`, `supptable6_*` |
| Supp. Tables 4, 5, 7 | `supplementary/by_month.py` | `tables/supptable4_*`, `supptable5_*`, `supptable7_*` |

## System requirements

- **Software:** Python >= 3.10 and the packages in `requirements.txt`
  (minimum versions) / `environment.yml`. All are standard PyPI /
  conda-forge packages.
- **Tested on:** macOS 15.7.9 (Intel x86_64), Python 3.10.13, with the exact
  package versions in `requirements-tested.txt` (numpy 2.2.6, pandas 2.3.3,
  scipy 1.15.3, matplotlib 3.10.9, seaborn 0.13.2, statsmodels 0.15.0,
  patsy 1.0.3, pingouin 0.6.1, scikit-learn 1.7.2, openpyxl 3.1.5,
  Pillow 12.3.0). The code is pure Python and is expected to run on Linux
  and Windows, but has not been tested there.
- **Hardware:** no non-standard hardware is required; a standard
  desktop/laptop CPU and 1 GB of free RAM are sufficient (measured peak
  memory use: ~0.7 GB).

## Installation

```bash
git clone https://github.com/Brain-Modulation-Lab/AADC-GeneTherapy-SpatialMolecular.git
cd AADC-GeneTherapy-SpatialMolecular
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-tested.txt    # exact tested versions (recommended)
# or: pip install -r requirements.txt     # minimum versions
```

or, with conda:

```bash
conda env create -f environment.yml
conda activate aadc-gene-therapy
```

**Typical install time:** about 1 minute with pip on a standard desktop
computer with a broadband connection (measured: 50 s into a clean virtual
environment). Cloning the repository downloads ~80 MB, mostly
`data/raw/AHBA_Overlap_w_Vds.csv`.

## Demo: reproducing the manuscript analyses

The repository's own de-identified dataset (`data/`) serves as the demo
dataset. Scripts read/write paths relative to the repo root, so they can be
run directly from it, in this order (later scripts read datasets written by
earlier ones):

```bash
python code/figure1/figure1.py
python code/figure1/figure1_panel_d_composite.py   # after figure1.py
python code/figure2/figure2.py
python code/figure3/figure3.py
python code/figure4/figure4.py
python code/figure4/figure4_composite.py           # after figure4.py
python code/supplementary/dose_vs_coverage.py      # after figure2/3/4
python code/supplementary/by_month.py              # after figure2/3/4
python code/supplementary/figure4_supplement.py    # after figure4.py
python code/supplementary/supplement_tables.py     # last
```

**Expected output:** the scripts overwrite the figures (`figures/`), tables
(`tables/`), and processed datasets (`data/processed/`) shipped in this
repository; `git status` / `git diff` shows any difference from the shipped
results. All bootstrap procedures (mediation, threshold confidence
intervals, regression confidence bands) use fixed random seeds, so with the
versions in `requirements-tested.txt` the shipped results are reproduced
exactly (a few model-fit values can differ in the last floating-point digit,
~1e-15, because of multithreaded linear algebra). With other package
versions, all statistics reproduce to numerical precision except the
bootstrap mediation p-values, which can differ in the third decimal, and
figures may differ slightly in rendering.

**Expected run time:** about 3-4 minutes for the full sequence on a
standard desktop computer (measured: 198 s; the longest script,
`figure4.py`, takes about 1 minute).

Each script prints only a short progress trace by default; pass
`--verbose`/`-v` (e.g. `python code/figure1/figure1.py --verbose`) to see
every computed statistic and model summary as it runs
(`figure1_panel_d_composite.py` only assembles images and has no verbose
mode).

## Instructions for use with other data

The analyses run on any cohort whose data follow the input format below.
Replace the files in `data/raw/` with your own (same file names, columns,
and conventions) and run the scripts in the order above. Subject labels
must be identical across all files.

| File | Content and required format |
|---|---|
| `AADC_Vector_Dosing.xlsx` | One row per subject: `Subject ID`, `Sex` (`M`/`F`), `Age (y)` (years), `Total dose (vg)`, `Vector Conc (vg/mL)`, `Infusion Vol. (mL)`. A `Dose Cohort` column, if present, is carried through but not used. |
| `AADC_NT.xlsx` (sheet `CSF neurotransmitters`) | Wide format: columns `Group` (`HVA` or `3OMD`), `FU` (timepoint), then one column per subject. Rows per metabolite: `Screening`, `Surgery`, `Baseline_avg` (baseline used in all analyses), `Month 3 ` (note the trailing space), `Month 6`, `Month 12`, `Month 24`. Values in nmol/L; values below the detection limit written as `<x` are set to 0; other non-numeric entries are treated as missing. |
| `ClinicalData.csv` | One row per subject: `Subject ID`, `Sex`, `Age (y)`, GMFM total scores `GMFM_BL`, `GMFM_12m`, `GMFM_24m`; binary (0/1) outcomes `Sit>30sec_BL`, `Sit>30sec_12M`, `Sit>30sec_24M`, `OGC_Resolution`, `Insomnia>3m`, `Dyskinesia>6m*`, `Diarrhea_BL`, `Diarrhea`. Missing values are left empty. |
| `Vol_distribution_MNI.csv` | One row per subject: `Filename` (subject label), `Voxel Count`, `Volume (mm3)` of the infusion distribution volume (Vd) in MNI space. |
| `Vol_overlaps_MNI.csv` | One row per subject (first column = subject label) with a three-row header (`Atlas`, `Label`, `Hemisphere`); values are the percentage of each structure's volume covered by the subject's Vd (Edlow2012 DR; Pauli2017 SNc/SNr/VTA; DISTAL GPi/RN/STN; bilateral). |
| `AHBA_Overlap_w_Vds.csv` | Long format, one row per subject x gene: `ID` (subject label), `Vd` (number of Vd voxels in the gene-expression map space), `Gene_ID` (gene symbol), `Gene_Expression` (normative Allen Human Brain Atlas expression summed over the Vd voxels). |

Generating these inputs from imaging data (spatial normalization of
infusion volumes, atlas overlap, and AHBA expression sampling) is upstream
of this repository and is described in the Methods section of the
manuscript.

## Data availability

This is a rare-disease pediatric clinical trial cohort (n=45, multiple
sites). Both `data/raw/` and `data/processed/` are de-identified: subject
identifiers are recoded to sequential anonymous labels (`Subject 01`...
`Subject 45`, consistent across every file) and the exact surgery date has
been removed. With this data in place, every script in `code/` runs 
end-to-end from a fresh clone and reproduces every figure, table, and 
processed dataset shipped in this repository. The mapping between the 
original subject identifiers and these labels is not distributed and is not 
reconstructable from anything in this repository.

The data are provided **solely to verify and reproduce the results of the
manuscript** and are subject to the terms in [`data/DATA_USE.md`](data/DATA_USE.md):
no re-identification attempts, no linkage with other datasets, and no
redistribution. Requests for any other use (e.g. secondary analyses)
should be directed to the corresponding author and are subject to
institutional review board approval and applicable data-sharing agreements.

## Code availability

All analysis and figure-generation code is provided in this repository.

## License

The **source code** (`code/`, `requirements.txt`, `environment.yml`) is
covered under the **MIT License** (see [`LICENSE`](LICENSE)).

The **data, figures, and tables** (`data/`, `figures/`, `tables/`) are
**not** covered by the MIT License. All rights are reserved; their use is
governed by [`data/DATA_USE.md`](data/DATA_USE.md).

## Contact

Corresponding author: Clemens Neudorfer (see manuscript
for contact details).
