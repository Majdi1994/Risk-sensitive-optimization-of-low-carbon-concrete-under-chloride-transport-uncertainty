# Risk-sensitive optimization of low-carbon concrete under chloride transport uncertainty

Companion code and data for RINENG-D-26-22448 (*Results in Engineering*). Public repository: https://github.com/Majdi1994/Risk-sensitive-optimization-of-low-carbon-concrete-under-chloride-transport-uncertainty. Released under the MIT License (`LICENSE`).

## Reproduce the reported revision checks

The revision-check scripts, Figure 4c files, and input checksums at the repository root are the same files as the editorial R2 package in `r2_revision_checks/`. The package instructions are in [`r2_revision_checks/README.md`](r2_revision_checks/README.md).

From the repository root (Python 3.12 recommended):

```bash
python -m pip install -r r2_revision_checks/requirements.txt
python run_all.py
```

A complete run ends with `All R2 checks passed.` It regenerates and verifies Table 4, Tables D.3–D.4, Tables F.10–F.11, and Figure 4c from the archived candidate pools. Model training and NSGA-II search are not re-run here. The root `requirements.txt` remains the pin set for the full pipeline archive.

| Analysis | Key outputs | Expected headline |
|---|---|---|
| Table 4 | `r2_joint_summary.csv`, `paired_seeds.csv` | Ranking regret falls by 55.5% |
| Table D.3 / Figure 4c | `histogram.csv`, `R2_saturation.svg` / `.png` | Cap mass at 100 y; arm totals 960,000 draws |
| Table D.4 | `table_d4_additive.csv` | Below-cap / at-cap shares 100.2% / −0.2% |
| Table F.10 | `r2_joint_summary.csv`, `outputs/r2_strengthener_summary.json` | Variable vs constant dispersion (38.7%; gap 16.9 pp) |
| Table F.11 | `table_f11_joint.csv` | Joint adverse corner 13.2% (22/30 seeds) |

Provenance checksums for the three frozen inputs are in `SHA256SUMS` and match the editorial package. Manual script order (if not using `run_all.py`): `rescore.py` → `r2_additive_saturation_d4.py` → `plot_histogram.py` → `r2_adverse_and_saturation_audit.py`.

## Repository layout

| Path | Role |
|---|---|
| `run_all.py` | Single entry point for the paper’s revision checks |
| `rescore.py`, `r2_additive_saturation_d4.py`, `plot_histogram.py`, `r2_adverse_and_saturation_audit.py` | Check scripts |
| `rev2_matched_nsga2_pools.csv`, `rev2_grouped_validation_predictions.csv`, `engineering_worked_example.json` | Frozen inputs (`SHA256SUMS`) |
| `data/` | Curated ASTM C1556 corpus and model checkpoints |
| `code/` | Full modelling / search archive (`code/run_paper.py`) |
| `outputs/` | Deposited tables and audit JSON |
| `figures/`, `notebooks/` | Figure outputs and the UCI strength-fill notebook |

## Data

| File | Role |
|---|---|
| `ASTM_C1556_n540.csv` | Deposited modelling corpus (n = 540) with `source_id` / `source_label`, `Da_units`, and `cs_provenance` (source-reported vs UCI-filled compressive strength) |
| `ASTM C1556 - Data Collected.xlsx` | Human-readable workbook of the same deposited corpus |
| `chloride.csv` | Cleaned ASTM C1556 bulk-diffusion table used by the search |
| `astm_with_source.csv` | Same experiments with a source label, used by leave-one-source-out |
| `mk_aging.xlsx` | Aging-exponent workbook (MK mean \(m=0.283\) from 48 MK-only ASTM C1556 rows); includes `Source_ID` / `DOI` / `Reference` per row |
| `Compressive_Strength.xlsx` | UCI concrete compressive-strength set used to train the auxiliary fill model |
| `ngb_checkpoint.pkl` | Fitted NGBRegressor loaded by the validation |
| `ngb_model.joblib` | Saved production model from the archived run. The scripts do not read this file. |

The production scripts read the CSV deposit (`ASTM_C1556_n540.csv` / `chloride.csv` / `astm_with_source.csv`). The `.xlsx` workbook is a human-readable companion copy of the curated corpus; it is not required to run the checks above.

Missing compressive strengths for ordinary Portland cement mixtures, alone or with fly ash and/or slag, were filled with an auxiliary UCI Age-28 model before analysis (64 records from 11 sources: 47 with fly ash and/or slag and 17 plain OPC); silica-fume and metakaolin rows with missing strength were not filled that way. See `data/README_DATA_DEPOSIT.txt`.

The 24-source companion diagnostic that removes the dominant source **before** retraining is `code/loso_exclude_dominant.py` → `outputs/rev2_loso24_*` (pooled R² ≈ 0.220).

## Notebooks

`notebooks/Final_project_notebook_majdi.ipynb` is the course notebook used to develop the UCI Age-28 compressive-strength fill workflow. It reads `data/Compressive_Strength.xlsx` (n = 1030; identical records to the original `Concrete_Data.xlsx`).

## Full pipeline archive

To regenerate the parent study artefacts (validation, search, audits, and figures):

```bash
python -m pip install -r requirements.txt
python code/run_paper.py
```

That command is the archive entry point for model training, search, and figure regeneration. Tables are written to `outputs/`. Figures are written to `figures/`. The validation loads `data/ngb_checkpoint.pkl` and writes the scoring model to `outputs/rev2_production_ngb.joblib`.

`chloride_pipeline.py`, `initiation_physics.py`, and `plot_style.py` are imported by those steps. They are not launched on their own.

The command prints the archived pooled leave-one-source-out diffusivity R² on n = 540 (~0.316). It also rescores the deposited fronts under production mu/sigma and constant sigma. Summary: `outputs/_cross_law_rescore/cross_law_rescore_summary.json`. Residual-dependence arms in `dependence_sensitivity.py` draw one residual array over each seed's 160-candidate union.

## Revision 2 checks (R2)

The self-contained revision-2 audit package lives in `r2_revision_checks/`. It is the editorial R2 code package: the same scripts, tables, Figure 4c files, README, and `SHA256SUMS`. It rescores the archived matched candidate pools and regenerates Table D.4 / F.11 companions and Figure 4c without re-running NSGA-II.

```bash
cd r2_revision_checks
python -m pip install -r requirements.txt
python run_all.py
```

A complete run ends with `All R2 checks passed.` Package instructions, expected results, and checksums are in [`r2_revision_checks/README.md`](r2_revision_checks/README.md) and `r2_revision_checks/SHA256SUMS`.
