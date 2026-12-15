# RINENG-D-26-22448 | Revision 2
## Risk-sensitive optimization of low-carbon concrete under chloride transport uncertainty

This package reproduces the revision checks on the archived candidate pools. The two searches generated each pool at 50 mm cover. All alternate covers, residual assumptions and constant dispersion cases in this package use those fixed candidates. Model training and NSGA-II generation belong to the parent study archive.

## Run the checks

Use Python 3.12 in a writable directory. The tested interpreter was Python 3.12.16. From the extracted directory run

```sh
python -m pip install -r requirements.txt
python run_all.py
```

The second command regenerates all tables and Figure 4c, then checks agreement between the scripts. The included results can be overwritten by rerunning. A complete run ends with “All R2 checks passed.” The checks cover the archived examples, main contrast and selected sensitivity analyses, with paired optimization seeds as the unit of inference. Numerical precision in CSV files exceeds the precision printed in the paper.

## Input provenance

All three inputs match the original R1 archive files byte for byte. The candidate CSV came with the R2 scripts. The prediction and worked example files are included from R1 to support the supplementary diagnostic script. SHA256SUMS lists their checksums.

| Input | Contents |
| --- | --- |
| rev2_matched_nsga2_pools.csv | 30 matched seeds, 80 candidate records per search and seed, 4,800 records |
| rev2_grouped_validation_predictions.csv | 540 held out predictions in 25 source groups |
| engineering_worked_example.json | Matched seed 42 and the two mixtures compared at equal reported GWP |

## Reading the results

| Analysis | Output | Protocol and expected result |
| --- | --- | --- |
| Table 4 | r2_joint_summary.csv, paired_seeds.csv | 4,000 draws, offset 91000, residuals drawn first. Expected ranking regret falls by 55.5%. |
| Table D.3 and Figure 4c | histogram.csv, candidate_saturation.csv, R2_saturation.svg and .png | 400 draws per candidate, offset 17. Each arm totals 960,000 draws. The final bin contains the full probability mass at 100 years. |
| Table D.4 | table_d4_additive.csv | Table 4 draws and shortlists. Component differences divided by total difference give 100.2% below the cap and −0.2% at the cap. Shares sum to 100%. The separate relative reduction uses mean search as the denominator. |
| Table F.9 | r2_joint_summary.csv | Exposure drawn first. Shared and independent residuals yield reductions of 55.2% and 28.4%. |
| Table F.10 | r2_joint_summary.csv | 2,000 draws, offset 92000. Variable and constant dispersion rows yield 55.6% and 38.7%. Subtracting the full precision estimates yields 16.9 percentage points at one decimal place. |
| Table F.11 | table_f11_joint.csv, r2_additive_d4_f11.json | 4,000 draws, offset 91000, exposure drawn first. Independent residuals, common dispersion and 65 mm cover yield a 13.2% reduction with 22 of 30 seeds favoring the embedded search. |
| Dispersion diagnostics | outputs/r2_strengthener_summary.json | Observed Spearman correlation of −0.058 across 540 records. The 2,000 Gaussian simulations give a reference mean of 0.396 under the assumed error model. |
| Joint adverse (Comment 2) | outputs/r2_strengthener_tables.csv, outputs/r2_strengthener_summary.json | Offset 91000; matches Table F.11 / 13.2%. |

For each rescoring case the seed equals its offset plus the optimization seed. In the histogram, a draw reaching the cap contributes to the 100 year category alone. Table D.4 uses the shortlisted candidates and a common denominator for both components. Figure 4c uses all candidate records. Supplementary intervals and tests are descriptive.

## Manual run order (if not using run_all.py)

```sh
python rescore.py                      # -> r2_joint_summary.csv, paired_seeds.csv, histogram.csv
python r2_additive_saturation_d4.py    # -> table_d4_additive.csv, table_f11_joint.csv
python plot_histogram.py               # -> R2_saturation.png / .svg
python r2_adverse_and_saturation_audit.py  # -> outputs/r2_strengthener_*.json/csv (needs predictions + worked example)
```

Tested with Python 3.12, numpy and scipy as pinned in `requirements.txt`. The deposited `r2_joint_summary.csv` name matches the response letter (not `summary.csv`).

## Changes in this copy

The supplementary script includes its two input files (`rev2_grouped_validation_predictions.csv`, `engineering_worked_example.json`) and computes the matched Table F.10 gap from the two regenerated rows. Offset-94000 conditional saturation outputs are **superseded by Table D.4** (`r2_additive_saturation_d4.py`). The summary file name matches the response letter. The runner executes all four scripts and checks the results.
