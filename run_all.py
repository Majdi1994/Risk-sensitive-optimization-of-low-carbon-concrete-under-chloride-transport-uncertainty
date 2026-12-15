"""Regenerate the R2 rescoring results and check agreement across scripts."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def verify():
    cases = pd.read_csv(ROOT / "r2_joint_summary.csv").set_index("case")
    hist = pd.read_csv(ROOT / "histogram.csv")
    ref = pd.read_csv(ROOT / "outputs" / "teq_histogram_d3.csv")
    pd.testing.assert_frame_equal(hist, ref)
    np.testing.assert_equal(hist[["mean_count", "q10_count"]].sum().to_numpy(), [960000, 960000])
    np.testing.assert_equal(hist.iloc[[0, -1]][["mean_count", "q10_count"]].to_numpy(),
                            [[116172, 80324], [432243, 488913]])
    additive = pd.read_csv(ROOT / "table_d4_additive.csv")
    cols = ["mean", "q10", "delta"]
    np.testing.assert_allclose(additive[cols].iloc[:2].sum(), additive[cols].iloc[2], atol=1e-12)
    np.testing.assert_allclose(additive.share_of_paired_delta_pct.round(1), [100.2, -0.2, 100.0])
    refcols = ["mean_regret", "q10_regret", "q10_minus_mean", "bootstrap_low", "bootstrap_high", "reduction_pct"]
    fields = cols + ["ci_low", "ci_high", "rel_red_pct"]
    joint = pd.read_csv(ROOT / "table_f11_joint.csv").iloc[0]
    for case, row in [("Table_4", additive.iloc[2]), ("R2_joint", joint)]:
        np.testing.assert_allclose(row[fields].astype(float), cases.loc[case, refcols].astype(float),
                                   atol=1e-12, rtol=1e-12)
    if int(joint.seeds_favor_q10) != 22 or round(joint.rel_red_pct, 1) != 13.2:
        raise ValueError("Check the joint scenario.")
    audit = json.loads((ROOT / "outputs" / "r2_strengthener_summary.json").read_text(encoding="utf-8"))
    d = audit["sigma_diagnostics"]
    np.testing.assert_allclose([d["production_or_raw_sigma"]["spearman_rho"],
                                d["fold_local_calibrated_sigma"]["spearman_rho"],
                                d["source_or_fold_averaged"]["spearman_rho"],
                                d["model_reference_simulation"]["oracle_rho_mean"]],
                               [-0.058, -0.008, 0.146, 0.396], atol=0.0005)
    np.testing.assert_allclose(d["F10_variable_minus_constant_pp"], 16.9495744, atol=1e-6)
    j = audit["joint_adverse_corner"]
    np.testing.assert_allclose([j["mean_regret"], j["q10_regret"], j["delta"], *j["ci95"], j["rel_red_pct"]],
                               joint[fields].astype(float), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(j["wilcoxon_p"], 0.00276632048, atol=1e-8)
    if not all((ROOT / ("R2_saturation." + ext)).stat().st_size > 0 for ext in ["svg", "png"]):
        raise ValueError("Check Figure 4c output.")
    print("All R2 checks passed. Table 4, D.3, D.4, F.10, F.11 and Figure 4c verified.")


if __name__ == "__main__":
    for script in ["rescore.py", "plot_histogram.py", "r2_additive_saturation_d4.py",
                   "r2_adverse_and_saturation_audit.py"]:
        subprocess.run([sys.executable, "-X", "utf8", str(ROOT / script)], cwd=ROOT, check=True)
    verify()
