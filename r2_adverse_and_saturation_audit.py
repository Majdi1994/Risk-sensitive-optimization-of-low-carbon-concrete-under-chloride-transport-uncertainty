#!/usr/bin/env python3
"""R2 strengtheners for RINENG-D-26-22448 Comments 1, 2, 4, and 10.

Reproduces:
  - observed Spearman rho(sigma, |error|) diagnostics
  - reference rho under the assumed Gaussian model
  - joint adverse corner (independent + constant sigma + 65 mm)
  - saturation asymmetry and unsaturated/saturated/uncapped decompositions
  - teq histogram counts at 50 mm / 100 y (Table D.3 stream)

Does NOT re-run NSGA. Uses deposited fronts only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import erfinv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

TREF = 35.0 / 365.25
SECONDS_PER_YEAR = 365.25 * 24 * 3600
LAMBDA = 4.300734397560443
TOP_K = 10
CAP = 100.0
BOOT_SEED = 72031 + sum(map(ord, "s3_expected_category_b_regret"))


def sample_cs(n: int, rng: np.random.Generator) -> np.ndarray:
    sigma = np.sqrt(np.log1p(0.30**2))
    return rng.lognormal(np.log(2.0), sigma, size=n)


def sample_ccrit(n: int, rng: np.random.Generator) -> np.ndarray:
    u = (0.60 - 0.20) / (2.0 - 0.20)
    variance = min((0.15 / (2.0 - 0.20)) ** 2, u * (1 - u) * 0.9)
    common = u * (1 - u) / max(variance, 1e-8) - 1
    a, b = max(u * common, 1.01), max((1 - u) * common, 1.01)
    return 0.20 + 1.80 * rng.beta(a, b, size=n)


def t_init_years(d_ref_m2s, m, cs, ccrit, cover_m):
    d = np.maximum(np.asarray(d_ref_m2s, dtype=float), 1e-20)
    m = np.clip(np.asarray(m, dtype=float), 0.0, 0.95)
    cs = np.asarray(cs, dtype=float)
    ccrit = np.asarray(ccrit, dtype=float)
    beta = np.clip(ccrit / np.maximum(cs, 1e-12), 1e-6, 1 - 1e-6)
    z = np.maximum(np.abs(erfinv(1.0 - beta)), 1e-9)
    required_y = cover_m**2 / (4.0 * d * z**2) / SECONDS_PER_YEAR
    after_ref = np.maximum(required_y - TREF, 0.0)
    one_minus_m = 1.0 - m
    t_power = (
        after_ref * one_minus_m / np.maximum(TREF**m, 1e-20) + TREF**one_minus_m
    ) ** (1.0 / one_minus_m)
    t = np.where(required_y <= TREF, required_y, t_power)
    return np.maximum(t, 1e-8)


def paired_summary(mean_regs, q10_regs, boot_seed=BOOT_SEED):
    mean_regs = np.asarray(mean_regs, float)
    q10_regs = np.asarray(q10_regs, float)
    deltas = q10_regs - mean_regs
    boot = np.random.default_rng(boot_seed).choice(
        deltas, size=(20_000, len(deltas)), replace=True
    ).mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975])
    if np.allclose(deltas, 0):
        wilcoxon_p = 1.0
    else:
        wilcoxon_p = float(
            stats.wilcoxon(deltas, alternative="two-sided", zero_method="pratt").pvalue
        )
    return {
        "mean_regret": float(mean_regs.mean()),
        "q10_regret": float(q10_regs.mean()),
        "delta": float(deltas.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "rel_red_pct": float(100.0 * (-deltas.mean()) / mean_regs.mean()),
        "wilcoxon_p": wilcoxon_p,
        "seeds_favor_q10": int(np.sum(deltas < 0)),
        "n_seeds": int(len(deltas)),
    }


def spearman_and_oracle(preds: pd.DataFrame) -> dict:
    y = preds["y_log10_Da"].to_numpy(float) if "y_log10_Da" in preds.columns else preds["y"].to_numpy(float)
    mu = preds["mu"].to_numpy(float)
    if "sigma_raw" in preds.columns:
        sig_raw = preds["sigma_raw"].to_numpy(float)
    elif "sigma" in preds.columns:
        sig_raw = preds["sigma"].to_numpy(float)
    else:
        sig_raw = preds["sigma_calibrated"].to_numpy(float)
    sig_cal = preds["sigma_calibrated"].to_numpy(float)
    err = np.abs(y - mu)

    rho_prod, p_prod = stats.spearmanr(sig_raw, err)
    rho_fold, p_fold = stats.spearmanr(sig_cal, err)

    # Source-averaged: prefer fold column if present, else source
    group_col = "fold" if "fold" in preds.columns else ("source" if "source" in preds.columns else None)
    if group_col is not None:
        g = preds.assign(abs_err=err, sig=sig_cal).groupby(group_col).agg(
            mean_sig=("sig", "mean"), mean_abs=("abs_err", "mean")
        )
        rho_src, p_src = stats.spearmanr(g["mean_sig"], g["mean_abs"])
        n_groups = int(len(g))
    else:
        rho_src, p_src, n_groups = float("nan"), float("nan"), 0

    # Oracle: errors ~ N(0, sigma^2) with the observed predicted sigma.
    # Rank correlation of sigma vs |error| under perfect calibration.
    rng = np.random.default_rng(20261214)
    s_ln = float(np.std(np.log(np.maximum(sig_raw, 1e-12)), ddof=1))
    oracle_rhos = []
    for _ in range(2000):
        e_sim = np.abs(rng.normal(0.0, sig_raw))
        oracle_rhos.append(float(stats.spearmanr(sig_raw, e_sim).correlation))
    oracle_rhos = np.asarray(oracle_rhos)

    return {
        "production_or_raw_sigma": {
            "spearman_rho": float(rho_prod),
            "p": float(p_prod),
            "n": int(len(err)),
        },
        "fold_local_calibrated_sigma": {
            "spearman_rho": float(rho_fold),
            "p": float(p_fold),
            "n": int(len(err)),
        },
        "source_or_fold_averaged": {
            "spearman_rho": float(rho_src),
            "p": float(p_src),
            "n_groups": n_groups,
            "group_col": group_col,
        },
        "model_reference_simulation": {
            "sd_log_sigma_raw": s_ln,
            "oracle_rho_mean": float(oracle_rhos.mean()),
            "oracle_rho_median": float(np.median(oracle_rhos)),
            "oracle_rho_p025": float(np.quantile(oracle_rhos, 0.025)),
            "oracle_rho_p975": float(np.quantile(oracle_rhos, 0.975)),
            "n_sims": int(len(oracle_rhos)),
            "note": (
                "Simulated absolute Gaussian errors use each held-out prediction's raw sigma. "
                "The simulated correlations describe the assumed model. "
                "Power against weaker alternatives remains unassessed."
            ),
        },
    }


def matched_f10_gap() -> float:
    path = ROOT / "r2_joint_summary.csv"
    if not path.exists():
        from rescore import main as rescore_main
        rescore_main()
    df = pd.read_csv(path).set_index("case")
    pair = df.loc[["F10_variable", "F10_constant"]]
    if not ((pair.draws == 2000) & (pair.cover_mm == 50) &
            (pair.residuals == "shared") & (pair.seeds == 30)).all():
        raise ValueError("Please regenerate the matched F.10 rows with rescore.py")
    return float(pair.reduction_pct.iloc[0] - pair.reduction_pct.iloc[1])


def score_seed(
    pools: pd.DataFrame,
    seed: int,
    *,
    cover_m: float,
    mc_n: int,
    independent: bool,
    constant_sigma: bool,
    const_sig: float,
    seed_offset: int,
    order: str = "cs_first",
    cap: float | None = CAP,
):
    m_df = pools[(pools["pool"] == "mean") & (pools["optimization_seed"] == seed)].sort_values("local_id")
    q_df = pools[(pools["pool"] == "q10") & (pools["optimization_seed"] == seed)].sort_values("local_id")
    nm, nq = len(m_df), len(q_df)
    rng = np.random.default_rng(seed_offset + int(seed))
    if order == "cs_first":
        cs, cc = sample_cs(mc_n, rng), sample_ccrit(mc_n, rng)
        z_u = rng.standard_normal((nm + nq, mc_n) if independent else (1, mc_n))
        if not independent:
            z_u = np.broadcast_to(z_u, (nm + nq, mc_n)).copy()
    else:
        z_u = rng.standard_normal((nm + nq, mc_n) if independent else (1, mc_n))
        if not independent:
            z_u = np.broadcast_to(z_u, (nm + nq, mc_n)).copy()
        cs, cc = sample_cs(mc_n, rng), sample_ccrit(mc_n, rng)

    res = {}
    for mode, df, z in (("mean", m_df, z_u[:nm]), ("q10", q_df, z_u[nm:])):
        mu = df["ngb_mu_log10"].to_numpy(float)[:, None]
        sig = (
            np.full_like(mu, const_sig)
            if constant_sigma
            else df["ngb_sigma_log10"].to_numpy(float)[:, None]
        )
        m = df["m"].to_numpy(float)[:, None]
        gwp = df["gwp"].to_numpy(float)[:, None]
        d = (10.0 ** (mu + LAMBDA * sig * z)) * 1e-12
        ti = t_init_years(d, m, cs[None, :], cc[None, :], cover_m)
        te = np.minimum(ti, cap) if cap is not None else ti
        b = gwp / np.maximum(te, 1e-12)
        res[mode] = {"b": b, "ti": ti, "te": te, "gwp": gwp[:, 0]}
    return res


def shortlist_regret(res, mode, baseline):
    b = res[mode]["b"]
    rank = np.argsort(b.mean(axis=1))[:TOP_K]
    return float((b[rank, :] - baseline[None, :]).mean()), rank


def joint_adverse(pools: pd.DataFrame) -> dict:
    const_sig = float(pools["ngb_sigma_log10"].median())
    seeds = sorted(int(s) for s in pools["optimization_seed"].unique())
    mean_regs, q10_regs = [], []
    for seed in seeds:
        res = score_seed(
            pools,
            seed,
            cover_m=0.065,
            mc_n=4000,
            independent=True,
            constant_sigma=True,
            const_sig=const_sig,
            seed_offset=91000,
            order="cs_first",
            cap=CAP,
        )
        base = np.minimum(res["mean"]["b"].min(axis=0), res["q10"]["b"].min(axis=0))
        rm, _ = shortlist_regret(res, "mean", base)
        rq, _ = shortlist_regret(res, "q10", base)
        mean_regs.append(rm)
        q10_regs.append(rq)
    out = paired_summary(mean_regs, q10_regs)
    out["constant_sigma_value"] = const_sig
    out["setting"] = "independent + constant_sigma + 65 mm + 100 y cap + MC=4000"
    out["method"] = "fixed-front rescoring of 50 mm-generated candidates"
    return out


def saturation_decomposition(pools: pd.DataFrame) -> dict:
    """Shared residuals, 50 mm, MC=4000, production sigma (Comment 4)."""
    seeds = sorted(int(s) for s in pools["optimization_seed"].unique())
    buckets = {
        "all_draws_capped": {"mean": [], "q10": []},
        "uncapped_tinit": {"mean": [], "q10": []},
        "cand_unsat_only": {"mean": [], "q10": []},
        "cand_sat_only": {"mean": [], "q10": []},
        "draw_all160_unsat": {"mean": [], "q10": []},
        "pool_sat_frac": {"mean": [], "q10": []},
        "shortlist_sat_frac": {"mean": [], "q10": []},
        "shortlist_mean_gwp": {"mean": [], "q10": []},
    }
    frac_all160 = []

    for seed in seeds:
        res = score_seed(
            pools,
            seed,
            cover_m=0.050,
            mc_n=4000,
            independent=False,
            constant_sigma=False,
            const_sig=0.0,
            seed_offset=94000,
            order="z_first",
            cap=CAP,
        )
        # Also uncapped B
        for mode in ("mean", "q10"):
            gwp = res[mode]["gwp"][:, None]
            ti = res[mode]["ti"]
            b_uncap = gwp / np.maximum(ti, 1e-12)
            res[mode]["b_uncap"] = b_uncap

        base_cap = np.minimum(res["mean"]["b"].min(axis=0), res["q10"]["b"].min(axis=0))
        base_uncap = np.minimum(
            res["mean"]["b_uncap"].min(axis=0), res["q10"]["b_uncap"].min(axis=0)
        )
        mask_all160 = (res["mean"]["ti"] < CAP).all(axis=0) & (res["q10"]["ti"] < CAP).all(axis=0)
        frac_all160.append(float(mask_all160.mean()))

        for mode in ("mean", "q10"):
            b = res[mode]["b"]
            b_uncap = res[mode]["b_uncap"]
            ti = res[mode]["ti"]
            rank = np.argsort(b.mean(axis=1))[:TOP_K]
            reg = b[rank, :] - base_cap[None, :]
            reg_uncap = b_uncap[rank, :] - base_uncap[None, :]
            unsat = ti[rank, :] < CAP
            sat = ~unsat
            buckets["all_draws_capped"][mode].append(float(reg.mean()))
            buckets["uncapped_tinit"][mode].append(float(reg_uncap.mean()))
            buckets["cand_unsat_only"][mode].append(float(reg[unsat].mean()))
            buckets["cand_sat_only"][mode].append(float(reg[sat].mean()))
            buckets["draw_all160_unsat"][mode].append(float(reg[:, mask_all160].mean()))
            buckets["pool_sat_frac"][mode].append(float((ti >= CAP).mean()))
            buckets["shortlist_sat_frac"][mode].append(float(sat.mean()))
            buckets["shortlist_mean_gwp"][mode].append(float(res[mode]["gwp"][rank].mean()))

    summary = {
        "seed_offset": 94000,
        "description": "Secondary sensitivity using a separate draw stream. Table D.4 uses offset 91000.",
        "frac_draws_all160_unsaturated": float(np.mean(frac_all160)),
        "arms": {},
    }
    for name, arms in buckets.items():
        summary["arms"][name] = paired_summary(arms["mean"], arms["q10"])
    return summary


def teq_histogram_d3(pools: pd.DataFrame) -> dict:
    """Table D.3 stream: offset 17, MC=400, shared, 50 mm."""
    seeds = sorted(int(s) for s in pools["optimization_seed"].unique())
    bins = np.zeros((2, 11), dtype=int)
    half = {"mean": [], "q10": []}
    for seed in seeds:
        res = score_seed(
            pools,
            seed,
            cover_m=0.050,
            mc_n=400,
            independent=False,
            constant_sigma=False,
            const_sig=0.0,
            seed_offset=17,
            order="z_first",
            cap=CAP,
        )
        for i, mode in enumerate(("mean", "q10")):
            te = res[mode]["te"]
            below = te[te < CAP]
            bins[i, :10] += np.histogram(below, bins=np.arange(0, 101, 10))[0]
            bins[i, 10] += int((te == CAP).sum())
            half[mode].append(float(((te == CAP).mean(axis=1) >= 0.5).mean()))
    hist = {
        "years": [f"[{i},{i+10})" for i in range(0, 100, 10)] + ["100"],
        "mean_count": bins[0].tolist(),
        "q10_count": bins[1].tolist(),
        "mean_pct": (bins[0] / 9600.0).tolist(),
        "q10_pct": (bins[1] / 9600.0).tolist(),
        "candidate_half_sat_mean": float(np.mean(half["mean"])),
        "candidate_half_sat_q10": float(np.mean(half["q10"])),
        "n_draws_per_arm": 960_000,
    }
    return hist


def main() -> int:
    pools = pd.read_csv(ROOT / "rev2_matched_nsga2_pools.csv")
    preds = pd.read_csv(ROOT / "rev2_grouped_validation_predictions.csv")
    example = json.loads((ROOT / "engineering_worked_example.json").read_text(encoding="utf-8"))

    results: dict = {
        "manuscript_rounding_seed42": {
            "mean_teq": float(example["mean_arm_near_equal_gwp"]["t_eq_mean_y"]),
            "q10_teq": float(example["q10_arm_near_equal_gwp"]["t_eq_mean_y"]),
            "delta_mean_teq": float(
                example["q10_arm_near_equal_gwp"]["t_eq_mean_y"]
                - example["mean_arm_near_equal_gwp"]["t_eq_mean_y"]
            ),
            "mean_teq_q10": float(example["mean_arm_near_equal_gwp"]["t_eq_q10_y"]),
            "q10_teq_q10": float(example["q10_arm_near_equal_gwp"]["t_eq_q10_y"]),
            "recommended_report": "77.15 vs 81.06 y (delta 3.91); q10 teq 25.81 vs 27.58",
        },
        "m_range_candidates": {
            "min": float(pools["m"].min()),
            "max": float(pools["m"].max()),
            "amplification_1_over_1_minus_m_min": float(1.0 / (1.0 - pools["m"].min())),
            "amplification_1_over_1_minus_m_max": float(1.0 / (1.0 - pools["m"].max())),
        },
    }

    print("1) Spearman + oracle rho...")
    results["sigma_diagnostics"] = spearman_and_oracle(preds)
    results["sigma_diagnostics"]["F10_variable_minus_constant_pp"] = matched_f10_gap()
    print(json.dumps(results["sigma_diagnostics"], indent=2))

    print("2) Joint adverse corner...")
    results["joint_adverse_corner"] = joint_adverse(pools)
    print(json.dumps(results["joint_adverse_corner"], indent=2))

    print("3) Saturation decomposition (superseded by Table D.4)...")
    # Offset-94000 conditional splits are retained only as a code comment for history.
    # Manuscript / SI Table D.4 is produced by r2_additive_saturation_d4.py (offset 91000).
    results["saturation_decomposition_superseded_by_table_d4"] = {
        "status": "superseded",
        "use": "r2_additive_saturation_d4.py -> table_d4_additive.csv / Table D.4",
        "seed_offset_production": 91000,
        "note": "Do not cite offset-94000 conditional saturation rows; they are not in the R2 paper.",
    }
    print(json.dumps(results["saturation_decomposition_superseded_by_table_d4"], indent=2))

    print("4) teq histogram (D.3 stream)...")
    results["teq_histogram_d3"] = teq_histogram_d3(pools)
    hist_df = pd.DataFrame(
        {
            "years": results["teq_histogram_d3"]["years"],
            "mean_count": results["teq_histogram_d3"]["mean_count"],
            "q10_count": results["teq_histogram_d3"]["q10_count"],
            "mean_pct": results["teq_histogram_d3"]["mean_pct"],
            "q10_pct": results["teq_histogram_d3"]["q10_pct"],
        }
    )
    hist_df.to_csv(OUT / "teq_histogram_d3.csv", index=False)
    print(hist_df.to_string(index=False))

    (OUT / "r2_strengthener_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    # Flat CSV for SI Table F.11 / D.3 companion
    rows = []
    j = results["joint_adverse_corner"]
    rows.append(
        {
            "analysis": "joint_adverse_independent_const_sigma_65mm",
            "seed_offset": 91000,
            "mean_regret": j["mean_regret"],
            "q10_regret": j["q10_regret"],
            "delta": j["delta"],
            "ci_low": j["ci95"][0],
            "ci_high": j["ci95"][1],
            "rel_red_pct": j["rel_red_pct"],
            "seeds_favor_q10": j["seeds_favor_q10"],
            "wilcoxon_p": j["wilcoxon_p"],
        }
    )
    pd.DataFrame(rows).to_csv(OUT / "r2_strengthener_tables.csv", index=False)
    print("WROTE", OUT / "r2_strengthener_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
