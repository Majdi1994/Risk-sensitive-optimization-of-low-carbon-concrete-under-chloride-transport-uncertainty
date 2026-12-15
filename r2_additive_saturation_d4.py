#!/usr/bin/env python3
"""Comment-4 additive regret decomposition on production RNG (Table 4 stream).

Retains Table-4 shortlists (meanB top-10). Splits each shortlisted candidate's
union-referenced regret into draws with t_init < 100 y vs t_init >= 100 y.
All-draws row must reproduce Table 4 (~1.60558 / 0.71394 / 55.5%).

Also reprints joint adverse corner for Table F.11.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import erfinv

ROOT = Path(__file__).resolve().parent
# Prefer local pools; else extract beside script from archive path in env/sibling
POOLS = ROOT / "rev2_matched_nsga2_pools.csv"
OUT = ROOT / "r2_additive_d4_f11.json"

TREF = 35.0 / 365.25
SECONDS_PER_YEAR = 365.25 * 24 * 3600
LAMBDA = 4.300734397560443
TOP_K = 10
CAP = 100.0
MC_N = 4000
COVER_M = 0.050
SEED_OFFSET = 91000  # Table 4 / F.9 production stream
BOOT_SEED = 72031 + sum(map(ord, "s3_expected_category_b_regret"))


def sample_cs(n, rng):
    sigma = np.sqrt(np.log1p(0.30**2))
    return rng.lognormal(np.log(2.0), sigma, size=n)


def sample_ccrit(n, rng):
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


def paired_summary(mean_regs, q10_regs):
    mean_regs = np.asarray(mean_regs, float)
    q10_regs = np.asarray(q10_regs, float)
    deltas = q10_regs - mean_regs
    boot = np.random.default_rng(BOOT_SEED).choice(
        deltas, size=(20_000, len(deltas)), replace=True
    ).mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975])
    wilcoxon_p = float(
        stats.wilcoxon(deltas, alternative="two-sided", zero_method="pratt").pvalue
    )
    return {
        "mean": float(mean_regs.mean()),
        "q10": float(q10_regs.mean()),
        "delta": float(deltas.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "rel_red_pct": float(100.0 * (-deltas.mean()) / mean_regs.mean()),
        "seeds_favor_q10": int(np.sum(deltas < 0)),
        "wilcoxon_p": wilcoxon_p,
    }


def score_seed_production(pools, seed):
    """z_first shared residual stream matching Table 4 (offset 91000)."""
    m_df = pools[(pools["pool"] == "mean") & (pools["optimization_seed"] == seed)].sort_values("local_id")
    q_df = pools[(pools["pool"] == "q10") & (pools["optimization_seed"] == seed)].sort_values("local_id")
    rng = np.random.default_rng(SEED_OFFSET + int(seed))
    z = rng.standard_normal(MC_N)  # shared
    cs, cc = sample_cs(MC_N, rng), sample_ccrit(MC_N, rng)
    res = {}
    for mode, df in (("mean", m_df), ("q10", q_df)):
        mu = df["ngb_mu_log10"].to_numpy(float)[:, None]
        sig = df["ngb_sigma_log10"].to_numpy(float)[:, None]
        m = df["m"].to_numpy(float)[:, None]
        gwp = df["gwp"].to_numpy(float)[:, None]
        d = (10.0 ** (mu + LAMBDA * sig * z[None, :])) * 1e-12
        ti = t_init_years(d, m, cs[None, :], cc[None, :], COVER_M)
        te = np.minimum(ti, CAP)
        b = gwp / np.maximum(te, 1e-12)
        res[mode] = {"b": b, "ti": ti, "gwp": gwp[:, 0]}
    return res


def additive_decomposition(pools):
    seeds = sorted(int(s) for s in pools["optimization_seed"].unique())
    buckets = {
        "below_cap": {"mean": [], "q10": []},
        "at_cap": {"mean": [], "q10": []},
        "all_draws": {"mean": [], "q10": []},
    }
    for seed in seeds:
        res = score_seed_production(pools, seed)
        base = np.minimum(res["mean"]["b"].min(axis=0), res["q10"]["b"].min(axis=0))
        for mode in ("mean", "q10"):
            b = res[mode]["b"]
            ti = res[mode]["ti"]
            rank = np.argsort(b.mean(axis=1))[:TOP_K]
            # Per shortlist-candidate × draw excess over union baseline
            excess = b[rank, :] - base[None, :]
            ti_sl = ti[rank, :]
            # Mean over shortlist candidates and draws, but split by whether THAT
            # candidate-draw is below/at cap. Additive: E[excess] = E[excess*1_below] + E[excess*1_at]
            # using the same denominator (n_cand * n_draws).
            below = ti_sl < CAP
            at = ~below
            n = excess.size
            contrib_below = float(excess[below].sum() / n) if n else 0.0
            contrib_at = float(excess[at].sum() / n) if n else 0.0
            contrib_all = float(excess.mean())
            buckets["below_cap"][mode].append(contrib_below)
            buckets["at_cap"][mode].append(contrib_at)
            buckets["all_draws"][mode].append(contrib_all)
    return {k: paired_summary(v["mean"], v["q10"]) for k, v in buckets.items()}


def joint_adverse(pools):
    const_sig = float(pools["ngb_sigma_log10"].median())
    seeds = sorted(int(s) for s in pools["optimization_seed"].unique())
    mean_regs, q10_regs = [], []
    for seed in seeds:
        m_df = pools[(pools["pool"] == "mean") & (pools["optimization_seed"] == seed)].sort_values("local_id")
        q_df = pools[(pools["pool"] == "q10") & (pools["optimization_seed"] == seed)].sort_values("local_id")
        nm, nq = len(m_df), len(q_df)
        rng = np.random.default_rng(91000 + int(seed))  # F.9 cs_first stream
        cs, cc = sample_cs(MC_N, rng), sample_ccrit(MC_N, rng)
        z_u = rng.standard_normal((nm + nq, MC_N))
        res = {}
        for mode, df, z in (("mean", m_df, z_u[:nm]), ("q10", q_df, z_u[nm:])):
            mu = df["ngb_mu_log10"].to_numpy(float)[:, None]
            sig = np.full_like(mu, const_sig)
            m = df["m"].to_numpy(float)[:, None]
            gwp = df["gwp"].to_numpy(float)[:, None]
            d = (10.0 ** (mu + LAMBDA * sig * z)) * 1e-12
            ti = t_init_years(d, m, cs[None, :], cc[None, :], 0.065)
            te = np.minimum(ti, CAP)
            b = gwp / np.maximum(te, 1e-12)
            res[mode] = b
        base = np.minimum(res["mean"].min(axis=0), res["q10"].min(axis=0))
        for mode, regs in (("mean", mean_regs), ("q10", q10_regs)):
            b = res[mode]
            rank = np.argsort(b.mean(axis=1))[:TOP_K]
            regs.append(float((b[rank, :] - base[None, :]).mean()))
    out = paired_summary(mean_regs, q10_regs)
    out["constant_sigma"] = const_sig
    return out


def main():
    if not POOLS.exists():
        raise SystemExit(f"Missing {POOLS}; copy rev2_matched_nsga2_pools.csv beside this script")
    pools = pd.read_csv(POOLS)
    print("1) Additive D.4 on production stream...")
    d4 = additive_decomposition(pools)
    for v in d4.values():
        v["share_of_paired_delta_pct"] = 100.0 * v["delta"] / d4["all_draws"]["delta"]
    for k, v in d4.items():
        print(k, v)
    print("2) Joint F.11...")
    f11 = joint_adverse(pools)
    print(f11)
    payload = {"table_d4_additive": d4, "table_f11_joint": f11, "seed_offset_production": SEED_OFFSET}
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Flat CSV for Word insertion
    rows = []
    labels = {
        "below_cap": "Below 100 years",
        "at_cap": "At the 100-year cap",
        "all_draws": "All draws (Table 4 baseline)",
    }
    for key, label in labels.items():
        v = d4[key]
        rows.append(
            {
                "initiation_time": label,
                "mean": v["mean"],
                "q10": v["q10"],
                "delta": v["delta"],
                "ci_low": v["ci95"][0],
                "ci_high": v["ci95"][1],
                "rel_red_pct": v["rel_red_pct"],
                "share_of_paired_delta_pct": v["share_of_paired_delta_pct"],
                "seeds_favor_q10": v["seeds_favor_q10"],
            }
        )
    pd.DataFrame(rows).to_csv(ROOT / "table_d4_additive.csv", index=False)
    pd.DataFrame(
        [
            {
                "cover_mm": 65,
                "mean": f11["mean"],
                "q10": f11["q10"],
                "delta": f11["delta"],
                "ci_low": f11["ci95"][0],
                "ci_high": f11["ci95"][1],
                "rel_red_pct": f11["rel_red_pct"],
                "seeds_favor_q10": f11["seeds_favor_q10"],
            }
        ]
    ).to_csv(ROOT / "table_f11_joint.csv", index=False)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
