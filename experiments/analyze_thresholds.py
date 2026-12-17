"""Summary of the simulated invasion thresholds.

Reads results_structural/threshold_shift.csv and threshold_round2.csv and writes
results_structural/threshold_summary.csv with, per (family, n, q, beta):
  p_star_over_pc  linear-extrapolation estimate (fit over points with stationary
                  fraction in [0.02, 0.25]) from the replicate-averaged curve
  boot_se         bootstrap standard error over replicates (500 resamples)
  mf_estimator    the same estimator applied to the annealed mean-field curve on
                  the same p grid (calibration: 1 would mean no estimator bias)
  offset          p_star_over_pc - mf_estimator
  pair_heuristic  root of p (kappa - 1) = f(1), divided by p_c
Run from the repository root: python3 experiments/analyze_thresholds.py
"""
import csv
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import run_structural_dynamics as S  # noqa: E402
import run_threshold_shift as TS  # noqa: E402

RES = os.path.join(HERE, "results_structural")
LO, HI = 0.02, 0.25
rng = np.random.default_rng(12345)


def estimate(xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    m = (ys >= LO) & (ys <= HI)
    if m.sum() < 2:
        return float("nan")
    sl, ic = np.polyfit(xs[m], ys[m], 1)
    return -ic / sl


def curve_est(df):
    g = df.groupby("p_over_pc").stationary_frac.mean()
    return estimate(g.index.values, g.values)


def boot_se(df, B=500):
    reps = df.rep.unique()
    if len(reps) < 3:
        return float("nan")
    vals = []
    for _ in range(B):
        pick = rng.choice(reps, len(reps))
        vals.append(curve_est(pd.concat([df[df.rep == r] for r in pick])))
    return float(np.nanstd(vals))


def main():
    old = pd.read_csv(os.path.join(RES, "threshold_shift.csv"))
    old["q"] = 0.1
    old["n"] = 100000  # nominal size (threshold_shift.csv stores the non-isolated count)
    r2 = pd.read_csv(os.path.join(RES, "threshold_round2.csv"))
    cols = ["family", "n", "q", "beta", "p_over_pc", "rep", "stationary_frac", "kappa"]
    data = pd.concat([old[cols], r2[cols]], ignore_index=True)
    indeg = {}
    for fam in ("regular", "er"):
        src, dst, n = TS.graph(fam)
        indeg[fam] = np.bincount(dst, minlength=n)
    rows = []
    for (fam, n, q, b), d in data.groupby(["family", "n", "q", "beta"]):
        kappa = float(d.kappa.iloc[0])
        xs = np.sort(d.p_over_pc.unique())
        est = curve_est(d)
        se = boot_se(d)
        if n == 100000:
            pc = q / kappa
            mf = [S.predict_hmf(indeg[fam], x * pc, q, b)[0] for x in xs]
            mf_est = estimate(xs, mf)
        else:
            mf_est = float("nan")
        pair = brentq(lambda p: p * (kappa - 1) - (1 - p) * (1 - (1 - q) * (1 - b * p)),
                      1e-8, 0.99) / (q / kappa)
        rows.append([fam, n, q, b, d.rep.nunique(), est, se, mf_est, est - mf_est, pair])
        print(rows[-1], flush=True)
    with open(os.path.join(RES, "threshold_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "n", "q", "beta", "n_reps", "p_star_over_pc", "boot_se",
                    "mf_estimator", "offset", "pair_heuristic"])
        for r in rows:
            w.writerow(r[:5] + [repr(float(x)) for x in r[5:]])


if __name__ == "__main__":
    main()
