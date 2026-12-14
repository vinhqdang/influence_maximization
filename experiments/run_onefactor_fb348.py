#!/usr/bin/env python3
"""One-factor-at-a-time study of the reduced vs full configuration on
real_facebook_348 (MF-BWI-Fair vs repeated-greedy only).

The reduced configuration differs from the full one in several settings at
once. Starting from the full configuration, this driver switches ONE setting
at a time to its reduced value and measures MF-BWI-Fair's spread and
min-group reach relative to repeated-greedy at the Table-II checkpoints:

  full          T=30, K/B=20/100, repeated-greedy lookahead 2 x 16 CRN samples
  T12           horizon T=12
  B50           K/B = 10/50
  rg1x1         repeated-greedy with 1-round lookahead, 1 sample
  q03           beta-sweep recovery rate q=0.3 (reduced config's value)
  reduced       all four switched together

Checkpoints: beta in {0, 0.5} (at the variant's beta-sweep q) and q in
{0.1, 0.4} (at beta=0.15). 6 trials each, seeds from the full config's names.
Output: experiments/results_multigraph/diagnostics/onefactor_fb348.csv

Run: python3 experiments/run_onefactor_fb348.py
"""

from __future__ import annotations

import csv
import dataclasses
import multiprocessing as mp
import os
import sys
import time

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import networkx

assert networkx.__version__ == "3.6", networkx.__version__

import multigraph_common as MC  # noqa: E402
from im_lab import graphs  # noqa: E402
from rerun_mfbwi_rows import TARGETS, RESULTS_DIR  # noqa: E402

BASE = TARGETS["real_facebook_348_fullbudget"]
N_TRIALS = 6
VARIANTS = {
    "full": dict(),
    "T12": dict(T=12),
    "B50": dict(K=10, B=50.0),
    "rg1x1": dict(rg=(1, 1)),
    "q03": dict(BETA_SWEEP_Q=0.3),
    "reduced": dict(T=12, K=10, B=50.0, rg=(1, 1), BETA_SWEEP_Q=0.3),
}
POINTS = [("beta", 0.0), ("beta", 0.5), ("q", 0.1), ("q", 0.4)]
OUT = os.path.join(RESULTS_DIR, "diagnostics", "onefactor_fb348.csv")
_G = {}


def job_fn(job):
    variant, sweep, v, trial = job
    over = dict(VARIANTS[variant])
    rg = over.pop("rg", (2, 16))
    cfg = dataclasses.replace(BASE, **over)
    if "G" not in _G:
        _G["G"] = BASE.build_graph()
    G = _G["G"]
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    # seeds keyed on the full config's name so every variant sees the same trials
    trial_seed = MC.context_seed(BASE.name, "trial_seed", sweep, trial)
    if sweep == "beta":
        tb, qr = v, (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    else:
        tb, qr = cfg.Q_SWEEP_BETA, (v, v)
    traj, rt = MC.run_mfbwi_forward(G, cfg, tb, cfg.DEFAULT_ALPHA_FAIR, qr, trial_seed, sweep, v)
    mf = MC.metrics_row(sweep, v, "mf_bwi_fair", trial, traj, go, gs, rt)
    traj, rt = MC.run_repeatedgreedy_vec_forward(G, cfg, tb, qr, trial_seed, sweep, v,
                                                 lookahead_rounds=rg[0], num_sims=rg[1])
    rgm = MC.metrics_row(sweep, v, "repeated_greedy", trial, traj, go, gs, rt)
    return {"variant": variant, "sweep": sweep, "param": v, "trial": trial,
            "mf_spread": mf["time_avg_spread"], "rg_spread": rgm["time_avg_spread"],
            "mf_minreach": mf["min_group_reach"], "rg_minreach": rgm["min_group_reach"]}


def main():
    jobs = [(var, sw, v, t) for var in VARIANTS for sw, v in POINTS for t in range(N_TRIALS)]
    t0 = time.time()
    rows = []
    with mp.Pool(4) as pool:
        for i, r in enumerate(pool.imap_unordered(job_fn, jobs, chunksize=1)):
            rows.append(r)
            if (i + 1) % 12 == 0:
                print(f"  {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (list(VARIANTS).index(r["variant"]), r["sweep"], r["param"], r["trial"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
