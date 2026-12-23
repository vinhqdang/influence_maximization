#!/usr/bin/env python3
"""Check that the incremental greedy leaves the part V results unchanged.

Re-runs the first 12 jobs of part V (run_e2_battery.py: V_GRAPHS x V_BETAS x V_TRIALS in that
order) for e2 only, built twice: with incremental=False (control, the existing path) and with
incremental=True. Each run is compared with the stored e2 row of V/jobs.csv (source "new") on
time_avg_spread and min_group_reach, exactly (repr equality).

Output: experiments/results_revision/e2_battery/V12_incremental/comparison.csv and summary.txt.
Run:  OMP_NUM_THREADS=1 python3 experiments/run_e2_incremental_v12.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multigraph_common as MC  # noqa: E402
import revision_common as RC  # noqa: E402
import run_revision_baselines as RB  # noqa: E402
import run_e2_battery as B  # noqa: E402
import e2_common as E  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

N_JOBS = 12
OUT = os.path.join(B.BASE, "V12_incremental")


def first_jobs():
    jobs = [(g, b, t) for g in B.V_GRAPHS for b in B.V_BETAS for t in B.V_TRIALS]
    return jobs[:N_JOBS]


def run_e2(name, beta, trial, incremental):
    """e2 exactly as job_V runs it (same graph, parameters, seeds, learning), with the flag set."""
    cfg, G = RB.get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (B.Q, B.Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    p_true, q_true = true_params_from_graph(G)
    n_dec = cfg.T + 1
    pol = E.E2DB(G, budget=cfg.B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR, log_static=True,
                 incremental=incremental, **E.e2_kwargs(n_dec))
    sim = RC.base_sim(G, p_true, q_true, beta)
    seed = MC.context_seed(cfg.name, "mfbwi_forward", "beta", beta, trial_seed)
    t0 = time.perf_counter()
    traj = RC.policy_loop(G, pol, sim, n_dec, seed, learn="trials")
    rt = time.perf_counter() - t0 - getattr(pol, "static_time", 0.0)
    assert len(pol.select_log) == n_dec
    return MC.metrics_row("beta", beta, "e2", trial, traj, go, gs, rt), rt


def stored_e2():
    out = {}
    for r in B._read(os.path.join(B.BASE, "V", "jobs.csv")):
        if r["algorithm"] == "e2" and r["source"] == "new":
            out[(r["graph"], round(float(r["beta"]), 9), int(r["trial"]))] = r
    return out


def main():
    stored = stored_e2()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, beta_s, trial in first_jobs():
        beta = float(beta_s)
        key = (name, round(beta, 9), trial)
        st = stored[key]
        rec = {"graph": name, "beta": beta, "trial": trial,
               "stored_time_avg_spread": st["time_avg_spread"], "stored_min_group_reach": st["min_group_reach"]}
        for label, inc in (("full", False), ("incremental", True)):
            row, rt = run_e2(name, beta, trial, inc)
            rec[f"{label}_time_avg_spread"] = repr(row["time_avg_spread"])
            rec[f"{label}_min_group_reach"] = repr(row["min_group_reach"])
            rec[f"{label}_runtime_s"] = rt
            rec[f"{label}_eq_stored"] = (row["time_avg_spread"] == float(st["time_avg_spread"])
                                         and row["min_group_reach"] == float(st["min_group_reach"]))
        rows.append(rec)
        print(f"{name} beta={beta} trial={trial}: full==stored {rec['full_eq_stored']}, "
              f"incremental==stored {rec['incremental_eq_stored']} "
              f"(spread {rec['incremental_time_avg_spread']})", flush=True)
    with open(os.path.join(OUT, "comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_inc = sum(r["incremental_eq_stored"] for r in rows)
    n_full = sum(r["full_eq_stored"] for r in rows)
    summary = (f"jobs={len(rows)}  incremental==stored: {n_inc}/{len(rows)}  "
               f"full (control)==stored: {n_full}/{len(rows)}\n")
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
