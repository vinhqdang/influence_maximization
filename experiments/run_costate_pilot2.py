#!/usr/bin/env python3
"""Pilot 2 for im_lab.costate_policy.CostatePolicy against the stored E1 baselines
(index-gap terminal variants; see im_lab/costate_policy.py).

Graphs: ws_r0.01, ws_r0.2, er, cm_g2.5, main. beta in {0.0, 0.3}, q = 0.05, trials 0..3
-> 40 jobs. Per job the CostatePolicy variants below are run with the same budget,
horizon T, trial parameters and simulator seeds as run_revision_baselines.py.

Old algorithms (mf, mf_s, rg16_est, rg16) are NOT rerun: their rows are read from
experiments/results_revision/baselines/jobs.csv for the same (graph, beta, trial).

Variants:
  cs_h2_b10        horizon=2, sweeps=6, future_control=False, commit_batches=10
  ct_h1_b10        horizon=1, sweeps=1, future_control=False, commit_batches=10, terminal="index_gap"
  ct_h2_b10        horizon=2, sweeps=6, future_control=False, commit_batches=10, terminal="index_gap"
  ct_h3_b10        horizon=3, sweeps=6, future_control=False, commit_batches=10, terminal="index_gap"
  ct_h2_b10_fc     horizon=2, sweeps=6, future_control=True, commit_batches=10, terminal="index_gap"
  ct_h2_b25        horizon=2, sweeps=6, future_control=False, commit_batches=25, terminal="index_gap"
  ct_h2_b10_s05    as ct_h2_b10 with terminal_scale=0.5

Outputs under experiments/results_revision/costate_pilot2/ (or _smoke/costate_pilot2/):
  checkpoint.jsonl   one record per (graph, beta, trial) job
  jobs.csv           one row per (job, algorithm), stored and new algorithms
  summary.csv        per (graph, algorithm) and ALL, with 95% t-intervals over jobs

Run:
  python3 experiments/run_costate_pilot.py --smoke   # one job: ws_r0.01, beta=0.3, trial 0
  python3 experiments/run_costate_pilot.py           # full pilot (2 workers)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multigraph_common as MC  # noqa: E402
import revision_common as RC  # noqa: E402
import run_revision_baselines as RB  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.costate_policy import CostatePolicy  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "costate_pilot2")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "costate_pilot2")
BASELINES_JOBS = os.path.join(EXP_DIR, "results_revision", "baselines", "jobs.csv")
GRAPHS = ["ws_r0.01", "ws_r0.2", "er", "cm_g2.5", "main"]
BETAS = (0.0, 0.3)
Q = 0.05
N_TRIALS = 4
STORED_ALGOS = ["mf", "mf_s", "rg16_est", "rg16"]
CS_VARIANTS = {
    "cs_h2_b10": dict(horizon=2, sweeps=6, future_control=False, commit_batches=10),
    "ct_h1_b10": dict(horizon=1, sweeps=1, future_control=False, commit_batches=10, terminal="index_gap"),
    "ct_h2_b10": dict(horizon=2, sweeps=6, future_control=False, commit_batches=10, terminal="index_gap"),
    "ct_h3_b10": dict(horizon=3, sweeps=6, future_control=False, commit_batches=10, terminal="index_gap"),
    "ct_h2_b10_fc": dict(horizon=2, sweeps=6, future_control=True, commit_batches=10, terminal="index_gap"),
    "ct_h2_b25": dict(horizon=2, sweeps=6, future_control=False, commit_batches=25, terminal="index_gap"),
    "ct_h2_b10_s05": dict(horizon=2, sweeps=6, future_control=False, commit_batches=10,
                          terminal="index_gap", terminal_scale=0.5),
}
ALGOS = STORED_ALGOS + list(CS_VARIANTS)
JOB_FIELDS = ["graph", "beta", "q", "trial", "algorithm", "source", "time_avg_spread",
              "min_group_reach", "runtime_s", "gap_pct_vs_rg16", "gap_pct_vs_rg16_est",
              "gap_pct_vs_mf_s"]


def load_stored_baselines(path=BASELINES_JOBS):
    """{(graph, beta, trial, algorithm): row} for the stored algorithms."""
    import csv

    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["algorithm"] not in STORED_ALGOS:
                continue
            key = (r["graph"], round(float(r["beta"]), 9), int(r["trial"]), r["algorithm"])
            out[key] = {
                "time_avg_spread": float(r["time_avg_spread"]),
                "min_group_reach": float(r["min_group_reach"]),
                "runtime_s": float(r["runtime_s"]),
            }
    return out


_STORED = None


def _stored():
    global _STORED
    if _STORED is None:
        _STORED = load_stored_baselines()
    return _STORED


def run_cs(G, cfg, beta, qr, trial_seed, kw):
    return RC.controller_run(
        G, cfg, beta, qr, trial_seed, "beta", beta,
        lambda p, q: CostatePolicy(G, budget=cfg.B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR, **kw),
    )


def job_fn(job):
    name, beta, trial = job
    beta = float(beta)
    cfg, G = RB.get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)

    rows = []
    for algo, kw in CS_VARIANTS.items():
        traj, rt = run_cs(G, cfg, beta, qr, trial_seed, kw)
        row = MC.metrics_row("beta", beta, algo, trial, traj, go, gs, rt)
        row.update({"graph": name, "beta": beta, "q": Q, "trial": trial, "algorithm": algo,
                    "source": "costate"})
        rows.append(row)

    stored = _stored()
    for algo in STORED_ALGOS:
        s = stored.get((name, round(beta, 9), int(trial), algo))
        if s is None:
            raise KeyError(f"no stored {algo} row for job {job}")
        rows.append({"graph": name, "beta": beta, "q": Q, "trial": trial, "algorithm": algo,
                     "source": "stored", "time_avg_spread": s["time_avg_spread"],
                     "min_group_reach": s["min_group_reach"], "runtime_s": s["runtime_s"]})

    return rows


def add_gaps(rows):
    """Per-job gaps: vs the stored rg16, the stored rg16_est and the stored mf_s of the same job."""
    by_job = {}
    for r in rows:
        by_job.setdefault((r["graph"], r["beta"], r["trial"]), {})[r["algorithm"]] = r
    for job_rows in by_job.values():
        rg = job_rows["rg16"]["time_avg_spread"]
        rg_est = job_rows["rg16_est"]["time_avg_spread"]
        mf_s = job_rows["mf_s"]["time_avg_spread"]
        for r in job_rows.values():
            r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg)
            r["gap_pct_vs_rg16_est"] = RC.gap_pct(r["time_avg_spread"], rg_est)
            r["gap_pct_vs_mf_s"] = RC.gap_pct(r["time_avg_spread"], mf_s)
    return rows


def summary_rows(rows):
    out = []
    for name in GRAPHS + ["ALL"]:
        for algo in ALGOS:
            sub = [r for r in rows if r["algorithm"] == algo
                   and (name == "ALL" or r["graph"] == name)]
            if not sub:
                continue
            m1, lo1, hi1 = RC.t_interval([r["gap_pct_vs_rg16"] for r in sub])
            m2, lo2, hi2 = RC.t_interval([r["gap_pct_vs_rg16_est"] for r in sub])
            m3, lo3, hi3 = RC.t_interval([r["gap_pct_vs_mf_s"] for r in sub])
            out.append({
                "graph": name, "algorithm": algo, "source": sub[0]["source"], "n_jobs": len(sub),
                "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub])),
                "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                "mean_gap_pct_vs_rg16": m1, "gap_vs_rg16_ci95_lo": lo1, "gap_vs_rg16_ci95_hi": hi1,
                "mean_gap_pct_vs_rg16_est": m2, "gap_vs_rg16_est_ci95_lo": lo2,
                "gap_vs_rg16_est_ci95_hi": hi2,
                "mean_gap_pct_vs_mf_s": m3, "gap_vs_mf_s_ci95_lo": lo3, "gap_vs_mf_s_ci95_hi": hi3,
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
            })
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (ws_r0.01, beta=0.3, trial 0)")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE_DIR if args.smoke else OUT_DIR
    if args.smoke:
        jobs = [("ws_r0.01", 0.3, 0)]
    else:
        jobs = [(g, b, t) for g in GRAPHS for b in BETAS for t in range(N_TRIALS)]

    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = add_gaps(RC.flatten(per_job))
    RC.write_csv(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)

    summ = summary_rows(rows)
    RC.write_csv(summ, os.path.join(out, "summary.csv"))
    print(f"{'graph':<10}{'algorithm':>14}{'src':>8}{'n':>4}{'gap% RG16':>11}{'CI lo':>9}{'CI hi':>9}"
          f"{'gap% RG16e':>12}{'CI lo':>9}{'CI hi':>9}{'gap% mf_s':>11}{'CI lo':>9}{'CI hi':>9}"
          f"{'runtime_s':>11}", flush=True)
    for r in summ:
        print(f"{r['graph']:<10}{r['algorithm']:>14}{r['source']:>8}{r['n_jobs']:>4d}"
              f"{r['mean_gap_pct_vs_rg16']:>11.2f}{r['gap_vs_rg16_ci95_lo']:>9.2f}"
              f"{r['gap_vs_rg16_ci95_hi']:>9.2f}"
              f"{r['mean_gap_pct_vs_rg16_est']:>12.2f}{r['gap_vs_rg16_est_ci95_lo']:>9.2f}"
              f"{r['gap_vs_rg16_est_ci95_hi']:>9.2f}"
              f"{r['mean_gap_pct_vs_mf_s']:>11.2f}{r['gap_vs_mf_s_ci95_lo']:>9.2f}"
              f"{r['gap_vs_mf_s_ci95_hi']:>9.2f}{r['mean_runtime_s']:>11.2f}", flush=True)
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
