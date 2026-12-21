#!/usr/bin/env python3
"""E1: component baselines for the MF-BWI-Fair controller (revision study).

Graphs (n=500 structural graphs from run_structural_control.py, same generation,
instance and per-trial edge probabilities; plus the 120-node main benchmark of
run_main_study_fullbudget.py):
  er, ws_r0.2, ws_r0.01, cm_g2.5, main (main_study_fullbudget)
beta in {0, 0.3}, q = 0.05, trials 0..3 -> 40 jobs.

Algorithms per job (all with budget B=100, T=30 horizon, same costs and the same
trial parameters / simulator noise seeds as the existing harness):
  mf            MF-BWI-Fair default
  mf_s          MF-BWI-Fair with spillover=1.0 (exact)
  indep_arm     independent-arm index policy, no network (im_lab/indep_arm.py)
  myopic        MF-BWI-Fair with gamma=0.01
  utilitarian   MF-BWI-Fair with alpha_fair=1.0
  true_params   MF-BWI-Fair with posterior means pinned to the true parameters
  rg16_est      repeated greedy, 16 CRN samples, lookahead 2, given ESTIMATED parameters
  rg16          repeated greedy, 16 CRN samples, lookahead 2, TRUE parameters (reference)

Reproduction check: mf and rg16 use the same seeds as the stored structural control
(experiments/results_structural/control/<g>/beta_sweep.csv) and the stored main study
(experiments/results_multigraph/main_study_fullbudget/beta_sweep.csv). Every job is
compared with the stored rows; the outcome is written to reproduction_check.csv.

Outputs under experiments/results_revision/baselines/:
  checkpoint.jsonl         one record per (graph, beta, trial) job
  jobs.csv                 one row per (job, algorithm)
  summary.csv              per (graph, beta, algorithm), plus ALL rows per algorithm
  reproduction_check.csv   mf / rg16 spread vs stored rows, max abs diff

Run:
  python3 experiments/run_revision_baselines.py --smoke   # one job, er beta=0.3 trial 0
  python3 experiments/run_revision_baselines.py           # full E1 (2 workers)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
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
import run_main_study_fullbudget as RM  # noqa: E402
import run_structural_control as RS  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.indep_arm import IndepArmPolicy  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "baselines")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "baselines")
GRAPHS = ["er", "ws_r0.2", "ws_r0.01", "cm_g2.5", "main"]
BETAS = (0.0, 0.3)
Q = 0.05
N_TRIALS = 4
ALGOS = ["mf", "mf_s", "indep_arm", "myopic", "utilitarian", "true_params", "rg16_est", "rg16"]
MAIN_STORED = os.path.join(EXP_DIR, "results_multigraph", "main_study_fullbudget", "beta_sweep.csv")
STRUCT_STORED = os.path.join(EXP_DIR, "results_structural", "control", "{g}", "beta_sweep.csv")

_CACHE = {}


def get_graph(name):
    """(cfg, G) for a graph name, built exactly as the existing harnesses build it."""
    if name not in _CACHE:
        if name == "main":
            cfg = RM.CONFIG
            G = cfg.build_graph()
        else:
            cfg = RS.CONFIGS[name]
            G = RS.build_graph(name)
        _CACHE[name] = (cfg, G)
    return _CACHE[name]


def run_algo(algo, G, cfg, beta, qr, trial_seed, param):
    sweep = "beta"
    B = cfg.B
    a0 = cfg.DEFAULT_ALPHA_FAIR
    if algo == "mf":
        return RC.controller_run(G, cfg, beta, qr, trial_seed, sweep, param,
                                 lambda p, q: MFBWIFair(G, budget=B, alpha_fair=a0))
    if algo == "mf_s":
        return RC.controller_run(G, cfg, beta, qr, trial_seed, sweep, param,
                                 lambda p, q: MFBWIFair(G, budget=B, alpha_fair=a0, spillover=1.0))
    if algo == "indep_arm":
        return RC.controller_run(G, cfg, beta, qr, trial_seed, sweep, param,
                                 lambda p, q: IndepArmPolicy(G, budget=B, alpha_fair=a0), learn="transitions")
    if algo == "myopic":
        return RC.controller_run(G, cfg, beta, qr, trial_seed, sweep, param,
                                 lambda p, q: MFBWIFair(G, budget=B, alpha_fair=a0, gamma=0.01))
    if algo == "utilitarian":
        return RC.controller_run(G, cfg, beta, qr, trial_seed, sweep, param,
                                 lambda p, q: MFBWIFair(G, budget=B, alpha_fair=1.0))
    if algo == "true_params":
        return RC.controller_run(G, cfg, beta, qr, trial_seed, sweep, param,
                                 lambda p, q: RC.TruePolicy(G, p, q, beta, budget=B, alpha_fair=a0),
                                 learn="none")
    if algo == "rg16_est":
        return RC.rg16_est_run(G, cfg, beta, qr, trial_seed, sweep, param)
    if algo == "rg16":
        return RC.rg16_true_run(G, cfg, beta, qr, trial_seed, sweep, param)
    raise ValueError(algo)


def job_fn(job):
    name, beta, trial = job
    beta = float(beta)
    cfg, G = get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for algo in ALGOS:
        traj, rt = run_algo(algo, G, cfg, beta, qr, trial_seed, beta)
        row = MC.metrics_row("beta", beta, algo, trial, traj, go, gs, rt)
        row.update({"graph": name, "beta": beta, "q": Q, "trial": trial, "algorithm": algo})
        rows.append(row)
    rg = next(r["time_avg_spread"] for r in rows if r["algorithm"] == "rg16")
    for r in rows:
        r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg)
    return rows


def reproduction_rows(all_rows):
    """Compare mf (and rg16 where stored) to the stored structural/main rows."""
    out = []
    for r in all_rows:
        if r["algorithm"] not in ("mf", "rg16"):
            continue
        path = MAIN_STORED if r["graph"] == "main" else STRUCT_STORED.format(g=r["graph"])
        if not os.path.exists(path):
            continue
        stored_key = "mf_bwi_fair" if r["algorithm"] == "mf" else "repeated_greedy_s16"
        stored = RC.load_stored(path, sweep_col="sweep", sweep="beta")
        s = stored.get((stored_key, round(r["beta"], 9), int(r["trial"])))
        if s is None:
            continue
        d = max(abs(float(s["time_avg_spread"]) - r["time_avg_spread"]),
                abs(float(s["min_group_reach"]) - r["min_group_reach"]))
        out.append({"graph": r["graph"], "beta": r["beta"], "trial": r["trial"],
                    "algorithm": r["algorithm"], "stored_algorithm": stored_key,
                    "time_avg_spread": r["time_avg_spread"], "stored_time_avg_spread": float(s["time_avg_spread"]),
                    "max_abs_diff": d, "match_1e9": d <= 1e-9})
    return out


def summary_rows(rows):
    out = []
    for name in GRAPHS + ["ALL"]:
        for beta in list(BETAS) + ["ALL"]:
            for algo in ALGOS:
                sub = [r for r in rows if r["algorithm"] == algo
                       and (name == "ALL" or r["graph"] == name)
                       and (beta == "ALL" or r["beta"] == beta)]
                if not sub:
                    continue
                gaps = [r["gap_pct_vs_rg16"] for r in sub]
                m, lo, hi = RC.t_interval(gaps)
                out.append({
                    "graph": name, "beta": beta, "algorithm": algo, "n_jobs": len(sub),
                    "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub])),
                    "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                    "mean_gap_pct_vs_rg16": m, "gap_ci95_lo": lo, "gap_ci95_hi": hi,
                    "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
                })
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (er, beta=0.3, trial 0)")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE_DIR if args.smoke else OUT_DIR
    if args.smoke:
        jobs = [("er", 0.3, 0)]
    else:
        jobs = [(g, b, t) for g in GRAPHS for b in BETAS for t in range(N_TRIALS)]

    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = RC.flatten(per_job)
    fields = ["graph", "beta", "q", "trial", "algorithm", "sweep", "param", "time_avg_spread",
              "min_group_reach", "runtime_s", "gap_pct_vs_rg16"]
    fields += sorted({k for r in rows for k in r if k.startswith("group")})
    RC.write_csv(rows, os.path.join(out, "jobs.csv"), fields)

    repro = reproduction_rows(rows)
    RC.write_csv(repro, os.path.join(out, "reproduction_check.csv"))
    n_ok = sum(r["match_1e9"] for r in repro)
    print(f"reproduction vs stored rows: {n_ok}/{len(repro)} within 1e-9; "
          f"worst |diff| = {max((r['max_abs_diff'] for r in repro), default=float('nan')):.3e}", flush=True)

    summ = summary_rows(rows)
    RC.write_csv(summ, os.path.join(out, "summary.csv"))
    print(f"{'graph':<10}{'beta':>6}{'algorithm':>14}{'n':>4}{'gap% RG16':>12}{'CI lo':>9}{'CI hi':>9}",
          flush=True)
    for r in summ:
        print(f"{r['graph']:<10}{str(r['beta']):>6}{r['algorithm']:>14}{r['n_jobs']:>4d}"
              f"{r['mean_gap_pct_vs_rg16']:>12.2f}{r['gap_ci95_lo']:>9.2f}{r['gap_ci95_hi']:>9.2f}",
              flush=True)
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
