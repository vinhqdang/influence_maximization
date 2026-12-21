#!/usr/bin/env python3
"""E2: spillover stress test where node state matters (revision study).

Graphs (n=500, from run_structural_control.py's builders): regular (random 6-regular),
ws_r0.01 (Watts-Strogatz, rewiring 0.01) and er (Erdos-Renyi, mean degree 6).
Parameters: per-edge p_plus ~ U(0.15, 0.30) (drawn once per graph and trial, shared by
all beta/q cells so the design is paired), beta in {0.5, 0.9}, q in {0.1, 0.2}, trials 0..3.
-> 3 graphs x 2 beta x 2 q x 4 trials = 48 jobs.

Algorithms per job (budget 100, same horizon and time-averaging as the existing harness):
  mf            MF-BWI-Fair, spillover 0
  mf_s          MF-BWI-Fair, spillover 1.0, mode "exact"
  mf_s_pos      spillover 1.0, mode "positive" (backfire part of Delta clipped at 0)
  mf_s_deg      spillover 1.0, mode "degree" (Delta replaced by pp[v,j])
  rg16          repeated greedy, 16 CRN samples, lookahead 2, true parameters

Outputs under experiments/results_revision/stress/:
  checkpoint.jsonl       one record per job
  jobs.csv               one row per (job, algorithm)
  summary_algorithms.csv per (graph, beta, q, algorithm) and ALL rows: mean % gap to RG16
                         with a 95% t-interval over trials
  summary_paired.csv     per (graph, beta, q) and ALL: paired difference of % gaps to RG16
                         (exact minus degree is the headline contrast), 95% t-interval

Run:
  python3 experiments/run_revision_stress.py --smoke   # one job
  python3 experiments/run_revision_stress.py           # full E2 (2 workers)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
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
import run_structural_control as RS  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "stress")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "stress")
GRAPHS = ["regular", "ws_r0.01", "er"]
BETAS = (0.5, 0.9)
QS = (0.1, 0.2)
P_RANGE = (0.15, 0.30)
N_TRIALS = 4
ALGOS = ["mf", "mf_s", "mf_s_pos", "mf_s_deg", "rg16"]
SPILL_ALGOS = {"mf_s": ("exact", 1.0), "mf_s_pos": ("positive", 1.0), "mf_s_deg": ("degree", 1.0)}
CONTRASTS = [("exact_minus_degree", "mf_s", "mf_s_deg"),
             ("exact_minus_positive", "mf_s", "mf_s_pos"),
             ("exact_minus_mf", "mf_s", "mf")]

_CACHE = {}


def get_graph(name):
    if name not in _CACHE:
        cfg = dataclasses.replace(RS.CONFIGS[name], p_plus_range=P_RANGE)
        _CACHE[name] = (cfg, RS.build_graph(name))
    return _CACHE[name]


def run_algo(algo, G, cfg, beta, qr, trial_seed, param):
    B, a0 = cfg.B, cfg.DEFAULT_ALPHA_FAIR
    if algo == "mf":
        return RC.controller_run(G, cfg, beta, qr, trial_seed, "stress", param,
                                 lambda p, q: MFBWIFair(G, budget=B, alpha_fair=a0))
    if algo in SPILL_ALGOS:
        mode, c = SPILL_ALGOS[algo]
        return RC.controller_run(G, cfg, beta, qr, trial_seed, "stress", param,
                                 lambda p, q: MFBWIFair(G, budget=B, alpha_fair=a0, spillover=c,
                                                        spillover_mode=mode))
    if algo == "rg16":
        return RC.rg16_true_run(G, cfg, beta, qr, trial_seed, "stress", param)
    raise ValueError(algo)


def job_fn(job):
    name, beta, q, trial = job
    beta, q = float(beta), float(q)
    cfg, G = get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (q, q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "stress", trial)
    param = f"beta{beta}_q{q}"
    rows = []
    for algo in ALGOS:
        traj, rt = run_algo(algo, G, cfg, beta, qr, trial_seed, param)
        row = MC.metrics_row("stress", param, algo, trial, traj, go, gs, rt)
        row.update({"graph": name, "beta": beta, "q": q, "trial": trial, "algorithm": algo})
        rows.append(row)
    rg = next(r["time_avg_spread"] for r in rows if r["algorithm"] == "rg16")
    for r in rows:
        r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg)
    return rows


def _cells(rows):
    """Per job: {algo: gap}, plus spreads and min reach, keyed by (graph, beta, q, trial)."""
    jobs = {}
    for r in rows:
        k = (r["graph"], r["beta"], r["q"], r["trial"])
        d = jobs.setdefault(k, {"graph": r["graph"], "beta": r["beta"], "q": r["q"], "trial": r["trial"],
                                "gap": {}, "spread": {}, "minr": {}})
        d["gap"][r["algorithm"]] = r["gap_pct_vs_rg16"]
        d["spread"][r["algorithm"]] = r["time_avg_spread"]
        d["minr"][r["algorithm"]] = r["min_group_reach"]
    return list(jobs.values())


def summaries(rows):
    jobs = _cells(rows)
    algo_out, paired_out = [], []
    for g in GRAPHS + ["ALL"]:
        for b in list(BETAS) + ["ALL"]:
            for q in list(QS) + ["ALL"]:
                sub = [j for j in jobs if (g == "ALL" or j["graph"] == g)
                       and (b == "ALL" or j["beta"] == b) and (q == "ALL" or j["q"] == q)]
                if not sub:
                    continue
                for algo in ALGOS:
                    gaps = [j["gap"][algo] for j in sub]
                    m, lo, hi = RC.t_interval(gaps)
                    algo_out.append({
                        "graph": g, "beta": b, "q": q, "algorithm": algo, "n_jobs": len(sub),
                        "mean_gap_pct_vs_rg16": m, "gap_ci95_lo": lo, "gap_ci95_hi": hi,
                        "mean_time_avg_spread": float(np.mean([j["spread"][algo] for j in sub])),
                        "mean_min_group_reach": float(np.mean([j["minr"][algo] for j in sub])),
                    })
                for name, a, c in CONTRASTS:
                    diffs = [j["gap"][a] - j["gap"][c] for j in sub]
                    m, lo, hi = RC.t_interval(diffs)
                    paired_out.append({
                        "graph": g, "beta": b, "q": q, "contrast": name, "n_jobs": len(sub),
                        "mean_diff_pp": m, "diff_ci95_lo": lo, "diff_ci95_hi": hi,
                    })
    return algo_out, paired_out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (er, beta=0.9, q=0.1, trial 0)")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE_DIR if args.smoke else OUT_DIR
    if args.smoke:
        jobs = [("er", 0.9, 0.1, 0)]
    else:
        jobs = [(g, b, q, t) for g in GRAPHS for b in BETAS for q in QS for t in range(N_TRIALS)]

    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = RC.flatten(per_job)
    RC.write_csv(rows, os.path.join(out, "jobs.csv"),
                 ["graph", "beta", "q", "trial", "algorithm", "sweep", "param", "time_avg_spread",
                  "min_group_reach", "runtime_s", "gap_pct_vs_rg16"])

    algo_rows, paired_rows = summaries(rows)
    RC.write_csv(algo_rows, os.path.join(out, "summary_algorithms.csv"))
    RC.write_csv(paired_rows, os.path.join(out, "summary_paired.csv"))
    print(f"{'graph':<10}{'beta':>6}{'q':>6}{'algorithm':>11}{'n':>4}{'gap% RG16':>11}{'CI lo':>9}{'CI hi':>9}")
    for r in algo_rows:
        if r["graph"] == "ALL" or r["beta"] == "ALL" or r["q"] == "ALL":
            continue
        print(f"{r['graph']:<10}{r['beta']:>6}{r['q']:>6}{r['algorithm']:>11}{r['n_jobs']:>4d}"
              f"{r['mean_gap_pct_vs_rg16']:>11.2f}{r['gap_ci95_lo']:>9.2f}{r['gap_ci95_hi']:>9.2f}")
    print("paired differences (pp of gap to RG16), exact_minus_degree:")
    for r in paired_rows:
        if r["contrast"] == "exact_minus_degree" and r["q"] == "ALL" and r["beta"] == "ALL":
            print(f"  {r['graph']:<10} n={r['n_jobs']} mean={r['mean_diff_pp']:+.2f} "
                  f"CI [{r['diff_ci95_lo']:+.2f}, {r['diff_ci95_hi']:+.2f}]")
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
