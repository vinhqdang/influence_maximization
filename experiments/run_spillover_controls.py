#!/usr/bin/env python3
"""Mechanism controls for the MF-BWI-Fair spillover correction.

Runs spillover=1.0 with spillover_mode "positive" (Delta clipped at 0) and
"degree" (Delta replaced by the posterior positive-trial probability pp[v,j]) on
exactly the same 7 graphs, (beta, trial) jobs and harness as run_spillover_pilot.py.
The spillover=0 and spillover=1.0 "exact" gaps are taken from the pilot's pilot.csv.

Outputs under experiments/results_structural/spillover_pilot/:
  controls_checkpoint.jsonl  one record per (graph, beta, trial, mode) job
  controls_pilot.csv         graph, beta, trial, mode, spillover, time_avg_spread, min_group_reach, runtime_s
  controls_summary.csv       per graph: mean gap % to RG16 for spillover 0, exact, positive, degree

Before the controls run, the "exact" mode is re-run on the first two pilot jobs of
each graph and must match pilot.csv (spillover=1.0) to 1e-9; this checks that the
new spillover_mode argument did not change the default path.

Run: python3 experiments/run_spillover_controls.py
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_spillover_pilot as P  # noqa: E402
import multigraph_common as MC  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import run_mf_bwi_fair  # noqa: E402

CTRL_CKPT = os.path.join(P.OUT_DIR, "controls_checkpoint.jsonl")
CTRL_CSV = os.path.join(P.OUT_DIR, "controls_pilot.csv")
SUMMARY_CSV = os.path.join(P.OUT_DIR, "controls_summary.csv")
PILOT_CSV = os.path.join(P.OUT_DIR, "pilot.csv")
MODES = ("positive", "degree")
SPILL = 1.0
GRAPHS = P.STRUCT_GRAPHS + P.REAL_GRAPHS


def mode_job(job):
    """job = (graph, beta, trial, mode). Same harness as run_spillover_pilot.job_fn,
    with spillover=1.0 and spillover_mode=mode."""
    name, beta, trial, mode = job
    cfg = P.config_for(name)
    G = P._graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", P.SWEEP, trial)
    q_range = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    MC._assign_params(G, cfg, q_range=q_range, trial_seed=trial_seed)
    t0 = time.perf_counter()
    result = run_mf_bwi_fair(
        G, true_beta=float(beta), T=cfg.T + 1, budget=cfg.B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR,
        seed=MC.context_seed(cfg.name, "mfbwi_forward", P.SWEEP, float(beta), trial_seed),
        spillover=SPILL, spillover_mode=mode,
    )
    rt = time.perf_counter() - t0
    row = MC.metrics_row(P.SWEEP, float(beta), "mf_bwi_fair", trial, result["trajectory"][1:], go, gs, rt)
    return {
        "graph": name, "beta": float(beta), "trial": int(trial), "mode": mode, "spillover": SPILL,
        "time_avg_spread": float(row["time_avg_spread"]),
        "min_group_reach": float(row["min_group_reach"]),
        "runtime_s": float(rt),
    }


def _key(job):
    return (job[0], float(job[1]), int(job[2]), job[3])


def _keyed(job):
    return _key(job), mode_job(job)


def run_jobs(jobs):
    os.makedirs(P.OUT_DIR, exist_ok=True)
    done = {}
    if os.path.exists(CTRL_CKPT):
        with open(CTRL_CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[tuple(rec["job"])] = rec["row"]
    todo = [j for j in jobs if _key(j) not in done]
    print(f"{len(done)} jobs from checkpoint, {len(todo)} to run", flush=True)
    t0 = time.time()
    if todo:
        with mp.Pool(4) as pool, open(CTRL_CKPT, "a") as fck:
            for i, (key, row) in enumerate(pool.imap_unordered(_keyed, todo, chunksize=1)):
                done[key] = row
                fck.write(json.dumps({"job": [key[0], key[1], key[2], key[3]], "row": row}) + "\n")
                fck.flush()
                print(f"  job {i + 1}/{len(todo)} {key[0]} beta={key[1]} trial={key[2]} mode={key[3]} "
                      f"spread={row['time_avg_spread']:.2f} elapsed {time.time() - t0:.0f}s", flush=True)
    return [done[_key(j)] for j in jobs]


def pilot_index():
    """pilot.csv keyed by (graph, beta, trial, spillover)."""
    out = {}
    with open(PILOT_CSV) as f:
        for r in csv.DictReader(f):
            out[(r["graph"], float(r["beta"]), int(r["trial"]), float(r["spillover"]))] = r
    return out


def verify_exact_matches_pilot(pidx):
    """Re-run spillover=1.0 in default 'exact' mode on the first two pilot jobs of each
    graph; the time-avg spread and min-group reach must match pilot.csv to 1e-9."""
    jobs = []
    for name in GRAPHS:
        for b in P.graph_betas(name)[:1]:
            for t in (0, 1):
                jobs.append((name, b, t))
    worst = 0.0
    for name, b, t in jobs:
        cfg = P.config_for(name)
        G = P._graph(name)
        go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
        trial_seed = MC.context_seed(cfg.name, "trial_seed", P.SWEEP, t)
        MC._assign_params(G, cfg, q_range=(cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q), trial_seed=trial_seed)
        res = run_mf_bwi_fair(
            G, true_beta=float(b), T=cfg.T + 1, budget=cfg.B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR,
            seed=MC.context_seed(cfg.name, "mfbwi_forward", P.SWEEP, float(b), trial_seed),
            spillover=SPILL,
        )
        row = MC.metrics_row(P.SWEEP, float(b), "mf_bwi_fair", t, res["trajectory"][1:], go, gs, 0.0)
        ref = pidx[(name, float(b), t, SPILL)]
        d = max(abs(row["time_avg_spread"] - float(ref["time_avg_spread"])),
                abs(row["min_group_reach"] - float(ref["min_group_reach"])))
        worst = max(worst, d)
    ok = worst <= P.REPRO_TOL
    print(f"exact-mode recheck vs pilot.csv (spillover=1.0): {len(jobs)} jobs, max|diff|={worst:.3e} "
          f"{'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise SystemExit("exact-mode recheck failed; not running controls")


def write_rows(rows):
    fields = ["graph", "beta", "trial", "mode", "spillover", "time_avg_spread", "min_group_reach", "runtime_s"]
    P.write_csv(rows, CTRL_CSV, fields)


def summarize(pidx, ctrl_rows):
    """Per graph: mean over (beta, trial) jobs of the gap % to RG16 for each arm.
    spill0 and exact come from pilot.csv (spillover 0.0 and 1.0 in exact mode)."""
    arm_spread = {}  # (graph, beta, trial, arm) -> time_avg_spread
    for (g, b, t, m), v in pidx.items():
        if m == 0.0:
            arm_spread[(g, b, t, "spill0")] = float(v["time_avg_spread"])
        elif m == SPILL:
            arm_spread[(g, b, t, "exact")] = float(v["time_avg_spread"])
    for r in ctrl_rows:
        arm_spread[(r["graph"], r["beta"], r["trial"], r["mode"])] = r["time_avg_spread"]
    out = []
    for name in GRAPHS:
        keys = sorted({(b, t) for (g, b, t, _a) in arm_spread if g == name})
        row = {"graph": name, "n_jobs": len(keys)}
        for arm in ("spill0", "exact", "positive", "degree"):
            gaps = []
            for b, t in keys:
                rg = float(P.stored_value(name, "repeated_greedy_s16", b, t)["time_avg_spread"])
                gaps.append(100.0 * (arm_spread[(name, b, t, arm)] - rg) / rg)
            row[f"gap_pct_{arm}"] = float(np.mean(gaps))
        out.append(row)
    return out


def main():
    t0 = time.time()
    pidx = pilot_index()
    verify_exact_matches_pilot(pidx)
    jobs = [(name, b, t, m) for name in GRAPHS for b in P.graph_betas(name)
            for t in range(P.n_trials_for(name)) for m in MODES]
    rows = run_jobs(jobs)
    write_rows(rows)

    summary = summarize(pidx, rows)
    fields = ["graph", "n_jobs", "gap_pct_spill0", "gap_pct_exact", "gap_pct_positive", "gap_pct_degree"]
    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in summary:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    print(f"\n{'graph':<14}{'n':>4}{'spill0 %':>11}{'exact %':>10}{'positive %':>12}{'degree %':>10}")
    for r in summary:
        print(f"{r['graph']:<14}{r['n_jobs']:>4d}{r['gap_pct_spill0']:>11.2f}{r['gap_pct_exact']:>10.2f}"
              f"{r['gap_pct_positive']:>12.2f}{r['gap_pct_degree']:>10.2f}")
    print(f"wrote {SUMMARY_CSV}")
    print(f"total runtime {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
