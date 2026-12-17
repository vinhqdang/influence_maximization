#!/usr/bin/env python3
"""Pilot of the MF-BWI-Fair spillover correction (see im_lab/mf_bwi_fair.py,
"Spillover correction").

Graphs and configs are reused from the existing harnesses:
  structural  run_structural_control.py graph builder and CONFIGS for
              ws_r0.01, ws_r0.2, er, sbm_mu0.2, cm_g2.5
  real        run_large_real_graphs.py CONFIGS for email_eu_core and ca_grqc

Each MF-BWI-Fair run reproduces multigraph_common.run_mfbwi_forward exactly
(same _assign_params call, seed = context_seed(name, "mfbwi_forward", sweep,
param, trial_seed), T = config.T + 1, first round dropped) but passes the extra
keyword spillover=<value> to run_mf_bwi_fair.

Reproduction check (--verify): for spillover=0.0 the function must reproduce the
stored mf_bwi_fair rows (time_avg_spread and min_group_reach, to 1e-9). The check
is run on two (beta, trial) pairs per graph before the full pilot; the full pilot
also re-checks every spillover=0.0 job it runs.

Outputs under experiments/results_structural/spillover_pilot/:
  checkpoint.jsonl   one record per (graph, beta, trial, spillover) job
  pilot.csv          graph, beta, trial, spillover, time_avg_spread, min_group_reach, runtime_s
  summary.csv        per (graph, spillover): mean relative gap to repeated_greedy_s16 (percent),
                     the spillover=0 gap on the same jobs, the paired difference, and mean
                     min_group_reach

Run:
  python3 experiments/run_spillover_pilot.py --verify   # reproduction check only
  python3 experiments/run_spillover_pilot.py            # full pilot (checks spillover=0 too)
"""

from __future__ import annotations

import argparse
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

import networkx

assert networkx.__version__ == "3.6", networkx.__version__

import multigraph_common as MC  # noqa: E402
import run_large_real_graphs as RL  # noqa: E402
import run_structural_control as RS  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import run_mf_bwi_fair  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_structural", "spillover_pilot")
CKPT = os.path.join(OUT_DIR, "checkpoint.jsonl")
SPILLOVERS = (0.0, 0.5, 1.0, 2.0)
STRUCT_GRAPHS = ["ws_r0.01", "ws_r0.2", "er", "sbm_mu0.2", "cm_g2.5"]
STRUCT_BETAS = (0.0, 0.15, 0.3, 0.5)
REAL_GRAPHS = ["email_eu_core", "ca_grqc"]
REAL_BETAS = (0.0, 0.3, 0.5)
REPRO_TOL = 1e-9
SWEEP = "beta"
STORED_PATHS = {
    **{g: os.path.join(EXP_DIR, "results_structural", "control", g, "beta_sweep.csv") for g in STRUCT_GRAPHS},
    **{g: os.path.join(EXP_DIR, "results_multigraph", g, "beta_sweep.csv") for g in REAL_GRAPHS},
}


def config_for(name):
    if name in RS.CONFIGS:
        return RS.CONFIGS[name]
    return RL.CONFIGS[name]


def graph_betas(name):
    return STRUCT_BETAS if name in RS.CONFIGS else REAL_BETAS


# Graphs are built once in the parent so forked workers inherit them.
_G = {}


def _graph(name):
    if name not in _G:
        _G[name] = config_for(name).build_graph()
    return _G[name]


def mf_spillover_run(G, cfg, true_beta, trial_seed, param, spillover):
    """Same harness as MC.run_mfbwi_forward, with the spillover kwarg added.
    Returns (trajectory without its first state, runtime_s)."""
    q_range = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    MC._assign_params(G, cfg, q_range=q_range, trial_seed=trial_seed)
    t0 = time.perf_counter()
    result = run_mf_bwi_fair(
        G, true_beta=true_beta, T=cfg.T + 1, budget=cfg.B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR,
        seed=MC.context_seed(cfg.name, "mfbwi_forward", SWEEP, param, trial_seed),
        spillover=spillover,
    )
    runtime = time.perf_counter() - t0
    return result["trajectory"][1:], runtime


def job_fn(job):
    name, beta, trial, spill = job
    cfg = config_for(name)
    G = _graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", SWEEP, trial)
    traj, rt = mf_spillover_run(G, cfg, float(beta), trial_seed, float(beta), float(spill))
    row = MC.metrics_row(SWEEP, float(beta), "mf_bwi_fair", trial, traj, go, gs, rt)
    return {
        "graph": name,
        "beta": float(beta),
        "trial": int(trial),
        "spillover": float(spill),
        "time_avg_spread": float(row["time_avg_spread"]),
        "min_group_reach": float(row["min_group_reach"]),
        "runtime_s": float(rt),
    }


def _job_with_key(job):
    return job, job_fn(job)


# ---------------------------------------------------------------- stored results

_STORED = {}


def stored_rows(name):
    """Stored rows of one graph's beta sweep, keyed by (algorithm, beta, trial)."""
    if name not in _STORED:
        out = {}
        with open(STORED_PATHS[name]) as f:
            for r in csv.DictReader(f):
                if r["sweep"] != SWEEP:
                    continue
                out[(r["algorithm"], float(r["param"]), int(r["trial"]))] = r
        _STORED[name] = out
    return _STORED[name]


def stored_value(name, algo, beta, trial):
    r = stored_rows(name).get((algo, float(beta), int(trial)))
    return r


def n_trials_for(name):
    return config_for(name).N_TRIALS


def verify_jobs():
    """Two (beta, trial) pairs per graph, spillover=0.0."""
    jobs = []
    for name in STRUCT_GRAPHS + REAL_GRAPHS:
        betas = graph_betas(name)
        for b in (betas[0], betas[-1]):
            for t in (0, 1):
                jobs.append((name, b, t, 0.0))
    return jobs


def check_against_stored(rows):
    """Compare spillover=0 rows to the stored mf_bwi_fair rows. Returns list of
    (graph, beta, trial, max_abs_diff, ok) and the overall max diff."""
    report = []
    for r in rows:
        if r["spillover"] != 0.0:
            continue
        s = stored_value(r["graph"], "mf_bwi_fair", r["beta"], r["trial"])
        if s is None:
            raise RuntimeError(f"no stored mf_bwi_fair row for {r['graph']} beta={r['beta']} trial={r['trial']}")
        d_spread = abs(float(s["time_avg_spread"]) - r["time_avg_spread"])
        d_min = abs(float(s["min_group_reach"]) - r["min_group_reach"])
        m = max(d_spread, d_min)
        report.append((r["graph"], r["beta"], r["trial"], m, m <= REPRO_TOL))
    return report


def run_jobs(jobs, ckpt_path):
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    done = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            for line in f:
                rec = json.loads(line)
                done[tuple(rec["job"])] = rec["row"]
    todo = [j for j in jobs if (j[0], float(j[1]), int(j[2]), float(j[3])) not in done]
    print(f"{len(done)} jobs from checkpoint, {len(todo)} to run", flush=True)
    t0 = time.time()
    if todo:
        with mp.Pool(4) as pool, open(ckpt_path, "a") as fck:
            for i, (job, row) in enumerate(pool.imap_unordered(_job_with_key, todo, chunksize=1)):
                key = (job[0], float(job[1]), int(job[2]), float(job[3]))
                done[key] = row
                fck.write(json.dumps({"job": list(key), "row": row}) + "\n")
                fck.flush()
                print(f"  job {i + 1}/{len(todo)} {job[0]} beta={job[1]} trial={job[2]} "
                      f"spill={job[3]} spread={row['time_avg_spread']:.2f} "
                      f"({row['runtime_s']:.1f}s, elapsed {time.time() - t0:.0f}s)", flush=True)
    return [done[(j[0], float(j[1]), int(j[2]), float(j[3]))] for j in jobs]


def pilot_jobs():
    jobs = []
    for name in STRUCT_GRAPHS + REAL_GRAPHS:
        n_t = n_trials_for(name)
        for b in graph_betas(name):
            for t in range(n_t):
                for s in SPILLOVERS:
                    jobs.append((name, b, t, s))
    return jobs


def write_csv(rows, path, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    out = []
    for name in STRUCT_GRAPHS + REAL_GRAPHS:
        gap_by_key = {}
        for r in rows:
            if r["graph"] != name:
                continue
            rg = stored_value(name, "repeated_greedy_s16", r["beta"], r["trial"])
            if rg is None:
                raise RuntimeError(f"no stored repeated_greedy_s16 for {name} beta={r['beta']} trial={r['trial']}")
            rg_spread = float(rg["time_avg_spread"])
            gap_by_key[(r["beta"], r["trial"], r["spillover"])] = 100.0 * (r["time_avg_spread"] - rg_spread) / rg_spread
        for s in SPILLOVERS:
            sub = [r for r in rows if r["graph"] == name and r["spillover"] == s]
            if not sub:
                continue
            gaps = np.array([gap_by_key[(r["beta"], r["trial"], s)] for r in sub])
            base = np.array([gap_by_key[(r["beta"], r["trial"], 0.0)] for r in sub])
            minr = np.array([r["min_group_reach"] for r in sub])
            out.append({
                "graph": name,
                "spillover": s,
                "n_jobs": len(sub),
                "mean_gap_pct_vs_RG16": float(gaps.mean()),
                "gap_pct_vs_RG16_spill0_same_jobs": float(base.mean()),
                "paired_diff_vs_spill0_pp": float((gaps - base).mean()),
                "mean_min_group_reach": float(minr.mean()),
            })
    return out


def print_summary(summary):
    print(f"{'graph':<14}{'spill':>6}{'n':>5}{'gap% RG16':>12}{'spill0 gap%':>13}"
          f"{'paired d (pp)':>15}{'min_reach':>11}")
    for r in summary:
        print(f"{r['graph']:<14}{r['spillover']:>6.1f}{r['n_jobs']:>5d}"
              f"{r['mean_gap_pct_vs_RG16']:>12.2f}{r['gap_pct_vs_RG16_spill0_same_jobs']:>13.2f}"
              f"{r['paired_diff_vs_spill0_pp']:>15.2f}{r['mean_min_group_reach']:>11.4f}")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="reproduction check only (spillover=0)")
    args = ap.parse_args(argv)

    t0 = time.time()
    for name in STRUCT_GRAPHS + REAL_GRAPHS:
        G = _graph(name)
        print(f"[{name}] n={G.number_of_nodes()} arcs={G.number_of_edges()} "
              f"groups={graphs.group_sizes(G)}", flush=True)

    if args.verify:
        jobs = verify_jobs()
        rows = run_jobs(jobs, os.path.join(OUT_DIR, "verify_checkpoint.jsonl"))
        report = check_against_stored(rows)
        for g, b, t, m, ok in report:
            print(f"  verify {g:<14} beta={b} trial={t} max|diff|={m:.3e} {'OK' if ok else 'FAIL'}")
        worst = max(m for *_, m, _ in report)
        print(f"verify: {sum(ok for *_, ok in report)}/{len(report)} pass, max|diff|={worst:.3e}", flush=True)
        print(f"total {time.time() - t0:.0f}s")
        return

    jobs = pilot_jobs()
    rows = run_jobs(jobs, CKPT)
    repro = check_against_stored(rows)
    n_bad = sum(not ok for *_, ok in repro)
    print(f"reproduction (spillover=0, {len(repro)} jobs): "
          f"{len(repro) - n_bad} within {REPRO_TOL:g}, {n_bad} outside", flush=True)

    write_csv(rows, os.path.join(OUT_DIR, "pilot.csv"),
              ["graph", "beta", "trial", "spillover", "time_avg_spread", "min_group_reach", "runtime_s"])
    summary = summarize(rows)
    write_csv(summary, os.path.join(OUT_DIR, "summary.csv"))
    print_summary(summary)
    print(f"total runtime {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
