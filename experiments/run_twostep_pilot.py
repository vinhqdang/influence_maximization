#!/usr/bin/env python3
"""Pilot for im_lab.twostep_policy (TwoStepPolicy, CostateJointPolicy) on the five pilot
graphs of run_costate_pilot2.py: er, ws_r0.2, ws_r0.01, cm_g2.5, main; beta in {0.0, 0.3};
q = 0.05; trials 0..3 -> 40 jobs. Per job every algorithm below uses the same budget,
horizon, trial parameters and simulator seed (the run_costate_validation.run_controller
convention, identical to revision_common.controller_run).

Algorithms (empirical-Bayes pooled learning, EBPoolingMixin, unless marked true):
  ci_eb     CostateEB with CS_KW (current policy; reference)
  cij_eb    CostateJointPolicy + EB with CS_KW
  ts_eb     TwoStepPolicy + EB, terminal="index_gap", recompute_every=1
  ts_eb_w   TwoStepPolicy + EB, terminal="none"
  ts_eb_r10 TwoStepPolicy + EB, terminal="index_gap", recompute_every=10
  mf_s_eb   MFSEB(spillover=1.0)
  ts_true   TwoStepPolicy with the true parameters (as CostateTrue), terminal="index_gap"
  ci_true   CostateTrue with CS_KW (true parameters)
  rg16      stored repeated-greedy reference, read from baselines/jobs.csv (same job)

Outputs in experiments/results_revision/twostep_pilot/ (or _smoke/twostep_pilot/):
  checkpoint.jsonl  one record per job (resumable)
  jobs.csv          one row per (job, algorithm): time_avg_spread, min_group_reach,
                    runtime_s, mean budget spent per round, gap vs rg16
  paired.csv        per graph and ALL: mean paired difference (X - Y) / Y in percent with a 95%
                    t-interval over jobs; for ALL also the t-interval over the five per-graph
                    means (graph_level_*)
  summary.csv       per graph and algorithm (and ALL): mean spread, min-group reach, runtime

Run:
  python3 experiments/run_twostep_pilot.py --smoke   # one job: ws_r0.01, beta=0.3, trial 0
  python3 experiments/run_twostep_pilot.py           # full pilot (2 workers)
  python3 experiments/run_twostep_pilot.py --repro-check  # rows vs costate_allgraphs (same jobs)
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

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
import run_revision_baselines as RB  # noqa: E402
import run_costate_validation as RV  # noqa: E402  (CS_KW, CostateTrue, run_controller)
from eb_common import CostateEB, MFSEB  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.eb_pooling import EBPoolingMixin  # noqa: E402
from im_lab.twostep_policy import CostateJointPolicy, TwoStepPolicy  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "twostep_pilot")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "twostep_pilot")
BASELINES_JOBS = os.path.join(EXP_DIR, "results_revision", "baselines", "jobs.csv")
GRAPHS = ["er", "ws_r0.2", "ws_r0.01", "cm_g2.5", "main"]
BETAS = (0.0, 0.3)
Q = 0.05
N_TRIALS = 4
ALGOS = ["ci_eb", "cij_eb", "ts_eb", "ts_eb_w", "ts_eb_r10", "mf_s_eb", "ts_true", "ci_true", "rg16"]
TS_KW = dict(terminal="index_gap", recompute_every=1)
JOB_FIELDS = ["graph", "beta", "q", "trial", "algorithm", "source", "time_avg_spread",
              "min_group_reach", "runtime_s", "mean_budget_per_round", "gap_pct_vs_rg16"]
PAIRS = [
    ("cij_eb", "ci_eb"), ("ts_eb", "ci_eb"), ("ts_eb_w", "ci_eb"), ("ts_eb_r10", "ci_eb"),
    ("ts_eb", "mf_s_eb"), ("ts_true", "ci_true"),
] + [(a, "rg16") for a in ALGOS if a != "rg16"]


# ----------------------------------------------------------------- policies

class TwoStepEB(EBPoolingMixin, TwoStepPolicy):
    """TwoStepPolicy whose posterior means are EB-pooled."""


class CostateJointEB(EBPoolingMixin, CostateJointPolicy):
    """CostateJointPolicy whose posterior means are EB-pooled."""


class TwoStepTrue(TwoStepPolicy):
    """TwoStepPolicy with posterior means pinned to the true parameters (as CostateTrue)."""

    def __init__(self, G, p_true: dict, q_true: dict, true_beta: float, **kwargs):
        super().__init__(G, **kwargs)
        self._pp = dict(p_true)
        self._pm = {e: float(true_beta) * p for e, p in p_true.items()}
        self._q = dict(q_true)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


def run_algo(algo, G, cfg, beta, qr, trial, trial_seed):
    """Returns (trajectory, runtime_s, policy)."""
    B, a0 = cfg.B, cfg.DEFAULT_ALPHA_FAIR
    hetero = False
    if algo == "ci_eb":
        return RV.run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                                 lambda p, q: CostateEB(G, budget=B, alpha_fair=a0, **RV.CS_KW))
    if algo == "cij_eb":
        return RV.run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                                 lambda p, q: CostateJointEB(G, budget=B, alpha_fair=a0, **RV.CS_KW))
    if algo == "ts_eb":
        return RV.run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                                 lambda p, q: TwoStepEB(G, budget=B, alpha_fair=a0, **TS_KW))
    if algo == "ts_eb_w":
        return RV.run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                                 lambda p, q: TwoStepEB(G, budget=B, alpha_fair=a0,
                                                        terminal="none", recompute_every=1))
    if algo == "ts_eb_r10":
        return RV.run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                                 lambda p, q: TwoStepEB(G, budget=B, alpha_fair=a0,
                                                        terminal="index_gap", recompute_every=10))
    if algo == "mf_s_eb":
        return RV.run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                                 lambda p, q: MFSEB(G, budget=B, alpha_fair=a0, spillover=1.0))
    if algo == "ts_true":
        return RV.run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                                 lambda p, q: TwoStepTrue(G, p, q, beta, budget=B, alpha_fair=a0, **TS_KW),
                                 learn="none")
    if algo == "ci_true":
        return RV.run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                                 lambda p, q: RV.CostateTrue(G, p, q, beta, budget=B, alpha_fair=a0,
                                                             **RV.CS_KW),
                                 learn="none")
    raise ValueError(algo)


# ----------------------------------------------------------------- stored reference

_RG16 = None


def _rg16_stored():
    """{(graph, beta, trial): row} for the stored rg16 rows (baselines/jobs.csv)."""
    global _RG16
    if _RG16 is None:
        out = {}
        with open(BASELINES_JOBS, newline="") as f:
            for r in csv.DictReader(f):
                if r["algorithm"] != "rg16":
                    continue
                key = (r["graph"], round(float(r["beta"]), 9), int(r["trial"]))
                out[key] = {"time_avg_spread": float(r["time_avg_spread"]),
                            "min_group_reach": float(r["min_group_reach"]),
                            "runtime_s": float(r["runtime_s"])}
        _RG16 = out
    return _RG16


# ----------------------------------------------------------------- jobs

def job_fn(job):
    name, beta, trial = job
    beta = float(beta)
    cfg, G = RB.get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for algo in ALGOS:
        if algo == "rg16":
            s = _rg16_stored().get((name, round(beta, 9), int(trial)))
            if s is None:
                raise KeyError(f"no stored rg16 row for job {job}")
            rows.append({"graph": name, "beta": beta, "q": Q, "trial": trial, "algorithm": algo,
                         "source": "stored", "time_avg_spread": s["time_avg_spread"],
                         "min_group_reach": s["min_group_reach"], "runtime_s": s["runtime_s"],
                         "mean_budget_per_round": None})
            continue
        traj, rt, policy = run_algo(algo, G, cfg, beta, qr, trial, trial_seed)
        row = MC.metrics_row("beta", beta, algo, trial, traj, go, gs, rt)
        row.update({"graph": name, "beta": beta, "q": Q, "trial": trial, "algorithm": algo,
                    "source": "pilot",
                    "mean_budget_per_round": float(np.mean(policy.budget_usage_log))})
        rows.append(row)
    return rows


def add_gaps(rows):
    by_job = {}
    for r in rows:
        by_job.setdefault((r["graph"], r["beta"], r["trial"]), {})[r["algorithm"]] = r
    for jr in by_job.values():
        rg = jr["rg16"]["time_avg_spread"]
        for r in jr.values():
            r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg)
    return rows


def _by_job(rows):
    out = {}
    for r in rows:
        out.setdefault((r["graph"], r["beta"], r["trial"]), {})[r["algorithm"]] = r
    return out


def paired_rows(rows):
    by_job = _by_job(rows)
    out = []
    graph_means_by_pair = {}
    for x, y in PAIRS:
        for name in GRAPHS:
            diffs = [RC.gap_pct(jr[x]["time_avg_spread"], jr[y]["time_avg_spread"])
                     for k, jr in by_job.items() if k[0] == name and x in jr and y in jr]
            if not diffs:
                continue
            m, lo, hi = RC.t_interval(diffs)
            graph_means_by_pair.setdefault((x, y), []).append(m)
            out.append({"graph": name, "contrast": f"{x} vs {y}", "unit": "percent",
                        "n_jobs": len(diffs), "mean_value": m, "ci95_lo": lo, "ci95_hi": hi,
                        "graph_level_mean": "", "graph_level_ci95_lo": "", "graph_level_ci95_hi": ""})
        diffs = [RC.gap_pct(jr[x]["time_avg_spread"], jr[y]["time_avg_spread"])
                 for jr in by_job.values() if x in jr and y in jr]
        if not diffs:
            continue
        m, lo, hi = RC.t_interval(diffs)
        gm, glo, ghi = RC.t_interval(graph_means_by_pair.get((x, y), []))
        out.append({"graph": "ALL", "contrast": f"{x} vs {y}", "unit": "percent",
                    "n_jobs": len(diffs), "mean_value": m, "ci95_lo": lo, "ci95_hi": hi,
                    "graph_level_mean": gm, "graph_level_ci95_lo": glo, "graph_level_ci95_hi": ghi})
    return out


def summary_rows(rows):
    out = []
    for name in GRAPHS + ["ALL"]:
        for algo in ALGOS:
            sub = [r for r in rows if r["algorithm"] == algo and (name == "ALL" or r["graph"] == name)]
            if not sub:
                continue
            budgets = [r["mean_budget_per_round"] for r in sub if r["mean_budget_per_round"] is not None]
            out.append({
                "graph": name, "algorithm": algo, "source": sub[0]["source"], "n_jobs": len(sub),
                "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub])),
                "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
                "mean_budget_per_round": float(np.mean(budgets)) if budgets else "",
            })
    return out


# ----------------------------------------------------------------- main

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
    RC.write_csv(paired_rows(rows), os.path.join(out, "paired.csv"))
    summ = summary_rows(rows)
    RC.write_csv(summ, os.path.join(out, "summary.csv"))

    print(f"{'graph':<10}{'algorithm':>11}{'n':>4}{'spread':>10}{'min-grp':>10}{'budget/rd':>11}"
          f"{'runtime_s':>11}{'vs rg16 %':>11}", flush=True)
    for r in summ:
        b = r["mean_budget_per_round"]
        bs = f"{b:>11.2f}" if b != "" else f"{'':>11}"
        gap = RC.gap_pct(r["mean_time_avg_spread"], summ_ref(summ, r["graph"]))
        print(f"{r['graph']:<10}{r['algorithm']:>11}{r['n_jobs']:>4d}{r['mean_time_avg_spread']:>10.3f}"
              f"{r['mean_min_group_reach']:>10.3f}{bs}{r['mean_runtime_s']:>11.2f}{gap:>11.2f}", flush=True)
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


def summ_ref(summ, graph):
    for r in summ:
        if r["graph"] == graph and r["algorithm"] == "rg16":
            return r["mean_time_avg_spread"]
    return float("nan")


ALLGRAPHS_JOBS = os.path.join(EXP_DIR, "results_revision", "costate_allgraphs", "jobs.csv")
ALLGRAPHS_NAME = {"main": "main_study_fullbudget"}  # pilot name -> name in the stored battery


def repro_check(out=OUT_DIR):
    """Compare the pilot's rows with the stored battery (costate_allgraphs/jobs.csv) for the
    same jobs and algorithms (ci_eb, ci_true, mf_s_eb, rg16). The stored battery uses the same
    trial parameters, seeds and harness, so time_avg_spread should agree exactly."""
    pilot = {}
    with open(os.path.join(out, "jobs.csv"), newline="") as f:
        for r in csv.DictReader(f):
            pilot[(r["graph"], round(float(r["beta"]), 9), int(r["trial"]), r["algorithm"])] = r
    shared = ["ci_eb", "ci_true", "mf_s_eb", "rg16"]
    stored = {}
    with open(ALLGRAPHS_JOBS, newline="") as f:
        for r in csv.DictReader(f):
            if r["algorithm"] in shared:
                key = (r["graph"], round(float(r["beta"]), 9), int(r["trial"]), r["algorithm"])
                stored[key] = r
    rows = []
    for (g, b, t, algo), pr in sorted(pilot.items()):
        if algo not in shared:
            continue
        sg = ALLGRAPHS_NAME.get(g, g)
        sr = stored.get((sg, b, t, algo))
        if sr is None:
            rows.append({"graph": g, "beta": b, "trial": t, "algorithm": algo, "pilot": float(pr["time_avg_spread"]),
                         "stored": "", "abs_diff": "", "stored_source": "missing"})
            continue
        new = float(pr["time_avg_spread"])
        old = float(sr["time_avg_spread"])
        rows.append({"graph": g, "beta": b, "trial": t, "algorithm": algo, "pilot": new,
                     "stored": old, "abs_diff": abs(new - old), "stored_source": sr["source"]})
    RC.write_csv(rows, os.path.join(out, "repro_check.csv"))
    done = [r for r in rows if r["abs_diff"] != ""]
    worst = max((r["abs_diff"] for r in done), default=float("nan"))
    print(f"repro vs stored battery: {len(done)} of {len(rows)} (job, algorithm) pairs compared; "
          f"max |diff| = {worst:.3e}", flush=True)
    for algo in shared:
        sub = [r for r in done if r["algorithm"] == algo]
        exact = sum(1 for r in sub if r["abs_diff"] < 1e-9)
        print(f"  {algo:>8}: {exact}/{len(sub)} exact (|diff| < 1e-9)", flush=True)
    return rows


if __name__ == "__main__":
    if "--repro-check" in sys.argv[1:]:
        repro_check()
    else:
        main(sys.argv[1:])
