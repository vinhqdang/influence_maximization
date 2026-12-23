#!/usr/bin/env python3
"""Validation V1 / V2 of the costate policy with empirical-Bayes pooling.

V1 (default): fresh trials 4..11 on the five benchmark graphs (er, ws_r0.2, ws_r0.01,
  cm_g2.5, main), beta in {0, 0.3}, q = 0.05 -> 80 jobs. Output:
  experiments/results_revision/costate_validation/
V2 (--hetero): heterogeneous edges. Graphs er, ws_r0.01; beta in {0, 0.3}; trials 4..7
  -> 16 jobs. After the usual trial parameters are drawn, every edge's p_plus is replaced
  by 0.25 * p_orig or 1.75 * p_orig (fair coin per edge, clipped to [0.001, 0.95]).
  Output: experiments/results_revision/costate_validation_hetero/

Algorithms (per job; the trial parameters and seeds follow run_revision_baselines.job_fn):
  ci_eb        CostateEB (EB-pooled per-edge/per-node means), NEW frozen configuration
  ci_b11       CostatePolicy, plain Beta(1,1) per-edge learning, same configuration
  ci_true      same planner with the true parameters (learn='none')
  mf_s         MFBWIFair(spillover=1.0)
  mf_s_eb      MFSEB(spillover=1.0)
  rg16_est     repeated greedy (lookahead 2, 16 CRN) with Beta(1,1) estimates
  rg16_est_eb  as rg16_est with EBBetaEstimator
  rg16         repeated greedy, 16 CRN, true parameters
  rg64         repeated greedy, 64 CRN, true parameters (V1 only)

The runners below are local copies of revision_common's and multigraph_common's runners.
They take an `assign` step, so the hetero overwrite can be applied after the usual
MC._assign_params call; revision_common itself is not modified. Their outputs are the
same as the originals (checked by --repro-check against baselines/jobs.csv for trial 0).

Outputs (in the output directory):
  checkpoint.jsonl   one record per job (rows of metrics plus EB records)
  jobs.csv           one row per (job, algorithm)
  summary.csv        per (graph, algorithm) and ALL: mean spread, mean paired gap vs rg16
                     (95% t-interval), mean runtime
  paired.csv         per (graph) and ALL: mean paired difference (X-Y)/Y in % with a 95%
                     t-interval; plus the mean runtime ratio rg16_est_eb / ci_eb
  eb_kappa.csv       (mu, kappa) per parameter type and planning round for the EB algorithms

Run:
  python3 experiments/run_costate_validation.py --smoke              # one job
  python3 experiments/run_costate_validation.py --repro-check        # reproduction check
  python3 experiments/run_costate_validation.py                      # full V1 (2 workers)
  python3 experiments/run_costate_validation.py --hetero             # V2
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import functools  # noqa: E402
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
from eb_common import CostateEB, EBBetaEstimator, MFSEB  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.baselines.repeated_greedy_vec import run_repeated_greedy_vec  # noqa: E402
from im_lab.costate_policy import CostatePolicy  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

OUT_V1 = os.path.join(EXP_DIR, "results_revision", "costate_validation")
OUT_V2 = os.path.join(EXP_DIR, "results_revision", "costate_validation_hetero")
SMOKE_V1 = os.path.join(EXP_DIR, "results_revision", "_smoke", "costate_validation")
SMOKE_V2 = os.path.join(EXP_DIR, "results_revision", "_smoke", "costate_validation_hetero")
BASELINES_JOBS = os.path.join(EXP_DIR, "results_revision", "baselines", "jobs.csv")

GRAPHS_V1 = ["er", "ws_r0.2", "ws_r0.01", "cm_g2.5", "main"]
GRAPHS_V2 = ["er", "ws_r0.01"]
BETAS = (0.0, 0.3)
Q = 0.05
TRIALS_V1 = list(range(4, 12))
TRIALS_V2 = list(range(4, 8))
ALGOS_V1 = ["ci_eb", "ci_b11", "ci_true", "mf_s", "mf_s_eb", "rg16_est", "rg16_est_eb", "rg16", "rg64"]
ALGOS_V2 = ["ci_eb", "ci_b11", "ci_true", "mf_s", "rg16_est_eb", "rg16"]
CS_KW = dict(horizon=2, sweeps=6, future_control=False, commit_batches=10, terminal="index_gap")
RG64_SIMS = 64
HETERO_CLIP = (0.001, 0.95)


# ------------------------------------------------------------- trial parameters

def assign_plain(G, cfg, qr, trial_seed, trial, hetero):
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)


def assign_hetero(G, cfg, qr, trial_seed, trial, hetero):
    """Usual trial parameters, then the two-point p_plus mixture (see module docstring)."""
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    if not hetero:
        return
    rng = np.random.default_rng(MC.context_seed(cfg.name, "hetero", trial))
    edges = list(G.edges())
    p0 = np.array([G.edges[u, v]["p_plus"] for u, v in edges])
    low = rng.random(len(edges)) < 0.5
    p = np.where(low, 0.25 * p0, 1.75 * p0)
    p = np.clip(p, *HETERO_CLIP)
    for (u, v), pv in zip(edges, p):
        G.edges[u, v]["p_plus"] = float(pv)


def _assign(G, cfg, qr, trial, trial_seed, hetero):
    (assign_hetero if hetero else assign_plain)(G, cfg, qr, trial_seed, trial, hetero)


# ------------------------------------------------------------- policies

class CostateTrue(CostatePolicy):
    """CostatePolicy with posterior means pinned to the true parameters (as RC.TruePolicy)."""

    def __init__(self, G, p_true: dict, q_true: dict, true_beta: float, **kwargs):
        super().__init__(G, **kwargs)
        self._pp = dict(p_true)
        self._pm = {e: float(true_beta) * p for e, p in p_true.items()}
        self._q = dict(q_true)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


# ------------------------------------------------------------- local runners

def run_controller(G, cfg, beta, qr, trial, trial_seed, hetero, make_policy, learn="trials"):
    """RC.controller_run with the assign step injected. Seed: mfbwi_forward convention."""
    _assign(G, cfg, qr, trial, trial_seed, hetero)
    p_true, q_true = true_params_from_graph(G)
    policy = make_policy(p_true, q_true)
    sim = RC.base_sim(G, p_true, q_true, beta)
    seed = MC.context_seed(cfg.name, "mfbwi_forward", "beta", beta, trial_seed)
    t0 = time.perf_counter()
    traj = RC.policy_loop(G, policy, sim, cfg.T + 1, seed, learn=learn)
    return traj, time.perf_counter() - t0, policy


def run_rg_true(G, cfg, beta, qr, trial, trial_seed, hetero, num_sims):
    """MC.run_repeatedgreedy_vec_forward with lookahead 2 and the assign step injected."""
    _assign(G, cfg, qr, trial, trial_seed, hetero)
    seed = MC.context_seed(cfg.name, "repeated_forward", "beta", beta, trial_seed)
    t0 = time.perf_counter()
    result = run_repeated_greedy_vec(
        G, true_beta=beta, T=cfg.T + 1, budget=cfg.B,
        lookahead_rounds=RC.RG_LOOKAHEAD, num_sims=num_sims, seed=seed,
    )
    return result["trajectory"][1:], time.perf_counter() - t0


def run_rg_est(G, cfg, beta, qr, trial, trial_seed, hetero, estimator_cls):
    """RC.rg16_est_run with the assign step injected and a selectable estimator."""
    _assign(G, cfg, qr, trial, trial_seed, hetero)
    p_true, q_true = true_params_from_graph(G)
    est = estimator_cls(G)

    def params_fn():
        pp, _pm, qh, beta_hat = est.params()
        return pp, qh, beta_hat

    seed = MC.context_seed(cfg.name, "rg_est_forward", "beta", beta, trial_seed)
    t0 = time.perf_counter()
    traj = RC.rg_loop(G, RC.base_sim(G, p_true, q_true, beta), cfg.T + 1, cfg.B, seed,
                      params_fn=params_fn, estimator=est)
    return traj, time.perf_counter() - t0, est


def run_algo(algo, G, cfg, beta, qr, trial, trial_seed, hetero):
    """Returns (trajectory, runtime_s, policy_or_estimator_or_None)."""
    B, a0 = cfg.B, cfg.DEFAULT_ALPHA_FAIR
    if algo == "ci_eb":
        return run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                              lambda p, q: CostateEB(G, budget=B, alpha_fair=a0, **CS_KW))
    if algo == "ci_b11":
        return run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                              lambda p, q: CostatePolicy(G, budget=B, alpha_fair=a0, **CS_KW))
    if algo == "ci_true":
        return run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                              lambda p, q: CostateTrue(G, p, q, beta, budget=B, alpha_fair=a0, **CS_KW),
                              learn="none")
    if algo == "mf_s":
        return run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                              lambda p, q: MFBWIFair(G, budget=B, alpha_fair=a0, spillover=1.0))
    if algo == "mf_s_eb":
        return run_controller(G, cfg, beta, qr, trial, trial_seed, hetero,
                              lambda p, q: MFSEB(G, budget=B, alpha_fair=a0, spillover=1.0))
    if algo == "rg16_est":
        return run_rg_est(G, cfg, beta, qr, trial, trial_seed, hetero, RC.BetaEstimator)
    if algo == "rg16_est_eb":
        return run_rg_est(G, cfg, beta, qr, trial, trial_seed, hetero, EBBetaEstimator)
    if algo == "rg16":
        traj, rt = run_rg_true(G, cfg, beta, qr, trial, trial_seed, hetero, RC.RG16_SIMS)
        return traj, rt, None
    if algo == "rg64":
        traj, rt = run_rg_true(G, cfg, beta, qr, trial, trial_seed, hetero, RG64_SIMS)
        return traj, rt, None
    raise ValueError(algo)


def eb_records(policy_or_est, algo, graph, beta, trial):
    log = getattr(policy_or_est, "eb_log", None)
    if not log:
        return []
    out = []
    for rnd, entry in enumerate(log):
        for typ, d in entry.items():
            out.append({"record": "eb", "graph": graph, "beta": beta, "trial": trial,
                        "algorithm": algo, "round": rnd, "param_type": typ,
                        "mu": d["mu"], "kappa": d["kappa"]})
    return out


# ------------------------------------------------------------- jobs

def job_fn(job, algos, hetero):
    name, beta, trial = job
    beta = float(beta)
    cfg, G = RB.get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for algo in algos:
        traj, rt, obj = run_algo(algo, G, cfg, beta, qr, trial, trial_seed, hetero)
        row = MC.metrics_row("beta", beta, algo, trial, traj, go, gs, rt)
        row.update({"record": "metric", "graph": name, "beta": beta, "q": Q, "trial": trial,
                    "algorithm": algo, "hetero": int(hetero)})
        rows.append(row)
        rows.extend(eb_records(obj, algo, name, beta, trial))
    return rows


def metric_rows(rows):
    return [r for r in rows if r.get("record") == "metric"]


def add_paired_gaps(rows):
    by_job = {}
    for r in rows:
        by_job.setdefault((r["graph"], r["beta"], r["trial"]), {})[r["algorithm"]] = r
    for jr in by_job.values():
        rg = jr["rg16"]["time_avg_spread"]
        for r in jr.values():
            r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg)
    return rows


def summary_rows(rows, graphs_list, algos):
    out = []
    for name in graphs_list + ["ALL"]:
        for algo in algos:
            sub = [r for r in rows if r["algorithm"] == algo and (name == "ALL" or r["graph"] == name)]
            if not sub:
                continue
            m, lo, hi = RC.t_interval([r["gap_pct_vs_rg16"] for r in sub])
            out.append({
                "graph": name, "algorithm": algo, "n_jobs": len(sub),
                "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub])),
                "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                "mean_gap_pct_vs_rg16": m, "gap_ci95_lo": lo, "gap_ci95_hi": hi,
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
            })
    return out


PAIRS = [
    ("ci_eb", "rg16"), ("ci_eb", "rg64"), ("ci_eb", "rg16_est_eb"), ("ci_eb", "rg16_est"),
    ("ci_eb", "mf_s"), ("ci_eb", "mf_s_eb"), ("ci_true", "rg16"), ("ci_true", "rg64"),
    ("mf_s_eb", "rg16"),
]


def paired_rows(rows, graphs_list, algos):
    """Per graph and ALL: mean of (X-Y)/Y in % over jobs, with a 95% t-interval, for each
    pair whose algorithms are both present; plus the runtime ratio rg16_est_eb / ci_eb."""
    by_job = {}
    for r in rows:
        by_job.setdefault((r["graph"], r["beta"], r["trial"]), {})[r["algorithm"]] = r
    out = []
    for name in graphs_list + ["ALL"]:
        jobs = [jr for k, jr in by_job.items() if name == "ALL" or k[0] == name]
        for x, y in PAIRS:
            if x not in algos or y not in algos:
                continue
            diffs = [RC.gap_pct(jr[x]["time_avg_spread"], jr[y]["time_avg_spread"])
                     for jr in jobs if x in jr and y in jr]
            if not diffs:
                continue
            m, lo, hi = RC.t_interval(diffs)
            out.append({"graph": name, "contrast": f"{x} vs {y}", "unit": "percent",
                        "n_jobs": len(diffs), "mean_value": m, "ci95_lo": lo, "ci95_hi": hi})
        if "rg16_est_eb" in algos and "ci_eb" in algos:
            ratios = [jr["rg16_est_eb"]["runtime_s"] / jr["ci_eb"]["runtime_s"]
                      for jr in jobs if "rg16_est_eb" in jr and "ci_eb" in jr]
            if ratios:
                m, lo, hi = RC.t_interval(ratios)
                out.append({"graph": name, "contrast": "runtime rg16_est_eb / ci_eb", "unit": "ratio_of_job_runtimes",
                            "n_jobs": len(ratios), "mean_value": m, "ci95_lo": lo, "ci95_hi": hi})
    return out


# ------------------------------------------------------------- main

def repro_check():
    """Re-run mf_s, rg16_est and rg16 on (er, beta 0.3, trial 0) and compare with the
    stored E1 rows in baselines/jobs.csv (the seeds and assign step must reproduce them)."""
    import csv as _csv
    cfg, G = RB.get_graph("er")
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", 0)
    stored = {}
    with open(BASELINES_JOBS, newline="") as f:
        for r in _csv.DictReader(f):
            if r["graph"] == "er" and float(r["beta"]) == 0.3 and int(r["trial"]) == 0:
                stored[r["algorithm"]] = float(r["time_avg_spread"])
    out = {}
    for algo in ("mf_s", "rg16_est", "rg16"):
        traj, _rt, _o = run_algo(algo, G, cfg, 0.3, qr, 0, trial_seed, False)
        out[algo] = (MC.time_avg_spread(traj), stored[algo])
    for algo, (new, old) in out.items():
        print(f"repro {algo}: new={new!r} stored={old!r} |diff|={abs(new - old):.3e}")
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (er, beta=0.3, trial 4)")
    ap.add_argument("--hetero", action="store_true", help="V2: heterogeneous edges")
    ap.add_argument("--repro-check", action="store_true", help="check against stored E1 rows")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    if args.repro_check:
        repro_check()
        return

    if args.hetero:
        graphs_list, trials, algos = GRAPHS_V2, TRIALS_V2, ALGOS_V2
        out = SMOKE_V2 if args.smoke else OUT_V2
    else:
        graphs_list, trials, algos = GRAPHS_V1, TRIALS_V1, ALGOS_V1
        out = SMOKE_V1 if args.smoke else OUT_V1
    if args.smoke:
        jobs = [("er", 0.3, 4)]
    else:
        jobs = [(g, b, t) for g in graphs_list for b in BETAS for t in trials]

    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    fn = functools.partial(job_fn, algos=algos, hetero=args.hetero)
    per_job = RC.run_jobs(jobs, fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    flat = RC.flatten(per_job)
    rows = add_paired_gaps(metric_rows(flat))
    eb = [r for r in flat if r.get("record") == "eb"]

    fields = ["graph", "beta", "q", "trial", "algorithm", "hetero", "time_avg_spread",
              "min_group_reach", "runtime_s", "gap_pct_vs_rg16"]
    RC.write_csv([{k: r[k] for k in fields} for r in rows], os.path.join(out, "jobs.csv"), fields)
    eb_fields = ["graph", "beta", "trial", "algorithm", "round", "param_type", "mu", "kappa"]
    RC.write_csv([{k: r[k] for k in eb_fields} for r in eb], os.path.join(out, "eb_kappa.csv"), eb_fields)
    summ = summary_rows(rows, graphs_list, algos)
    RC.write_csv(summ, os.path.join(out, "summary.csv"))
    pr = paired_rows(rows, graphs_list, algos)
    RC.write_csv(pr, os.path.join(out, "paired.csv"))

    print(f"{'graph':<10}{'algorithm':>13}{'n':>4}{'gap% RG16':>11}{'CI lo':>9}{'CI hi':>9}{'runtime_s':>11}",
          flush=True)
    for r in summ:
        print(f"{r['graph']:<10}{r['algorithm']:>13}{r['n_jobs']:>4d}{r['mean_gap_pct_vs_rg16']:>11.2f}"
              f"{r['gap_ci95_lo']:>9.2f}{r['gap_ci95_hi']:>9.2f}{r['mean_runtime_s']:>11.2f}", flush=True)
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
