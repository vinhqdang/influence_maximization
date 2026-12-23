"""Harder parameter regimes for the costate policy (stress runs S1-S3).

Mirrors the V2 ("hetero") mode of experiments/run_costate_validation.py: local copies of
its runners with an injectable parameter overwrite that is applied after the usual
MC._assign_params call (revision_common and multigraph_common are not modified).
Graphs er and ws_r0.01; betas (0.0, 0.3); trials 4..9 -> 24 jobs per regime.

Regimes (rng for the overwrites: np.random.default_rng(MC.context_seed(cfg.name, regime, trial))):
  hetero_q     each node's q is a draw from {0.01, 0.05, 0.15} with probabilities
               (0.4, 0.4, 0.2), in node order; p_plus unchanged.
  wc           weighted-cascade edge probabilities p_plus(u->v) = min(0.95, 1.5 / indeg(v));
               q unchanged (0.05).
  hetero_both  the V2 two-point edge mixture (0.25x or 1.75x per edge, clipped to
               [0.001, 0.95], rng context_seed(cfg.name, "hetero", trial) exactly as in V2)
               followed by hetero_q.

Algorithms (per job; trial parameters and seeds follow run_revision_baselines.job_fn):
  ci_eb        CostateEB (EB-pooled means), frozen configuration CS_KW
  ci_b11       CostatePolicy, Beta(1,1) per-edge learning, same configuration
  ci_true      same planner with the true parameters (learn='none')
  mf_s         MFBWIFair(spillover=1.0)
  mf_s_eb      MFSEB(spillover=1.0)
  rg16_est_eb  repeated greedy (lookahead 2, 16 CRN) with EB-pooled estimates
  rg16         repeated greedy, 16 CRN, true parameters
  rg64         repeated greedy, 64 CRN, true parameters

Outputs, per regime, in experiments/results_revision/costate_stress/<regime>/:
  checkpoint.jsonl  one record per job (checkpointed through revision_common.run_jobs)
  jobs.csv          one row per (job, algorithm)
  summary.csv       per (graph, algorithm) and ALL: mean spread, mean min_group_reach,
                    paired gap % vs rg16 and vs rg64 (mean, 95% t-interval), mean runtime
  paired.csv        per graph and ALL: mean paired difference (X-Y)/Y in % with a 95%
                    t-interval for ci_eb vs rg16, rg64, rg16_est_eb, mf_s, mf_s_eb and
                    ci_true vs rg64
  eb_kappa_final.csv  per algorithm and parameter type: the (mu, kappa) selected at the
                    final planning round, median over jobs

Run:
  python3 experiments/run_costate_stress.py --repro-check        # plain harness vs stored baselines
  python3 experiments/run_costate_stress.py --smoke              # one job per regime (smoke dir)
  python3 experiments/run_costate_stress.py                      # all three regimes (2 workers)
  python3 experiments/run_costate_stress.py --regime wc          # one regime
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
import run_costate_validation as V  # noqa: E402  (frozen CS_KW, CostateTrue, eb_records, HETERO_CLIP, Q)
from eb_common import CostateEB, EBBetaEstimator, MFSEB  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.baselines.repeated_greedy_vec import run_repeated_greedy_vec  # noqa: E402
from im_lab.costate_policy import CostatePolicy  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

OUT_ROOT = os.path.join(EXP_DIR, "results_revision", "costate_stress")
SMOKE_ROOT = os.path.join(EXP_DIR, "results_revision", "_smoke", "costate_stress")
BASELINES_JOBS = os.path.join(EXP_DIR, "results_revision", "baselines", "jobs.csv")

REGIMES = ("hetero_q", "wc", "hetero_both")
GRAPHS = ["er", "ws_r0.01"]
BETAS = (0.0, 0.3)
TRIALS = list(range(4, 10))
ALGOS = ["ci_eb", "ci_b11", "ci_true", "mf_s", "mf_s_eb", "rg16_est_eb", "rg16", "rg64"]
Q = V.Q
CS_KW = V.CS_KW
RG64_SIMS = 64
Q_VALUES = (0.01, 0.05, 0.15)
Q_PROBS = (0.4, 0.4, 0.2)
WC_CAP = 0.95
WC_NUMERATOR = 1.5


# ------------------------------------------------------------- parameter overwrites

def _hetero_edges(G, cfg, trial):
    """V2 two-point edge mixture, identical to run_costate_validation.assign_hetero."""
    rng = np.random.default_rng(MC.context_seed(cfg.name, "hetero", trial))
    edges = list(G.edges())
    p0 = np.array([G.edges[u, v]["p_plus"] for u, v in edges])
    low = rng.random(len(edges)) < 0.5
    p = np.clip(np.where(low, 0.25 * p0, 1.75 * p0), *V.HETERO_CLIP)
    for (u, v), pv in zip(edges, p):
        G.edges[u, v]["p_plus"] = float(pv)


def _hetero_q(G, cfg, trial, regime):
    rng = np.random.default_rng(MC.context_seed(cfg.name, regime, trial))
    nodes = list(G.nodes())
    qs = rng.choice(np.asarray(Q_VALUES), size=len(nodes), p=np.asarray(Q_PROBS))
    for v, qv in zip(nodes, qs):
        G.nodes[v]["q"] = float(qv)


def _weighted_cascade(G):
    for u, v in G.edges():
        G.edges[u, v]["p_plus"] = float(min(WC_CAP, WC_NUMERATOR / G.in_degree(v)))


def assign(G, cfg, trial, trial_seed, regime):
    """Usual trial parameters (MC._assign_params with q_range (Q, Q)), then the regime overwrite."""
    MC._assign_params(G, cfg, q_range=(Q, Q), trial_seed=trial_seed)
    if regime is None:
        return
    if regime == "hetero_q":
        _hetero_q(G, cfg, trial, regime)
    elif regime == "wc":
        _weighted_cascade(G)
    elif regime == "hetero_both":
        _hetero_edges(G, cfg, trial)
        _hetero_q(G, cfg, trial, regime)
    else:
        raise ValueError(regime)


# ------------------------------------------------------------- policies

def make_policy_factory(algo, G, budget, alpha_fair):
    """Returns a callable (p_true, q_true) -> policy for the controller algorithms."""
    if algo == "ci_eb":
        return lambda p, q: CostateEB(G, budget=budget, alpha_fair=alpha_fair, **CS_KW)
    if algo == "ci_b11":
        return lambda p, q: CostatePolicy(G, budget=budget, alpha_fair=alpha_fair, **CS_KW)
    if algo == "mf_s":
        return lambda p, q: MFBWIFair(G, budget=budget, alpha_fair=alpha_fair, spillover=1.0)
    if algo == "mf_s_eb":
        return lambda p, q: MFSEB(G, budget=budget, alpha_fair=alpha_fair, spillover=1.0)
    raise ValueError(algo)


# ------------------------------------------------------------- local runners

def run_controller(G, cfg, beta, trial, trial_seed, regime, make_policy, learn="trials"):
    """Mirror of run_costate_validation.run_controller with the overwrite step injected."""
    assign(G, cfg, trial, trial_seed, regime)
    p_true, q_true = true_params_from_graph(G)
    policy = make_policy(p_true, q_true)
    sim = RC.base_sim(G, p_true, q_true, beta)
    seed = MC.context_seed(cfg.name, "mfbwi_forward", "beta", beta, trial_seed)
    t0 = time.perf_counter()
    traj = RC.policy_loop(G, policy, sim, cfg.T + 1, seed, learn=learn)
    return traj, time.perf_counter() - t0, policy


def run_rg_true(G, cfg, beta, trial, trial_seed, regime, num_sims):
    """Mirror of run_costate_validation.run_rg_true with the overwrite step injected."""
    assign(G, cfg, trial, trial_seed, regime)
    seed = MC.context_seed(cfg.name, "repeated_forward", "beta", beta, trial_seed)
    t0 = time.perf_counter()
    result = run_repeated_greedy_vec(
        G, true_beta=beta, T=cfg.T + 1, budget=cfg.B,
        lookahead_rounds=RC.RG_LOOKAHEAD, num_sims=num_sims, seed=seed,
    )
    return result["trajectory"][1:], time.perf_counter() - t0


def run_rg_est(G, cfg, beta, trial, trial_seed, regime, estimator_cls):
    """Mirror of run_costate_validation.run_rg_est with the overwrite step injected."""
    assign(G, cfg, trial, trial_seed, regime)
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


def run_algo(algo, G, cfg, beta, trial, trial_seed, regime):
    """Returns (trajectory, runtime_s, policy_or_estimator_or_None)."""
    B, a0 = cfg.B, cfg.DEFAULT_ALPHA_FAIR
    if algo == "ci_true":
        traj, rt, pol = run_controller(
            G, cfg, beta, trial, trial_seed, regime,
            lambda p, q: V.CostateTrue(G, p, q, beta, budget=B, alpha_fair=a0, **CS_KW),
            learn="none")
        return traj, rt, pol
    if algo in ("ci_eb", "ci_b11", "mf_s", "mf_s_eb"):
        return run_controller(G, cfg, beta, trial, trial_seed, regime,
                              make_policy_factory(algo, G, B, a0))
    if algo == "rg16_est_eb":
        return run_rg_est(G, cfg, beta, trial, trial_seed, regime, EBBetaEstimator)
    if algo == "rg16_est":  # not in ALGOS; used only by repro_check (stored E1 row)
        return run_rg_est(G, cfg, beta, trial, trial_seed, regime, RC.BetaEstimator)
    if algo == "rg16":
        traj, rt = run_rg_true(G, cfg, beta, trial, trial_seed, regime, RC.RG16_SIMS)
        return traj, rt, None
    if algo == "rg64":
        traj, rt = run_rg_true(G, cfg, beta, trial, trial_seed, regime, RG64_SIMS)
        return traj, rt, None
    raise ValueError(algo)


# ------------------------------------------------------------- jobs

def job_fn(job):
    """job = (graph name, beta, trial, regime)."""
    name, beta, trial, regime = job
    beta = float(beta)
    cfg, G = RB.get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for algo in ALGOS:
        traj, rt, obj = run_algo(algo, G, cfg, beta, trial, trial_seed, regime)
        row = MC.metrics_row("beta", beta, algo, trial, traj, go, gs, rt)
        row.update({"record": "metric", "graph": name, "beta": beta, "q": Q, "trial": trial,
                    "algorithm": algo, "regime": regime})
        rows.append(row)
        rows.extend(V.eb_records(obj, algo, name, beta, trial))
    return rows


def metric_rows(rows):
    return [r for r in rows if r.get("record") == "metric"]


def add_paired_gaps(rows):
    by_job = {}
    for r in rows:
        by_job.setdefault((r["graph"], r["beta"], r["trial"]), {})[r["algorithm"]] = r
    for jr in by_job.values():
        rg16 = jr["rg16"]["time_avg_spread"]
        rg64 = jr["rg64"]["time_avg_spread"]
        for r in jr.values():
            r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg16)
            r["gap_pct_vs_rg64"] = RC.gap_pct(r["time_avg_spread"], rg64)
    return rows


def summary_rows(rows, graphs_list, algos):
    out = []
    for name in graphs_list + ["ALL"]:
        for algo in algos:
            sub = [r for r in rows if r["algorithm"] == algo and (name == "ALL" or r["graph"] == name)]
            if not sub:
                continue
            m16, lo16, hi16 = RC.t_interval([r["gap_pct_vs_rg16"] for r in sub])
            m64, lo64, hi64 = RC.t_interval([r["gap_pct_vs_rg64"] for r in sub])
            out.append({
                "graph": name, "algorithm": algo, "n_jobs": len(sub),
                "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub])),
                "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                "mean_gap_pct_vs_rg16": m16, "gap_vs_rg16_ci95_lo": lo16, "gap_vs_rg16_ci95_hi": hi16,
                "mean_gap_pct_vs_rg64": m64, "gap_vs_rg64_ci95_lo": lo64, "gap_vs_rg64_ci95_hi": hi64,
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
            })
    return out


PAIRS = [
    ("ci_eb", "rg16"), ("ci_eb", "rg64"), ("ci_eb", "rg16_est_eb"), ("ci_eb", "mf_s"),
    ("ci_eb", "mf_s_eb"), ("ci_true", "rg64"),
]


def paired_rows(rows, graphs_list, algos):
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
    return out


def eb_final_rows(eb):
    """(mu, kappa) at the final planning round of each (job, algorithm), summarised per
    algorithm and parameter type as the median over jobs."""
    last = {}
    for r in eb:
        key = (r["graph"], r["beta"], r["trial"], r["algorithm"], r["param_type"])
        if key not in last or r["round"] > last[key]["round"]:
            last[key] = r
    groups = {}
    for r in last.values():
        groups.setdefault((r["algorithm"], r["param_type"]), []).append(r)
    out = []
    for (algo, typ), rs in sorted(groups.items()):
        out.append({
            "algorithm": algo, "param_type": typ, "n_jobs": len(rs),
            "median_kappa": float(np.median([r["kappa"] for r in rs])),
            "median_mu": float(np.median([r["mu"] for r in rs])),
            "min_kappa": float(np.min([r["kappa"] for r in rs])),
            "max_kappa": float(np.max([r["kappa"] for r in rs])),
        })
    return out


# ------------------------------------------------------------- checks

def repro_check():
    """Plain harness (no overwrite) against the stored E1 rows for er, beta 0.3, trial 0."""
    cfg, G = RB.get_graph("er")
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", 0)
    stored = {}
    with open(BASELINES_JOBS, newline="") as f:
        for r in csv.DictReader(f):
            if r["graph"] == "er" and float(r["beta"]) == 0.3 and int(r["trial"]) == 0:
                stored[r["algorithm"]] = float(r["time_avg_spread"])
    out = {}
    for algo in ("mf_s", "rg16_est", "rg16"):
        traj, _rt, _o = run_algo(algo, G, cfg, 0.3, 0, trial_seed, None)
        out[algo] = (MC.time_avg_spread(traj), stored[algo])
    for algo, (new, old) in out.items():
        print(f"repro {algo}: new={new!r} stored={old!r} |diff|={abs(new - old):.3e}")
    return out


# ------------------------------------------------------------- main

def run_regime(regime, smoke, workers):
    root = SMOKE_ROOT if smoke else OUT_ROOT
    out = os.path.join(root, regime)
    jobs = [("er", 0.3, 4, regime)] if smoke else [
        (g, b, t, regime) for g in GRAPHS for b in BETAS for t in TRIALS]
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=workers)
    flat = RC.flatten(per_job)
    rows = add_paired_gaps(metric_rows(flat))
    eb = [r for r in flat if r.get("record") == "eb"]
    for r in eb:
        r["regime"] = regime

    fields = ["graph", "beta", "q", "trial", "algorithm", "regime", "time_avg_spread",
              "min_group_reach", "runtime_s", "gap_pct_vs_rg16", "gap_pct_vs_rg64"]
    RC.write_csv([{k: r[k] for k in fields} for r in rows], os.path.join(out, "jobs.csv"), fields)
    summ = summary_rows(rows, GRAPHS if not smoke else ["er"], ALGOS)
    RC.write_csv(summ, os.path.join(out, "summary.csv"))
    pr = paired_rows(rows, GRAPHS if not smoke else ["er"], ALGOS)
    RC.write_csv(pr, os.path.join(out, "paired.csv"))
    ek = eb_final_rows(eb)
    RC.write_csv(ek, os.path.join(out, "eb_kappa_final.csv"))

    print(f"regime {regime}: {len(jobs)} jobs, total runtime {time.time() - t0:.0f}s -> {out}", flush=True)
    print(f"{'graph':<10}{'algorithm':>13}{'n':>4}{'gap% RG16':>11}{'gap% RG64':>11}{'runtime_s':>11}", flush=True)
    for r in summ:
        print(f"{r['graph']:<10}{r['algorithm']:>13}{r['n_jobs']:>4d}{r['mean_gap_pct_vs_rg16']:>11.2f}"
              f"{r['mean_gap_pct_vs_rg64']:>11.2f}{r['mean_runtime_s']:>11.2f}", flush=True)
    return summ


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regime", choices=REGIMES + ("all",), default="all")
    ap.add_argument("--smoke", action="store_true", help="one job per regime (er, beta=0.3, trial 4)")
    ap.add_argument("--repro-check", action="store_true", help="plain harness vs stored E1 rows")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    if args.repro_check:
        repro_check()
        return
    regimes = REGIMES if args.regime == "all" else (args.regime,)
    for regime in regimes:
        run_regime(regime, args.smoke, args.workers)


if __name__ == "__main__":
    main(sys.argv[1:])
