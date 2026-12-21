#!/usr/bin/env python3
"""E3: model misspecification on the main benchmark and two n=500 graphs (revision study).

Graphs: main (120-node benchmark, run_main_study_fullbudget.CONFIG), er and ws_r0.2
(run_structural_control.py builders). beta = 0.3, q = 0.05, trials 0..3.

Variants of the TRUE dynamics / learning (controllers are NOT changed; they still
assume the paper's model):
  lapse   (a) environment = simulator_misspec 'lapse': an active node that has been
              active for tau consecutive rounds lapses w.p. min(0.9, q*(1+tau/5)).
              Controllers learn from the observed trials (as usual). RG uses the true
              base parameters of the paper's model.
  dose    (b) environment = simulator_misspec 'dose': backfire trial prob beta*p*1.5 when
              the target has >= 3 active in-neighbours, beta*p*0.5 otherwise. Controllers
              learn from the observed trials. RG uses the true base parameters.
  pess    (c) state-only proxy, pessimistic: base environment; controllers receive NO
              trial observations and use fixed parameters p_plus, p_minus scaled by 0.5
              and q scaled by 2.0. RG is given the same fixed wrong parameters.
  opt     (c) as pess with p scaled by 2.0 and q by 0.5 (optimistic).
Clipping of fixed parameters to [0, 0.99].

Algorithms per job: mf, mf_s (spillover 1.0 exact), rg16 (repeated greedy, 16 CRN
samples, lookahead 2) and imm (one-shot IMM seeds, reference; same selection as
run_structural_control.py, forward with no further actions).

Jobs: 3 graphs x 4 variants x 4 trials = 48.

Outputs under experiments/results_revision/misspec/:
  checkpoint.jsonl   one record per job
  jobs.csv           one row per (job, algorithm)
  summary.csv        per (graph, variant, algorithm) and ALL-graph rows: mean % gap to RG16,
                     95% t-interval over trials (ALL rows: over graph x trial jobs)

Run:
  python3 experiments/run_revision_misspec.py --smoke   # one job
  python3 experiments/run_revision_misspec.py           # full E3 (2 workers)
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
import run_main_study_fullbudget as RM  # noqa: E402
import run_structural_control as RS  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.simulator import initial_state, seed_then_none_actions, true_params_from_graph  # noqa: E402
from im_lab.simulator_misspec import MisspecStepper  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "misspec")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "misspec")
GRAPHS = ["main", "er", "ws_r0.2"]
VARIANTS = ("lapse", "dose", "pess", "opt")
SCALES = {"pess": (0.5, 2.0), "opt": (2.0, 0.5)}  # (p scale, q scale)
BETA = 0.3
Q = 0.05
N_TRIALS = 4
ALGOS = ["mf", "mf_s", "rg16", "imm"]

_CACHE = {}


def get_graph(name):
    if name not in _CACHE:
        if name == "main":
            cfg = RM.CONFIG
            G = cfg.build_graph()
        else:
            cfg = RS.CONFIGS[name]
            G = RS.build_graph(name)
        _CACHE[name] = (cfg, G)
    return _CACHE[name]


def pinned_params(p_true, q_true, variant):
    sp, sq = SCALES[variant]
    pp = {e: RC.clip(sp * p) for e, p in p_true.items()}
    pm = {e: RC.clip(sp * BETA * p) for e, p in p_true.items()}
    qh = {v: RC.clip(sq * q) for v, q in q_true.items()}
    return pp, pm, qh


def imm_run(G, cfg, seeds, sim, T, seed):
    """One-shot IMM forward: seeds active at t=0 (as multigraph_common.run_baseline_forward),
    seed_then_none_actions afterwards. Returns the full trajectory (T+1 states)."""
    rng = np.random.default_rng(seed)
    state = initial_state(G, seeds)
    traj = [state]
    for acts in seed_then_none_actions(G, seeds, T):
        state, _obs = sim(state, acts, rng)
        traj.append(state)
    return traj


def run_job_algos(name, variant, trial):
    cfg, G = get_graph(name)
    B, a0 = cfg.B, cfg.DEFAULT_ALPHA_FAIR
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "misspec", trial)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    learned = variant in ("lapse", "dose")
    rows = {}

    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    p_true, q_true = true_params_from_graph(G)
    if learned:
        env = lambda p, q: MisspecStepper(G, p, q, BETA, variant=variant)  # noqa: E731
        ctrl_kw = dict(learn="trials", sim_factory=env)
    else:
        env = None
        ctrl_kw = dict(learn="none")
    pp_hat, pm_hat, q_hat = (None, None, None) if learned else pinned_params(p_true, q_true, variant)

    def mf_make(spill):
        def make(p, q):
            if learned:
                return MFBWIFair(G, budget=B, alpha_fair=a0, spillover=spill)
            return RC.PinnedPolicy(G, pp_hat, pm_hat, q_hat, budget=B, alpha_fair=a0, spillover=spill)
        return make

    traj, rt = RC.controller_run(G, cfg, BETA, qr, trial_seed, "misspec", variant, mf_make(0.0), **ctrl_kw)
    rows["mf"] = (traj, rt)
    traj, rt = RC.controller_run(G, cfg, BETA, qr, trial_seed, "misspec", variant, mf_make(1.0), **ctrl_kw)
    rows["mf_s"] = (traj, rt)

    # Repeated greedy: true base parameters for lapse/dose; fixed wrong parameters for pess/opt.
    seed_rg = MC.context_seed(cfg.name, "misspec_rg", variant, trial_seed)
    if learned:
        sim_rg = MisspecStepper(G, p_true, q_true, BETA, variant=variant)
        params_fn = lambda: (p_true, q_true, BETA)  # noqa: E731
    else:
        sim_rg = RC.base_sim(G, p_true, q_true, BETA)
        bh = RC.clip(sum(pm_hat.values()) / sum(pp_hat.values()))
        params_fn = lambda: (pp_hat, q_hat, bh)  # noqa: E731
    t0 = time.perf_counter()
    traj = RC.rg_loop(G, sim_rg, cfg.T + 1, B, seed_rg, params_fn=params_fn)
    rows["rg16"] = (traj, time.perf_counter() - t0)

    # One-shot IMM reference (selection on the true base p_plus, as in run_structural_control).
    seeds = RS.imm_seeds(G, cfg, trial_seed)
    if learned:
        sim_imm = MisspecStepper(G, p_true, q_true, BETA, variant=variant, init_state=initial_state(G, seeds))
    else:
        sim_imm = RC.base_sim(G, p_true, q_true, BETA)
    t0 = time.perf_counter()
    traj = imm_run(G, cfg, seeds, sim_imm, cfg.T, MC.context_seed(cfg.name, "misspec_imm", variant, trial_seed))
    rows["imm"] = (traj, time.perf_counter() - t0, len(seeds))

    out = []
    for algo in ALGOS:
        item = rows[algo]
        if algo == "imm":
            traj, rt, n_seeds = item
        else:
            traj, rt = item
            n_seeds = None
        row = MC.metrics_row("misspec", variant, algo, trial, traj, go, gs, rt, n_seeds=n_seeds)
        row.update({"graph": name, "variant": variant, "beta": BETA, "q": Q, "trial": trial, "algorithm": algo})
        out.append(row)
    return out


def job_fn(job):
    name, variant, trial = job
    rows = run_job_algos(name, variant, trial)
    rg = next(r["time_avg_spread"] for r in rows if r["algorithm"] == "rg16")
    for r in rows:
        r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg)
    return rows


def summaries(rows):
    out = []
    for g in GRAPHS + ["ALL"]:
        for v in VARIANTS:
            for algo in ALGOS:
                sub = [r for r in rows if r["variant"] == v and r["algorithm"] == algo
                       and (g == "ALL" or r["graph"] == g)]
                if not sub:
                    continue
                gaps = [r["gap_pct_vs_rg16"] for r in sub]
                m, lo, hi = RC.t_interval(gaps)
                out.append({
                    "graph": g, "variant": v, "algorithm": algo, "n_jobs": len(sub),
                    "mean_gap_pct_vs_rg16": m, "gap_ci95_lo": lo, "gap_ci95_hi": hi,
                    "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub])),
                    "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                })
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (er, lapse, trial 0)")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE_DIR if args.smoke else OUT_DIR
    if args.smoke:
        jobs = [("er", "lapse", 0)]
    else:
        jobs = [(g, v, t) for g in GRAPHS for v in VARIANTS for t in range(N_TRIALS)]

    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = RC.flatten(per_job)
    RC.write_csv(rows, os.path.join(out, "jobs.csv"),
                 ["graph", "variant", "beta", "q", "trial", "algorithm", "sweep", "param", "time_avg_spread",
                  "min_group_reach", "runtime_s", "n_seeds", "gap_pct_vs_rg16"])
    summ = summaries(rows)
    RC.write_csv(summ, os.path.join(out, "summary.csv"))
    print(f"{'graph':<10}{'variant':>9}{'algorithm':>11}{'n':>4}{'gap% RG16':>11}{'CI lo':>9}{'CI hi':>9}")
    for r in summ:
        print(f"{r['graph']:<10}{r['variant']:>9}{r['algorithm']:>11}{r['n_jobs']:>4d}"
              f"{r['mean_gap_pct_vs_rg16']:>11.2f}{r['gap_ci95_lo']:>9.2f}{r['gap_ci95_hi']:>9.2f}")
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
