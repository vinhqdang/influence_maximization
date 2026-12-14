#!/usr/bin/env python3
"""Budget-matched variants of the one-shot IMM baseline.

The one-shot baselines in the main sweeps spend the per-round budget B once,
at round 0, while MF-BWI-Fair and repeated-greedy may spend B every round.
This driver gives IMM the same total budget in three ways (true parameters,
like repeated-greedy):

  imm_upfront          all T rounds' budget at round 0: k = min(n, T*B/5) seeds
                       chosen by IMM, then no further action.
  imm_reseed           every round, CONVERT floor(B/5) inactive nodes in IMM
                       order (im_lab/baselines/imm_reseed.py, variant "reseed").
  imm_reseed_maintain  every round, MAINTAIN active nodes first (cost 1 each,
                       highest weighted out-degree first), then CONVERT inactive
                       nodes in IMM order with what is left.

Targets: the main benchmark and the three full-budget real graphs, every point
of the beta and q sweeps, the same trials and trial seeds as the main sweeps.
Output: experiments/results_multigraph/<target>/budget_matched.csv (metrics_row
format; join with the sweep CSVs on sweep/param/trial).

Run: python3 experiments/run_budget_matched.py [target ...]
"""

from __future__ import annotations

import csv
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
from im_lab import graphs  # noqa: E402
from im_lab.baselines.imm import imm_select  # noqa: E402
from im_lab.simulator import true_params_from_graph, seed_then_none_actions, initial_state, simulate  # noqa: E402
from rerun_mfbwi_rows import TARGETS, RESULTS_DIR, _match_value, _sweep_values  # noqa: E402

DEFAULT_TARGETS = ["main_study_fullbudget", "real_facebook_348_fullbudget",
                   "real_facebook_686_fullbudget", "real_facebook_3437_fullbudget"]
ALGOS = ("imm_upfront", "imm_reseed", "imm_reseed_maintain")
_G = {}


def _graph(name):
    if name not in _G:
        _G[name] = TARGETS[name].build_graph()
    return _G[name]


def run_upfront(G, cfg, tb, qr, trial_seed, sweep, v):
    """Round-0 seeding with the whole horizon's budget; same timing convention
    as the one-shot baselines (seeds active at trajectory[0])."""
    t0 = time.perf_counter()
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    p_plus, q = true_params_from_graph(G)
    n = G.number_of_nodes()
    k = int(min(n, cfg.T * cfg.B // 5))
    if k >= n:
        seeds = list(G.nodes())
    else:
        seeds = imm_select(G, p_plus, k=k, epsilon=cfg.IMM_EPSILON,
                           rng=np.random.default_rng(MC.context_seed(cfg.name, "imm_upfront_select", trial_seed)))
    acts = seed_then_none_actions(G, seeds, cfg.T)
    rng = np.random.default_rng(MC.context_seed(cfg.name, "forward", "imm_upfront", sweep, v, trial_seed))
    traj, _ = simulate(G, initial_state(G, seeds), p_plus, q, tb, acts, rng)
    return traj, time.perf_counter() - t0, len(seeds)


def job_fn(job):
    name, sweep, trial, pf = job
    cfg = TARGETS[name]
    G = _graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    v = _match_value(_sweep_values(cfg, sweep), pf)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", sweep, trial)
    if sweep == "beta":
        tb, qr = v, (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    else:
        tb, qr = cfg.Q_SWEEP_BETA, (v, v)
    rows = []
    traj, rt, k = run_upfront(G, cfg, tb, qr, trial_seed, sweep, v)
    rows.append(MC.metrics_row(sweep, v, "imm_upfront", trial, traj, go, gs, rt, n_seeds=k))
    for variant, algo in (("reseed", "imm_reseed"), ("reseed_maintain", "imm_reseed_maintain")):
        traj, rt = MC.run_imm_reseed_forward(G, cfg, tb, qr, trial_seed, sweep, v, variant)
        rows.append(MC.metrics_row(sweep, v, algo, trial, traj, go, gs, rt))
    return name, rows


def main(names):
    t0 = time.time()
    for name in names:
        cfg = TARGETS[name]
        jobs = []
        for sweep in ("beta", "q"):
            for v in _sweep_values(cfg, sweep):
                for t in range(cfg.N_TRIALS):
                    jobs.append((name, sweep, t, float(v)))
        out = []
        with mp.Pool(4) as pool:
            for i, (_, rows) in enumerate(pool.imap_unordered(job_fn, jobs, chunksize=1)):
                out.extend(rows)
                if (i + 1) % 20 == 0:
                    print(f"  [{name}] {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        out.sort(key=lambda r: (r["sweep"], float(r["param"]), r["trial"], ALGOS.index(r["algorithm"])))
        path = os.path.join(RESULTS_DIR, name, "budget_matched.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"[{name}] wrote {path} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_TARGETS)
