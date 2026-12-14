"""Per-instance certificate of the sandwich theorem on the main 120-node benchmark.

Per trial (parameters assigned as in the beta sweep, q = BETA_SWEEP_Q):
  f_beta(S) = E[sum_{t=1}^{T} |A_t|] with A_0 = S, under the beta-process with true q.
  U(S)      = f_0(S)
  L(S)      = beta=0 process with inflated recovery
              q'_v = 1 - (1 - q_v)(1 - delta_v),  delta_v = 1 - prod_{u in N_in(v)} (1 - beta p_plus[u,v])
  S_U       = lazy-greedy (CELF) maximiser of a Monte Carlo estimate of U with |S| <= K,
              300 simulations per evaluation, common random numbers (fixed seed per call).
              Computed once per trial (independent of beta).
  For each beta in BETA_VALUES: U(S_U), f_beta(S_U), L(S_U) with 3000 simulations each.

Reported per (trial, beta):
  rho_hat      = f_beta(S_U) / U(S_U)
  certificate  = rho_hat * (1 - 1/e)
  L_over_U     = L(S_U) / U(S_U)
  delta_max    = max_v delta_v
  prop1_bound  = (1 - delta_max)^T
  beta_Delta_in= beta * Delta_in, Delta_in = max_v sum_{u} p_plus[u,v]
  old_bound    = (1 - beta * Delta_in)^T

Outputs (experiments/results_multigraph/diagnostics/sandwich_certificate.csv).
Uses up to 2 worker processes (one trial per worker).

Run: python experiments/run_sandwich_certificate.py
     (--smoke for a tiny check, --out-dir DIR to redirect output)
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import multigraph_common as MC  # noqa: E402
from run_main_study_fullbudget import CONFIG  # noqa: E402
from im_lab.actions import Action  # noqa: E402
from im_lab.simulator import (  # noqa: E402
    count_active,
    initial_state,
    simulate,
    true_params_from_graph,
)

DEFAULT_OUT = os.path.join(HERE, "results_multigraph", "diagnostics")
TRIALS = (0, 1, 2)
N_SIMS_GREEDY = 300
N_SIMS_EVAL = 3000
K = CONFIG.K
T = CONFIG.T
E_INV_FACTOR = 1.0 - 1.0 / math.e


def _estimate_spread(G, S, p_plus, q, beta, T_rounds, n_sims, seed):
    """Mean of sum_{t=1}^{T} |A_t| over n_sims runs from seed set S (fixed seed: CRN)."""
    if not S:
        return 0.0
    rng = np.random.default_rng(seed)
    none_seq = [{v: Action.NONE for v in G.nodes()}] * T_rounds
    init = initial_state(G, S)
    total = 0.0
    for _ in range(n_sims):
        traj, _obs = simulate(G, init, p_plus, q, beta, none_seq, rng)
        total += sum(count_active(s) for s in traj[1:])
    return total / n_sims


def celf_max_U(G, p_plus, q, k, n_sims, seed):
    """Lazy greedy (CELF) on the MC estimate of U(S) = f_0(S), common random numbers."""
    def U(S):
        return _estimate_spread(G, S, p_plus, q, 0.0, T, n_sims, seed)

    nodes = list(G.nodes())
    S: list = []
    cur_val = 0.0
    heap = [(-U([v]), v, 0) for v in nodes]
    heapq.heapify(heap)
    n_evals = len(nodes)
    while len(S) < k and heap:
        neg_gain, v, stamp = heapq.heappop(heap)
        if stamp == len(S):
            S.append(v)
            cur_val = U(S)
            n_evals += 1
        else:
            new_gain = U(S + [v]) - cur_val
            n_evals += 1
            heapq.heappush(heap, (-new_gain, v, len(S)))
    return S, cur_val, n_evals


def delta_and_qprime(G, p_plus, q, beta):
    delta = {}
    for v in G.nodes():
        prod = 1.0
        for u in G.predecessors(v):
            prod *= (1.0 - beta * p_plus[(u, v)])
        delta[v] = 1.0 - prod
    q_prime = {v: 1.0 - (1.0 - q[v]) * (1.0 - delta[v]) for v in G.nodes()}
    return delta, q_prime


def run_trial(trial, n_sims_greedy, n_sims_eval, k, T_rounds):
    t0 = time.time()
    G = CONFIG.build_graph()
    trial_seed = MC.context_seed(CONFIG.name, "trial_seed", "beta", trial)
    MC._assign_params(G, CONFIG, (CONFIG.BETA_SWEEP_Q, CONFIG.BETA_SWEEP_Q), trial_seed)
    p_plus, q = true_params_from_graph(G)

    greedy_seed = MC.context_seed(CONFIG.name, "sandwich_greedy", trial)
    S_U, U_greedy, n_evals = celf_max_U(G, p_plus, q, k, n_sims_greedy, greedy_seed)
    print(f"[trial {trial}] S_U chosen ({len(S_U)} nodes, {n_evals} evals, "
          f"greedy U={U_greedy:.2f}) at {time.time() - t0:.1f}s", flush=True)

    # One common seed for all evaluations of this trial (common random numbers):
    # the beta=0 ratios are then exactly 1 and the ratios across beta are less noisy.
    eval_seed = MC.context_seed(CONFIG.name, "sandwich_eval", trial)
    U_val = _estimate_spread(G, S_U, p_plus, q, 0.0, T_rounds, n_sims_eval, eval_seed)
    Delta_in = max(sum(p_plus[(u, v)] for u in G.predecessors(v)) for v in G.nodes())

    rows = []
    for beta in CONFIG.BETA_VALUES:
        f_val = _estimate_spread(G, S_U, p_plus, q, beta, T_rounds, n_sims_eval, eval_seed)
        delta, q_prime = delta_and_qprime(G, p_plus, q, beta)
        L_val = _estimate_spread(G, S_U, p_plus, q_prime, 0.0, T_rounds, n_sims_eval, eval_seed)
        delta_max = max(delta.values())
        rho_hat = f_val / U_val
        rows.append({
            "trial": trial,
            "beta": beta,
            "rho_hat": rho_hat,
            "certificate": rho_hat * E_INV_FACTOR,
            "L_over_U": L_val / U_val,
            "delta_max": delta_max,
            "prop1_bound": (1.0 - delta_max) ** T_rounds,
            "beta_Delta_in": beta * Delta_in,
            "old_bound": (1.0 - beta * Delta_in) ** T_rounds,
        })
        print(f"[trial {trial}] beta={beta}: rho_hat={rho_hat:.4f} L/U={L_val / U_val:.4f} "
              f"delta_max={delta_max:.4f}", flush=True)
    print(f"[trial {trial}] done at {time.time() - t0:.1f}s", flush=True)
    return rows


def _worker(args):
    trial, n_sims_greedy, n_sims_eval, k, T_rounds = args
    return run_trial(trial, n_sims_greedy, n_sims_eval, k, T_rounds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny run for testing")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.smoke:
        trials = (0,)
        n_g, n_e, k, T_rounds = 5, 20, 3, T
    else:
        trials = TRIALS
        n_g, n_e, k, T_rounds = N_SIMS_GREEDY, N_SIMS_EVAL, K, T
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    jobs = [(trial, n_g, n_e, k, T_rounds) for trial in trials]
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        for trial_rows in ex.map(_worker, jobs):
            rows.extend(trial_rows)

    out_path = os.path.join(args.out_dir, "sandwich_certificate.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Mean over trials per beta ===")
    print(f"{'beta':>5} {'rho_hat':>8} {'certif.':>8} {'L/U':>8} {'delta_max':>10} "
          f"{'prop1':>9} {'beta*D_in':>10} {'old_bound':>10}")
    for beta in CONFIG.BETA_VALUES:
        sub = [r for r in rows if r["beta"] == beta]
        m = {key: np.mean([r[key] for r in sub]) for key in sub[0] if key not in ("trial", "beta")}
        print(f"{beta:>5} {m['rho_hat']:8.4f} {m['certificate']:8.4f} {m['L_over_U']:8.4f} "
              f"{m['delta_max']:10.4f} {m['prop1_bound']:9.4g} {m['beta_Delta_in']:10.4f} {m['old_bound']:10.4g}")
    print(f"\nTotal runtime: {time.time() - t0:.1f}s  -> {out_path}")


if __name__ == "__main__":
    main()
