"""Mean-field accuracy diagnostic on the main 120-node benchmark.

Compares the OLD and CORRECTED mean-field one-step maps against Monte Carlo,
using TRUE parameters (p_minus = beta * p_plus, q = true q) so that the error
measured is approximation error only, not estimation error.

With A_v(m) = prod_u (1 - p_plus[u,v] m_u) and D_v(m) = prod_u (1 - beta p_plus[u,v] m_u):
  OLD:       F_old(m)_v = m_v (1-q_v) D_v + (1-m_v)(1-A_v)
  CORRECTED: F_new(m)_v = 1 - A_v + m_v (1-q_v) D_v A_v

(a) one-step: a random 0/1 state (each node active w.p. 0.4), MC over
    simulate_step with all-NONE actions (20000 draws).
(b) multi-step: 20 random nodes active initially, MC over 4000 ten-round
    uncontrolled trajectories; mean-field marginals iterated from the same state.

Outputs (experiments/results_multigraph/diagnostics/):
  meanfield_accuracy_onestep.csv
  meanfield_accuracy_multistep.csv

Run: python experiments/run_meanfield_accuracy.py
     (--smoke for a tiny check, --out-dir DIR to redirect output)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import multigraph_common as MC  # noqa: E402
from run_main_study_fullbudget import CONFIG  # noqa: E402
from im_lab.actions import Action  # noqa: E402
from im_lab.simulator import (  # noqa: E402
    initial_state,
    simulate,
    simulate_step,
    true_params_from_graph,
)

DEFAULT_OUT = os.path.join(HERE, "results_multigraph", "diagnostics")
TRIALS = (0, 1, 2)
BETAS = (0.0, 0.3, 0.7)
P_ACTIVE = 0.4
N_ONESTEP = 20000
N_MULTI = 4000
T_MULTI = 10
N_INIT = 20


class ArrayGraph:
    """Node/edge index arrays so the mean-field maps can be evaluated in numpy."""

    def __init__(self, G):
        self.nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(self.nodes)}
        self.n = len(self.nodes)
        self.edges = list(G.edges())
        self.src = np.array([idx[u] for u, _ in self.edges], dtype=np.intp)
        self.dst = np.array([idx[v] for _, v in self.edges], dtype=np.intp)

    def state_vec(self, state):
        return np.array([1.0 if state[v] else 0.0 for v in self.nodes])

    def edge_vec(self, d):
        return np.array([float(d[e]) for e in self.edges], dtype=float)

    def node_vec(self, d):
        return np.array([float(d[v]) for v in self.nodes], dtype=float)

    def products(self, m, pp, pm):
        """A_v(m) = prod_u (1 - pp_uv m_u) and D_v(m) = prod_u (1 - pm_uv m_u)."""
        A = np.ones(self.n)
        D = np.ones(self.n)
        np.multiply.at(A, self.dst, 1.0 - pp * m[self.src])
        np.multiply.at(D, self.dst, 1.0 - pm * m[self.src])
        return A, D


def f_old(ag, m, pp, pm, q):
    A, D = ag.products(m, pp, pm)
    return m * (1.0 - q) * D + (1.0 - m) * (1.0 - A)


def f_new(ag, m, pp, pm, q):
    A, D = ag.products(m, pp, pm)
    return 1.0 - A + m * (1.0 - q) * D * A


def build_trial_model(trial):
    G = CONFIG.build_graph()
    trial_seed = MC.context_seed(CONFIG.name, "trial_seed", "beta", trial)
    MC._assign_params(G, CONFIG, (CONFIG.BETA_SWEEP_Q, CONFIG.BETA_SWEEP_Q), trial_seed)
    p_plus, q = true_params_from_graph(G)
    ag = ArrayGraph(G)
    return G, ag, p_plus, q, ag.edge_vec(p_plus), ag.node_vec(q)


def onestep_rows(trial, G, ag, p_plus, q, pp_vec, q_vec, n_samples):
    rng_state = np.random.default_rng(MC.context_seed(CONFIG.name, "meanfield_onestep_state", trial))
    m_vec = (rng_state.random(ag.n) < P_ACTIVE).astype(float)
    state = {v: bool(m_vec[i] > 0.5) for i, v in enumerate(ag.nodes)}
    active_mask = m_vec > 0.5
    none = {v: Action.NONE for v in ag.nodes}

    rows = []
    for beta in BETAS:
        pm_vec = beta * pp_vec
        rng = np.random.default_rng(MC.context_seed(CONFIG.name, "meanfield_onestep_mc", trial, beta))
        counts = np.zeros(ag.n)
        for _ in range(n_samples):
            new_state, _obs = simulate_step(G, state, p_plus, q, beta, none, rng)
            counts += ag.state_vec(new_state)
        emp = counts / n_samples
        se = np.sqrt(emp * (1.0 - emp) / n_samples)
        fo = f_old(ag, m_vec, pp_vec, pm_vec, q_vec)
        fn = f_new(ag, m_vec, pp_vec, pm_vec, q_vec)
        for scope, mask in (("all", np.ones(ag.n, dtype=bool)), ("active", active_mask)):
            eo = np.abs(fo - emp)[mask]
            en = np.abs(fn - emp)[mask]
            rows.append({
                "trial": trial, "beta": beta, "scope": scope, "n_nodes": int(mask.sum()),
                "mean_abs_err_old": float(eo.mean()), "max_abs_err_old": float(eo.max()),
                "mean_abs_err_new": float(en.mean()), "max_abs_err_new": float(en.max()),
                "mc_noise_floor_mean": float(se[mask].mean()),
            })
    return rows


def multistep_rows(trial, G, ag, p_plus, q, pp_vec, q_vec, n_traj, T):
    rng0 = np.random.default_rng(MC.context_seed(CONFIG.name, "meanfield_multistep_init", trial))
    init_idx = rng0.choice(ag.n, size=N_INIT, replace=False)
    init = initial_state(G, [ag.nodes[i] for i in init_idx])
    m0 = ag.state_vec(init)
    none_seq = [{v: Action.NONE for v in ag.nodes}] * T

    rows = []
    for beta in BETAS:
        pm_vec = beta * pp_vec
        rng = np.random.default_rng(MC.context_seed(CONFIG.name, "meanfield_multistep_mc", trial, beta))
        mc_marg = np.zeros((T, ag.n))
        for _ in range(n_traj):
            traj, _obs = simulate(G, init, p_plus, q, beta, none_seq, rng)
            for t in range(T):
                mc_marg[t] += ag.state_vec(traj[t + 1])
        mc_marg /= n_traj

        mo = m0.copy()
        mn = m0.copy()
        for t in range(T):
            mo = f_old(ag, mo, pp_vec, pm_vec, q_vec)
            mn = f_new(ag, mn, pp_vec, pm_vec, q_vec)
            emp = mc_marg[t]
            mc_count = float(emp.sum())
            pred_o = float(mo.sum())
            pred_n = float(mn.sum())
            rows.append({
                "trial": trial, "beta": beta, "t": t + 1,
                "mae_old": float(np.mean(np.abs(mo - emp))),
                "mae_new": float(np.mean(np.abs(mn - emp))),
                "mc_count": mc_count,
                "pred_count_old": pred_o,
                "pred_count_new": pred_n,
                "count_abs_err_old": abs(pred_o - mc_count),
                "count_abs_err_new": abs(pred_n - mc_count),
                "count_rel_err_old_pct": 100.0 * abs(pred_o - mc_count) / mc_count,
                "count_rel_err_new_pct": 100.0 * abs(pred_n - mc_count) / mc_count,
            })
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _mean(rows, **filt):
    sel = [r for r in rows if all(r[k] == v for k, v in filt.items())]
    return {k: float(np.mean([r[k] for r in sel])) for k in sel[0] if isinstance(sel[0][k], float)}


def print_summary(onestep, multistep):
    print("\n=== One-step error vs MC (mean over trials) ===")
    print(f"{'beta':>5} {'scope':>7} {'MAE old':>9} {'MAE new':>9} {'max old':>9} {'max new':>9} {'MC floor':>9}")
    for beta in BETAS:
        for scope in ("all", "active"):
            m = _mean(onestep, beta=beta, scope=scope)
            print(f"{beta:>5} {scope:>7} {m['mean_abs_err_old']:9.5f} {m['mean_abs_err_new']:9.5f} "
                  f"{m['max_abs_err_old']:9.5f} {m['max_abs_err_new']:9.5f} {m['mc_noise_floor_mean']:9.5f}")

    print("\n=== Multi-step forecast error vs MC (mean over trials) ===")
    print(f"{'beta':>5} {'t':>3} {'MAE old':>9} {'MAE new':>9} {'MC count':>9} {'cnt old':>9} {'cnt new':>9} "
          f"{'rel% old':>9} {'rel% new':>9}")
    for beta in BETAS:
        for t in (1, 5, 10):
            if not any(r["t"] == t for r in multistep):
                continue
            m = _mean(multistep, beta=beta, t=t)
            print(f"{beta:>5} {t:>3} {m['mae_old']:9.5f} {m['mae_new']:9.5f} {m['mc_count']:9.2f} "
                  f"{m['pred_count_old']:9.2f} {m['pred_count_new']:9.2f} "
                  f"{m['count_rel_err_old_pct']:9.2f} {m['count_rel_err_new_pct']:9.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny run for testing")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    args = parser.parse_args()

    trials = (0,) if args.smoke else TRIALS
    n_one = 200 if args.smoke else N_ONESTEP
    n_multi = 50 if args.smoke else N_MULTI
    T = T_MULTI
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    onestep, multistep = [], []
    for trial in trials:
        G, ag, p_plus, q, pp_vec, q_vec = build_trial_model(trial)
        print(f"trial {trial}: n={ag.n} edges={len(ag.edges)} ({time.time() - t0:.1f}s)", flush=True)
        onestep.extend(onestep_rows(trial, G, ag, p_plus, q, pp_vec, q_vec, n_one))
        multistep.extend(multistep_rows(trial, G, ag, p_plus, q, pp_vec, q_vec, n_multi, T))
        print(f"  trial {trial} done ({time.time() - t0:.1f}s)", flush=True)

    write_csv(onestep, os.path.join(args.out_dir, "meanfield_accuracy_onestep.csv"))
    write_csv(multistep, os.path.join(args.out_dir, "meanfield_accuracy_multistep.csv"))
    print_summary(onestep, multistep)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
