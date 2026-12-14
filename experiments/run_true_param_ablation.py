"""True-parameter ablation of MF-BWI-Fair on the real_facebook_3437_fullbudget graph.

Two variants at each operating point:
  bayesian    : the standard policy (Beta-Bernoulli tracker drives the posterior means)
  true_params : same policy, but posterior means are pinned to the simulator's true
                parameters (p_plus_hat = true p_plus, p_minus_hat = beta * true p_plus,
                q_hat = true q)

Operating points (graph config from run_real_facebook_multi_fullbudget.make_config):
  beta sweep: beta in {0.0, 0.3, 0.7}, q = BETA_SWEEP_Q
  q sweep:    q in {0.0, 0.2, 0.4},    beta = Q_SWEEP_BETA
  trials 0..4

Seeds are exactly those MC.run_mfbwi_forward would use for each (sweep, param, trial).
The T+1-round loop mirrors im_lab.mf_bwi_fair.run_mf_bwi_fair, and the first round is
dropped before time_avg_spread, as MC.run_mfbwi_forward does.

Also reads the repeated_greedy rows for the same (sweep, param, trial) from
experiments/results_multigraph/real_facebook_3437_fullbudget/{beta,q}_sweep.csv (read only)
to report the mean percentage gap (mf - rg)/rg and the paired difference
(true_params - bayesian) with a 95% CI (t = 2.045, n = 30).

Outputs (experiments/results_multigraph/diagnostics/):
  true_param_ablation.csv   sweep,param,variant,trial,time_avg_spread

Run: python experiments/run_true_param_ablation.py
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
import run_real_facebook_multi_fullbudget as RF  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair, run_mf_bwi_fair  # noqa: E402
from im_lab.simulator import simulate_step, true_params_from_graph  # noqa: E402

DEFAULT_OUT = os.path.join(HERE, "results_multigraph", "diagnostics")
RG_DIR = os.path.join(HERE, "results_multigraph", "real_facebook_3437_fullbudget")
BETA_PARAMS = (0.0, 0.3, 0.7)
Q_PARAMS = (0.0, 0.2, 0.4)
N_TRIALS = 5
T_CRIT_30 = 2.045


class TruePolicy(MFBWIFair):
    """MFBWIFair whose posterior means are pinned to the simulator's true parameters."""

    def __init__(self, G, true_pp, true_q, true_beta, **kwargs):
        super().__init__(G, **kwargs)
        self._true_pp = dict(true_pp)
        self._true_q = dict(true_q)
        self._true_beta = float(true_beta)

    def posterior_means(self):
        pp = dict(self._true_pp)
        pm = {e: self._true_beta * p for e, p in self._true_pp.items()}
        q = dict(self._true_q)
        return pp, pm, q


def run_policy_loop(G, policy, true_beta, T, seed):
    """Mirror of run_mf_bwi_fair's loop for an arbitrary policy object. Returns T+1 states."""
    rng = np.random.default_rng(seed)
    p_plus_true, q_true = true_params_from_graph(G)
    state = {v: False for v in G.nodes()}
    trajectory = [state]
    for _t in range(T):
        actions = policy.choose_actions(state, rng)
        new_state, observations = simulate_step(G, state, p_plus_true, q_true, true_beta, actions, rng)
        policy.observe(observations)
        policy.update_group_reach(new_state)
        trajectory.append(new_state)
        state = new_state
    return trajectory


def run_item(G, config, sweep, param, true_beta, q_range, trial, variant):
    trial_seed = MC.context_seed(config.name, "trial_seed", sweep, trial)
    MC._assign_params(G, config, q_range=q_range, trial_seed=trial_seed)
    run_seed = MC.context_seed(config.name, "mfbwi_forward", sweep, param, trial_seed)
    t0 = time.perf_counter()
    if variant == "bayesian":
        policy = MFBWIFair(G, budget=config.B, alpha_fair=config.DEFAULT_ALPHA_FAIR)
    else:
        p_true, q_true = true_params_from_graph(G)
        policy = TruePolicy(G, p_true, q_true, true_beta,
                            budget=config.B, alpha_fair=config.DEFAULT_ALPHA_FAIR)
    traj = run_policy_loop(G, policy, true_beta, config.T + 1, run_seed)
    traj = traj[1:]  # as MC.run_mfbwi_forward
    _ = time.perf_counter() - t0
    return MC.time_avg_spread(traj)


def load_rg(sweep):
    """repeated_greedy time_avg_spread keyed by (param, trial) from the existing CSV (read only)."""
    path = os.path.join(RG_DIR, f"{sweep}_sweep.csv")
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["algorithm"] == "repeated_greedy" and r["sweep"] == sweep:
                out[(round(float(r["param"]), 6), int(r["trial"]))] = float(r["time_avg_spread"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="one trial, one param per sweep")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    args = parser.parse_args()

    spec = next(s for s in RF.GRAPHS if s["name"] == "real_facebook_3437_fullbudget")
    config = RF.make_config(spec)
    G = config.build_graph()
    print(f"=== {config.name} === nodes={G.number_of_nodes()} edges={G.number_of_edges()} "
          f"groups={graphs.group_sizes(G)}", flush=True)

    n_trials = 1 if args.smoke else N_TRIALS
    beta_params = BETA_PARAMS[:1] if args.smoke else BETA_PARAMS
    q_params = Q_PARAMS[:1] if args.smoke else Q_PARAMS
    os.makedirs(args.out_dir, exist_ok=True)

    cells = []
    for b in beta_params:
        cells.append(("beta", b, b, (config.BETA_SWEEP_Q, config.BETA_SWEEP_Q)))
    for qv in q_params:
        cells.append(("q", qv, config.Q_SWEEP_BETA, (qv, qv)))

    t0 = time.time()
    rows = []
    for sweep, param, true_beta, q_range in cells:
        for trial in range(n_trials):
            for variant in ("bayesian", "true_params"):
                spread = run_item(G, config, sweep, param, true_beta, q_range, trial, variant)
                rows.append({"sweep": sweep, "param": param, "variant": variant,
                             "trial": trial, "time_avg_spread": spread})
            print(f"  {sweep}={param} trial {trial} done at {time.time() - t0:.1f}s", flush=True)

    # Sanity check: the loop with the normal policy must reproduce run_mf_bwi_fair exactly.
    sweep, param, true_beta, q_range = cells[0]
    trial_seed = MC.context_seed(config.name, "trial_seed", sweep, 0)
    MC._assign_params(G, config, q_range=q_range, trial_seed=trial_seed)
    run_seed = MC.context_seed(config.name, "mfbwi_forward", sweep, param, trial_seed)
    ref = run_mf_bwi_fair(G, true_beta=true_beta, T=config.T + 1, budget=config.B,
                          alpha_fair=config.DEFAULT_ALPHA_FAIR, seed=run_seed)["trajectory"][1:]
    ref_spread = MC.time_avg_spread(ref)
    mine = [r for r in rows if r["sweep"] == sweep and r["param"] == param
            and r["trial"] == 0 and r["variant"] == "bayesian"][0]["time_avg_spread"]
    print(f"sanity: loop={mine:.6f} run_mf_bwi_fair={ref_spread:.6f} match={abs(mine - ref_spread) < 1e-9}",
          flush=True)

    out_path = os.path.join(args.out_dir, "true_param_ablation.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Per-item comparison against repeated_greedy.
    rg = {"beta": load_rg("beta"), "q": load_rg("q")}
    table = {}
    for r in rows:
        table[(r["sweep"], round(float(r["param"]), 6), r["trial"], r["variant"])] = r["time_avg_spread"]
    items = sorted({(r["sweep"], round(float(r["param"]), 6), r["trial"]) for r in rows})
    gap_b, gap_t, diffs = [], [], []
    missing = 0
    for sweep, param, trial in items:
        key = (param, trial)
        if key not in rg[sweep]:
            missing += 1
            continue
        base = rg[sweep][key]
        gb = 100.0 * (table[(sweep, param, trial, "bayesian")] - base) / base
        gt = 100.0 * (table[(sweep, param, trial, "true_params")] - base) / base
        gap_b.append(gb)
        gap_t.append(gt)
        diffs.append(gt - gb)

    print("\n=== Mean percentage gap vs repeated_greedy, (mf - rg)/rg ===")
    print(f"  n items = {len(gap_b)} (missing rg rows: {missing})")
    print(f"  bayesian    : {np.mean(gap_b):+.2f}%")
    print(f"  true_params : {np.mean(gap_t):+.2f}%")
    d = np.array(diffs)
    half = T_CRIT_30 * d.std(ddof=1) / np.sqrt(len(d))
    print(f"\n=== Paired difference (true_params - bayesian), percentage points ===")
    print(f"  mean = {d.mean():+.2f} pp, 95% CI [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] "
          f"(half-width {half:.2f}, n={len(d)})")

    print("\n=== time_avg_spread by operating point (mean over trials) ===")
    for sweep, param, _tb, _qr in cells:
        b = np.mean([table[(sweep, round(float(param), 6), t, "bayesian")] for t in range(n_trials)])
        tp = np.mean([table[(sweep, round(float(param), 6), t, "true_params")] for t in range(n_trials)])
        print(f"  {sweep}={param}: bayesian={b:8.3f}  true_params={tp:8.3f}")
    print(f"\nTotal runtime: {time.time() - t0:.1f}s  -> {out_path}")


if __name__ == "__main__":
    main()
