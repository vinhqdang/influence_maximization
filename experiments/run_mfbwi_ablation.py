"""MF-BWI-Fair ablation on the main 120-node benchmark.

Replicates MC.run_mfbwi_forward exactly (same trial seeds, same run seeds, same
T+1 rounds with the first round dropped), but calls im_lab.mf_bwi_fair.run_mf_bwi_fair
directly so that variant kwargs can be passed through:

  transient        : default kwargs
  stationary       : field_mode="stationary"
  current          : field_mode="current"
  transient_nofill : fill_leftover=False

Sweeps: beta (all CONFIG.BETA_VALUES, q = BETA_SWEEP_Q) and q (all CONFIG.Q_VALUES,
beta = Q_SWEEP_BETA), 15 trials, alpha_fair = CONFIG.DEFAULT_ALPHA_FAIR.

Outputs (experiments/results_multigraph/diagnostics/):
  mfbwi_ablation.csv   sweep,param,variant,trial,time_avg_spread,min_group_reach,runtime_s

Run: python experiments/run_mfbwi_ablation.py
     (--smoke for a tiny check, --out-dir DIR to redirect output)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import multigraph_common as MC  # noqa: E402
from run_main_study_fullbudget import CONFIG  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import run_mf_bwi_fair  # noqa: E402

DEFAULT_OUT = os.path.join(HERE, "results_multigraph", "diagnostics")
VARIANTS = {
    "transient": {"field_mode": "transient"},
    "stationary": {"field_mode": "stationary"},
    "current": {"field_mode": "current"},
    "transient_nofill": {"fill_leftover": False},
}
T_CRIT_15 = 2.145  # two-sided 95% t critical value, n = 15


def run_variant(G, config, true_beta, alpha_fair, q_range, trial_seed, sweep, param, variant_kwargs):
    """Mirror of MC.run_mfbwi_forward with extra policy kwargs."""
    MC._assign_params(G, config, q_range=q_range, trial_seed=trial_seed)
    t0 = time.perf_counter()
    result = run_mf_bwi_fair(
        G, true_beta=true_beta, T=config.T + 1, budget=config.B, alpha_fair=alpha_fair,
        seed=MC.context_seed(config.name, "mfbwi_forward", sweep, param, trial_seed),
        **variant_kwargs,
    )
    runtime = time.perf_counter() - t0
    return result["trajectory"][1:], runtime


def sweep_cells(config):
    """(sweep, param, true_beta, q_range) for every swept value, as in run_main_study."""
    cells = []
    for v in config.BETA_VALUES:
        cells.append(("beta", v, v, (config.BETA_SWEEP_Q, config.BETA_SWEEP_Q)))
    for v in config.Q_VALUES:
        cells.append(("q", v, config.Q_SWEEP_BETA, (v, v)))
    return cells


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="2 trials, 1 value per sweep")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    args = parser.parse_args()

    config = CONFIG
    n_trials = 2 if args.smoke else config.N_TRIALS
    cells = sweep_cells(config)
    if args.smoke:
        cells = [cells[0], cells[-1]]
    os.makedirs(args.out_dir, exist_ok=True)

    G = config.build_graph()
    group_of = graphs.group_of_map(G)
    group_sizes = graphs.group_sizes(G)

    rows = []
    t0 = time.time()
    for sweep, v, true_beta, q_range in cells:
        for trial in range(n_trials):
            trial_seed = MC.context_seed(config.name, "trial_seed", sweep, trial)
            for variant, kwargs in VARIANTS.items():
                traj, rt = run_variant(G, config, true_beta, config.DEFAULT_ALPHA_FAIR, q_range,
                                       trial_seed, sweep, v, kwargs)
                m = MC.metrics_row(sweep, v, variant, trial, traj, group_of, group_sizes, rt)
                rows.append({
                    "sweep": sweep, "param": v, "variant": variant, "trial": trial,
                    "time_avg_spread": m["time_avg_spread"],
                    "min_group_reach": m["min_group_reach"],
                    "runtime_s": rt,
                })
        print(f"[{sweep}={v}] done at {time.time() - t0:.1f}s", flush=True)

    out_path = os.path.join(args.out_dir, "mfbwi_ablation.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Summary table: mean spread and 95% CI half-width per (sweep, param, variant).
    groups = defaultdict(list)
    for r in rows:
        groups[(r["sweep"], r["param"], r["variant"])].append(r["time_avg_spread"])
    print(f"\n=== time_avg_spread: mean +/- 95% CI half-width (n={n_trials}) ===")
    print(f"{'sweep':>5} {'param':>6} " + " ".join(f"{name:>22}" for name in VARIANTS))
    for sweep, v, _tb, _qr in cells:
        line = f"{sweep:>5} {v:>6} "
        for variant in VARIANTS:
            vals = np.array(groups[(sweep, v, variant)])
            half = T_CRIT_15 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else float("nan")
            line += f"{vals.mean():>14.3f} +/-{half:6.3f} "
        print(line)

    print("\n=== Per-variant average over each sweep (mean of all rows) ===")
    for sweep in ("beta", "q"):
        for variant in VARIANTS:
            vals = np.array([r["time_avg_spread"] for r in rows if r["sweep"] == sweep and r["variant"] == variant])
            if len(vals) == 0:
                continue
            print(f"  sweep={sweep:<5} variant={variant:<18} mean spread={vals.mean():8.3f}  (n={len(vals)})")
    print(f"\nTotal runtime: {time.time() - t0:.1f}s  -> {out_path}")


if __name__ == "__main__":
    main()
