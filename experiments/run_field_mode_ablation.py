#!/usr/bin/env python3
"""Belief-field ablation for MF-BWI-Fair on every experiment target.

For each target graph used in the paper and for the beta and q sweeps, run
MF-BWI-Fair with each of the three belief fields

    current     observed neighbour state (default)
    transient   discount-weighted mean-field forecast from the observed state
    stationary  mean-field fixed point

using exactly the trial seeds of the main drivers (multigraph_common), so the
"current" rows coincide with the mf_bwi_fair rows of the sweep CSVs. The
repeated-greedy rows of the sweep CSVs are joined in for reference.

The field choice was made on the main benchmark (main_study_fullbudget) and on
real_facebook_3437_fullbudget; the remaining targets are out-of-sample checks.

Output: experiments/results_multigraph/diagnostics/field_mode_ablation.csv
        (one row per target, sweep, param, trial, field_mode) and
        field_mode_ablation_summary.csv (means and 95% CIs per cell).

Run with: python3 experiments/run_field_mode_ablation.py
"""

from __future__ import annotations

import csv
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import networkx

assert networkx.__version__ == "3.6", (
    f"networkx must be 3.6 to reproduce stored graphs, got {networkx.__version__}")

import multigraph_common as MC  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import run_mf_bwi_fair  # noqa: E402
from rerun_mfbwi_rows import TARGETS, RESULTS_DIR, SWEEPS, _match_value, _sweep_values  # noqa: E402

MODES = ("current", "transient", "stationary")
SELECTION_TARGETS = ("main_study_fullbudget", "real_facebook_3437_fullbudget")
OUT_DIR = os.path.join(RESULTS_DIR, "diagnostics")
OUT_CSV = os.path.join(OUT_DIR, "field_mode_ablation.csv")
SUMMARY_CSV = os.path.join(OUT_DIR, "field_mode_ablation_summary.csv")

_G_CACHE: dict = {}


def _items(name, sweep):
    """Unique (trial, param) pairs of the mf_bwi_fair rows in the sweep CSV."""
    path = os.path.join(RESULTS_DIR, name, SWEEPS[sweep]["file"])
    seen, out = set(), []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["algorithm"] != "mf_bwi_fair":
                continue
            key = (int(r["trial"]), float(r["param"]))
            if key not in seen:
                seen.add(key)
                out.append(key)
    return out


def run_job(job):
    name, sweep, trial, pf = job
    cfg = TARGETS[name]
    if name not in _G_CACHE:
        _G_CACHE[name] = cfg.build_graph()
    G = _G_CACHE[name]
    group_of, group_sizes = graphs.group_of_map(G), graphs.group_sizes(G)
    v = _match_value(_sweep_values(cfg, sweep), pf)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", sweep, trial)
    if sweep == "beta":
        true_beta, q_range = v, (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    else:
        true_beta, q_range = cfg.Q_SWEEP_BETA, (v, v)
    rows = []
    for mode in MODES:
        MC._assign_params(G, cfg, q_range=q_range, trial_seed=trial_seed)
        t0 = time.perf_counter()
        res = run_mf_bwi_fair(
            G, true_beta=true_beta, T=cfg.T + 1, budget=cfg.B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR,
            seed=MC.context_seed(cfg.name, "mfbwi_forward", sweep, v, trial_seed),
            field_mode=mode,
        )
        rt = time.perf_counter() - t0
        m = MC.metrics_row(sweep, v, "mf_bwi_fair", trial, res["trajectory"][1:], group_of, group_sizes, rt)
        rows.append({"target": name, "sweep": sweep, "param": pf, "trial": trial, "field_mode": mode,
                     "time_avg_spread": m["time_avg_spread"], "min_group_reach": m["min_group_reach"],
                     "runtime_s": rt})
    return rows


def _rg_means():
    out = {}
    for name in TARGETS:
        for sweep in ("beta", "q"):
            acc = defaultdict(list)
            with open(os.path.join(RESULTS_DIR, name, SWEEPS[sweep]["file"]), newline="") as f:
                for r in csv.DictReader(f):
                    if r["algorithm"] == "repeated_greedy":
                        acc[float(r["param"])].append(float(r["time_avg_spread"]))
            for p, xs in acc.items():
                out[(name, sweep, p)] = sum(xs) / len(xs)
    return out


def _ci(xs):
    n = len(xs)
    mu = sum(xs) / n
    if n < 2:
        return mu, 0.0
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    # two-sided 95% t quantiles for the trial counts used here
    t = {4: 3.182, 5: 2.776, 6: 2.571, 10: 2.262, 15: 2.145, 20: 2.093, 30: 2.045}.get(n, 1.96)
    return mu, t * sd / math.sqrt(n)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = [(name, sweep, t, p) for name in TARGETS for sweep in ("beta", "q") for (t, p) in _items(name, sweep)]
    print(f"{len(jobs)} jobs x {len(MODES)} modes", flush=True)
    t0 = time.time()
    rows = []
    with mp.Pool(4) as pool:
        for i, rs in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1)):
            rows.extend(rs)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["target"], r["sweep"], r["param"], r["trial"], MODES.index(r["field_mode"])))
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    print(f"done in {time.time() - t0:.0f}s -> {OUT_CSV}, {SUMMARY_CSV}", flush=True)


def _read_rows():
    with open(OUT_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["param"] = float(r["param"]); r["trial"] = int(r["trial"])
        r["time_avg_spread"] = float(r["time_avg_spread"]); r["min_group_reach"] = float(r["min_group_reach"])
    return rows


def summarize(rows):
    """Write SUMMARY_CSV; gaps are relative to the current repeated_greedy rows
    of the sweep CSVs (lookahead 2, 16 CRN samples per round)."""
    rg = _rg_means()
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[(r["target"], r["sweep"], r["param"])][r["field_mode"]].append(r)
    summ = []
    for (name, sweep, p), by_mode in sorted(cells.items()):
        rec = {"target": name, "selection_set": name in SELECTION_TARGETS, "sweep": sweep, "param": p,
               "n_trials": len(by_mode["current"]), "rg_spread": round(rg[(name, sweep, p)], 3)}
        for mode in MODES:
            mu, ci = _ci([r["time_avg_spread"] for r in by_mode[mode]])
            mr, _ = _ci([r["min_group_reach"] for r in by_mode[mode]])
            rec[f"{mode}_spread"] = round(mu, 3)
            rec[f"{mode}_ci"] = round(ci, 3)
            rec[f"{mode}_minreach"] = round(mr, 4)
            rec[f"{mode}_gap_vs_rg_pct"] = round(100 * (mu / rg[(name, sweep, p)] - 1), 2)
        summ.append(rec)
    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)


if __name__ == "__main__":
    import sys
    if "--summarize-only" in sys.argv:
        summarize(_read_rows())
    else:
        main()
