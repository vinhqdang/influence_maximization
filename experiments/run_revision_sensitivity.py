#!/usr/bin/env python3
"""E5: sensitivity of MF-BWI-Fair to the fairness floor and to the Beta prior (revision study).

Same graphs, beta grid, trials, seeds, budget, horizon and environment as E1
(run_revision_baselines.py): er, ws_r0.2, ws_r0.01, cm_g2.5 (n=500) and main (120 nodes),
beta in {0, 0.3}, q = 0.05, trials 0..3. The controllers run through
revision_common.controller_run, so each run uses the seed convention of the existing
harness. RG16 (the reference) is NOT re-run: its time_avg_spread is read from the stored
E1 rows (experiments/results_revision/baselines/jobs.csv) of the same (graph, beta, trial).

Settings
  (a) fairness floor: alpha_fair in {0.0 (E1 default), -8.0} x u_floor in {1e-2, 1e-3, 1e-4},
      Beta(1,1) prior. Policies: mf (spillover 0) and mf_s (spillover 1.0, exact).
  (b) prior: (alpha0, beta0) in {(1,1), (0.5,0.5), (1,9)}, alpha_fair = 0.0 and u_floor = 1e-3.
      Policies: mf and mf_s.

Units for the summary CI: a graph-trial pair (n = 5 graphs x 4 trials = 20). The two betas
of a pair are averaged first, so each unit is a mean of 2 jobs. The per-graph gap is the
mean over that graph's 8 jobs.

Outputs under experiments/results_revision/sensitivity/:
  checkpoint.jsonl         one record per (setting, graph, beta, trial) job
  jobs.csv                 one row per (setting, policy, graph, beta, trial)
  summary.csv              one row per (experiment, setting, policy)
  reproduction_check.csv   default-setting mf / mf_s rows vs. stored E1 rows (and mf vs. the
                           stored structural / main-study rows)

Run:
  python3 experiments/run_revision_sensitivity.py --smoke   # one job, er beta=0.3 trial 0
  python3 experiments/run_revision_sensitivity.py           # full E5 (2 workers)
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
import run_revision_baselines as RB  # noqa: E402  (graph builders, E1 stored-row paths)
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "sensitivity")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "sensitivity")
E1_JOBS = os.path.join(EXP_DIR, "results_revision", "baselines", "jobs.csv")
GRAPHS = RB.GRAPHS
BETAS = RB.BETAS
Q = RB.Q
N_TRIALS = RB.N_TRIALS
POLICIES = ("mf", "mf_s")
DEFAULT_ALPHA = 0.0
DEFAULT_FLOOR = 1e-3
DEFAULT_PRIOR = (1.0, 1.0)

# (experiment, setting label, alpha_fair, u_floor, alpha0, beta0)
SETTINGS = []
for _alpha in (DEFAULT_ALPHA, -8.0):
    for _floor in (1e-2, 1e-3, 1e-4):
        SETTINGS.append(("floor", f"alpha{_alpha:g}_floor{_floor:g}", _alpha, _floor, *DEFAULT_PRIOR))
for _a0, _b0 in ((1.0, 1.0), (0.5, 0.5), (1.0, 9.0)):
    SETTINGS.append(("prior", f"prior_a{_a0:g}_b{_b0:g}", DEFAULT_ALPHA, DEFAULT_FLOOR, _a0, _b0))
SETTING_BY_NAME = {s[1]: s for s in SETTINGS}

STRUCT_STORED = RB.STRUCT_STORED
MAIN_STORED = RB.MAIN_STORED


def make_policy(policy, G, budget, alpha, floor, a0, b0):
    kw = dict(budget=budget, alpha_fair=alpha, alpha0=a0, beta0=b0, u_floor=floor)
    if policy == "mf":
        return MFBWIFair(G, **kw)
    if policy == "mf_s":
        return MFBWIFair(G, spillover=1.0, spillover_mode="exact", **kw)
    raise ValueError(policy)


def job_fn(job):
    setting_name, name, beta, trial = job
    _exp, _label, alpha, floor, a0, b0 = SETTING_BY_NAME[setting_name]
    beta = float(beta)
    cfg, G = RB.get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for policy in POLICIES:
        traj, rt = RC.controller_run(
            G, cfg, beta, qr, trial_seed, "beta", beta,
            lambda p, q, pol=policy: make_policy(pol, G, cfg.B, alpha, floor, a0, b0),
        )
        row = MC.metrics_row("beta", beta, policy, trial, traj, go, gs, rt)
        row.update({"experiment": _exp, "setting": setting_name, "alpha_fair": alpha, "u_floor": floor,
                    "alpha0": a0, "beta0": b0, "graph": name, "beta": beta, "q": Q, "trial": trial,
                    "algorithm": policy})
        rows.append(row)
    return rows


def load_rg16_reference():
    """(graph, beta, trial) -> stored RG16 time_avg_spread from the E1 jobs file."""
    import csv
    ref = {}
    with open(E1_JOBS, newline="") as f:
        for r in csv.DictReader(f):
            if r["algorithm"] == "rg16":
                ref[(r["graph"], round(float(r["beta"]), 9), int(r["trial"]))] = float(r["time_avg_spread"])
    return ref


def reproduction_rows(rows):
    """Default-setting mf / mf_s rows vs. the stored E1 rows; mf also vs. the stored structural
    control / main study rows (beta sweep, algorithm mf_bwi_fair)."""
    import csv
    e1 = {}
    with open(E1_JOBS, newline="") as f:
        for r in csv.DictReader(f):
            if r["algorithm"] in POLICIES:
                e1[(r["graph"], r["algorithm"], round(float(r["beta"]), 9), int(r["trial"]))] = r
    out = []
    default_names = {f"alpha{DEFAULT_ALPHA:g}_floor{DEFAULT_FLOOR:g}", f"prior_a{1:g}_b{1:g}"}
    for r in rows:
        if r["setting"] not in default_names:
            continue
        s = e1.get((r["graph"], r["algorithm"], round(r["beta"], 9), int(r["trial"])))
        if s is None:
            continue
        d = max(abs(float(s["time_avg_spread"]) - r["time_avg_spread"]),
                abs(float(s["min_group_reach"]) - r["min_group_reach"]))
        out.append({"source": "E1 jobs.csv", "setting": r["setting"], "graph": r["graph"], "beta": r["beta"],
                    "trial": r["trial"], "algorithm": r["algorithm"],
                    "time_avg_spread": r["time_avg_spread"], "stored_time_avg_spread": float(s["time_avg_spread"]),
                    "max_abs_diff": d, "match_1e9": d <= 1e-9})
    # mf against the stored structural / main-study rows (same seeds, same controller)
    for r in rows:
        if r["setting"] != f"alpha{DEFAULT_ALPHA:g}_floor{DEFAULT_FLOOR:g}" or r["algorithm"] != "mf":
            continue
        path = MAIN_STORED if r["graph"] == "main" else STRUCT_STORED.format(g=r["graph"])
        if not os.path.exists(path):
            continue
        stored = RC.load_stored(path, sweep_col="sweep", sweep="beta")
        s = stored.get(("mf_bwi_fair", round(r["beta"], 9), int(r["trial"])))
        if s is None:
            continue
        d = max(abs(float(s["time_avg_spread"]) - r["time_avg_spread"]),
                abs(float(s["min_group_reach"]) - r["min_group_reach"]))
        out.append({"source": os.path.relpath(path, EXP_DIR), "setting": r["setting"], "graph": r["graph"],
                    "beta": r["beta"], "trial": r["trial"], "algorithm": "mf",
                    "time_avg_spread": r["time_avg_spread"],
                    "stored_time_avg_spread": float(s["time_avg_spread"]),
                    "max_abs_diff": d, "match_1e9": d <= 1e-9})
    return out


def summarise(rows, rg16):
    """One summary row per (experiment, setting, policy). Gap = 100*(X-RG16)/RG16 per job;
    the CI unit is the graph-trial pair (mean of its two betas)."""
    out = []
    for setting in SETTINGS:
        exp, label, alpha, floor, a0, b0 = setting
        for policy in POLICIES:
            sub = [r for r in rows if r["setting"] == label and r["algorithm"] == policy]
            if not sub:
                continue
            for r in sub:
                r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg16[(r["graph"], round(r["beta"], 9), int(r["trial"]))])
            pairs = {}
            for r in sub:
                pairs.setdefault((r["graph"], r["trial"]), []).append(r["gap_pct_vs_rg16"])
            units = [float(np.mean(v)) for v in pairs.values()]
            m, lo, hi = RC.t_interval(units)
            row = {"experiment": exp, "setting": label, "alpha_fair": alpha, "u_floor": floor,
                   "alpha0": a0, "beta0": b0, "policy": policy, "n_units": len(units), "n_jobs": len(sub),
                   "mean_gap_pct_vs_rg16": m, "gap_ci95_lo": lo, "gap_ci95_hi": hi,
                   "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                   "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub]))}
            for g in GRAPHS:
                gs_ = [r["gap_pct_vs_rg16"] for r in sub if r["graph"] == g]
                row[f"gap_{g}"] = float(np.mean(gs_)) if gs_ else float("nan")
            out.append(row)
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (er, beta=0.3, trial 0, floor setting)")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE_DIR if args.smoke else OUT_DIR

    if args.smoke:
        jobs = [("alpha0_floor0.001", "er", 0.3, 0)]
    else:
        jobs = [(s[1], g, b, t) for s in SETTINGS for g in GRAPHS for b in BETAS for t in range(N_TRIALS)]

    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = RC.flatten(per_job)
    rg16 = load_rg16_reference()
    for r in rows:
        r["rg16_time_avg_spread"] = rg16[(r["graph"], round(r["beta"], 9), int(r["trial"]))]
        r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], r["rg16_time_avg_spread"])
    fields = ["experiment", "setting", "alpha_fair", "u_floor", "alpha0", "beta0", "graph", "beta", "q", "trial",
              "algorithm", "sweep", "param", "time_avg_spread", "min_group_reach", "gap_pct_vs_rg16",
              "rg16_time_avg_spread", "runtime_s", "n_seeds", "round0_cost"]
    fields += sorted({k for r in rows for k in r if k.startswith("group") and k.endswith("_reach")})
    RC.write_csv(rows, os.path.join(out, "jobs.csv"), fields)

    repro = reproduction_rows(rows)
    RC.write_csv(repro, os.path.join(out, "reproduction_check.csv"))
    n_ok = sum(r["match_1e9"] for r in repro)
    print(f"reproduction vs stored rows: {n_ok}/{len(repro)} within 1e-9; "
          f"worst |diff| = {max((r['max_abs_diff'] for r in repro), default=float('nan')):.3e}", flush=True)

    summ = summarise(rows, rg16)
    RC.write_csv(summ, os.path.join(out, "summary.csv"))
    print(f"{'setting':<22}{'policy':>7}{'units':>6}{'gap% RG16':>11}{'CI lo':>9}{'CI hi':>9}{'min-grp':>9}",
          flush=True)
    for r in summ:
        print(f"{r['setting']:<22}{r['policy']:>7}{r['n_units']:>6d}{r['mean_gap_pct_vs_rg16']:>11.2f}"
              f"{r['gap_ci95_lo']:>9.2f}{r['gap_ci95_hi']:>9.2f}{r['mean_min_group_reach']:>9.4f}", flush=True)
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
