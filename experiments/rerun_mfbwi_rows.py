#!/usr/bin/env python3
"""Recompute ONLY the mf_bwi_fair rows of the multigraph sweep CSVs.

The MF-BWI-Fair algorithm (im_lab/mf_bwi_fair.py) was bug-fixed after the
experiment CSVs under experiments/results_multigraph/ were produced. This
script re-runs just the mf_bwi_fair (trial, param) work items of each
existing sweep CSV with the exact deterministic seeds the original drivers
used (see multigraph_common.run_*_sweep_value), and splices the new rows
back in place. Every other algorithm's rows are left untouched.

Design:
- Targets are the GraphConfig objects defined in the drivers; each target's
  results live in experiments/results_multigraph/<config.name>/.
- Work items per (target, sweep) = the unique (trial, param) pairs of the
  existing mf_bwi_fair rows in that sweep's CSV.
- Progress is checkpointed after each item in
  <results dir>/mf_rerun_checkpoint.json (one shared file per target, written
  under a multiprocessing lock). A restart skips completed items.
- The CSV is rewritten only after all of that sweep's items are done. Before
  the first overwrite, the original is copied to <stem>.pre_mf_fix.csv (never
  overwritten if it already exists).
- Jobs run in a multiprocessing.Pool(4). Plots are regenerated afterwards and
  a summary is written to experiments/results_multigraph/mf_rerun_summary.csv.

Run with: cd experiments && python3 rerun_mfbwi_rows.py
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import networkx

assert networkx.__version__ == "3.6", (
    f"networkx must be 3.6 to reproduce stored graphs, got {networkx.__version__}")

import matplotlib

matplotlib.use("Agg")

import multigraph_common as MC  # noqa: E402
from im_lab import graphs  # noqa: E402
import run_multigraph_validation as RMV  # noqa: E402
import run_main_study_fullbudget as RMS  # noqa: E402
import run_real_facebook_fullbudget as RRF  # noqa: E402
import run_real_facebook_multi_fullbudget as RRM  # noqa: E402
import run_large_community_sbm as RLC  # noqa: E402

RESULTS_DIR = os.path.join(EXP_DIR, "results_multigraph")
CHECKPOINT_NAME = "mf_rerun_checkpoint.json"
SUMMARY_PATH = os.path.join(RESULTS_DIR, "mf_rerun_summary.csv")
MF = "mf_bwi_fair"
ONE_SHOT = ("kkt_greedy", "fair_greedy", "imm", "robust_kempe")

SWEEPS = {
    "beta": {"file": "beta_sweep.csv"},
    "q": {"file": "q_sweep.csv"},
    "alpha": {"file": "alpha_sweep.csv"},
}


def build_targets() -> dict:
    targets = {}

    def add(cfg):
        targets[cfg.name] = cfg

    add(RMS.CONFIG)
    add(RRF.CONFIG)
    for spec in RRM.GRAPHS:
        add(RRM.make_config(spec))
    for cfg in RMV.CONFIGS:
        add(cfg)
    add(RLC.CONFIG)
    return targets


# Built in the parent before the Pool forks, so workers inherit it.
TARGETS = build_targets()

_LOCK = None
_G_CACHE: dict = {}


def _init_worker(lock):
    global _LOCK
    _LOCK = lock


def _sweep_values(cfg, sweep):
    return {"beta": cfg.BETA_VALUES, "q": cfg.Q_VALUES, "alpha": cfg.ALPHA_VALUES}[sweep]


def _match_value(values, pf):
    for v in values:
        if float(v) == pf:
            return v
    raise ValueError(f"param {pf!r} not among config values {values!r}")


def _get_graph(cfg):
    if cfg.name not in _G_CACHE:
        _G_CACHE[cfg.name] = cfg.build_graph()
    return _G_CACHE[cfg.name]


def _ckpt_load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _ckpt_store(path, sweep, key, strs):
    with _LOCK:
        data = _ckpt_load(path)
        data.setdefault(sweep, {})[key] = strs
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)


def _read_raw(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def _item_key(trial, pf):
    return f"{trial}|{pf!r}"


def run_job(job):
    name, sweep = job
    cfg = TARGETS[name]
    out_dir = os.path.join(RESULTS_DIR, name)
    csv_path = os.path.join(out_dir, SWEEPS[sweep]["file"])
    ckpt_path = os.path.join(out_dir, CHECKPOINT_NAME)
    t0 = time.time()

    header, body = _read_raw(csv_path)
    ai, ti, pi = header.index("algorithm"), header.index("trial"), header.index("param")

    # Unique mf_bwi_fair work items, in file order.
    items = {}
    for r in body:
        if r[ai] != MF:
            continue
        trial, pf = int(r[ti]), float(r[pi])
        key = _item_key(trial, pf)
        if key not in items:
            items[key] = (trial, pf, _match_value(_sweep_values(cfg, sweep), pf))

    done = _ckpt_load(ckpt_path).get(sweep, {})
    new_strs = {}
    computed = skipped = 0
    G = None
    group_of = group_sizes = None

    for key, (trial, pf, v) in items.items():
        if key in done:
            new_strs[key] = done[key]
            skipped += 1
            continue
        if G is None:
            G = _get_graph(cfg)
            group_of = graphs.group_of_map(G)
            group_sizes = graphs.group_sizes(G)
        trial_seed = MC.context_seed(cfg.name, "trial_seed", sweep, trial)
        if sweep == "beta":
            true_beta, q_range, alpha_fair = v, (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q), cfg.DEFAULT_ALPHA_FAIR
        elif sweep == "q":
            true_beta, q_range, alpha_fair = cfg.Q_SWEEP_BETA, (v, v), cfg.DEFAULT_ALPHA_FAIR
        else:  # alpha
            true_beta, q_range, alpha_fair = cfg.ALPHA_SWEEP_BETA, (cfg.ALPHA_SWEEP_Q, cfg.ALPHA_SWEEP_Q), v
        traj, rt = MC.run_mfbwi_forward(G, cfg, true_beta, alpha_fair, q_range, trial_seed, sweep, v)
        row = MC.metrics_row(sweep, v, MF, trial, traj, group_of, group_sizes, rt)
        strs = {k: ("" if val is None else str(val)) for k, val in row.items()}
        _ckpt_store(ckpt_path, sweep, key, strs)
        new_strs[key] = strs
        computed += 1
        print(f"  [{name}] {sweep} trial {trial} param {v}: done ({computed + skipped}/{len(items)})", flush=True)

    # Splice: replace each mf row in place, keep every other row verbatim.
    out_rows = [header]
    replaced = 0
    for r in body:
        if r[ai] == MF:
            s = new_strs[_item_key(int(r[ti]), float(r[pi]))]
            missing = [h for h in header if h not in s]
            if missing:
                raise KeyError(f"new mf row lacks header fields {missing} for {csv_path}")
            out_rows.append([s[h] for h in header])
            replaced += 1
        else:
            out_rows.append(r)

    backup = os.path.join(out_dir, SWEEPS[sweep]["file"].replace(".csv", ".pre_mf_fix.csv"))
    if not os.path.exists(backup):
        shutil.copy2(csv_path, backup)
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="") as f:
        csv.writer(f).writerows(out_rows)
    os.replace(tmp, csv_path)

    dt = time.time() - t0
    print(f"[{name}] {sweep}: {replaced} mf rows replaced ({computed} computed, {skipped} from checkpoint) in {dt:.1f}s", flush=True)
    return {"target": name, "sweep": sweep, "replaced": replaced, "computed": computed,
            "skipped": skipped, "seconds": dt}


def load_rows(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["trial"] = int(r["trial"])
            r["param"] = float(r["param"])
            r["time_avg_spread"] = float(r["time_avg_spread"])
            r["min_group_reach"] = float(r["min_group_reach"])
            r["runtime_s"] = float(r["runtime_s"])
            rows.append(r)
    return rows


def make_plots(cfg, sweep, rows):
    out_dir = os.path.join(RESULTS_DIR, cfg.name)
    summary, values = MC.summarize(rows, MC.ALGOS)
    if sweep == "beta":
        RMV.plot_sweep(summary, values, MC.ALGOS, f"Backfire intensity beta (q={cfg.BETA_SWEEP_Q})",
                       f"{cfg.name}: spread vs. beta", os.path.join(out_dir, "beta_sweep.png"))
    elif sweep == "q":
        RMV.plot_sweep(summary, values, MC.ALGOS, f"Recovery rate q (beta={cfg.Q_SWEEP_BETA})",
                       f"{cfg.name}: spread vs. q", os.path.join(out_dir, "q_sweep.png"))
    else:
        RMV.plot_sweep(summary, values, MC.ALGOS, "Fairness parameter alpha_fair",
                       f"{cfg.name}: spread vs. alpha_fair", os.path.join(out_dir, "alpha_sweep.png"))
        RMV.plot_sweep(summary, values, MC.ALGOS, "Fairness parameter alpha_fair",
                       f"{cfg.name}: min-group reach vs. alpha_fair",
                       os.path.join(out_dir, "alpha_sweep_fairness.png"),
                       y_key="mean_min_reach", std_key="std_min_reach", ylabel="Min group reach fraction")


def main():
    t_start = time.time()
    jobs = []
    processed = []  # (name, sweep)
    for name, cfg in TARGETS.items():
        d = os.path.join(RESULTS_DIR, name)
        if not os.path.isdir(d):
            print(f"skip {name}: no results dir", flush=True)
            continue
        for sweep, spec in SWEEPS.items():
            if os.path.exists(os.path.join(d, spec["file"])):
                jobs.append((name, sweep))
                processed.append((name, sweep))
            else:
                print(f"skip {name}/{sweep}: no {spec['file']}", flush=True)
    print(f"{len(jobs)} (target, sweep) jobs", flush=True)

    lock = mp.Lock()
    with mp.Pool(4, initializer=_init_worker, initargs=(lock,)) as pool:
        stats = pool.map(run_job, jobs, chunksize=1)

    print("\n=== plots and summary ===", flush=True)
    summary_rows = []
    for name, sweep in processed:
        cfg = TARGETS[name]
        d = os.path.join(RESULTS_DIR, name)
        new_path = os.path.join(d, SWEEPS[sweep]["file"])
        backup = os.path.join(d, SWEEPS[sweep]["file"].replace(".csv", ".pre_mf_fix.csv"))
        new_rows = load_rows(new_path)
        old_rows = load_rows(backup)
        make_plots(cfg, sweep, new_rows)

        old_sum, _ = MC.summarize(old_rows, MC.ALGOS)
        new_sum, values = MC.summarize(new_rows, MC.ALGOS)
        for v in values:
            om = old_sum[MF].get(v)
            nm = new_sum[MF].get(v)
            if nm is None:
                continue
            one_shot = [new_sum[a][v]["mean_spread"] for a in ONE_SHOT if v in new_sum[a]]
            summary_rows.append({
                "target": name,
                "sweep": sweep,
                "param": v,
                "old_mf_mean_spread": om["mean_spread"] if om else "",
                "new_mf_mean_spread": nm["mean_spread"],
                "repeated_greedy_mean_spread": new_sum["repeated_greedy"][v]["mean_spread"],
                "best_one_shot_mean_spread": max(one_shot),
                "old_mf_mean_min_reach": om["mean_min_reach"] if om else "",
                "new_mf_mean_min_reach": nm["mean_min_reach"],
                "n_trials": nm["n"],
            })
        print(f"  plots written for {name}/{sweep}", flush=True)

    fields = ["target", "sweep", "param", "old_mf_mean_spread", "new_mf_mean_spread",
              "repeated_greedy_mean_spread", "best_one_shot_mean_spread",
              "old_mf_mean_min_reach", "new_mf_mean_min_reach", "n_trials"]
    with open(SUMMARY_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\n{'target':<30}{'sweep':<7}{'param':>7}{'old_mf':>10}{'new_mf':>10}{'rep_gr':>10}{'best_1s':>10}"
          f"{'old_minR':>10}{'new_minR':>10}{'n':>4}")
    for r in summary_rows:
        print(f"{r['target']:<30}{r['sweep']:<7}{r['param']:>7.3f}"
              f"{float(r['old_mf_mean_spread']):>10.2f}{r['new_mf_mean_spread']:>10.2f}"
              f"{r['repeated_greedy_mean_spread']:>10.2f}{r['best_one_shot_mean_spread']:>10.2f}"
              f"{float(r['old_mf_mean_min_reach']):>10.3f}{r['new_mf_mean_min_reach']:>10.3f}{r['n_trials']:>4}")

    print(f"\nWrote {SUMMARY_PATH}")
    print(f"Total runtime: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
