#!/usr/bin/env python3
"""Full-grid runs of the MF-BWI-Fair spillover variant (spillover=1.0, mode "exact").

Targets: every stored sweep CSV that contains mf_bwi_fair rows:
  experiments/results_multigraph/<dir>/{beta,q,alpha}_sweep.csv for
      main_study_fullbudget, small_sbm, barabasi_albert, large_sbm, large_community_sbm,
      real_facebook_686_fullbudget, real_facebook_348_fullbudget, real_facebook_3437_fullbudget,
      email_eu_core, ca_grqc
  experiments/results_structural/control/<graph>/beta_sweep.csv for the 9 structural graphs.

Each stored mf_bwi_fair row is re-run with the same harness the original driver used
(multigraph_common.run_mfbwi_forward: same parameter draw, seed and T+1-round trajectory
with the first state dropped), once with spillover=0 (reproduction check) and once with
spillover=1.0 (the variant). The only difference between the two runs is the spillover
argument. Config objects are taken from the driver modules (rerun_mfbwi_rows.TARGETS,
run_large_real_graphs.CONFIGS, run_structural_control.CONFIGS).

Phases (each job is checkpointed to a JSON-lines file; restarts skip finished jobs):
  1. reproduce  spillover=0 for every stored mf_bwi_fair row; compare time_avg_spread,
                min_group_reach and every group*_reach column with the stored row (tol 1e-9).
                A directory with any mismatch is reported and skipped in phase 2.
  2. spill      spillover=1.0 for every row of the reproducible directories, written as
                algorithm "mf_bwi_fair_spill" to results_spillover/<dir>/<sweep>_sweep.csv.
  3. summary    results_spillover/summary.csv (see README.md).

Outputs under experiments/results_spillover/:
  reproduction_check.csv, verify_checkpoint.jsonl, spill_checkpoint.jsonl,
  <dir_or_graph>/<sweep>_sweep.csv, summary.csv, dir_status.csv

Run: python3 experiments/run_spillover_full.py [--only-summary]
"""

from __future__ import annotations

import argparse
import csv
import json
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
from im_lab.mf_bwi_fair import run_mf_bwi_fair  # noqa: E402
import rerun_mfbwi_rows as RR  # noqa: E402  (TARGETS: multigraph GraphConfig objects)
import run_large_real_graphs as RL  # noqa: E402
import run_structural_control as RS  # noqa: E402

MF = "mf_bwi_fair"
SPILL_ALGO = "mf_bwi_fair_spill"
SPILLOVER = 1.0
SPILL_MODE = "exact"
TOL = 1e-9
RESULTS = os.path.join(EXP_DIR, "results_spillover")
SWEEP_FILES = {"beta": "beta_sweep.csv", "q": "q_sweep.csv", "alpha": "alpha_sweep.csv"}
MULTIGRAPH_DIRS = [
    "main_study_fullbudget", "small_sbm", "barabasi_albert", "large_sbm", "large_community_sbm",
    "real_facebook_686_fullbudget", "real_facebook_348_fullbudget", "real_facebook_3437_fullbudget",
]
REAL_DIRS = ["email_eu_core", "ca_grqc"]
STRUCT_DIRS = ["er", "regular", "cm_g2.5", "ws_r0.01", "ws_r0.2", "ws_r1.0", "sbm_mu0.05", "sbm_mu0.2", "sbm_mu0.5"]


def build_targets():
    """key -> {cfg, stored_dir, out_dir_rel}; key is the directory name in the results tree."""
    targets = {}
    for name in MULTIGRAPH_DIRS:
        targets[name] = dict(cfg=RR.TARGETS[name],
                             stored=os.path.join(EXP_DIR, "results_multigraph", name))
    for name in REAL_DIRS:
        targets[name] = dict(cfg=RL.CONFIGS[name],
                             stored=os.path.join(EXP_DIR, "results_multigraph", name))
    for name in STRUCT_DIRS:
        targets[name] = dict(cfg=RS.CONFIGS[name],
                             stored=os.path.join(EXP_DIR, "results_structural", "control", name))
    for k, t in targets.items():
        assert os.path.isdir(t["stored"]), t["stored"]
        assert t["cfg"].name == k, (k, t["cfg"].name)
    return targets


TARGETS = build_targets()  # built in the parent before the pool forks
_GRAPH_CACHE: dict = {}


def sweeps_for(key):
    d = TARGETS[key]["stored"]
    return [s for s, f in SWEEP_FILES.items() if os.path.exists(os.path.join(d, f))]


def stored_rows(key, sweep):
    with open(os.path.join(TARGETS[key]["stored"], SWEEP_FILES[sweep]), newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def sweep_values(cfg, sweep):
    return {"beta": cfg.BETA_VALUES, "q": cfg.Q_VALUES, "alpha": cfg.ALPHA_VALUES}[sweep]


def config_value(cfg, sweep, param_str):
    """Map the stored param text to the config's own value object (same as rerun_mfbwi_rows)."""
    pf = float(param_str)
    for v in sweep_values(cfg, sweep):
        if float(v) == pf:
            return v
    raise ValueError(f"{cfg.name}/{sweep}: param {param_str!r} not among config values")


def _graph(key):
    if key not in _GRAPH_CACHE:
        G = TARGETS[key]["cfg"].build_graph()
        _GRAPH_CACHE[key] = (G, graphs.group_of_map(G), graphs.group_sizes(G))
    return _GRAPH_CACHE[key]


def mf_forward(cfg, G, sweep, v, trial, spillover):
    """MC.run_mfbwi_forward with an extra spillover argument. Identical arguments otherwise."""
    trial_seed = MC.context_seed(cfg.name, "trial_seed", sweep, trial)
    if sweep == "beta":
        tb, qr, af = v, (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q), cfg.DEFAULT_ALPHA_FAIR
    elif sweep == "q":
        tb, qr, af = cfg.Q_SWEEP_BETA, (v, v), cfg.DEFAULT_ALPHA_FAIR
    else:
        tb, qr, af = cfg.ALPHA_SWEEP_BETA, (cfg.ALPHA_SWEEP_Q, cfg.ALPHA_SWEEP_Q), v
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    t0 = time.perf_counter()
    res = run_mf_bwi_fair(
        G, true_beta=tb, T=cfg.T + 1, budget=cfg.B, alpha_fair=af,
        seed=MC.context_seed(cfg.name, "mfbwi_forward", sweep, v, trial_seed),
        spillover=spillover, spillover_mode=SPILL_MODE,
    )
    rt = time.perf_counter() - t0
    return res["trajectory"][1:], rt


def run_one(job):
    """job = (kind, key, sweep, trial, param_str). kind is 'reproduce' (spillover 0) or 'spill' (1.0).
    Returns the metric dict for the row, keyed as in the stored CSV."""
    kind, key, sweep, trial, param_str = job
    cfg = TARGETS[key]["cfg"]
    G, go, gs = _graph(key)
    v = config_value(cfg, sweep, param_str)
    sp = 0.0 if kind == "reproduce" else SPILLOVER
    traj, rt = mf_forward(cfg, G, sweep, v, int(trial), sp)
    algo = MF if kind == "reproduce" else SPILL_ALGO
    row = MC.metrics_row(sweep, v, algo, int(trial), traj, go, gs, rt)
    return {k: (float(val) if isinstance(val, (int, float, np.floating)) else val) for k, val in row.items()}


def _keyed(job):
    return job, run_one(job)


def _jkey(job):
    return json.dumps(list(job))


def run_pool(jobs, ckpt):
    done = {}
    if os.path.exists(ckpt):
        with open(ckpt) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["job"]] = rec["row"]
    todo = [j for j in jobs if _jkey(j) not in done]
    print(f"[{os.path.basename(ckpt)}] {len(done)} from checkpoint, {len(todo)} to run", flush=True)
    t0 = time.time()
    if todo:
        with mp.Pool(4) as pool, open(ckpt, "a") as fck:
            for i, (job, row) in enumerate(pool.imap_unordered(_keyed, todo, chunksize=1)):
                done[_jkey(job)] = row
                fck.write(json.dumps({"job": list(job), "row": row}) + "\n")
                fck.flush()
                if (i + 1) % 25 == 0 or i + 1 == len(todo):
                    print(f"  {i + 1}/{len(todo)} done, elapsed {time.time() - t0:.0f}s", flush=True)
    return {_jkey(j): done[_jkey(j)] for j in jobs}


def reproduce_jobs():
    jobs = []
    for key in TARGETS:
        for sweep in sweeps_for(key):
            _, rows = stored_rows(key, sweep)
            for r in rows:
                if r["algorithm"] == MF:
                    jobs.append(("reproduce", key, sweep, int(r["trial"]), r["param"]))
    return jobs


def compare_to_stored(job, new_row):
    """Max abs difference between a reproduced row and the stored mf row."""
    kind, key, sweep, trial, param_str = job
    _, rows = stored_rows(key, sweep)
    stored = [r for r in rows if r["algorithm"] == MF and int(r["trial"]) == int(trial) and r["param"] == param_str]
    assert len(stored) == 1, (job, len(stored))
    s = stored[0]
    diffs = {"time_avg_spread": abs(float(s["time_avg_spread"]) - new_row["time_avg_spread"]),
             "min_group_reach": abs(float(s["min_group_reach"]) - new_row["min_group_reach"]),
             "runtime_s": float(s["runtime_s"]) - new_row["runtime_s"]}
    for c in s:
        if c.startswith("group") and c.endswith("_reach"):
            diffs[c] = abs(float(s[c]) - new_row[c])
    worst_key = max((k for k in diffs if k != "runtime_s"), key=lambda k: diffs[k])
    return diffs[worst_key], worst_key


def phase_reproduce():
    jobs = reproduce_jobs()
    results = run_pool(jobs, os.path.join(RESULTS, "verify_checkpoint.jsonl"))
    rep_rows = []
    per_dir = {}
    for job in jobs:
        kind, key, sweep, trial, param_str = job
        new = results[_jkey(job)]
        diff, worst = compare_to_stored(job, new)
        ok = diff <= TOL
        rep_rows.append({"dir": key, "sweep": sweep, "param": param_str, "trial": trial,
                         "max_abs_diff": f"{diff:.3e}", "worst_field": worst,
                         "reproduced": ok, "runtime_spill0_s": f"{new['runtime_s']:.6f}"})
        d = per_dir.setdefault(key, {"n": 0, "n_ok": 0, "max": 0.0, "rt": []})
        d["n"] += 1
        d["n_ok"] += int(ok)
        d["max"] = max(d["max"], diff)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "reproduction_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rep_rows[0].keys()))
        w.writeheader()
        w.writerows(rep_rows)
    status = {}
    for key in TARGETS:
        d = per_dir.get(key)
        if d is None:
            status[key] = ("no_mf_rows", 0, 0, 0.0)
            continue
        status[key] = ("ok" if d["n_ok"] == d["n"] else "FAIL", d["n"], d["n_ok"], d["max"])
    for key, st in status.items():
        print(f"  reproduce {key:<30} {st[0]:<12} rows={st[1]:>4} within_tol={st[2]:>4} max|diff|={st[3]:.3e}",
              flush=True)
    return status


def spill_rows_path(key, sweep):
    return os.path.join(RESULTS, key, SWEEP_FILES[sweep])


def phase_spill(ok_keys):
    jobs = []
    for key in ok_keys:
        for sweep in sweeps_for(key):
            _, rows = stored_rows(key, sweep)
            for r in rows:
                if r["algorithm"] == MF:
                    jobs.append(("spill", key, sweep, int(r["trial"]), r["param"]))
    results = run_pool(jobs, os.path.join(RESULTS, "spill_checkpoint.jsonl"))
    for key in ok_keys:
        for sweep in sweeps_for(key):
            header, _ = stored_rows(key, sweep)
            group_cols = [c for c in header if c.startswith("group") and c.endswith("_reach")]
            cols = ["sweep", "param", "algorithm", "trial", "time_avg_spread", "min_group_reach"] + group_cols + ["runtime_s"]
            out_rows = []
            for job in jobs:
                if job[1] == key and job[2] == sweep:
                    r = results[_jkey(job)]
                    out_rows.append({
                        "sweep": sweep, "param": job[4], "algorithm": SPILL_ALGO, "trial": job[3],
                        "time_avg_spread": repr(r["time_avg_spread"]),
                        "min_group_reach": repr(r["min_group_reach"]),
                        **{c: repr(r[c]) for c in group_cols},
                        "runtime_s": repr(r["runtime_s"]),
                    })
            os.makedirs(os.path.dirname(spill_rows_path(key, sweep)), exist_ok=True)
            with open(spill_rows_path(key, sweep), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(out_rows)
            print(f"  wrote {spill_rows_path(key, sweep)} ({len(out_rows)} rows)", flush=True)


def _load_pairs(path, algo):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["algorithm"] == algo:
                out[(float(r["param"]), int(r["trial"]))] = r
    return out


def phase_summary(status):
    """results_spillover/summary.csv and dir_status.csv."""
    out = []
    for key in TARGETS:
        for sweep in sweeps_for(key):
            stored_path = os.path.join(TARGETS[key]["stored"], SWEEP_FILES[sweep])
            spill_path = spill_rows_path(key, sweep)
            if not os.path.exists(spill_path):
                continue
            _, srows = stored_rows(key, sweep)
            algos = {r["algorithm"] for r in srows}
            rg_name = "repeated_greedy_s16" if "repeated_greedy_s16" in algos else "repeated_greedy"
            assert rg_name in algos, (key, sweep)
            mf = _load_pairs(stored_path, MF)
            sp = _load_pairs(spill_path, SPILL_ALGO)
            rg = _load_pairs(stored_path, rg_name)
            imm_rows = [r for r in srows if r["algorithm"] == "imm"]
            pairs = sorted(set(mf) & set(sp) & set(rg))
            assert len(pairs) == len(mf) == len(sp), (key, sweep, len(pairs), len(mf), len(sp))

            def pair_mean(f):
                return float(np.mean([f(p) for p in pairs]))

            def spread(d, p):
                return float(d[p]["time_avg_spread"])

            def gap(d, p):
                return 100.0 * (spread(d, p) - spread(rg, p)) / spread(rg, p)

            def minr(d, p):
                return float(d[p]["min_group_reach"]) - float(rg[p]["min_group_reach"])

            rt_mf = pair_mean(lambda p: float(mf[p]["runtime_s"]))
            rt_sp = pair_mean(lambda p: float(sp[p]["runtime_s"]))
            # same-session comparison: spill0 reproduction runtime of the same rows
            rep = _load_pairs_rep(key, sweep)
            rt_same = float(np.mean([rep[p] for p in pairs])) if all(p in rep for p in pairs) else float("nan")
            out.append({
                "config": key,
                "sweep": sweep,
                "n_pairs": len(pairs),
                "rg_algorithm": rg_name,
                "mean_spread_mf_bwi_fair": pair_mean(lambda p: spread(mf, p)),
                "mean_spread_mf_bwi_fair_spill": pair_mean(lambda p: spread(sp, p)),
                "mean_spread_repeated_greedy_s16": pair_mean(lambda p: spread(rg, p)),
                "mean_spread_imm": float(np.mean([float(r["time_avg_spread"]) for r in imm_rows])),
                "gap_pct_mf_bwi_fair": pair_mean(lambda p: gap(mf, p)),
                "gap_pct_mf_bwi_fair_spill": pair_mean(lambda p: gap(sp, p)),
                "min_reach_diff_mf_bwi_fair": pair_mean(lambda p: minr(mf, p)),
                "min_reach_diff_mf_bwi_fair_spill": pair_mean(lambda p: minr(sp, p)),
                "mean_runtime_mf_bwi_fair_stored_s": rt_mf,
                "mean_runtime_mf_bwi_fair_spill_s": rt_sp,
                "runtime_ratio_spill_over_stored": rt_sp / rt_mf,
                "mean_runtime_mf_bwi_fair_rerun_s": rt_same,
                "runtime_ratio_spill_over_rerun": rt_sp / rt_same,
            })
    fields = list(out[0].keys())
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(RESULTS, "dir_status.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "reproduction", "rows_checked", "rows_within_tol", "max_abs_diff"])
        for key, st in status.items():
            w.writerow([key, st[0], st[1], st[2], f"{st[3]:.3e}"])
    return out


def _load_pairs_rep(key, sweep):
    """Runtimes of the spillover=0 reproduction runs, keyed by (param, trial)."""
    path = os.path.join(RESULTS, "reproduction_check.csv")
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["dir"] == key and r["sweep"] == sweep:
                out[(float(r["param"]), int(r["trial"]))] = float(r["runtime_spill0_s"])
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-summary", action="store_true", help="rebuild summary from existing outputs")
    args = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(RESULTS, exist_ok=True)
    if args.only_summary:
        status = {}
        with open(os.path.join(RESULTS, "dir_status.csv")) as f:
            for r in list(csv.reader(f))[1:]:
                status[r[0]] = (r[1], int(r[2]), int(r[3]), float(r[4]))
    else:
        status = phase_reproduce()
    ok_keys = [k for k in TARGETS if status.get(k, ("",))[0] == "ok"]
    skipped = [k for k in TARGETS if k not in ok_keys]
    print(f"reproducible directories: {len(ok_keys)}; skipped: {skipped}", flush=True)
    if not args.only_summary:
        phase_spill(ok_keys)
    summary = phase_summary(status)
    for r in summary:
        print(f"{r['config']:<30}{r['sweep']:<6}n={r['n_pairs']:<4}"
              f"gap_mf={r['gap_pct_mf_bwi_fair']:7.2f}% gap_spill={r['gap_pct_mf_bwi_fair_spill']:7.2f}% "
              f"rt_ratio={r['runtime_ratio_spill_over_stored']:.2f}", flush=True)
    print(f"total wall time {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
