#!/usr/bin/env python3
"""Recompute the repeated_greedy rows of every sweep CSV with a 2-round
lookahead and common-random-number rollouts, at 4, 16 and 64 rollout samples
per round (rows repeated_greedy_s4, repeated_greedy [16 samples, the headline
setting], repeated_greedy_s64).

Before this re-run, every target except main_study_fullbudget ran
repeated-greedy with GraphConfig's default of a 1-round lookahead and 1
rollout. With a 1-round lookahead a forced action is credited with no effect
on any neighbour (see im_lab/baselines/repeated_greedy.py), so that baseline
was much weaker than intended. This script re-runs ONLY the repeated_greedy
rows of each target's beta/q/alpha CSVs, using the vectorized implementation
(im_lab/baselines/repeated_greedy_vec.py) with LOOKAHEAD rounds and each sample
count in SAMPLES, on every target (the main benchmark
included, so all graphs use the same baseline). All other rows are kept.

- Same trial seeds and rollout seed contexts as the original drivers.
- The alpha sweep's repeated_greedy trajectory does not depend on alpha; it is
  computed once per trial (sweep "alpha", param "fixed") as in
  multigraph_common.compute_alpha_baselines and reused for every alpha row.
- Originals are copied once to <stem>.pre_rg_fix.csv (never overwritten).
- Per-target checkpoint rg_rerun_checkpoint.json (resumable).

Run: python3 experiments/rerun_repeated_greedy_rows.py [target ...]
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

assert networkx.__version__ == "3.6", networkx.__version__

import multigraph_common as MC  # noqa: E402
from im_lab import graphs  # noqa: E402
from rerun_mfbwi_rows import TARGETS, RESULTS_DIR, SWEEPS, _match_value, _sweep_values  # noqa: E402

LOOKAHEAD = 2
SAMPLES = (4, 16, 64)   # rollout samples per round; 16 is the headline setting
HEADLINE = 16
RG = "repeated_greedy"
CKPT = "rg_rerun_checkpoint.json"
_G = {}


def _graph(name):
    if name not in _G:
        _G[name] = TARGETS[name].build_graph()
    return _G[name]


def _ckpt_path(name):
    return os.path.join(RESULTS_DIR, name, CKPT)


def _ckpt_load(name):
    p = _ckpt_path(name)
    return json.load(open(p)) if os.path.exists(p) else {}


def compute(job):
    """job = (name, sweep, trial, pf) for beta/q; (name, 'alpha', trial, None) for alpha."""
    name, sweep, trial, pf = job
    cfg = TARGETS[name]
    G = _graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", sweep, trial)
    if sweep == "alpha":
        tb, qr, v = cfg.ALPHA_SWEEP_BETA, (cfg.ALPHA_SWEEP_Q, cfg.ALPHA_SWEEP_Q), "fixed"
    else:
        v = _match_value(_sweep_values(cfg, sweep), pf)
        if sweep == "beta":
            tb, qr = v, (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
        else:
            tb, qr = cfg.Q_SWEEP_BETA, (v, v)
    t0 = time.perf_counter()
    res = {}
    for S in SAMPLES:
        traj, rt = MC.run_repeatedgreedy_vec_forward(G, cfg, tb, qr, trial_seed, sweep, v,
                                                     lookahead_rounds=LOOKAHEAD, num_sims=S)
        algo = RG if S == HEADLINE else f"{RG}_s{S}"
        row = MC.metrics_row(sweep, v if sweep != "alpha" else 0.0, algo, trial, traj, go, gs, rt)
        res[str(S)] = {k: ("" if x is None else str(x)) for k, x in row.items()}
    return job, res, time.perf_counter() - t0


def _jobs(name):
    out = []
    for sweep in ("beta", "q", "alpha"):
        path = os.path.join(RESULTS_DIR, name, SWEEPS[sweep]["file"])
        if not os.path.exists(path):
            continue
        seen = set()
        for r in csv.DictReader(open(path)):
            if r["algorithm"] != RG:
                continue
            key = (sweep, int(r["trial"]), None if sweep == "alpha" else float(r["param"]))
            if key not in seen:
                seen.add(key)
                out.append((name, *key))
    return out


def _key(job):
    _, sweep, trial, pf = job
    return f"{sweep}|{trial}|{pf!r}"


def splice(name, results):
    for sweep in ("beta", "q", "alpha"):
        path = os.path.join(RESULTS_DIR, name, SWEEPS[sweep]["file"])
        if not os.path.exists(path):
            continue
        rows = list(csv.reader(open(path)))
        header, body = rows[0], rows[1:]
        ai, ti, pi = header.index("algorithm"), header.index("trial"), header.index("param")
        out = [header]
        for r in body:
            if r[ai].startswith(RG + "_s"):
                continue  # regenerated below
            if r[ai] == RG:
                pf = None if sweep == "alpha" else float(r[pi])
                res = results[f"{sweep}|{int(r[ti])}|{pf!r}"]
                for S in SAMPLES:
                    s = dict(res[str(S)])
                    s["param"] = r[pi]  # keep the row's own param (alpha rows repeat per alpha)
                    out.append([s[h] for h in header])
            else:
                out.append(r)
        backup = path.replace(".csv", ".pre_rg_fix.csv")
        if not os.path.exists(backup):
            shutil.copy2(path, backup)
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            csv.writer(f).writerows(out)
        os.replace(tmp, path)


def main(names):
    t0 = time.time()
    for name in names:
        done = _ckpt_load(name)
        todo = [j for j in _jobs(name) if _key(j) not in done]
        print(f"[{name}] {len(todo)} jobs to run ({len(done)} checkpointed)", flush=True)
        if todo:
            with mp.Pool(4) as pool:
                for i, (job, strs, dt) in enumerate(pool.imap_unordered(compute, todo, chunksize=1)):
                    done[_key(job)] = strs
                    tmp = _ckpt_path(name) + ".tmp"
                    json.dump(done, open(tmp, "w"))
                    os.replace(tmp, _ckpt_path(name))
                    print(f"  [{name}] {job[1]} trial {job[2]} param {job[3]}: {dt:.1f}s ({i + 1}/{len(todo)})", flush=True)
        splice(name, done)
        print(f"[{name}] spliced ({time.time() - t0:.0f}s elapsed)", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or list(TARGETS)
    for n in names:
        assert n in TARGETS, n
    main(names)
