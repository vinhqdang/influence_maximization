#!/usr/bin/env python3
"""Spread and fairness on two larger real networks.

  email_eu_core  SNAP email-Eu-core, 986 nodes (largest component), 32,128
                 directed arcs; fairness groups are REAL department labels
                 (six largest departments + one residual group).
  ca_grqc        SNAP ca-GrQc co-authorship, 4,158 nodes, 26,844 arcs; groups
                 are detected communities of size >= 200 plus one residual.

Both use Weighted-Cascade edge probabilities (fixed) and the full-budget real
graph protocol: T=30, B=100 (K=20), the beta and q sweep grids of the
ego-Facebook full-budget runs. email_eu_core: 6 trials, RG samples 4/16/64.
ca_grqc: 3 trials, RG samples 4/16 only (the 64-sample variant and the extra
trials are too slow at 4,158 nodes). Algorithms: IMM (the scalable one-shot
baseline; the Monte Carlo greedy baselines are too slow at this size),
MF-BWI-Fair (default observed-state field), and repeated-greedy with a 2-round
lookahead at each sample count in the graph's RG sample list (algorithm name
repeated_greedy_s<S>).

Output: experiments/results_multigraph/<name>/{beta,q}_sweep.csv

Run: python3 experiments/run_large_real_graphs.py [email_eu_core|ca_grqc ...]
"""

from __future__ import annotations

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
from im_lab.baselines.imm import imm_select  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

DATA = os.path.join(REPO_ROOT, "data")
RESULTS_DIR = os.path.join(EXP_DIR, "results_multigraph")
RG_SAMPLES = {"email_eu_core": (4, 16, 64), "ca_grqc": (4, 16)}
RG_LOOKAHEAD = 2


def build_email_eu_core():
    path = os.path.join(DATA, "email-eu-core", "email-Eu-core.txt")
    G = graphs.load_edge_list_graph(path)
    # Reconstruct the loader's relabeling (ascending original integer id over
    # the largest connected component) to attach department labels.
    H = networkx.Graph()
    with open(path) as f:
        H.add_edges_from(tuple(line.split()[:2]) for line in f if line.strip())
    H.remove_edges_from(list(networkx.selfloop_edges(H)))
    cc = max(networkx.connected_components(H), key=len)
    old_ids = sorted(cc, key=int)
    dept = {}
    with open(os.path.join(DATA, "email-eu-core", "email-Eu-core-department-labels.txt")) as f:
        for line in f:
            a, b = line.split()
            dept[a] = b
    labels = [dept[o] for o in old_ids]
    counts = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    top = sorted(counts, key=lambda d: (-counts[d], int(d)))[:6]
    gid = {d: i for i, d in enumerate(top)}
    for new, lab in enumerate(labels):
        G.nodes[new]["group"] = gid.get(lab, len(top))
    return G


def build_ca_grqc():
    G = graphs.load_edge_list_graph(os.path.join(DATA, "ca-grqc", "ca-GrQc.txt"))
    graphs.assign_communities_as_groups(G, method="greedy_modularity", min_size=200)
    return G


def _config(name, build, n_trials):
    return MC.GraphConfig(
        name=name, build_graph=build, p_plus_mode="fixed",
        K=20, B=100.0, T=30, N_TRIALS=n_trials, IMM_EPSILON=0.5,
        DEFAULT_ALPHA_FAIR=0.0,
        BETA_VALUES=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7),
        Q_VALUES=(0.0, 0.05, 0.1, 0.2, 0.4),
        BETA_SWEEP_Q=0.05, Q_SWEEP_BETA=0.15,
        REPEATED_GREEDY_LOOKAHEAD=RG_LOOKAHEAD, REPEATED_GREEDY_NUM_SIMS=RG_SAMPLES[name][0],
    )


CONFIGS = {"email_eu_core": _config("email_eu_core", build_email_eu_core, 6),
           "ca_grqc": _config("ca_grqc", build_ca_grqc, 3)}
_G = {}


def _graph(name):
    if name not in _G:
        _G[name] = CONFIGS[name].build_graph()
    return _G[name]


def imm_seeds(G, cfg, trial_seed):
    MC._assign_params(G, cfg, q_range=(cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q), trial_seed=trial_seed)
    p_plus, _ = true_params_from_graph(G)
    return list(imm_select(G, p_plus, k=cfg.K, epsilon=cfg.IMM_EPSILON,
                           rng=np.random.default_rng(MC.context_seed(cfg.name, "imm_select", trial_seed))))


def job_fn(job):
    name, sweep, trial, v = job
    cfg = CONFIGS[name]
    G = _graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", sweep, trial)
    tb, qr = (v, (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)) if sweep == "beta" else (cfg.Q_SWEEP_BETA, (v, v))
    rows = []
    seeds = imm_seeds(G, cfg, trial_seed)
    traj, rt = MC.run_baseline_forward(G, cfg, seeds, tb, qr, trial_seed, "imm", sweep, v)
    rows.append(MC.metrics_row(sweep, v, "imm", trial, traj, go, gs, rt, n_seeds=len(seeds)))
    traj, rt = MC.run_mfbwi_forward(G, cfg, tb, cfg.DEFAULT_ALPHA_FAIR, qr, trial_seed, sweep, v)
    rows.append(MC.metrics_row(sweep, v, "mf_bwi_fair", trial, traj, go, gs, rt))
    for S in RG_SAMPLES[name]:
        traj, rt = MC.run_repeatedgreedy_vec_forward(G, cfg, tb, qr, trial_seed, sweep, v,
                                                     lookahead_rounds=RG_LOOKAHEAD, num_sims=S)
        rows.append(MC.metrics_row(sweep, v, f"repeated_greedy_s{S}", trial, traj, go, gs, rt))
    return name, sweep, rows


def _job_with_key(job):
    _, _, rows = job_fn(job)
    return job, rows


def main(names):
    t0 = time.time()
    for name in names:
        cfg = CONFIGS[name]
        G = _graph(name)
        print(f"[{name}] n={G.number_of_nodes()} arcs={G.number_of_edges()} groups={graphs.group_sizes(G)}", flush=True)
        jobs = [(name, sw, t, float(v)) for sw in ("beta", "q")
                for v in (cfg.BETA_VALUES if sw == "beta" else cfg.Q_VALUES) for t in range(cfg.N_TRIALS)]
        d = os.path.join(RESULTS_DIR, name)
        os.makedirs(d, exist_ok=True)
        # Per-job checkpoint so an interrupted run resumes where it stopped.
        ckpt = os.path.join(d, "checkpoint.jsonl")
        out = {"beta": [], "q": []}
        done = set()
        if os.path.exists(ckpt):
            with open(ckpt) as f:
                for line in f:
                    rec = json.loads(line)
                    done.add(tuple(rec["job"]))
                    out[rec["job"][1]].extend(rec["rows"])
        todo = [j for j in jobs if tuple(j) not in done]
        print(f"  [{name}] {len(done)} jobs from checkpoint, {len(todo)} to run", flush=True)
        with mp.Pool(4) as pool, open(ckpt, "a") as fck:
            for i, (job, rows) in enumerate(pool.imap_unordered(_job_with_key, todo, chunksize=1)):
                out[job[1]].extend(rows)
                fck.write(json.dumps({"job": list(job), "rows": rows}) + "\n")
                fck.flush()
                print(f"  [{name}] {len(done) + i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        for sw, rows in out.items():
            rows.sort(key=lambda r: (float(r["param"]), r["trial"], r["algorithm"]))
            with open(os.path.join(d, f"{sw}_sweep.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        print(f"[{name}] done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CONFIGS))
