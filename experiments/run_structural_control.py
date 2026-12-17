#!/usr/bin/env python3
"""Controller comparison across network structures (n=500, mean degree ~6).

Nine undirected synthetic graphs, each converted to a bidirected DiGraph with
im_lab.graphs._to_digraph_both_directions:

  er            Erdos-Renyi G(n, 6/(n-1))
  regular       random 6-regular
  cm_g2.5       configuration model, degree pmf ~ k^-2.5 on [kmin, 55]
                (kmin chosen so the theoretical mean is closest to 6;
                self-loops and multi-edges removed)
  ws_r0.01      Watts-Strogatz, k=6, rewiring probability 0.01
  ws_r0.2       Watts-Strogatz, k=6, rewiring probability 0.2
  ws_r1.0       Watts-Strogatz, k=6, rewiring probability 1.0
  sbm_mu0.05    4 equal blocks of 125 nodes, mu = expected fraction of edges
  sbm_mu0.2     leaving a block, mean degree 6
  sbm_mu0.5

Fairness groups: the 4 planted blocks ("group" attribute) for the SBM graphs;
for all others, greedy-modularity communities with min_size=100 (communities
below 100 nodes are merged into one residual group).

Edge probabilities are drawn per trial exactly as in the other multigraph
experiments (p_plus ~ U(0.05, 0.15) per edge, q fixed at 0.05 for the sweep).
Only the beta sweep is run (beta in {0, 0.15, 0.3, 0.5}).

Algorithms per (graph, beta, trial):
  imm                  one-shot IMM seeds, forward with no further actions
  imm_reseed_maintain  budget-matched IMM re-seed + maintain (variant
                       "reseed_maintain" of im_lab.baselines.imm_reseed)
  mf_bwi_fair          MF-BWI-Fair
  repeated_greedy_s4   repeated greedy, vectorized, lookahead 2, 4 CRN samples
  repeated_greedy_s16  repeated greedy, vectorized, lookahead 2, 16 CRN samples

Outputs (under experiments/results_structural/control/ unless --out-dir):
  <graph>/checkpoint.jsonl   one record per (graph, beta, trial) job; a restarted
                             run skips completed jobs
  <graph>/beta_sweep.csv     all metrics_row rows for the graph
  summary.csv                per (graph, beta, algorithm) aggregates
  graph_stats.csv            per-graph structural statistics

Run:
  python3 experiments/run_structural_control.py                 # all graphs
  python3 experiments/run_structural_control.py er regular      # subset
  python3 experiments/run_structural_control.py --smoke         # er, beta=0.3, 1 trial
  options: --betas 0.3,0.5  --trials 2  --s16-graphs sbm_mu0.2,ws_r0.01,er
           --out-dir PATH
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
from im_lab.baselines.imm import imm_select  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

RESULTS_ROOT = os.path.join(EXP_DIR, "results_structural", "control")
SMOKE_DIR = RESULTS_ROOT + "_smoke"

N = 500
MEAN_DEG = 6
RG_LOOKAHEAD = 2
RG_S_VALUES = (4, 16)
IMM_RESEED_VARIANT = "reseed_maintain"
ALGO_ORDER = ["imm", "imm_reseed_maintain", "mf_bwi_fair", "repeated_greedy_s4", "repeated_greedy_s16"]

GRAPH_NAMES = ["er", "regular", "cm_g2.5", "ws_r0.01", "ws_r0.2", "ws_r1.0",
               "sbm_mu0.05", "sbm_mu0.2", "sbm_mu0.5"]
# Graphs on which repeated_greedy_s16 runs. Default: all. Narrowed only if the
# projected runtime exceeds the budget (see README).
S16_GRAPHS = set(GRAPH_NAMES)


# ---------------------------------------------------------------- graphs

def _graph_seed(name: str) -> int:
    return MC.context_seed(name, "structural_graph")


def _cm_kmin(gamma: float, kmax: int, target_mean: float) -> int:
    best = None
    for kmin in range(1, 20):
        ks = np.arange(kmin, kmax + 1)
        w = ks.astype(float) ** -gamma
        mean = float((ks * w).sum() / w.sum())
        if best is None or abs(mean - target_mean) < best[0]:
            best = (abs(mean - target_mean), kmin)
    return best[1]


def build_er(name: str):
    H = networkx.gnp_random_graph(N, MEAN_DEG / (N - 1), seed=_graph_seed(name))
    return graphs._to_digraph_both_directions(H)


def build_regular(name: str):
    H = networkx.random_regular_graph(MEAN_DEG, N, seed=_graph_seed(name))
    return graphs._to_digraph_both_directions(H)


def build_cm(name: str, gamma: float = 2.5, kmax: int = 55):
    kmin = _cm_kmin(gamma, kmax, MEAN_DEG)
    rng = np.random.default_rng(_graph_seed(name))
    ks = np.arange(kmin, kmax + 1)
    w = ks.astype(float) ** -gamma
    w /= w.sum()
    deg = rng.choice(ks, size=N, p=w)
    while deg.sum() % 2:
        deg = rng.choice(ks, size=N, p=w)
    M = networkx.configuration_model(deg.tolist(), seed=int(rng.integers(2**31 - 1)))
    H = networkx.Graph(M)  # collapses multi-edges
    H.remove_edges_from(list(networkx.selfloop_edges(H)))
    return graphs._to_digraph_both_directions(H)


def build_ws(name: str):
    p = float(name.split("_r")[1])
    H = networkx.watts_strogatz_graph(N, MEAN_DEG, p, seed=_graph_seed(name))
    return graphs._to_digraph_both_directions(H)


def build_sbm(name: str):
    mu = float(name.split("_mu")[1])
    block = N // 4
    sizes = [block] * 4
    m_total = N * MEAN_DEG / 2  # undirected edges
    intra_pairs = block * (block - 1) / 2
    inter_pairs = block * block * 6
    p_in = (1 - mu) * (m_total / 4) / intra_pairs
    p_out = mu * m_total / inter_pairs
    # stochastic_block_model_graph stores the planted block as the "group" attribute.
    return graphs.stochastic_block_model_graph(sizes, p_in, p_out, seed=_graph_seed(name))


def assign_groups_3_to_5(G, preferred_min_size: int = 100):
    """Fairness groups from greedy-modularity communities (graphs.assign_communities_as_groups).

    Uses min_size=preferred_min_size when that yields 3-5 groups. Otherwise
    (the unstructured graphs, whose communities are all below 100 nodes, so
    min_size=100 leaves a single group) it uses the largest community size as
    the threshold that yields 3-5 groups. Communities below the threshold, and
    isolated nodes, are merged into one residual group. Returns the threshold used.
    """
    H = G.to_undirected()
    sizes = sorted({len(c) for c in networkx.algorithms.community.greedy_modularity_communities(H)},
                   reverse=True)
    candidates = [preferred_min_size] + [s for s in sizes if s < preferred_min_size]
    for m in candidates:
        comms = networkx.algorithms.community.greedy_modularity_communities(H)
        n_big = sum(1 for c in comms if len(c) >= m)
        n_groups = n_big + (1 if sum(len(c) for c in comms if len(c) < m) > 0 else 0)
        if 3 <= n_groups <= 5:
            graphs.assign_communities_as_groups(G, method="greedy_modularity", min_size=m)
            return m
    raise RuntimeError("no min_size gives 3-5 groups")


def build_graph(name: str):
    if name == "er":
        G = build_er(name)
    elif name == "regular":
        G = build_regular(name)
    elif name == "cm_g2.5":
        G = build_cm(name)
    elif name.startswith("ws_"):
        G = build_ws(name)
    elif name.startswith("sbm_"):
        G = build_sbm(name)
        G.graph["group_min_size"] = "planted_block"
        return G
    else:
        raise ValueError(f"unknown graph {name!r}")
    G.graph["group_min_size"] = assign_groups_3_to_5(G, preferred_min_size=100)
    return G


def _config(name):
    return MC.GraphConfig(
        name=name, build_graph=lambda: build_graph(name), p_plus_mode="range",
        p_plus_range=(0.05, 0.15), K=20, B=100.0, T=30, N_TRIALS=4, IMM_EPSILON=0.5,
        DEFAULT_ALPHA_FAIR=0.0, BETA_VALUES=(0.0, 0.15, 0.3, 0.5), BETA_SWEEP_Q=0.05,
        REPEATED_GREEDY_LOOKAHEAD=RG_LOOKAHEAD, REPEATED_GREEDY_NUM_SIMS=RG_S_VALUES[0],
    )


CONFIGS = {name: _config(name) for name in GRAPH_NAMES}
_G = {}


def _graph(name):
    if name not in _G:
        _G[name] = CONFIGS[name].build_graph()
    return _G[name]


def graph_stats(name, G):
    H = G.to_undirected()
    deg = np.array([d for _, d in H.degree()], dtype=float)
    groups = {}
    for v in H.nodes():
        groups.setdefault(G.nodes[v]["group"], set()).add(v)
    parts = [groups[g] for g in sorted(groups)]
    return {
        "graph": name,
        "n": G.number_of_nodes(),
        "arcs": G.number_of_edges(),
        "undirected_edges": H.number_of_edges(),
        "mean_degree": float(deg.mean()),
        "k2_over_k": float((deg ** 2).mean() / deg.mean()),
        "avg_clustering": float(networkx.average_clustering(H)),
        "n_groups": len(groups),
        "group_source": G.graph.get("group_min_size"),
        "group_sizes": ";".join(str(len(groups[g])) for g in sorted(groups)),
        "modularity_groups": float(networkx.algorithms.community.modularity(H, parts)),
    }


# ---------------------------------------------------------------- jobs

def imm_seeds(G, cfg, trial_seed):
    MC._assign_params(G, cfg, q_range=(cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q), trial_seed=trial_seed)
    p_plus, _ = true_params_from_graph(G)
    return list(imm_select(G, p_plus, k=cfg.K, epsilon=cfg.IMM_EPSILON,
                           rng=np.random.default_rng(MC.context_seed(cfg.name, "imm_select", trial_seed))))


def job_fn(job):
    name, sweep, trial, beta = job
    cfg = CONFIGS[name]
    G = _graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", sweep, trial)
    qr = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    rows = []

    t0 = time.perf_counter()
    seeds = imm_seeds(G, cfg, trial_seed)
    select_s = time.perf_counter() - t0
    traj, rt = MC.run_baseline_forward(G, cfg, seeds, beta, qr, trial_seed, "imm", sweep, beta)
    row = MC.metrics_row(sweep, beta, "imm", trial, traj, go, gs, rt, n_seeds=len(seeds))
    row["seed_select_runtime_s"] = select_s
    rows.append(row)

    traj, rt = MC.run_imm_reseed_forward(G, cfg, beta, qr, trial_seed, sweep, beta, IMM_RESEED_VARIANT)
    rows.append(MC.metrics_row(sweep, beta, "imm_reseed_maintain", trial, traj, go, gs, rt))

    traj, rt = MC.run_mfbwi_forward(G, cfg, beta, cfg.DEFAULT_ALPHA_FAIR, qr, trial_seed, sweep, beta)
    rows.append(MC.metrics_row(sweep, beta, "mf_bwi_fair", trial, traj, go, gs, rt))

    for S in RG_S_VALUES:
        if S == 16 and name not in S16_GRAPHS:
            continue
        traj, rt = MC.run_repeatedgreedy_vec_forward(G, cfg, beta, qr, trial_seed, sweep, beta,
                                                     lookahead_rounds=RG_LOOKAHEAD, num_sims=S)
        rows.append(MC.metrics_row(sweep, beta, f"repeated_greedy_s{S}", trial, traj, go, gs, rt))
    return rows


def _job_with_key(job):
    return job, job_fn(job)


def _write_csv(rows, path):
    fieldnames = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def summarize_rows(by_graph):
    out = []
    for name, rows in by_graph.items():
        for beta in sorted({float(r["param"]) for r in rows}):
            for algo in ALGO_ORDER:
                sub = [r for r in rows if r["algorithm"] == algo and float(r["param"]) == beta]
                if not sub:
                    continue
                spread = np.array([r["time_avg_spread"] for r in sub], dtype=float)
                minr = np.array([r["min_group_reach"] for r in sub], dtype=float)
                rt = np.array([r["runtime_s"] for r in sub], dtype=float)
                out.append({
                    "graph": name,
                    "beta": beta,
                    "algorithm": algo,
                    "mean_time_avg_spread": float(spread.mean()),
                    "std_time_avg_spread": float(spread.std()),
                    "mean_min_group_reach": float(minr.mean()),
                    "std_min_group_reach": float(minr.std()),
                    "mean_runtime_s": float(rt.mean()),
                    "n_trials": len(sub),
                })
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs", nargs="*", help="graph names (default: all nine)")
    ap.add_argument("--betas", default=None, help="comma-separated beta values (default: config)")
    ap.add_argument("--trials", type=int, default=None, help="trials per (graph, beta) (default: config)")
    ap.add_argument("--s16-graphs", default="all",
                    help="comma-separated graphs on which repeated_greedy_s16 runs, or 'all'")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="er only, beta=0.3, 1 trial, output to results_structural/control_smoke")
    args = ap.parse_args(argv)

    global S16_GRAPHS
    if args.smoke:
        names = ["er"]
        betas = [0.3]
        n_trials = 1
        out_root = args.out_dir or SMOKE_DIR
    else:
        names = args.graphs or list(GRAPH_NAMES)
        betas = [float(b) for b in args.betas.split(",")] if args.betas else None
        n_trials = args.trials
        out_root = args.out_dir or RESULTS_ROOT
    for n in names:
        if n not in CONFIGS:
            raise SystemExit(f"unknown graph {n!r}")
    if args.s16_graphs != "all":
        S16_GRAPHS = set(args.s16_graphs.split(","))

    t0 = time.time()
    os.makedirs(out_root, exist_ok=True)
    # Build every graph in the parent first so forked workers inherit it.
    stats = []
    for name in names:
        G = _graph(name)
        stats.append(graph_stats(name, G))
        print(f"[{name}] n={G.number_of_nodes()} arcs={G.number_of_edges()} "
              f"groups={graphs.group_sizes(G)}", flush=True)
    _write_csv(stats, os.path.join(out_root, "graph_stats.csv"))

    by_graph = {}
    for name in names:
        cfg = CONFIGS[name]
        betas_here = betas if betas is not None else list(cfg.BETA_VALUES)
        trials_here = n_trials if n_trials is not None else cfg.N_TRIALS
        jobs = [(name, "beta", t, float(b)) for b in betas_here for t in range(trials_here)]
        d = os.path.join(out_root, name)
        os.makedirs(d, exist_ok=True)
        ckpt = os.path.join(d, "checkpoint.jsonl")
        rows_all = []
        done = set()
        if os.path.exists(ckpt):
            with open(ckpt) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # truncated last line from an interrupted write
                    if tuple(rec["job"]) not in {tuple(j) for j in jobs}:
                        continue  # job not requested in this run
                    done.add(tuple(rec["job"]))
                    rows_all.extend(rec["rows"])
        todo = [j for j in jobs if tuple(j) not in done]
        print(f"[{name}] {len(done)} jobs from checkpoint, {len(todo)} to run", flush=True)
        tg = time.time()
        with mp.Pool(4) as pool, open(ckpt, "a") as fck:
            for i, (job, rows) in enumerate(pool.imap_unordered(_job_with_key, todo, chunksize=1)):
                rows_all.extend(rows)
                fck.write(json.dumps({"job": list(job), "rows": rows}) + "\n")
                fck.flush()
                el = time.time() - tg
                per_alg = ", ".join(f"{r['algorithm']}={r['runtime_s']:.1f}s" for r in rows)
                print(f"  [{name}] job {i + 1}/{len(todo)} beta={job[3]} trial={job[2]} "
                      f"elapsed={el:.0f}s ({per_alg})", flush=True)
        rows_all.sort(key=lambda r: (float(r["param"]), r["trial"], ALGO_ORDER.index(r["algorithm"])))
        _write_csv(rows_all, os.path.join(d, "beta_sweep.csv"))
        by_graph[name] = rows_all
        print(f"[{name}] done in {time.time() - tg:.0f}s (total {time.time() - t0:.0f}s)", flush=True)

    summary = summarize_rows(by_graph)
    with open(os.path.join(out_root, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"all done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
