#!/usr/bin/env python3
"""E4: graph-realization variability of MF-BWI-Fair vs repeated greedy (revision study).

For each of the nine structural families of run_structural_control.py, 8 independent
graph instances are generated with seeds distinct from the original instance
(seed = context_seed(family, 'realization_instance', k), k = 0..7). Same builders and
parameters as run_structural_control.py (n = 500, mean degree 6, fairness groups from
greedy-modularity communities for the unstructured families, planted blocks for SBM).

Per instance: beta in {0, 0.3}, q = 0.05, 2 trials (trial 0, 1), per-edge
p_plus ~ U(0.05, 0.15) as in the structural study. Algorithms: mf (MF-BWI-Fair,
spillover 0), mf_s (spillover 1.0 exact), rg16 (repeated greedy, 16 CRN samples,
lookahead 2, true parameters). Jobs: 9 families x 8 instances x 2 beta x 2 trials = 288.

Outputs under experiments/results_revision/realizations/:
  checkpoint.jsonl   one record per job
  jobs.csv           one row per (job, algorithm)
  instances.csv      one row per instance: family, instance, average clustering,
                     mean % gap to RG16 of mf and mf_s over its 4 jobs, rg16 mean spread
  summary.csv        per family: mean gap to RG16 of mf and of mf_s over the 8 instances,
                     between-instance SD of the per-instance gap, and a random-effects
                     style 95% t-interval (df = 7) over instance means; also the
                     paired mf_s - mf difference and average clustering (mean, SD)

Run:
  python3 experiments/run_revision_realizations.py --smoke   # builder check + one job
  python3 experiments/run_revision_realizations.py           # full E4 (2 workers)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import networkx
import numpy as np  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multigraph_common as MC  # noqa: E402
import revision_common as RC  # noqa: E402
import run_structural_control as RS  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "realizations")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "realizations")
FAMILIES = ["er", "regular", "cm_g2.5", "ws_r0.01", "ws_r0.2", "ws_r1.0",
            "sbm_mu0.05", "sbm_mu0.2", "sbm_mu0.5"]
N_INSTANCES = 8
BETAS = (0.0, 0.3)
Q = 0.05
TRIALS = (0, 1)
ALGOS = ["mf", "mf_s", "rg16"]
N = RS.N
MEAN_DEG = RS.MEAN_DEG

_CACHE = {}


def build_instance(family: str, seed: int):
    """Same generator as run_structural_control.build_graph, with an explicit seed.
    Returns the DiGraph with fairness groups set."""
    if family == "er":
        H = networkx.gnp_random_graph(N, MEAN_DEG / (N - 1), seed=seed)
        G = graphs._to_digraph_both_directions(H)
    elif family == "regular":
        H = networkx.random_regular_graph(MEAN_DEG, N, seed=seed)
        G = graphs._to_digraph_both_directions(H)
    elif family == "cm_g2.5":
        gamma, kmax = 2.5, 55
        kmin = RS._cm_kmin(gamma, kmax, MEAN_DEG)
        rng = np.random.default_rng(seed)
        ks = np.arange(kmin, kmax + 1)
        w = ks.astype(float) ** -gamma
        w /= w.sum()
        deg = rng.choice(ks, size=N, p=w)
        while deg.sum() % 2:
            deg = rng.choice(ks, size=N, p=w)
        M = networkx.configuration_model(deg.tolist(), seed=int(rng.integers(2**31 - 1)))
        H = networkx.Graph(M)
        H.remove_edges_from(list(networkx.selfloop_edges(H)))
        G = graphs._to_digraph_both_directions(H)
    elif family.startswith("ws_r"):
        p = float(family.split("_r")[1])
        H = networkx.watts_strogatz_graph(N, MEAN_DEG, p, seed=seed)
        G = graphs._to_digraph_both_directions(H)
    elif family.startswith("sbm_mu"):
        mu = float(family.split("_mu")[1])
        block = N // 4
        sizes = [block] * 4
        m_total = N * MEAN_DEG / 2
        intra_pairs = block * (block - 1) / 2
        inter_pairs = block * block * 6
        p_in = (1 - mu) * (m_total / 4) / intra_pairs
        p_out = mu * m_total / inter_pairs
        G = graphs.stochastic_block_model_graph(sizes, p_in, p_out, seed=seed)
        G.graph["group_min_size"] = "planted_block"
        return G
    else:
        raise ValueError(f"unknown family {family!r}")
    G.graph["group_min_size"] = RS.assign_groups_3_to_5(G, preferred_min_size=100)
    return G


def instance_seed(family: str, k: int) -> int:
    return MC.context_seed(family, "realization_instance", k)


def get_instance(family: str, k: int):
    key = (family, k)
    if key not in _CACHE:
        cfg = dataclasses.replace(RS.CONFIGS[family])
        _CACHE[key] = (cfg, build_instance(family, instance_seed(family, k)))
    return _CACHE[key]


def check_builders():
    """The explicit-seed builder with the ORIGINAL structural seed must reproduce
    run_structural_control.build_graph exactly (same arcs and groups)."""
    worst_ok = True
    for f in FAMILIES:
        A = build_instance(f, RS._graph_seed(f))
        B = RS.build_graph(f)
        same_arcs = sorted(A.edges()) == sorted(B.edges())
        same_groups = graphs.group_of_map(A) == graphs.group_of_map(B)
        print(f"  builder check {f:<11} arcs {'OK' if same_arcs else 'MISMATCH'}  "
              f"groups {'OK' if same_groups else 'MISMATCH'}", flush=True)
        worst_ok = worst_ok and same_arcs and same_groups
    if not worst_ok:
        raise SystemExit("builder check failed")


def job_fn(job):
    family, k, beta, trial = job
    beta = float(beta)
    cfg, G = get_instance(family, k)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "realization", k, trial)
    param = f"inst{k}_beta{beta}"
    clustering = float(networkx.average_clustering(G.to_undirected()))
    rows = []
    B, a0 = cfg.B, cfg.DEFAULT_ALPHA_FAIR
    for algo in ALGOS:
        if algo == "mf":
            traj, rt = RC.controller_run(G, cfg, beta, qr, trial_seed, "realization", param,
                                         lambda p, q: MFBWIFair(G, budget=B, alpha_fair=a0))
        elif algo == "mf_s":
            traj, rt = RC.controller_run(G, cfg, beta, qr, trial_seed, "realization", param,
                                         lambda p, q: MFBWIFair(G, budget=B, alpha_fair=a0, spillover=1.0))
        else:
            traj, rt = RC.rg16_true_run(G, cfg, beta, qr, trial_seed, "realization", param)
        row = MC.metrics_row("realization", param, algo, trial, traj, go, gs, rt)
        row.update({"family": family, "instance": k, "beta": beta, "q": Q, "trial": trial,
                    "algorithm": algo, "avg_clustering": clustering})
        rows.append(row)
    rg = next(r["time_avg_spread"] for r in rows if r["algorithm"] == "rg16")
    for r in rows:
        r["gap_pct_vs_rg16"] = RC.gap_pct(r["time_avg_spread"], rg)
    return rows


def instance_table(rows):
    out = []
    for f in FAMILIES:
        for k in range(N_INSTANCES):
            sub = [r for r in rows if r["family"] == f and r["instance"] == k]
            if not sub:
                continue
            mf = [r["gap_pct_vs_rg16"] for r in sub if r["algorithm"] == "mf"]
            mfs = [r["gap_pct_vs_rg16"] for r in sub if r["algorithm"] == "mf_s"]
            rg = [r["time_avg_spread"] for r in sub if r["algorithm"] == "rg16"]
            out.append({
                "family": f, "instance": k, "n_jobs": len(mf),
                "avg_clustering": sub[0]["avg_clustering"],
                "gap_mf_pct": float(np.mean(mf)), "gap_mf_s_pct": float(np.mean(mfs)),
                "mean_rg16_time_avg_spread": float(np.mean(rg)),
            })
    return out


def family_summary(inst_rows):
    out = []
    for f in FAMILIES:
        sub = [r for r in inst_rows if r["family"] == f]
        if not sub:
            continue
        g_mf = np.array([r["gap_mf_pct"] for r in sub])
        g_mfs = np.array([r["gap_mf_s_pct"] for r in sub])
        cl = np.array([r["avg_clustering"] for r in sub])
        m_mf, lo_mf, hi_mf = RC.t_interval(g_mf)
        m_mfs, lo_mfs, hi_mfs = RC.t_interval(g_mfs)
        m_d, lo_d, hi_d = RC.t_interval(g_mfs - g_mf)
        out.append({
            "family": f, "n_instances": len(sub),
            "mean_gap_mf_pct": m_mf, "ci95_lo_mf": lo_mf, "ci95_hi_mf": hi_mf,
            "between_instance_sd_gap_mf": float(g_mf.std(ddof=1)) if len(g_mf) > 1 else float("nan"),
            "mean_gap_mf_s_pct": m_mfs, "ci95_lo_mf_s": lo_mfs, "ci95_hi_mf_s": hi_mfs,
            "between_instance_sd_gap_mf_s": float(g_mfs.std(ddof=1)) if len(g_mfs) > 1 else float("nan"),
            "mean_diff_mf_s_minus_mf_pp": m_d, "ci95_lo_diff": lo_d, "ci95_hi_diff": hi_d,
            "mean_avg_clustering": float(cl.mean()), "sd_avg_clustering": float(cl.std(ddof=1)),
        })
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="builder check, then one job (er, instance 0)")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE_DIR if args.smoke else OUT_DIR
    t0 = time.time()
    if args.smoke:
        check_builders()
        jobs = [("er", 0, 0.3, 0)]
    else:
        jobs = [(f, k, b, t) for f in FAMILIES for k in range(N_INSTANCES) for b in BETAS for t in TRIALS]

    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = RC.flatten(per_job)
    RC.write_csv(rows, os.path.join(out, "jobs.csv"),
                 ["family", "instance", "beta", "q", "trial", "algorithm", "sweep", "param",
                  "time_avg_spread", "min_group_reach", "runtime_s", "avg_clustering", "gap_pct_vs_rg16"])
    inst = instance_table(rows)
    RC.write_csv(inst, os.path.join(out, "instances.csv"))
    summ = family_summary(inst)
    RC.write_csv(summ, os.path.join(out, "summary.csv"))
    print(f"{'family':<11}{'mf gap%':>9}{'CI lo':>8}{'CI hi':>8}{'sd_inst':>9}{'mf_s gap%':>11}"
          f"{'CI lo':>8}{'CI hi':>8}{'sd_inst':>9}{'clust':>8}", flush=True)
    for r in summ:
        print(f"{r['family']:<11}{r['mean_gap_mf_pct']:>9.2f}{r['ci95_lo_mf']:>8.2f}{r['ci95_hi_mf']:>8.2f}"
              f"{r['between_instance_sd_gap_mf']:>9.2f}{r['mean_gap_mf_s_pct']:>11.2f}"
              f"{r['ci95_lo_mf_s']:>8.2f}{r['ci95_hi_mf_s']:>8.2f}{r['between_instance_sd_gap_mf_s']:>9.2f}"
              f"{r['mean_avg_clustering']:>8.3f}", flush=True)
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
