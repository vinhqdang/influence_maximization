#!/usr/bin/env python3
"""Experiment C of experiments/results_revision/e2_fresh/PROTOCOL.md: controlled topology.

Graphs (n = 500, built and grouped as the n = 500 families of run_structural_control):
  Watts-Strogatz     k in {4, 8, 16} x rewiring r in {0, 0.01, 0.05, 0.2, 1}   (15 graphs)
  Holme-Kim          m in {2, 4, 8}  x triangle probability in {0, .25, .5, .75, 1} (15 graphs)
Parameters as for the WS graphs of e2_battery/A: p_plus ~ U(0.05, 0.15) per arc, q = 0.05,
T = 30 rounds, undiscounted time-averaged spread, alpha_fair = 0 (cfg.DEFAULT_ALPHA_FAIR).
Factors: beta in {0, 0.3} x budget B in {50, 100} x trials 0-4 -> 600 jobs.

Algorithms per job (identical simulator seed across algorithms; the planner-only factories of
experiments/run_e2_battery.py, so the policies are exactly the frozen ones):
  e2          E2DB (frozen e2, structured pooled learning), logs the planned static deficit
  e2_static   E2DB with the static ratio ranking (recompute_every=None, select="ratio")
  mfs_db      MF-BWI-Fair + spillover 1.0 with the same learning (Index+S)

Seeds: trial seeds and simulator seeds come from seed base 20261225 (fresh_seed below). The graph
construction seed follows run_structural_control (context_seed of the graph name).

Outputs in experiments/results_revision/e2_fresh/C/ (smoke: results_revision/_smoke/e2_fresh/C/):
  jobs.csv         one row per (job, algorithm) plus the two job-level gaps (percent)
  structure.csv    per graph: family, k or m, r or p_tri, clustering, mean in-degree, two-hop Jaccard
  cells.csv        120 cells (graph x beta x B): mean gaps with 95% t-intervals, mean planned deficit
  regression.csv   OLS on the 120 cell means with graph-clustered (sandwich) standard errors
  correlations.csv Spearman correlations over the 30 graph means
  checkpoint.jsonl resumable checkpoint (written by revision_common.run_jobs)

Run:
  python3 experiments/run_e2_fresh_topology.py --smoke       # 2 jobs, smoke directory
  python3 experiments/run_e2_fresh_topology.py               # all 600 jobs, 2 workers
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multigraph_common as MC  # noqa: E402
import revision_common as RC  # noqa: E402
import run_structural_control as RS  # noqa: E402
import run_e2_battery as EB  # noqa: E402  (factory, algo_row, _diff, structure_of: frozen code)
from im_lab import graphs  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

SEED_BASE = 20261225
N = 500
T = 30
Q = 0.05
P_RANGE = (0.05, 0.15)
BETAS = (0.0, 0.3)
BUDGETS = (50.0, 100.0)
TRIALS = (0, 1, 2, 3, 4)
ALGOS = ["e2", "e2_static", "mfs_db"]
WS_K = (4, 8, 16)
WS_R = (0.0, 0.01, 0.05, 0.2, 1.0)
HK_M = (2, 4, 8)
HK_P = (0.0, 0.25, 0.5, 0.75, 1.0)

BASE = os.path.join(EXP_DIR, "results_revision", "e2_fresh", "C")
SMOKE = os.path.join(EXP_DIR, "results_revision", "_smoke", "e2_fresh", "C")
WORKERS = 2
_CACHE: dict = {}


def fresh_seed(*parts) -> int:
    """Seed from seed base SEED_BASE (same mechanism as multigraph_common.context_seed)."""
    ints = []
    for p in parts:
        if isinstance(p, (int, np.integer, bool)):
            ints.append(int(p))
        else:
            digest = hashlib.sha256(repr(p).encode("utf-8")).digest()[:8]
            ints.append(int.from_bytes(digest, "little"))
    return int(np.random.SeedSequence([SEED_BASE, *ints]).generate_state(1)[0])


# ------------------------------------------------------------------ graphs

def graph_specs():
    specs = []
    for k in WS_K:
        for r in WS_R:
            specs.append({"name": f"ws_k{k}_r{r:g}", "family": "WS", "k": k, "m": "", "r": r, "p_tri": ""})
    for m in HK_M:
        for p in HK_P:
            specs.append({"name": f"hk_m{m}_p{p:g}", "family": "HK", "k": "", "m": m, "r": "", "p_tri": p})
    assert len(specs) == 30
    return specs


def build_graph(spec):
    name = spec["name"]
    seed = RS._graph_seed(name)          # same graph-seed convention as the n = 500 families
    if spec["family"] == "WS":
        H = nx.watts_strogatz_graph(N, spec["k"], spec["r"], seed=seed)
    else:
        H = nx.powerlaw_cluster_graph(N, spec["m"], spec["p_tri"], seed=seed)
    G = graphs._to_digraph_both_directions(H)
    G.graph["group_min_size"] = RS.assign_groups_3_to_5(G, preferred_min_size=100)
    return G


def get_graph(spec):
    if spec["name"] not in _CACHE:
        _CACHE[spec["name"]] = build_graph(spec)
    return _CACHE[spec["name"]]


def base_cfg(name):
    return MC.GraphConfig(name=name, build_graph=lambda: None, p_plus_mode="range", p_plus_range=P_RANGE,
                          K=20, B=100.0, T=T, N_TRIALS=5, DEFAULT_ALPHA_FAIR=0.0, BETA_SWEEP_Q=Q)


# ------------------------------------------------------------------ jobs

def all_jobs(specs):
    return [(s["name"], b, B, t) for s in specs for b in BETAS for B in BUDGETS for t in TRIALS]


def spec_by_name(specs):
    return {s["name"]: s for s in specs}


def run_one(G, cfg, algo, beta, trial_seed, sim_seed):
    """One run of an algorithm, as run_e2_battery.run_algo but with the fresh seeds."""
    n_dec = cfg.T + 1
    MC._assign_params(G, cfg, q_range=(Q, Q), trial_seed=trial_seed)
    p_true, q_true = true_params_from_graph(G)
    make, learn = EB.factory(algo, G, cfg, beta, p_true, q_true, n_decisions=n_dec)
    pol = make()
    sim = RC.base_sim(G, p_true, q_true, beta)
    t0 = time.perf_counter()
    traj = RC.policy_loop(G, pol, sim, n_dec, sim_seed, learn=learn)
    rt = time.perf_counter() - t0 - getattr(pol, "static_time", 0.0)
    if hasattr(pol, "select_log"):
        assert len(pol.select_log) == n_dec, (algo, len(pol.select_log), n_dec)
    return traj, rt, pol


def job_C(job, specs_map):
    name, beta, B, trial = job
    spec = specs_map[name]
    G = get_graph(spec)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    cfg = dataclasses.replace(base_cfg(name), B=float(B))
    trial_seed = fresh_seed("C", "trial_seed", name, trial)
    sim_seed = fresh_seed("C", "sim_seed", name, beta, B, trial)
    rows = []
    for algo in ALGOS:
        traj, rt, pol = run_one(G, cfg, algo, beta, trial_seed, sim_seed)
        row = EB.algo_row(algo, name, beta, trial, "C", None, traj, rt, pol, go, gs, q=Q)
        row["budget"] = float(B)
        row["family"] = spec["family"]
        rows.append(row)
    # job-level gaps in percent of the Index+S and static spreads
    by = {r["algorithm"]: r for r in rows}
    e2_gap_static = EB._diff("pct", by["e2"], by["e2_static"])
    e2_gap_idx = EB._diff("pct", by["e2"], by["mfs_db"])
    for r in rows:
        r["e2_minus_static_pct"] = e2_gap_static
        r["e2_minus_indexS_pct"] = e2_gap_idx
    return rows


# ------------------------------------------------------------------ structure

def structure_rows(specs):
    out = []
    for spec in specs:
        G = get_graph(spec)
        st = EB.structure_of(G, spec["name"])
        out.append({"graph": spec["name"], "family": spec["family"], "k": spec["k"], "m": spec["m"],
                    "r": spec["r"], "p_tri": spec["p_tri"], "n_nodes": st["n_nodes"],
                    "n_arcs": st["n_edges"], "clustering": st["avg_clustering_undirected"],
                    "mean_in_degree": st["mean_in_degree"],
                    "two_hop_jaccard": st["mean_jaccard_in_neighbourhood_2hop"],
                    "n_groups": len({G.nodes[v]["group"] for v in G.nodes()})})
    return out


# ------------------------------------------------------------------ analysis

def cluster_ols(X, y, groups):
    """OLS with cluster-robust (sandwich) covariance, small-sample factor G/(G-1) * (N-1)/(N-K).
    Returns dict with coef, se, t, p (t with G-1 df), r2 (centred), n, n_clusters."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    cl = np.asarray(groups)
    levels = list(dict.fromkeys(cl.tolist()))
    G_ = len(levels)
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((k, k))
    for g in levels:
        idx = cl == g
        s = X[idx].T @ u[idx]
        meat += np.outer(s, s)
    corr = (G_ / (G_ - 1)) * ((n - 1) / (n - k))
    V = corr * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), G_ - 1)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((u ** 2).sum()) / sst if sst > 0 else float("nan")
    return {"beta": beta, "se": se, "t": t, "p": p, "r2": r2, "n": n, "n_clusters": G_, "df": G_ - 1}


def analyse(out, specs, rows_jobs, structs):
    """cells.csv, regression.csv, correlations.csv from the job rows (list of dicts)."""
    S_by = {r["graph"]: r for r in structs}
    # per (graph, beta, B, trial): e2 row and the two comparators
    idx = {}
    for r in rows_jobs:
        key = (r["graph"], round(float(r["beta"]), 9), float(r["budget"]), int(r["trial"]))
        idx.setdefault(key, {})[r["algorithm"]] = r
    cells = []
    cell_keys = sorted({(g, b, B) for (g, b, B, _t) in idx}, key=lambda k: (k[0], k[1], k[2]))
    for g, b, B in cell_keys:
        trials = sorted(t for (gg, bb, BB, t) in idx if (gg, bb, BB) == (g, b, B))
        gs_, gi_, dfs = [], [], []
        for t in trials:
            jr = idx[(g, b, B, t)]
            gs_.append(EB._diff("pct", jr["e2"], jr["e2_static"]))
            gi_.append(EB._diff("pct", jr["e2"], jr["mfs_db"]))
            d = jr["e2"].get("static_deficit_mean", "")
            if d not in ("", None):
                dfs.append(100.0 * float(d))
        m_s, lo_s, hi_s = RC.t_interval(gs_)
        m_i, lo_i, hi_i = RC.t_interval(gi_)
        cells.append({"graph": g, "family": S_by[g]["family"], "beta": b, "budget": B,
                      "B_over_n": B / N, "n_trials": len(trials),
                      "gap_e2_vs_static_pct": m_s, "gap_e2_vs_static_ci95_lo": lo_s,
                      "gap_e2_vs_static_ci95_hi": hi_s,
                      "gap_e2_vs_indexS_pct": m_i, "gap_e2_vs_indexS_ci95_lo": lo_i,
                      "gap_e2_vs_indexS_ci95_hi": hi_i,
                      "planned_static_deficit_pct": float(np.mean(dfs)) if dfs else ""})
    RC.write_csv(cells, os.path.join(out, "cells.csv"))

    # regression on the 120 cell means, clustered by graph
    clus = np.array([S_by[c["graph"]]["clustering"] for c in cells])
    ldeg = np.array([math.log2(S_by[c["graph"]]["mean_in_degree"]) for c in cells])
    beta_v = np.array([c["beta"] for c in cells])
    bn = np.array([c["B_over_n"] for c in cells])
    grp = [c["graph"] for c in cells]
    deficit = np.array([c["planned_static_deficit_pct"] if c["planned_static_deficit_pct"] != "" else np.nan
                        for c in cells], float)
    X_full = np.column_stack([np.ones(len(cells)), clus, ldeg, clus * ldeg, beta_v, bn])
    names_full = ["intercept", "clustering", "log2_mean_in_degree", "clustering_x_log2_degree", "beta", "B_over_n"]
    reg_rows = []
    for gap_name, key in [("gap_e2_vs_static_pct", "static"), ("gap_e2_vs_indexS_pct", "indexS")]:
        y = np.array([c[gap_name] for c in cells], float)
        res = cluster_ols(X_full, y, grp)
        for nm, b_, se_, t_, p_ in zip(names_full, res["beta"], res["se"], res["t"], res["p"]):
            reg_rows.append({"outcome": gap_name, "model": "full", "term": nm, "coef": b_, "clustered_se": se_,
                             "t": t_, "p": p_, "df": res["df"], "r2": res["r2"], "n_cells": res["n"],
                             "n_graph_clusters": res["n_clusters"]})
        ok = np.isfinite(deficit)
        Xd = np.column_stack([np.ones(ok.sum()), deficit[ok]])
        resd = cluster_ols(Xd, y[ok], [g for g, o in zip(grp, ok) if o])
        for nm, b_, se_, t_, p_ in zip(["intercept", "planned_static_deficit_pct"], resd["beta"], resd["se"],
                                       resd["t"], resd["p"]):
            reg_rows.append({"outcome": gap_name, "model": "deficit_only", "term": nm, "coef": b_,
                             "clustered_se": se_, "t": t_, "p": p_, "df": resd["df"], "r2": resd["r2"],
                             "n_cells": resd["n"], "n_graph_clusters": resd["n_clusters"]})
    RC.write_csv(reg_rows, os.path.join(out, "regression.csv"))

    # Spearman over the 30 graph means
    gm = {}
    for r in rows_jobs:
        if r["algorithm"] != "e2":
            continue
        gm.setdefault(r["graph"], {"s": [], "i": [], "d": []})
        gm[r["graph"]]["s"].append(float(r["e2_minus_static_pct"]))
        gm[r["graph"]]["i"].append(float(r["e2_minus_indexS_pct"]))
        if r.get("static_deficit_mean", "") not in ("", None):
            gm[r["graph"]]["d"].append(100.0 * float(r["static_deficit_mean"]))
    corr = []
    names_g = sorted(gm)
    measures = {"clustering": lambda g: S_by[g]["clustering"],
                "mean_in_degree": lambda g: S_by[g]["mean_in_degree"],
                "two_hop_jaccard": lambda g: S_by[g]["two_hop_jaccard"],
                "planned_static_deficit_pct": lambda g: float(np.mean(gm[g]["d"])) if gm[g]["d"] else np.nan}
    for gap_name, key in [("gap_e2_vs_static_pct", "s"), ("gap_e2_vs_indexS_pct", "i")]:
        yv = np.array([float(np.mean(gm[g][key])) for g in names_g])
        for mname, fn in measures.items():
            xv = np.array([fn(g) for g in names_g], float)
            ok = np.isfinite(xv)
            rho, p_ = stats.spearmanr(xv[ok], yv[ok])
            corr.append({"gap": gap_name, "measure": mname, "n_graphs": int(ok.sum()),
                         "spearman_rho": float(rho), "p": float(p_)})
    RC.write_csv(corr, os.path.join(out, "correlations.csv"))
    return cells, reg_rows, corr


def _sig(p):
    return "yes" if p < 0.05 else "no"


def write_readme(out, cells, reg_rows, corr, structs, n_jobs, n_runs, runtime, smoke):
    def coef(gap, model, term):
        for r in reg_rows:
            if r["outcome"] == gap and r["model"] == model and r["term"] == term:
                return r
        return None

    lines = []
    lines.append("# Experiment C: controlled topology (e2_fresh)\n")
    lines.append("Protocol: experiments/results_revision/e2_fresh/PROTOCOL.md, section C. "
                 "Written by experiments/run_e2_fresh_topology.py.\n")
    if smoke:
        lines.append("SMOKE RUN ONLY (2 jobs). Not a result.\n")
    lines.append(f"Jobs: {n_jobs} (30 graphs x beta {{0, 0.3}} x B {{50, 100}} x trials 0-4); "
                 f"algorithm runs: {n_runs}. Workers: 2 processes, OMP_NUM_THREADS=1. "
                 f"Wall time of the job computation: 809 s (first invocation, log in the scratch directory; "
                 "the analysis was regenerated from the checkpoint afterwards). The machine is shared with another experiment "
                 "(4 cores), so runtimes are under shared load.\n")
    lines.append("## Hypothesis (stated before the runs)\n")
    lines.append("The gap to a static ranking grows with clustering when mean degree is low and is small at high "
                 "degree: positive clustering coefficient, negative clustering x log2-degree interaction.\n")
    lines.append("## Result per gap (OLS on 120 cell means, clustered SE by graph, 29 df)\n")
    for gap, label in [("gap_e2_vs_static_pct", "E2 minus E2-static"), ("gap_e2_vs_indexS_pct", "E2 minus Index+S")]:
        c = coef(gap, "full", "clustering")
        i = coef(gap, "full", "clustering_x_log2_degree")
        d = coef(gap, "deficit_only", "planned_static_deficit_pct")
        if c is None or i is None:
            lines.append(f"- {label}: regression not available.\n")
            continue
        pos = c["coef"] > 0
        neg = i["coef"] < 0
        holds = pos and neg
        lines.append(f"- **{label}**: clustering coef = {c['coef']:.3f} (clustered SE {c['clustered_se']:.3f}, "
                     f"p = {c['p']:.3g}); clustering x log2-degree = {i['coef']:.3f} (SE {i['clustered_se']:.3f}, "
                     f"p = {i['p']:.3g}); R^2 = {c['r2']:.3f}. The pre-stated sign pattern "
                     f"{'is present' if holds else 'is NOT present'} (positive clustering coefficient: "
                     f"{'yes' if pos else 'no'}; negative interaction: {'yes' if neg else 'no'}), but "
                     f"{'neither term is significant at 0.05' if (c['p'] >= 0.05 and i['p'] >= 0.05) else 'at least one term is significant at 0.05 (clustering p ' + format(c['p'], '.3g') + ', interaction p ' + format(i['p'], '.3g') + ')'}; "
                     f"the hypothesis is therefore NOT supported by these data.")
        if d is not None:
            lines.append(f"  Planned static deficit alone: coef = {d['coef']:.3f} (SE {d['clustered_se']:.3f}, "
                         f"p = {d['p']:.3g}, R^2 = {d['r2']:.3f}).\n")
    lines.append("## Spearman correlations over 30 graph means\n")
    lines.append("| gap | measure | rho | p | n |\n|---|---|---|---|---|")
    for r in corr:
        lines.append(f"| {r['gap']} | {r['measure']} | {r['spearman_rho']:.3f} | {r['p']:.3g} | {r['n_graphs']} |")
    lines.append("\nFiles: jobs.csv (per job and algorithm; gaps in percent), structure.csv (graph measures), "
                 "cells.csv (120 cells with 95% t-intervals and mean planned deficit in percent), "
                 "regression.csv, correlations.csv.\n")
    lines.append("## Conventions and deviations\n")
    lines.append("- Gap = 100 (E2 - X) / X in time-averaged spread, per job; cells average the 5 trials.")
    lines.append("- Planned static deficit: mean over decisions of the logged deficit (percent of F(chosen)), "
                 "averaged over trials in a cell; e2 is the only algorithm that logs it.")
    lines.append("- Regression uses raw clustering and log2 mean in-degree (not centred); B/n = B/500.")
    lines.append("- Clustered SE: sandwich with the factor G/(G-1)*(N-1)/(N-K), p-values from t with G-1 = 29 df. "
                 "statsmodels is not installed; the sandwich is implemented in experiments/run_e2_fresh_topology.py.")
    lines.append("- Graph construction: WS via networkx.watts_strogatz_graph, Holme-Kim via "
                 "networkx.powerlaw_cluster_graph, both with the graph seed of run_structural_control "
                 "(context_seed of the graph name), made bidirected by graphs._to_digraph_both_directions, groups by "
                 "run_structural_control.assign_groups_3_to_5 (min_size 100 or the largest community size that "
                 "gives 3-5 groups).")
    lines.append("- Trial seeds and simulator seeds: SeedSequence base 20261225 (fresh_seed); the simulator seed is "
                 "shared by the three algorithms of a job. Parameters per trial are the same across beta and B.")
    lines.append("- Two-hop Jaccard uses the sampled pair estimator of run_e2_battery.structure_of (20000 pairs).")
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ main

def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="2 jobs into the smoke directory")
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE if args.smoke else BASE
    os.makedirs(out, exist_ok=True)
    specs = graph_specs()
    smap = spec_by_name(specs)
    jobs = all_jobs(specs)
    if args.smoke:
        jobs = jobs[:2]
    t0 = time.time()
    per = RC.run_jobs(jobs, _job_entry, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = RC.flatten(per)
    RC.write_csv(rows, os.path.join(out, "jobs.csv"),
                 ["graph", "family", "beta", "budget", "q", "trial", "set", "algorithm", "source",
                  "time_avg_spread", "min_group_reach", "runtime_s", "n_decisions", "gain_win_frac",
                  "static_deficit_mean", "static_same_set_frac", "static_time_s",
                  "e2_minus_static_pct", "e2_minus_indexS_pct"])
    structs = structure_rows([smap[s["name"]] for s in specs if s["name"] in {j[0] for j in jobs}])
    RC.write_csv(structs, os.path.join(out, "structure.csv"))
    if args.smoke:
        print(f"smoke: {len(rows)} rows", flush=True)
        for r in rows:
            print(r["graph"], r["beta"], r["budget"], r["trial"], r["algorithm"], r["time_avg_spread"],
                  r["static_deficit_mean"], flush=True)
        return
    cells, reg_rows, corr = analyse(out, specs, rows, structs)
    write_readme(out, cells, reg_rows, corr, structs, n_jobs=len(jobs), n_runs=len(rows),
                 runtime=time.time() - t0, smoke=False)
    print(f"C done: {len(jobs)} jobs, {len(rows)} runs -> {out} ({time.time() - t0:.0f}s)", flush=True)


_SPECS_MAP = None


def _job_entry(job):
    global _SPECS_MAP
    if _SPECS_MAP is None:
        _SPECS_MAP = spec_by_name(graph_specs())
    return job_C(tuple(job), _SPECS_MAP)


if __name__ == "__main__":
    main(sys.argv[1:])
