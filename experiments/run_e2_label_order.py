#!/usr/bin/env python3
"""Node-label-order corrections of experiments/results_revision/e2_fresh/ADDENDUM_label_order.md.

C2  experiment C (run_e2_fresh_topology.py: same 30 graphs, betas, budgets, trials, seeds, algorithms,
    analysis) on label-permuted graphs. Outputs: results_revision/e2_fresh/C_shuffled/.
    Also compare_with_C.csv (C vs C2 gaps and relative change of mean spreads).
L   battery part A (run_e2_battery.py) on label-permuted graphs: the dev job set of part A (trials 0-3,
    0-1 on ca_grqc; all stored betas), algorithms e2, e2_static, mfs_db (Index+S), mf_db (Index),
    ci_db (CI), with the battery's own factories, trial seeds and simulator seeds.
    Outputs: results_revision/e2_fresh/L/.

Label permutation (both parts): the nodes of a graph in sorted order s_0 < ... < s_{n-1};
perm = default_rng(SeedSequence([20261226, crc32(graph name)])).permutation(n); the original node s_j
becomes node perm[j]. Arcs are relabelled (s_j, s_k) -> (perm[j], perm[k]) and inserted in sorted
order. Node attributes (group) are copied, G.graph is copied, p and q are assigned after relabelling by
the existing trial-seed mechanism inside each run. Sanity checks are asserted in check_relabel().

Runs (4 worker processes at most, OMP_NUM_THREADS=1, checkpointed per job):
  python3 experiments/run_e2_label_order.py C2 --smoke     # 2 jobs, results_revision/_smoke/e2_fresh/
  python3 experiments/run_e2_label_order.py C2             # 600 jobs + analysis
  python3 experiments/run_e2_label_order.py L --smoke      # reproduction check + 2 jobs (smoke dir)
  python3 experiments/run_e2_label_order.py L              # reproduction check -> timing and fallback
                                                           # decision (fallback_decision.json) -> full run
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multigraph_common as MC  # noqa: E402
import revision_common as RC  # noqa: E402
import run_costate_allgraphs as AG  # noqa: E402
import run_e2_battery as EB  # noqa: E402  (factories, run_algo, algo_row, a_jobs: frozen code)
import run_e2_fresh_topology as FT  # noqa: E402  (job_C, analyse, write_readme, structure_rows: frozen code)
import run_spillover_full as S  # noqa: E402
from im_lab import graphs  # noqa: E402

PERM_SEED_BASE = 20261226
WORKERS = 4
MAX_WORKERS = 4
LIMIT_S = 3 * 3600.0
FRESH = os.path.join(EXP_DIR, "results_revision", "e2_fresh")
C2_DIR = os.path.join(FRESH, "C_shuffled")
C2_SMOKE = os.path.join(EXP_DIR, "results_revision", "_smoke", "e2_fresh", "C_shuffled")
L_DIR = os.path.join(FRESH, "L")
L_SMOKE = os.path.join(EXP_DIR, "results_revision", "_smoke", "e2_fresh", "L")
C_JOBS = os.path.join(FRESH, "C", "jobs.csv")
A_JOBS = os.path.join(EB.BASE, "A", "jobs.csv")
L_ALGOS = ["e2", "e2_static", "mfs_db", "mf_db", "ci_db"]
L_NAMES = {"e2": "E2", "e2_static": "E2-static", "mfs_db": "Index+S", "mf_db": "Index", "ci_db": "CI"}
GAPS = [("e2", "e2_static", "E2 vs E2-static"), ("e2", "mfs_db", "E2 vs Index+S"),
        ("e2", "mf_db", "E2 vs Index"), ("e2", "ci_db", "E2 vs CI")]
RANK_ONCE = ["e2_static", "mfs_db", "mf_db"]
WS_GRAPHS = ["ws_r0.01", "ws_r0.2", "ws_r1.0"]
CA = "ca_grqc"
C2_FIELDS = ["graph", "family", "beta", "budget", "q", "trial", "set", "algorithm", "source",
             "time_avg_spread", "min_group_reach", "runtime_s", "n_decisions", "gain_win_frac",
             "static_deficit_mean", "static_same_set_frac", "static_time_s",
             "e2_minus_static_pct", "e2_minus_indexS_pct"]


# ============================================================== relabelling

def label_perm(name, n):
    rng = np.random.default_rng(np.random.SeedSequence([PERM_SEED_BASE, zlib.crc32(name.encode("utf-8"))]))
    return rng.permutation(n)


def relabel(G, name):
    """Copy of G with node labels permuted as described in the module docstring. Returns (H, perm)."""
    nodes = sorted(G.nodes())
    n = len(nodes)
    pos = {v: j for j, v in enumerate(nodes)}
    perm = label_perm(name, n)
    H = nx.DiGraph()
    H.graph.update(G.graph)
    attrs = [None] * n
    for j, v in enumerate(nodes):
        attrs[int(perm[j])] = dict(G.nodes[v])
    for i in range(n):
        H.add_node(i, **attrs[i])
    arcs = sorted(((int(perm[pos[u]]), int(perm[pos[v]]), dict(d)) for u, v, d in G.edges(data=True)),
                  key=lambda a: (a[0], a[1]))
    for a, b, d in arcs:
        H.add_edge(a, b, **d)
    check_relabel(G, H, pos, perm)
    return H, perm


def check_relabel(G, H, pos, perm):
    n = G.number_of_nodes()
    assert H.number_of_nodes() == n and H.number_of_edges() == G.number_of_edges()
    assert sorted(d for _, d in G.in_degree()) == sorted(d for _, d in H.in_degree()), "in-degree multiset"
    assert sorted(d for _, d in G.out_degree()) == sorted(d for _, d in H.out_degree()), "out-degree multiset"
    assert graphs.group_sizes(G) == graphs.group_sizes(H), "group sizes"
    assert list(H.nodes()) == list(range(n)), "node order"
    mapped = {(int(perm[pos[u]]), int(perm[pos[v]])) for u, v in G.edges()}
    assert mapped == set(H.edges()), "arc mapping"
    for v in G.nodes():
        assert H.nodes[int(perm[pos[v]])] == G.nodes[v], "node attributes"
    assert dict(H.graph) == dict(G.graph), "graph attributes"
    cG = nx.average_clustering(G.to_undirected())
    cH = nx.average_clustering(H.to_undirected())
    assert abs(cG - cH) < 1e-12, ("clustering", cG, cH)


# ============================================================== C2

_C2_CACHE = {}


def get_graph_c2(spec):
    """Relabelled version of run_e2_fresh_topology.get_graph (same graph, permuted labels)."""
    name = spec["name"]
    if name not in _C2_CACHE:
        H, _perm = relabel(FT.build_graph(spec), name)
        _C2_CACHE[name] = H
    return _C2_CACHE[name]


# job_C and structure_rows of run_e2_fresh_topology look up get_graph at call time: relabelled graphs now.
FT.get_graph = get_graph_c2
_SPECS = None


def _c2_job(job):
    global _SPECS
    if _SPECS is None:
        _SPECS = FT.spec_by_name(FT.graph_specs())
    return FT.job_C(tuple(job), _SPECS)


def _spread_index(rows, algos):
    idx = {}
    for r in rows:
        key = (r["graph"], round(float(r["beta"]), 9), float(r["budget"]), int(r["trial"]))
        idx.setdefault(key, {})[r["algorithm"]] = float(r["time_avg_spread"])
    return {k: v for k, v in idx.items() if all(a in v for a in algos)}


def compare_with_c(c2_rows, out, smap):
    """compare_with_C.csv: per graph, gaps (E2 vs E2-static, E2 vs Index+S) in C and C2 with 95% t-intervals
    over jobs, and the relative change of the mean spread of each algorithm from C to C2."""
    c_rows = EB._read(C_JOBS)
    cA = _spread_index(c_rows, FT.ALGOS)
    cB = _spread_index(c2_rows, FT.ALGOS)
    # the stored gap columns of C must equal the gaps recomputed from its spreads (same formula)
    stored_gap = {}
    for r in c_rows:
        if r["algorithm"] == "e2":
            stored_gap[(r["graph"], round(float(r["beta"]), 9), float(r["budget"]), int(r["trial"]))] = \
                float(r["e2_minus_static_pct"])
    worst = max(abs(stored_gap[k] - (100.0 * (cA[k]["e2"] - cA[k]["e2_static"]) / cA[k]["e2_static"]))
                for k in cA if k in stored_gap)
    assert worst < 1e-9, f"C gap recomputation differs from stored column by {worst}"
    rows = []
    for g in sorted({k[0] for k in cB}):
        keys = sorted(k for k in cB if k[0] == g and k in cA)
        rec = {"graph": g, "family": smap[g]["family"], "n_jobs": len(keys)}
        for tag, idx in (("C", cA), ("C2", cB)):
            gs_ = [100.0 * (idx[k]["e2"] - idx[k]["e2_static"]) / idx[k]["e2_static"] for k in keys]
            gi_ = [100.0 * (idx[k]["e2"] - idx[k]["mfs_db"]) / idx[k]["mfs_db"] for k in keys]
            m, lo, hi = RC.t_interval(gs_)
            rec.update({f"gap_e2_vs_static_{tag}_pct": m, f"gap_e2_vs_static_{tag}_ci95_lo": lo,
                        f"gap_e2_vs_static_{tag}_ci95_hi": hi})
            m, lo, hi = RC.t_interval(gi_)
            rec.update({f"gap_e2_vs_indexS_{tag}_pct": m, f"gap_e2_vs_indexS_{tag}_ci95_lo": lo,
                        f"gap_e2_vs_indexS_{tag}_ci95_hi": hi})
        for a in FT.ALGOS:
            mc = float(np.mean([cA[k][a] for k in keys]))
            mc2 = float(np.mean([cB[k][a] for k in keys]))
            rec[f"mean_spread_C_{a}"] = mc
            rec[f"mean_spread_C2_{a}"] = mc2
            rec[f"rel_change_spread_{a}_pct"] = 100.0 * (mc2 - mc) / mc
        rows.append(rec)
    RC.write_csv(rows, os.path.join(out, "compare_with_C.csv"))
    return rows


def _fmt(m, lo, hi):
    if any(x != x for x in (m, lo, hi)):
        return f"{m:+.2f} (CI n/a)"
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def patch_readme_c2(out, run_secs, workers):
    path = os.path.join(out, "README.md")
    with open(path) as f:
        txt = f.read()
    reps = [
        ("# Experiment C: controlled topology (e2_fresh)\n",
         "# Experiment C2: controlled topology on permuted node labels (e2_fresh)\n\n"
         "C2 is experiment C (experiments/run_e2_fresh_topology.py: same 30 graphs, betas, budgets, trials, "
         "seeds, algorithms and analysis) run on the label-permuted graphs of ADDENDUM_label_order.md. "
         "The original results of C are in e2_fresh/C/ and are unchanged. Node labels: the original node at "
         "sorted position j is node perm[j], perm from SeedSequence([20261226, crc32(graph name)]).\n"),
        ("Written by experiments/run_e2_fresh_topology.py.",
         "Written by experiments/run_e2_label_order.py, which calls job_C, analyse() and write_readme() of "
         "experiments/run_e2_fresh_topology.py on the relabelled graphs."),
        ("Workers: 2 processes", f"Workers: {workers} processes"),
        ("Wall time of the job computation: 809 s (first invocation, log in the scratch directory; the analysis "
         "was regenerated from the checkpoint afterwards). The machine is shared with another experiment (4 cores), "
         "so runtimes are under shared load.",
         f"Wall time of the jobs and analysis of this run: {run_secs:.0f} s ({workers} processes on a 4-core "
         "container)."),
    ]
    for old, new in reps:
        assert txt.count(old) == 1, old[:70]
        txt = txt.replace(old, new)
    txt += "\n## Comparison with experiment C (compare_with_C.csv)\n\n"
    txt += "Gap = 100 (E2 - X) / X in time-averaged spread, mean over the 20 jobs of a graph, 95% t-interval over jobs.\n\n"
    txt += "| graph | E2-static gap C | E2-static gap C2 | Index+S gap C | Index+S gap C2 |\n|---|---|---|---|---|\n"
    for r in compare_rows_cache(out):
        txt += (f"| {r['graph']} | {_fmt(r['gap_e2_vs_static_C_pct'], r['gap_e2_vs_static_C_ci95_lo'], r['gap_e2_vs_static_C_ci95_hi'])} | "
                f"{_fmt(r['gap_e2_vs_static_C2_pct'], r['gap_e2_vs_static_C2_ci95_lo'], r['gap_e2_vs_static_C2_ci95_hi'])} | "
                f"{_fmt(r['gap_e2_vs_indexS_C_pct'], r['gap_e2_vs_indexS_C_ci95_lo'], r['gap_e2_vs_indexS_C_ci95_hi'])} | "
                f"{_fmt(r['gap_e2_vs_indexS_C2_pct'], r['gap_e2_vs_indexS_C2_ci95_lo'], r['gap_e2_vs_indexS_C2_ci95_hi'])} |\n")
    txt += ("\nRelative change of the mean spread from C to C2 (percent): " +
            "; ".join(f"{r['graph']}: E2 {r['rel_change_spread_e2_pct']:+.2f}, E2-static {r['rel_change_spread_e2_static_pct']:+.2f}, "
                      f"Index+S {r['rel_change_spread_mfs_db_pct']:+.2f}" for r in compare_rows_cache(out)) + "\n")
    txt += ("\nTwo-hop Jaccard in structure.csv is a sampled estimate (20000 pairs, seed 0) over pairs sorted by "
            "label, so its sample differs between C and C2; clustering and mean in-degree are identical.\n")
    with open(path, "w") as f:
        f.write(txt)


_CMP = {}


def compare_rows_cache(out):
    return _CMP[out]


def run_c2(smoke, workers):
    out = C2_SMOKE if smoke else C2_DIR
    os.makedirs(out, exist_ok=True)
    specs = FT.graph_specs()
    smap = FT.spec_by_name(specs)
    jobs = FT.all_jobs(specs)
    if smoke:
        jobs = jobs[:2]
    t0 = time.time()
    per = RC.run_jobs(jobs, _c2_job, os.path.join(out, "checkpoint.jsonl"), workers=workers)
    rows = RC.flatten(per)
    RC.write_csv(rows, os.path.join(out, "jobs.csv"), C2_FIELDS)
    used = {j[0] for j in jobs}
    structs = FT.structure_rows([smap[s["name"]] for s in specs if s["name"] in used])
    RC.write_csv(structs, os.path.join(out, "structure.csv"))
    run_secs = time.time() - t0
    if smoke:
        cmp_rows = compare_with_c(rows, out, smap)
        print(f"C2 smoke: {len(rows)} rows, {len(cmp_rows)} compare rows", flush=True)
        for r in rows:
            print(r["graph"], r["beta"], r["budget"], r["trial"], r["algorithm"], r["time_avg_spread"], flush=True)
        return
    cells, reg_rows, corr = FT.analyse(out, specs, rows, structs)
    FT.write_readme(out, cells, reg_rows, corr, structs, n_jobs=len(jobs), n_runs=len(rows),
                    runtime=run_secs, smoke=False)
    cmp_rows = compare_with_c(rows, out, smap)
    _CMP[out] = cmp_rows
    patch_readme_c2(out, run_secs, workers)
    print(f"C2 done: {len(jobs)} jobs, {len(rows)} runs -> {out} ({run_secs:.0f}s)", flush=True)


# ============================================================== L

_REL_CACHE = {}


def K(graph, beta, trial, algo):
    return (graph, round(float(beta), 9), int(trial), algo)


def fresh_graph(key):
    return S.TARGETS[key]["cfg"].build_graph()


def check_fresh_matches_cache(key):
    """The fresh build used for relabelling is the graph that the battery uses (same arcs and groups)."""
    G0 = S._graph(key)[0]
    F = fresh_graph(key)
    assert sorted(F.edges()) == sorted(G0.edges()), key
    assert graphs.group_of_map(F) == graphs.group_of_map(G0), key


def relabelled_graph(key):
    if key not in _REL_CACHE:
        H, _perm = relabel(fresh_graph(key), key)
        _REL_CACHE[key] = H
    return _REL_CACHE[key]


def job_L(job):
    """job = (labels, graph key, beta string, trial). labels: 'relabelled' (the L grid) or 'original'
    (rerun on the stored labels, only for jobs without a stored value)."""
    labels, key, beta_str, trial = job
    t0 = time.perf_counter()
    cfg = S.TARGETS[key]["cfg"]
    G = relabelled_graph(key) if labels == "relabelled" else S._graph(key)[0]
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    v = S.config_value(cfg, "beta", beta_str)
    qr = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for algo in L_ALGOS:
        traj, rt, pol = EB.run_algo(algo, G, cfg, v, trial, trial_seed, qr)
        rows.append(EB.algo_row(algo, key, v, trial, "L", None, traj, rt, pol, go, gs, source=labels,
                                q=cfg.BETA_SWEEP_Q))
    wall = time.perf_counter() - t0
    for r in rows:
        r["job_wall_s"] = wall
    return rows


def dev_jobs():
    """The dev job set of battery part A: (graph key, beta string, trial), in the battery's order."""
    jobs_all, _held = EB.a_jobs()
    return [(k, b, t) for (k, b, t, s) in jobs_all if s == "dev"]


def stored_original():
    """Stored battery-A values on the original labels: dev set, algorithms of L (source 'new')."""
    out = {}
    for r in EB._read(A_JOBS):
        if r["set"] == "dev" and r["source"] == "new" and r["algorithm"] in L_ALGOS:
            out[K(r["graph"], r["beta"], r["trial"], r["algorithm"])] = r
    return out


def apply_fallback(jobs):
    """Addendum fallback: ca_grqc only at beta in {0, 0.3}; its two stored trials are kept."""
    return [(k, b, t) for (k, b, t) in jobs if not (k == CA and float(b) not in (0.0, 0.3))]


def phase_repro(out, dev):
    """Reproduce stored battery-A E2 values on the ORIGINAL labels (3 jobs, 3 graphs). Stop on failure."""
    picks = []
    for key in ["main_study_fullbudget", "small_sbm", "er"]:
        picks.append(next(j for j in dev if j[0] == key))
    stored = stored_original()
    rows = []
    for key, beta_str, trial in picks:
        check_fresh_matches_cache(key)
        cfg = S.TARGETS[key]["cfg"]
        G = S._graph(key)[0]
        go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
        v = S.config_value(cfg, "beta", beta_str)
        qr = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
        trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
        traj, rt, pol = EB.run_algo("e2", G, cfg, v, trial, trial_seed, qr)
        row = EB.algo_row("e2", key, v, trial, "repro", None, traj, rt, pol, go, gs, source="original",
                          q=cfg.BETA_SWEEP_Q)
        st = stored[K(key, beta_str, trial, "e2")]
        ds = abs(row["time_avg_spread"] - float(st["time_avg_spread"]))
        dm = abs(row["min_group_reach"] - float(st["min_group_reach"]))
        rows.append({"graph": key, "beta": float(beta_str), "trial": trial, "algorithm": "e2",
                     "rerun_time_avg_spread": repr(row["time_avg_spread"]),
                     "stored_time_avg_spread": st["time_avg_spread"], "abs_diff_spread": ds,
                     "rerun_min_group_reach": repr(row["min_group_reach"]),
                     "stored_min_group_reach": st["min_group_reach"], "abs_diff_min_group_reach": dm,
                     "exact": ds == 0.0 and dm == 0.0, "within_1e-9": ds <= 1e-9 and dm <= 1e-9})
        print(f"repro e2 {key} beta={beta_str} trial={trial}: |diff spread|={ds!r} |diff minr|={dm!r}", flush=True)
    RC.write_csv(rows, os.path.join(out, "reproduction_check.csv"))
    ok = len(rows) >= 3 and all(r["within_1e-9"] for r in rows) and len({r["graph"] for r in rows}) >= 3
    print(f"reproduction on original labels: {len(rows)} jobs, 3+ graphs, all within 1e-9: {ok}", flush=True)
    if not ok:
        raise SystemExit("reproduction check FAILED on original labels: stopped (see reproduction_check.csv)")
    return rows


def phase_timing(out, dev, stored, workers):
    """Time 8 evenly spaced jobs (they are also jobs of the full run, checkpointed), project the wall time,
    and record the fallback decision before the full run."""
    n_total = len(dev)
    idx = sorted({int(round(x)) for x in np.linspace(0, n_total - 1, 8)})
    sample = [("relabelled",) + dev[i] for i in idx]
    t0 = time.time()
    per = RC.run_jobs(sample, job_L, os.path.join(out, "checkpoint.jsonl"), workers=workers)
    batch_wall = time.time() - t0
    walls = [rows[0]["job_wall_s"] for rows in per]
    mean_job = float(np.mean(walls))
    proj_measured = mean_job * n_total / workers
    present = [stored[K(k, b, t, a)] for (k, b, t) in dev for a in L_ALGOS if K(k, b, t, a) in stored]
    stored_sum = float(sum(float(r["runtime_s"]) for r in present))
    proj_stored = stored_sum / workers
    projected = max(proj_measured, proj_stored)
    fallback = projected > LIMIT_S
    n_ca = sum(1 for (k, _b, _t) in dev if k == CA)
    n_ca_after = sum(1 for (k, _b, _t) in apply_fallback(dev) if k == CA)
    decision = {
        "rule": "fallback only if the projected wall time of L exceeds 3 hours (addendum)",
        "n_dev_jobs": n_total, "n_algorithm_runs": n_total * len(L_ALGOS), "workers": workers,
        "timing_sample_jobs": [list(s[1:]) for s in sample],
        "timing_sample_job_wall_s": walls, "timing_sample_batch_wall_s": batch_wall,
        "mean_measured_job_wall_s": mean_job,
        "projection_measured_s": proj_measured,
        "stored_runtime_sum_s": stored_sum, "stored_runtime_rows": len(present),
        "projection_stored_s": proj_stored,
        "projected_s": projected, "projected_h": projected / 3600.0,
        "fallback_applied": bool(fallback),
        "ca_grqc_jobs_before": n_ca, "ca_grqc_jobs_after": n_ca_after if fallback else n_ca,
        "decision_made_before_full_run": True,
    }
    with open(os.path.join(out, "fallback_decision.json"), "w") as f:
        json.dump(decision, f, indent=2)
    print(f"timing: mean job {mean_job:.2f}s, projected {projected / 60:.1f} min "
          f"(measured {proj_measured / 60:.1f}, stored {proj_stored / 60:.1f}); fallback={fallback}", flush=True)
    return decision


def phase_full(out, jobs_dev, stored, workers):
    """Full run on the relabelled graphs; reruns on the stored labels only for jobs with a missing stored value."""
    jobs = [("relabelled",) + j for j in jobs_dev]
    reruns = []
    for (k, b, t) in jobs_dev:
        if any(K(k, b, t, a) not in stored for a in L_ALGOS):
            reruns.append(("original", k, b, t))
    jobs += reruns
    per = RC.run_jobs(jobs, job_L, os.path.join(out, "checkpoint.jsonl"), workers=workers)
    return RC.flatten(per), reruns


def _ttest_rows(vals):
    m, lo, hi = RC.t_interval(vals)
    return m, lo, hi


def analyse_L(out, jobs_dev, rows, stored, repro, decision, n_reruns, full_wall, smoke, workers, t_all):
    rel, orig_run = {}, {}
    for r in rows:
        key = K(r["graph"], r["beta"], r["trial"], r["algorithm"])
        if r["source"] == "relabelled":
            rel[key] = r
        else:
            orig_run[key] = r
    S_orig, M_orig, R_orig, ref = {}, {}, {}, {}
    job_rows = []
    for key, r in rel.items():
        st = stored.get(key)
        if st is not None:
            S_orig[key], M_orig[key] = float(st["time_avg_spread"]), float(st["min_group_reach"])
            R_orig[key], ref[key] = float(st["runtime_s"]), "stored"
        elif key in orig_run:
            o = orig_run[key]
            S_orig[key], M_orig[key] = o["time_avg_spread"], o["min_group_reach"]
            R_orig[key], ref[key] = o["runtime_s"], "rerun"
        else:
            raise AssertionError(f"no original-label value for {key}")
        job_rows.append({"graph": key[0], "beta": key[1], "trial": key[2], "algorithm": key[3],
                         "spread_relabelled": r["time_avg_spread"], "min_group_reach_relabelled": r["min_group_reach"],
                         "runtime_s_relabelled": r["runtime_s"], "spread_original": S_orig[key],
                         "min_group_reach_original": M_orig[key], "runtime_s_original": R_orig[key],
                         "original_reference": ref[key], "job_wall_s": r["job_wall_s"]})
    RC.write_csv(job_rows, os.path.join(out, "jobs.csv"))
    S_rel = {k: float(r["time_avg_spread"]) for k, r in rel.items()}
    M_rel = {k: float(r["min_group_reach"]) for k, r in rel.items()}
    graph_list = [g for g in AG.GRAPH_ORDER if any(j[0] == g for j in jobs_dev)]

    # ---- outcome (a): change of each policy against its original-label value
    change = []
    for a in L_ALGOS:
        per = {}
        for (k, b, t) in jobs_dev:
            key = K(k, b, t, a)
            if key in S_rel:
                per.setdefault(k, []).append(100.0 * (S_rel[key] - S_orig[key]) / S_orig[key])
        for g in graph_list:
            if g in per:
                m, lo, hi = _ttest_rows(per[g])
                change.append({"policy": L_NAMES[a], "algorithm": a, "scope": "graph", "graph": g,
                               "n_jobs": len(per[g]), "n_graphs": 1, "change_pct": m,
                               "ci95_lo": lo, "ci95_hi": hi,
                               "original_reference": ",".join(sorted({ref[K(g, b, t, a)] for (gg, b, t) in jobs_dev if gg == g}))})
        for scope, gl in (("overall", graph_list), ("WS_group", [g for g in WS_GRAPHS if g in per])):
            gm = [float(np.mean(per[g])) for g in gl if g in per]
            m, lo, hi = _ttest_rows(gm)
            nj = sum(len(per[g]) for g in gl if g in per)
            change.append({"policy": L_NAMES[a], "algorithm": a, "scope": scope,
                           "graph": "ALL" if scope == "overall" else "WS (" + ", ".join(WS_GRAPHS) + ")",
                           "n_jobs": nj, "n_graphs": len(gm), "change_pct": m, "ci95_lo": lo, "ci95_hi": hi,
                           "original_reference": "stored (+rerun where needed)" if n_reruns else "stored"})
    RC.write_csv(change, os.path.join(out, "change.csv"))

    # ---- outcome (b): paired gaps on relabelled graphs and on original labels
    gaps = []
    gap_tables = {}
    for x, y, label in GAPS:
        g_rel, g_orig = {}, {}
        for (k, b, t) in jobs_dev:
            kx, ky = K(k, b, t, x), K(k, b, t, y)
            if kx in S_rel and ky in S_rel:
                g_rel.setdefault(k, []).append(100.0 * (S_rel[kx] - S_rel[ky]) / S_rel[ky])
                g_orig.setdefault(k, []).append(100.0 * (S_orig[kx] - S_orig[ky]) / S_orig[ky])
        gap_tables[label] = (g_rel, g_orig)
        for g in graph_list:
            if g in g_rel:
                mr, lr, hr = _ttest_rows(g_rel[g])
                mo, lo_, ho = _ttest_rows(g_orig[g])
                refs = ",".join(sorted({ref[K(g, b, t, x)] for (gg, b, t) in jobs_dev if gg == g}
                                       | {ref[K(g, b, t, y)] for (gg, b, t) in jobs_dev if gg == g}))
                gaps.append({"comparison": label, "scope": "graph", "graph": g, "n_jobs": len(g_rel[g]),
                             "n_graphs": 1, "gap_relabelled_pct": mr, "relabelled_ci95_lo": lr,
                             "relabelled_ci95_hi": hr, "gap_original_pct": mo, "original_ci95_lo": lo_,
                             "original_ci95_hi": ho, "original_reference": refs, "change_pp": mr - mo})
        for scope, gl in (("overall", graph_list), ("WS_group", [g for g in WS_GRAPHS if g in g_rel])):
            gl = [g for g in gl if g in g_rel]
            gmr = [float(np.mean(g_rel[g])) for g in gl]
            gmo = [float(np.mean(g_orig[g])) for g in gl]
            mr, lr, hr = _ttest_rows(gmr)
            mo, lo_, ho = _ttest_rows(gmo)
            gaps.append({"comparison": label, "scope": scope,
                         "graph": "ALL" if scope == "overall" else "WS (" + ", ".join(WS_GRAPHS) + ")",
                         "n_jobs": sum(len(g_rel[g]) for g in gl), "n_graphs": len(gl),
                         "gap_relabelled_pct": mr, "relabelled_ci95_lo": lr, "relabelled_ci95_hi": hr,
                         "gap_original_pct": mo, "original_ci95_lo": lo_, "original_ci95_hi": ho,
                         "original_reference": "stored (+rerun where needed)" if n_reruns else "stored",
                         "change_pp": mr - mo})
    RC.write_csv(gaps, os.path.join(out, "gaps.csv"))

    # ---- README
    lines = []
    lines.append("# Label-order correction L: battery part A on permuted labels (e2_fresh)\n")
    lines.append("Addendum: experiments/results_revision/e2_fresh/ADDENDUM_label_order.md. Driver: "
                 "experiments/run_e2_label_order.py L. Protocol: experiments/results_revision/e2_fresh/PROTOCOL.md "
                 "(sections above; this part is the addendum's L).\n")
    if smoke:
        lines.append("SMOKE RUN ONLY (reproduction check and 2 jobs). Not a result.\n")
    lines.append("## What ran\n")
    lines.append("- Graphs: the 19 control graphs of battery part A, relabelled. Permutation: the original node at sorted "
                 "position j becomes node perm[j], perm = default_rng(SeedSequence([20261226, crc32(graph name)])).permutation(n). "
                 "Arcs relabelled and inserted in sorted order; node attributes (group) and G.graph copied. Asserted for "
                 "every graph: in- and out-degree multisets, arc count and arc mapping, group sizes, average clustering "
                 "(undirected projection, |diff| < 1e-12), node attributes and graph attributes.")
    lines.append("- Jobs: the dev set of part A (`EB.a_jobs`, set dev): all stored betas of each graph, trials 0-3 "
                 "(0-1 on ca_grqc). Same betas, trial seeds (`context_seed(name, 'trial_seed', 'beta', trial)`) and "
                 "simulator seeds (as `run_e2_battery.run_algo`) as the stored run. p and q are assigned on the relabelled "
                 "graph after relabelling by the trial seed.")
    lines.append("- Algorithms (battery keys, same learning as in the battery, EB degree-shared beta): e2 (E2, frozen), "
                 "e2_static (E2-static), mfs_db (Index+S: MF-BWI-Fair spillover 1.0), mf_db (Index: MF-BWI-Fair "
                 "spillover 0), ci_db (CI: CostatePolicy with CS_KW). The other CI key of part A, ci_eb, was not run. "
                 "All five keys are in the part A dev run, so no key had to be taken from another part.")
    lines.append(f"- Jobs run: {len(jobs_dev)} (graph x beta x trial) x 5 algorithms = {len(jobs_dev) * 5} runs on the "
                 f"relabelled graphs. Original-label reruns needed: {n_reruns}. "
                 "Stored original-label values: e2_battery/A/jobs.csv, set dev, source new.")
    lines.append("- Sampling planners RG and RGR are not re-run; their stored runs are not used in L.")
    lines.append(f"- Fallback used: {'YES, ca_grqc at beta in {0, 0.3} only (see below)' if decision and decision['fallback_applied'] else 'NO'}.")
    lines.append(f"- Workers: {workers} processes, OMP_NUM_THREADS=1, checkpointed per job (checkpoint.jsonl).\n")
    lines.append("## Reproduction check on the original labels (before the relabelled runs)\n")
    lines.append("| graph | beta | trial | stored E2 spread | rerun E2 spread | abs diff | abs diff min-group-reach | exact |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in repro:
        lines.append(f"| {r['graph']} | {r['beta']} | {r['trial']} | {r['stored_time_avg_spread']} | {r['rerun_time_avg_spread']} | "
                     f"{r['abs_diff_spread']!r} | {r['abs_diff_min_group_reach']!r} | {r['exact']} |")
    lines.append("")
    if decision:
        lines.append("## Timing and fallback decision (fallback_decision.json)\n")
        lines.append(f"- 8 timing jobs (evenly spaced in the dev list), 4 workers: mean job wall {decision['mean_measured_job_wall_s']:.2f} s, "
                     f"batch wall {decision['timing_sample_batch_wall_s']:.1f} s.")
        lines.append(f"- Projection from measured job walls: {decision['projection_measured_s'] / 60:.1f} min. "
                     f"From stored battery-A runtimes of the same runs ({decision['stored_runtime_rows']} rows, "
                     f"{decision['stored_runtime_sum_s']:.0f} s CPU, 4 workers): {decision['projection_stored_s'] / 60:.1f} min. "
                     f"Projected (maximum): {decision['projected_h']:.3f} h against the 3 h limit. "
                     f"Fallback applied: {decision['fallback_applied']}.\n")
    lines.append("## Outcome (a): change of each policy against its stored original-label value\n")
    lines.append("Relative change (percent) of the time-averaged spread: 100 (relabelled - stored) / stored, "
                 "per graph: mean over its jobs, 95% t-interval over jobs; overall: mean of the graph means, 95% t-interval "
                 "over graph means.\n")
    lines.append("| policy | overall (graphs) | WS group (3 graphs) |\n|---|---|---|")
    for a in L_ALGOS:
        ov = [c for c in change if c["algorithm"] == a and c["scope"] == "overall"][0]
        wsr = [c for c in change if c["algorithm"] == a and c["scope"] == "WS_group"][0]
        lines.append(f"| {L_NAMES[a]} | {_fmt(ov['change_pct'], ov['ci95_lo'], ov['ci95_hi'])} "
                     f"(n_graphs {ov['n_graphs']}, n_jobs {ov['n_jobs']}) | "
                     f"{_fmt(wsr['change_pct'], wsr['ci95_lo'], wsr['ci95_hi'])} |")
    lines.append("\nPer graph (job-level 95% t-interval):\n")
    lines.append("| graph | E2 | E2-static | Index+S | Index | CI |\n|---|---|---|---|---|---|")
    for g in graph_list:
        cells = []
        for a in L_ALGOS:
            c = [c for c in change if c["algorithm"] == a and c["scope"] == "graph" and c["graph"] == g]
            cells.append(_fmt(c[0]["change_pct"], c[0]["ci95_lo"], c[0]["ci95_hi"]) if c else "n/a")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Outcome (b): paired gaps, relabelled graphs and stored original labels\n")
    lines.append("Gap = 100 (X - Y) / Y in time-averaged spread. Overall and WS rows: mean of graph means, 95% t-interval "
                 "over graph means. Per graph: 95% t-interval over jobs. Cells: relabelled [CI] / original [CI].\n")
    lines.append("| scope | " + " | ".join(lab for _x, _y, lab in GAPS) + " |\n|---|---|---|---|---|")
    for scope_label, scope, gname in (("overall", "overall", "ALL"), ("WS group", "WS_group", "WS")):
        cells = []
        for _x, _y, lab in GAPS:
            c = [g for g in gaps if g["comparison"] == lab and g["scope"] == scope]
            if not c:
                cells.append("n/a")
                continue
            c = c[0]
            cells.append(f"{_fmt(c['gap_relabelled_pct'], c['relabelled_ci95_lo'], c['relabelled_ci95_hi'])} / "
                         f"{_fmt(c['gap_original_pct'], c['original_ci95_lo'], c['original_ci95_hi'])} "
                         f"(graphs {c['n_graphs']})")
        lines.append(f"| {scope_label} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("| graph | " + " | ".join(lab for _x, _y, lab in GAPS) + " |\n|---|---|---|---|---|")
    for g in graph_list:
        cells = []
        for _x, _y, lab in GAPS:
            c = [r for r in gaps if r["comparison"] == lab and r["scope"] == "graph" and r["graph"] == g]
            cells.append(f"{_fmt(c[0]['gap_relabelled_pct'], c[0]['relabelled_ci95_lo'], c[0]['relabelled_ci95_hi'])} / "
                         f"{_fmt(c[0]['gap_original_pct'], c[0]['original_ci95_lo'], c[0]['original_ci95_hi'])}"
                         if c else "n/a")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Files\n")
    lines.append("- jobs.csv: one row per (graph, beta, trial, algorithm): relabelled spread, stored original-label spread, runtimes, "
                 "original_reference (stored or rerun).")
    lines.append("- change.csv: outcome (a) per policy, per graph and overall, and the WS group.")
    lines.append("- gaps.csv: outcome (b) per comparison, per graph and overall, and the WS group, relabelled and original.")
    lines.append("- reproduction_check.csv, fallback_decision.json, checkpoint.jsonl.")
    lines.append(f"\nWall time: full run {full_wall:.0f} s (all jobs, {workers} processes); whole driver {time.time() - t_all:.0f} s.")
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"L analysis written to {out}", flush=True)


def run_l(smoke, workers):
    out = L_SMOKE if smoke else L_DIR
    os.makedirs(out, exist_ok=True)
    t_all = time.time()
    dev = dev_jobs()
    stored = stored_original()
    repro = phase_repro(out, dev)
    decision = None
    if smoke:
        jobs_dev = dev[:2]
    else:
        dpath = os.path.join(out, "fallback_decision.json")
        if os.path.exists(dpath):
            with open(dpath) as f:
                decision = json.load(f)
        else:
            decision = phase_timing(out, dev, stored, workers)
        jobs_dev = apply_fallback(dev) if decision["fallback_applied"] else dev
    t_full = time.time()
    rows, reruns = phase_full(out, jobs_dev, stored, workers)
    full_wall = time.time() - t_full
    analyse_L(out, jobs_dev, rows, stored, repro, decision, len(reruns), full_wall, smoke, workers, t_all)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["C2", "L"])
    ap.add_argument("--smoke", action="store_true", help="small run into results_revision/_smoke/e2_fresh/")
    ap.add_argument("--workers", type=int, default=WORKERS, help="at most 4")
    args = ap.parse_args(argv)
    if args.workers > MAX_WORKERS:
        raise SystemExit("at most 4 worker processes")
    t0 = time.time()
    if args.part == "C2":
        run_c2(args.smoke, args.workers)
    else:
        run_l(args.smoke, args.workers)
    print(f"{args.part} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
