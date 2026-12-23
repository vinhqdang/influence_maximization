#!/usr/bin/env python3
"""CostateEB and related policies on all 19 control graphs of the paper (beta sweep).

Graphs: the 19 control graphs of Table tab:graphs in paper/eswa/backfire_influence_control.tex,
i.e. the 10 named graphs (small_sbm, main_study_fullbudget = "main benchmark", barabasi_albert,
large_sbm, large_community_sbm, real_facebook_686/348/3437_fullbudget, email_eu_core, ca_grqc)
and the 9 controlled n=500 families (er, regular, cm_g2.5, ws_r0.01, ws_r0.2, ws_r1.0,
sbm_mu0.05, sbm_mu0.2, sbm_mu0.5). Graph builders, GraphConfig objects (B, T, DEFAULT_ALPHA_FAIR,
BETA_SWEEP_Q) and stored-file locations are taken from run_spillover_full.py, which already maps
each graph to its stored harness and reproduced every stored MF-BWI-Fair row of these graphs.

Per graph, the jobs are the stored beta sweep values and trials, with these reductions:
  - default: the first 4 stored trials and all stored beta values;
  - graphs with more than 2000 nodes (ca_grqc, n = 4158): the first 2 stored trials and 4 beta
    values chosen by np.linspace over the stored beta indices (rounded, unique).

New algorithms, run per job through the same controller loop as the stored MF-BWI-Fair rows
(revision_common.policy_loop, seed = context_seed(cfg.name, 'mfbwi_forward', 'beta', beta, trial_seed),
trial_seed = context_seed(cfg.name, 'trial_seed', 'beta', trial), parameters from
multigraph_common._assign_params with q = cfg.BETA_SWEEP_Q):
  ci_eb     CostateEB(G, budget=B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR, **CS_KW)
  mf_s_eb   MFSEB(G, budget=B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR, spillover=1.0)
  ci_true   CostateTrue (true parameters, learn='none') with CS_KW
CS_KW and CostateTrue are imported from run_costate_validation.py (the frozen configuration).

Stored algorithms, read (not re-run) for the same (graph, beta, trial):
  rg16      repeated_greedy_s16 (named repeated_greedy in the multigraph CSVs, where it is the
            16-sample headline setting; named repeated_greedy_s16 in email/ca_grqc/structural CSVs)
  rg64      repeated_greedy_s64 where stored (multigraph CSVs only)
  mf_bwi_fair        results_multigraph/<dir>/beta_sweep.csv or results_structural/control/<g>/beta_sweep.csv
  mf_bwi_fair_spill  mf_bwi_fair_spill rows in results_spillover/<dir>/beta_sweep.csv (spillover 1.0, exact)

Modes:
  --repro-check  one (beta, trial) per graph (first beta, trial 0): plain MFBWIFair (spillover 0)
                 through the same controller loop; compared with the stored mf_bwi_fair row,
                 tolerance 1e-9 on time_avg_spread, min_group_reach and every group*_reach.
  --smoke        one job (er, beta 0.3, trial 0), outputs under results_revision/_smoke/.
  (default)      all jobs, checkpointed (checkpoint.jsonl), 2 worker processes.

Outputs (experiments/results_revision/costate_allgraphs/):
  reproduction_check.csv  (--repro-check)
  checkpoint.jsonl        one record per new job (rows of the three new algorithms)
  jobs.csv                one row per (graph, beta, trial, algorithm), new and stored
  summary.csv             per (graph, algorithm) and ALL: n jobs, mean spread, mean min-group reach,
                          mean gap % vs rg16 with 95% t-interval, mean gap % vs rg64 (where stored),
                          mean runtime
  paired.csv              per graph and ALL: paired contrasts (percent gap, or min-group-reach
                          difference in percentage points), 95% t-interval over jobs; ALL rows also
                          carry a graph-level t-interval over the per-graph means

Run:
  python3 experiments/run_costate_allgraphs.py --repro-check
  python3 experiments/run_costate_allgraphs.py --smoke
  python3 experiments/run_costate_allgraphs.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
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
import run_costate_validation as CV  # noqa: E402  (CS_KW and CostateTrue, frozen configuration)
import run_spillover_full as S  # noqa: E402  (TARGETS: graph -> cfg and stored dir; RESULTS)
from eb_common import CostateEB, MFSEB  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

OUT = os.path.join(EXP_DIR, "results_revision", "costate_allgraphs")
SMOKE_OUT = os.path.join(EXP_DIR, "results_revision", "_smoke", "costate_allgraphs")
GRAPH_ORDER = S.MULTIGRAPH_DIRS + S.REAL_DIRS + S.STRUCT_DIRS
LARGE_N = 2000
TOL = 1e-9
SPILL_ALGO = "mf_bwi_fair_spill"
NEW_ALGOS = ["ci_eb", "mf_s_eb", "ci_true"]
ALG_ORDER = ["ci_eb", "mf_s_eb", "ci_true", "rg16", "rg64", "mf_bwi_fair", "mf_bwi_fair_spill"]
STORED_ALGOS = ["rg16", "rg64", "mf_bwi_fair", "mf_bwi_fair_spill"]


# ------------------------------------------------------------------ stored rows

def stored_beta_path(key):
    return os.path.join(S.TARGETS[key]["stored"], "beta_sweep.csv")


def spill_beta_path(key):
    return os.path.join(S.RESULTS, key, "beta_sweep.csv")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def stored_index(key):
    """{(stored_algorithm, round(param, 9), trial): row} over the stored beta sweep and the +S file."""
    idx = {}
    for r in read_csv(stored_beta_path(key)):
        idx[(r["algorithm"], round(float(r["param"]), 9), int(r["trial"]))] = r
    if os.path.exists(spill_beta_path(key)):
        for r in read_csv(spill_beta_path(key)):
            idx[(r["algorithm"], round(float(r["param"]), 9), int(r["trial"]))] = r
    return idx


def stored_names(idx):
    """Stored algorithm names for rg16 and rg64 in this graph's CSVs."""
    algos = {a for (a, _, _) in idx}
    rg16 = "repeated_greedy_s16" if "repeated_greedy_s16" in algos else "repeated_greedy"
    rg64 = "repeated_greedy_s64" if "repeated_greedy_s64" in algos else None
    return {"rg16": rg16, "rg64": rg64, "mf_bwi_fair": "mf_bwi_fair", "mf_bwi_fair_spill": SPILL_ALGO}


# ------------------------------------------------------------------ job list

def graph_jobs(key):
    """(key, beta_param_str, trial) jobs for one graph, following the rules in the docstring."""
    cfg = S.TARGETS[key]["cfg"]
    G, _go, _gs = S._graph(key)
    n = G.number_of_nodes()
    rows = [r for r in read_csv(stored_beta_path(key)) if r["algorithm"] == "mf_bwi_fair"]
    betas = sorted({r["param"] for r in rows}, key=float)
    trials = sorted({int(r["trial"]) for r in rows})
    if n > LARGE_N:
        trials = trials[:2]
        pos = sorted(set(int(i) for i in np.linspace(0, len(betas) - 1, 4).round()))
        betas = [betas[i] for i in pos]
    else:
        trials = trials[:4]
    return [(key, b, t) for b in betas for t in trials], n


def build_jobs(keys):
    jobs, nodes = [], {}
    for key in keys:
        js, n = graph_jobs(key)
        jobs.extend(js)
        nodes[key] = n
    return jobs, nodes


# ------------------------------------------------------------------ policies / runs

def run_policy(cfg, G, v, trial, make_policy, learn):
    """Controller loop with the seed convention of multigraph_common.run_mfbwi_forward (sweep 'beta')."""
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    MC._assign_params(G, cfg, q_range=(cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q), trial_seed=trial_seed)
    p_true, q_true = true_params_from_graph(G)
    policy = make_policy(p_true, q_true)
    sim = RC.base_sim(G, p_true, q_true, v)
    seed = MC.context_seed(cfg.name, "mfbwi_forward", "beta", v, trial_seed)
    t0 = time.perf_counter()
    traj = RC.policy_loop(G, policy, sim, cfg.T + 1, seed, learn=learn)
    return traj, time.perf_counter() - t0


def job_fn(job):
    """Rows of the three new algorithms for one (graph, beta, trial)."""
    key, beta_str, trial = job
    cfg = S.TARGETS[key]["cfg"]
    G, go, gs = S._graph(key)
    v = S.config_value(cfg, "beta", beta_str)
    B, a0 = cfg.B, cfg.DEFAULT_ALPHA_FAIR
    specs = [
        ("ci_eb", lambda p, q: CostateEB(G, budget=B, alpha_fair=a0, **CV.CS_KW), "trials"),
        ("mf_s_eb", lambda p, q: MFSEB(G, budget=B, alpha_fair=a0, spillover=1.0), "trials"),
        ("ci_true", lambda p, q: CV.CostateTrue(G, p, q, v, budget=B, alpha_fair=a0, **CV.CS_KW), "none"),
    ]
    rows = []
    for algo, make, learn in specs:
        traj, rt = run_policy(cfg, G, v, trial, make, learn)
        row = MC.metrics_row("beta", v, algo, trial, traj, go, gs, rt)
        row.update({"graph": key, "n_nodes": G.number_of_nodes(), "beta_str": beta_str})
        rows.append(row)
    return rows


def repro_fn(job):
    """Plain MFBWIFair (spillover 0) through the controller loop, for the reproduction check."""
    key, beta_str, trial = job
    cfg = S.TARGETS[key]["cfg"]
    G, go, gs = S._graph(key)
    v = S.config_value(cfg, "beta", beta_str)
    traj, rt = run_policy(cfg, G, v, trial,
                          lambda p, q: MFBWIFair(G, budget=cfg.B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR),
                          "trials")
    return [MC.metrics_row("beta", v, "mf_bwi_fair", trial, traj, go, gs, rt)]


def repro_check(jobs, out, workers):
    os.makedirs(out, exist_ok=True)
    # one (beta, trial) per graph: trial 0 at the first and at the last stored beta (beta 0 has no backfire)
    rep_jobs = []
    for k in GRAPH_ORDER:
        js = [j for j in jobs if j[0] == k and j[2] == min(x[2] for x in jobs if x[0] == k)]
        if js:
            rep_jobs.extend(sorted({js[0], js[-1]}, key=lambda j: float(j[1])))
    res = RC.run_jobs(rep_jobs, repro_fn, os.path.join(out, "repro_checkpoint.jsonl"), workers=workers)
    out_rows = []
    for job, rows in zip(rep_jobs, res):
        key, beta_str, trial = job
        new = rows[0]
        st = stored_index(key)[("mf_bwi_fair", round(float(beta_str), 9), trial)]
        fields = {"time_avg_spread": (float(st["time_avg_spread"]), new["time_avg_spread"]),
                  "min_group_reach": (float(st["min_group_reach"]), new["min_group_reach"])}
        for c in st:
            if c.startswith("group") and c.endswith("_reach"):
                fields[c] = (float(st[c]), new[c])
        diffs = {k: abs(a - b) for k, (a, b) in fields.items()}
        worst = max(diffs, key=diffs.get)
        out_rows.append({"graph": key, "beta": beta_str, "trial": trial,
                         "max_abs_diff": f"{diffs[worst]:.3e}", "worst_field": worst,
                         "match_1e9": diffs[worst] <= TOL,
                         "new_runtime_s": f"{new['runtime_s']:.4f}",
                         "stored_runtime_s": st["runtime_s"]})
    RC.write_csv(out_rows, os.path.join(out, "reproduction_check.csv"))
    for r in out_rows:
        print(f"repro {r['graph']:<26} beta={r['beta']:<4} trial={r['trial']} "
              f"max|diff|={r['max_abs_diff']} ({r['worst_field']}) match={r['match_1e9']}", flush=True)
    n_ok = sum(r["match_1e9"] for r in out_rows)
    print(f"reproduction: {n_ok}/{len(out_rows)} graphs match to 1e-9", flush=True)
    return out_rows


# ------------------------------------------------------------------ assembly

def assemble(jobs, nodes, results):
    """per[(key, beta_float, trial)][algorithm] = {spread, minr, rt, source, stored_name, n_nodes}."""
    per = {}
    idx_cache = {}
    for job, rows in zip(jobs, results):
        key, beta_str, trial = job
        bf = round(float(beta_str), 9)
        d = per.setdefault((key, bf, trial), {})
        for r in rows:
            d[r["algorithm"]] = {"spread": r["time_avg_spread"], "minr": r["min_group_reach"],
                                 "rt": r["runtime_s"], "source": "new", "stored_name": "",
                                 "n_nodes": nodes[key], "beta_str": beta_str}
        if key not in idx_cache:
            idx_cache[key] = (stored_index(key), stored_names(stored_index(key)))
        idx, names = idx_cache[key]
        for alg in STORED_ALGOS:
            sname = names[alg]
            if sname is None:
                continue
            st = idx.get((sname, bf, trial))
            if st is None:
                if alg in ("rg16", "mf_bwi_fair"):
                    raise RuntimeError(f"missing stored row {sname} for {key} beta {beta_str} trial {trial}")
                continue
            d[alg] = {"spread": float(st["time_avg_spread"]), "minr": float(st["min_group_reach"]),
                      "rt": float(st["runtime_s"]), "source": "stored", "stored_name": sname,
                      "n_nodes": nodes[key], "beta_str": beta_str}
    return per


def gap(x, ref):
    return 100.0 * (x - ref) / ref


def write_jobs_csv(per, out):
    rows = []
    for (key, bf, trial) in sorted(per, key=lambda k: (GRAPH_ORDER.index(k[0]), k[1], k[2])):
        d = per[(key, bf, trial)]
        for alg in ALG_ORDER:
            if alg not in d:
                continue
            e = d[alg]
            rows.append({
                "graph": key, "n_nodes": e["n_nodes"], "beta": e["beta_str"], "trial": trial,
                "algorithm": alg, "stored_name": e["stored_name"], "source": e["source"],
                "time_avg_spread": e["spread"], "min_group_reach": e["minr"], "runtime_s": e["rt"],
                "gap_pct_vs_rg16": gap(e["spread"], d["rg16"]["spread"]),
                "gap_pct_vs_rg64": gap(e["spread"], d["rg64"]["spread"]) if "rg64" in d else "",
            })
    RC.write_csv(rows, os.path.join(out, "jobs.csv"))
    return rows


def write_summary(per, graph_list, out):
    rows = []
    for g in graph_list + ["ALL"]:
        keys = [k for k in per if g == "ALL" or k[0] == g]
        for alg in ALG_ORDER:
            sel = [k for k in keys if alg in per[k]]
            if not sel:
                continue
            g16 = [gap(per[k][alg]["spread"], per[k]["rg16"]["spread"]) for k in sel]
            m, lo, hi = RC.t_interval(g16)
            g64 = [gap(per[k][alg]["spread"], per[k]["rg64"]["spread"]) for k in sel if "rg64" in per[k]]
            rows.append({
                "graph": g,
                "n_nodes": per[sel[0]][alg]["n_nodes"] if g != "ALL" else "",
                "algorithm": alg,
                "source": per[sel[0]][alg]["source"],
                "n_jobs": len(sel),
                "mean_time_avg_spread": float(np.mean([per[k][alg]["spread"] for k in sel])),
                "mean_min_group_reach": float(np.mean([per[k][alg]["minr"] for k in sel])),
                "mean_gap_pct_vs_rg16": m,
                "gap_ci95_lo": lo,
                "gap_ci95_hi": hi,
                "n_jobs_with_rg64": len(g64),
                "mean_gap_pct_vs_rg64": float(np.mean(g64)) if g64 else "",
                "mean_runtime_s": float(np.mean([per[k][alg]["rt"] for k in sel])),
            })
    RC.write_csv(rows, os.path.join(out, "summary.csv"))
    return rows


CONTRASTS = [
    ("ci_eb", "rg16", "pct"),
    ("ci_eb", "rg64", "pct"),
    ("ci_eb", "mf_bwi_fair_spill", "pct"),
    ("ci_eb", "mf_s_eb", "pct"),
    ("ci_true", "rg16", "pct"),
    ("ci_eb", "rg16", "minr_pp"),
    ("ci_eb", "mf_bwi_fair_spill", "minr_pp"),
]


def _diff(kind, x, y):
    if kind == "pct":
        return gap(x["spread"], y["spread"])
    return 100.0 * (x["minr"] - y["minr"])


def write_paired(per, graph_list, out):
    rows = []
    for x, y, kind in CONTRASTS:
        unit = "percent" if kind == "pct" else "percentage_points"
        label = f"{x} vs {y} [{'paired gap %' if kind == 'pct' else 'min-group-reach diff, pp'}]"
        for g in graph_list + ["ALL"]:
            keys = [k for k in per if (g == "ALL" or k[0] == g) and x in per[k] and y in per[k]]
            if not keys:
                continue
            diffs = [_diff(kind, per[k][x], per[k][y]) for k in keys]
            m, lo, hi = RC.t_interval(diffs)
            row = {"graph": g, "contrast": label, "unit": unit, "n_jobs": len(diffs),
                   "mean_value": m, "ci95_lo": lo, "ci95_hi": hi,
                   "n_graphs": "", "graph_mean_of_means": "", "graph_ci95_lo": "", "graph_ci95_hi": ""}
            if g == "ALL":
                gm = []
                for gg in graph_list:
                    kk = [k for k in keys if k[0] == gg]
                    if kk:
                        gm.append(float(np.mean([_diff(kind, per[k][x], per[k][y]) for k in kk])))
                gmm, glo, ghi = RC.t_interval(gm)
                row.update({"n_graphs": len(gm), "graph_mean_of_means": gmm,
                            "graph_ci95_lo": glo, "graph_ci95_hi": ghi})
            rows.append(row)
    RC.write_csv(rows, os.path.join(out, "paired.csv"))
    return rows


# ------------------------------------------------------------------ main

def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (er, beta 0.3, trial 0)")
    ap.add_argument("--repro-check", action="store_true", help="plain MFBWIFair reproduction check")
    ap.add_argument("--graphs", default="", help="comma-separated subset of graph names (default: all 19)")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")

    keys = [g for g in GRAPH_ORDER if not args.graphs or g in args.graphs.split(",")]
    out = SMOKE_OUT if args.smoke else OUT
    t0 = time.time()

    if args.smoke:
        keys = ["er"]
        jobs, nodes = [("er", "0.3", 0)], {"er": S._graph("er")[0].number_of_nodes()}
    else:
        jobs, nodes = build_jobs(keys)

    if args.repro_check:
        all_jobs, _ = build_jobs(keys)
        repro_check(all_jobs, OUT, args.workers)
        print(f"total {time.time() - t0:.0f}s", flush=True)
        return

    print(f"{len(jobs)} jobs on {len(keys)} graphs -> {out}", flush=True)
    os.makedirs(out, exist_ok=True)
    results = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    per = assemble(jobs, nodes, results)
    write_jobs_csv(per, out)
    write_summary(per, keys, out)
    write_paired(per, keys, out)
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
