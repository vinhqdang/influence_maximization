#!/usr/bin/env python3
"""Final experiment battery for the frozen policy e2 (see experiments/e2_common.py).

Parts (outputs in experiments/results_revision/e2_battery/<PART>/):
  V  held-out validation: the 80 jobs of run_costate_validation (five graphs, trials 4-11,
     beta 0 and 0.3). Stored references: costate_validation/jobs.csv. New: all algorithms
     below plus rg16_est_db. Includes the 3-job reproduction check of ci_eb.
  A  all 19 control graphs (run_costate_allgraphs). Trial sets: dev = the stored run's trials
     (0-3; 0-1 on ca_grqc), heldout = trials 4-7 where stored rg16 and mf_bwi_fair rows exist.
     New on dev: the eight algorithms; on heldout also ci_eb, mf_s_eb, ci_true (stored only for dev).
  S  three stress regimes (run_costate_stress), jobs and stored references as there; new: e2,
     e2_true, mfs_db.
  D  exact optimum on the 80 tiny instances of run_revision_exact_dp (e2 planner with true
     parameters, terminal "index_gap" and terminal "finite").
  T  scaling (Barabasi-Albert, the stored scaling protocol): end-to-end, planner-only and
     estimator-only seconds per decision for e2 and mfs_db; log-log exponents.
  I  structure: clustering, mean in-degree, two-hop Jaccard vs the realised e2 gap and the
     planned static deficit from part A; Spearman and Pearson correlations.

Run:
  python3 experiments/run_e2_battery.py --part V --repro-check     # 3-job ci_eb reproduction
  python3 experiments/run_e2_battery.py --part V --smoke          # 1 job (smoke dir)
  python3 experiments/run_e2_battery.py --part V                  # full part (3 workers)
  python3 experiments/run_e2_battery.py --part {V,A,S,D,T,I} [--smoke]
Part I reads the part A jobs.csv; part T runs with one process (timing).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multigraph_common as MC  # noqa: E402
import revision_common as RC  # noqa: E402
import run_revision_baselines as RB  # noqa: E402
import run_costate_validation as V  # noqa: E402
import run_costate_stress as ST  # noqa: E402
import run_costate_allgraphs as AG  # noqa: E402
import run_spillover_full as S  # noqa: E402
import run_revision_exact_dp as DP  # noqa: E402
import run_twostep_dp2 as D2  # noqa: E402
import run_scaling_spillover as SS  # noqa: E402
import e2_common as E  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.graphs import barabasi_albert_graph  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

BASE = os.path.join(EXP_DIR, "results_revision", "e2_battery")
SMOKE = os.path.join(EXP_DIR, "results_revision", "_smoke", "e2_battery")
VAL_JOBS = os.path.join(EXP_DIR, "results_revision", "costate_validation", "jobs.csv")
STRESS_DIR = os.path.join(EXP_DIR, "results_revision", "costate_stress")
ALLGRAPHS_JOBS = os.path.join(EXP_DIR, "results_revision", "costate_allgraphs", "jobs.csv")
COSTATE_DP = os.path.join(EXP_DIR, "results_revision", "costate_dp", "per_instance.csv")
TS_DP2 = os.path.join(EXP_DIR, "results_revision", "twostep_dp2", "per_instance.csv")
TS_DP3 = os.path.join(EXP_DIR, "results_revision", "twostep_dp3", "per_instance.csv")
SCALING_STORED = os.path.join(EXP_DIR, "results_revision", "scaling_spillover", "runtime_scaling_spillover.csv")

Q = V.Q
WORKERS = 3
GAMMA_DP = 0.9
V_GRAPHS = ["er", "ws_r0.2", "ws_r0.01", "cm_g2.5", "main"]
V_BETAS = (0.0, 0.3)
V_TRIALS = list(range(4, 12))
S_GRAPHS = ["er", "ws_r0.01"]
S_BETAS = (0.0, 0.3)
S_TRIALS = list(range(4, 10))
A_HELD_TRIALS = (4, 5, 6, 7)

V_NEW = ["e2", "e2_true", "e2_static", "e2_eb", "e2_beta11", "ci_db", "mfs_db", "mf_db", "rg16_est_db"]
A_NEW_DEV = ["e2", "e2_true", "e2_static", "e2_eb", "e2_beta11", "ci_db", "mfs_db", "mf_db"]
A_NEW_HELD = A_NEW_DEV + ["ci_eb", "mf_s_eb", "ci_true"]
S_NEW = ["e2", "e2_true", "mfs_db"]
STRESS_STORED = ["ci_eb", "ci_b11", "ci_true", "mf_s", "mf_s_eb", "rg16_est_eb", "rg16", "rg64"]
VAL_STORED = ["rg16", "rg64", "rg16_est", "rg16_est_eb", "ci_eb", "ci_true", "mf_s_eb", "ci_b11", "mf_s"]

# (x, y, kind): kind "pct" = (X-Y)/Y in percent of the time-averaged spread; "minr" = min-group-reach
# difference X-Y in percentage points.
CONTRASTS_PCT = [
    ("e2", "rg16", "pct"), ("e2", "rg64", "pct"), ("e2", "rg16_est_eb", "pct"),
    ("e2", "rg16_est_db", "pct"), ("e2", "ci_eb", "pct"), ("e2", "ci_db", "pct"),
    ("e2", "mfs_db", "pct"), ("e2", "mf_db", "pct"), ("e2", "mf_s_eb", "pct"),
    ("e2", "e2_static", "pct"), ("e2", "e2_eb", "pct"), ("e2", "e2_beta11", "pct"),
    ("e2_true", "rg16", "pct"), ("e2_true", "rg64", "pct"), ("e2_true", "ci_true", "pct"),
    ("mfs_db", "mf_s_eb", "pct"),
]
CONTRASTS_MINR = [("e2", "rg16", "minr"), ("e2", "mfs_db", "minr"), ("e2", "ci_db", "minr")]
TOST_MARGIN = 1.0


# ============================================================== core run

def factory(algo, G, cfg, beta, p_true, q_true, n_decisions):
    """(make_policy, learn) for the controller algorithms of this battery."""
    B, a0 = cfg.B, cfg.DEFAULT_ALPHA_FAIR
    e2 = E.e2_kwargs(n_decisions)
    table = {
        "e2": (lambda: E.E2DB(G, budget=B, alpha_fair=a0, log_static=True, **e2), "trials"),
        "e2_true": (lambda: E.E2True(G, p_true, q_true, beta, budget=B, alpha_fair=a0, **e2), "none"),
        "e2_static": (lambda: E.E2DB(G, budget=B, alpha_fair=a0, **E.e2_static_kwargs(n_decisions)), "trials"),
        "e2_eb": (lambda: E.E2EB(G, budget=B, alpha_fair=a0, **e2), "trials"),
        "e2_beta11": (lambda: E.E2Beta11(G, budget=B, alpha_fair=a0, **e2), "trials"),
        "ci_db": (lambda: E.CostateDB(G, budget=B, alpha_fair=a0, **E.CS_KW), "trials"),
        "mfs_db": (lambda: E.MFSDB(G, budget=B, alpha_fair=a0, spillover=1.0), "trials"),
        "mf_db": (lambda: E.MFDB(G, budget=B, alpha_fair=a0), "trials"),
        # stored only for the dev trials; re-run on the heldout trials of part A
        "ci_eb": (lambda: E.CostateEB(G, budget=B, alpha_fair=a0, **E.CS_KW), "trials"),
        "mf_s_eb": (lambda: E.MFSEB(G, budget=B, alpha_fair=a0, spillover=1.0), "trials"),
        "ci_true": (lambda: E.CostateTrue(G, p_true, q_true, beta, budget=B, alpha_fair=a0, **E.CS_KW), "none"),
    }
    return table[algo]


def run_algo(algo, G, cfg, beta, trial, trial_seed, qr, regime=None):
    """One run. Returns (trajectory, runtime_s with the static-ranking time removed, policy)."""
    n_dec = cfg.T + 1                      # policy_loop runs cfg.T + 1 rounds (decisions)
    if algo == "rg16_est_db":
        traj, rt, est = V.run_rg_est(G, cfg, beta, qr, trial, trial_seed, False, E.DegBetaEstimator)
        return traj, rt, est
    if regime is None:
        MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    else:
        ST.assign(G, cfg, trial, trial_seed, regime)
    p_true, q_true = true_params_from_graph(G)
    make, learn = factory(algo, G, cfg, beta, p_true, q_true, n_decisions=n_dec)
    pol = make()
    sim = RC.base_sim(G, p_true, q_true, beta)
    seed = MC.context_seed(cfg.name, "mfbwi_forward", "beta", beta, trial_seed)
    t0 = time.perf_counter()
    traj = RC.policy_loop(G, pol, sim, n_dec, seed, learn=learn)
    rt = time.perf_counter() - t0 - getattr(pol, "static_time", 0.0)
    if hasattr(pol, "select_log"):
        assert len(pol.select_log) == n_dec, (algo, len(pol.select_log), n_dec)
    return traj, rt, pol


def algo_row(algo, name, beta, trial, set_label, regime, traj, rt, pol, go, gs, source="new", q=Q):
    row = MC.metrics_row("beta", beta, algo, trial, traj, go, gs, rt)
    row.update({"graph": name, "beta": float(beta), "q": q, "trial": trial, "set": set_label,
                "regime": regime or "", "algorithm": algo, "source": source,
                "n_decisions": "", "gain_win_frac": "", "static_deficit_mean": "",
                "static_same_set_frac": "", "static_time_s": ""})
    if isinstance(pol, E.E2Base) and pol.select_log:
        log = pol.select_log
        row["n_decisions"] = len(log)
        row["gain_win_frac"] = sum(1 for x in log if x == "gain") / len(log)
        if pol.log_static and pol.static_deficit_log:
            row["static_deficit_mean"] = float(np.nanmean(pol.static_deficit_log))
            row["static_same_set_frac"] = float(np.mean(pol.static_same_set_log))
            row["static_time_s"] = pol.static_time
    return row


# ============================================================== stored references

def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _stored_row(r, set_label, regime=""):
    return {"graph": r["graph"], "beta": float(r["beta"]), "q": Q, "trial": int(r["trial"]),
            "set": set_label, "regime": regime, "algorithm": r["algorithm"], "source": "stored",
            "time_avg_spread": float(r["time_avg_spread"]), "min_group_reach": float(r["min_group_reach"]),
            "runtime_s": float(r["runtime_s"]), "n_decisions": "", "gain_win_frac": "",
            "static_deficit_mean": "", "static_same_set_frac": "", "static_time_s": ""}


def stored_V(rows_needed):
    out = []
    for r in _read(VAL_JOBS):
        if r["algorithm"] in rows_needed and r["graph"] in V_GRAPHS and float(r["beta"]) in V_BETAS \
                and int(r["trial"]) in V_TRIALS:
            out.append(_stored_row(r, "V"))
    return out


A_STORED_DEV = ["ci_eb", "mf_s_eb", "ci_true", "rg16", "rg64", "mf_bwi_fair", "mf_bwi_fair_spill"]


def stored_A_dev():
    """Stored references of the dev jobs (costate_allgraphs/jobs.csv: the stored all-graph run)."""
    out = []
    for r in _read(ALLGRAPHS_JOBS):
        if r["algorithm"] in A_STORED_DEV:
            out.append(_stored_row(r, "dev"))
    return out


def stored_S(regime):
    out = []
    for r in _read(os.path.join(STRESS_DIR, regime, "jobs.csv")):
        if r["algorithm"] in STRESS_STORED:
            out.append(_stored_row(r, regime, regime))
    return out



# ============================================================== job functions

def job_V(job):
    name, beta, trial = job
    beta = float(beta)
    cfg, G = RB.get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for algo in V_NEW:
        traj, rt, pol = run_algo(algo, G, cfg, beta, trial, trial_seed, qr)
        rows.append(algo_row(algo, name, beta, trial, "V", None, traj, rt, pol, go, gs))
    return rows


def a_jobs():
    """(graph key, beta string, trial, set label) for part A, from the stored all-graph run."""
    jobs = []
    held_info = {}
    for key in AG.GRAPH_ORDER:
        dev, _n = AG.graph_jobs(key)
        idx = AG.stored_index(key)
        names = AG.stored_names(idx)
        betas = sorted({b for _k, b, _t in dev}, key=float)
        jobs += [(k, b, t, "dev") for k, b, t in dev]
        held = []
        for b in betas:
            for t in A_HELD_TRIALS:
                bf = round(float(b), 9)
                if (names["rg16"], bf, t) in idx and (names["mf_bwi_fair"], bf, t) in idx:
                    held.append((key, b, t, "heldout"))
        jobs += held
        held_info[key] = len(held)
    return jobs, held_info


def job_A(job):
    key, beta_str, trial, set_label = job
    cfg = S.TARGETS[key]["cfg"]
    G, go, gs = S._graph(key)
    v = S.config_value(cfg, "beta", beta_str)
    qr = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    algos = A_NEW_DEV if set_label == "dev" else A_NEW_HELD
    rows = []
    for algo in algos:
        traj, rt, pol = run_algo(algo, G, cfg, v, trial, trial_seed, qr)
        rows.append(algo_row(algo, key, v, trial, set_label, None, traj, rt, pol, go, gs, q=cfg.BETA_SWEEP_Q))
    if set_label == "heldout":
        # stored references of the heldout trials (rg16, rg64, mf_bwi_fair, +S) from the sweep files
        idx = AG.stored_index(key)
        names = AG.stored_names(idx)
        for alg_out, sname in (("rg16", names["rg16"]), ("rg64", names["rg64"]),
                               ("mf_bwi_fair", names["mf_bwi_fair"]), ("mf_bwi_fair_spill", names["mf_bwi_fair_spill"])):
            if sname is None:
                continue
            st = idx.get((sname, round(float(beta_str), 9), trial))
            if st is None:
                continue
            rows.append({"graph": key, "beta": float(v), "q": cfg.BETA_SWEEP_Q, "trial": trial, "set": set_label,
                         "regime": "", "algorithm": alg_out, "source": "stored",
                         "time_avg_spread": float(st["time_avg_spread"]),
                         "min_group_reach": float(st["min_group_reach"]), "runtime_s": float(st["runtime_s"]),
                         "n_decisions": "", "gain_win_frac": "", "static_deficit_mean": "",
                         "static_same_set_frac": "", "static_time_s": ""})
    return rows


def job_S(job):
    name, beta, trial, regime = job
    beta = float(beta)
    cfg, G = RB.get_graph(name)
    go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
    qr = (Q, Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for algo in S_NEW:
        traj, rt, pol = run_algo(algo, G, cfg, beta, trial, trial_seed, qr, regime=regime)
        rows.append(algo_row(algo, name, beta, trial, regime, regime, traj, rt, pol, go, gs))
    return rows


# ============================================================== paired statistics

def tost_p(gm, margin=TOST_MARGIN):
    """Two one-sided t-tests for equivalence within +-margin on per-graph means.
    Returns (p_lower, p_upper, p_tost) = (H0: mu <= -margin, H0: mu >= +margin, max)."""
    x = np.asarray(gm, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    m = x.mean()
    se = x.std(ddof=1) / math.sqrt(n)
    df = n - 1
    if se == 0:
        p_lo = 0.0 if m > -margin else 1.0
        p_hi = 0.0 if m < margin else 1.0
    else:
        p_lo = float(1.0 - stats.t.cdf((m + margin) / se, df))
        p_hi = float(stats.t.cdf((m - margin) / se, df))
    return p_lo, p_hi, max(p_lo, p_hi)


def _diff(kind, x, y):
    if kind == "pct":
        return 100.0 * (float(x["time_avg_spread"]) - float(y["time_avg_spread"])) / float(y["time_avg_spread"])
    return 100.0 * (float(x["min_group_reach"]) - float(y["min_group_reach"]))


def pair_index(rows):
    idx = {}
    for r in rows:
        key = (r["graph"], round(float(r["beta"]), 9), int(r["trial"]), r["set"])
        idx.setdefault(key, {})[r["algorithm"]] = r
    return idx


def paired_table(part, rows, set_filters, contrasts, graph_list):
    """set_filters: list of (label, predicate on the row's set value). Returns the paired rows."""
    idx = pair_index(rows)
    out = []
    for label, pred in set_filters:
        keys = [k for k in idx if pred(k[3])]
        for x, y, kind in contrasts:
            per_graph = {}
            all_d = []
            for k in keys:
                jr = idx[k]
                if x not in jr or y not in jr:
                    continue
                d = _diff(kind, jr[x], jr[y])
                all_d.append(d)
                per_graph.setdefault(k[0], []).append(d)
            if not all_d:
                continue
            m, lo, hi = RC.t_interval(all_d)
            gnames = [g for g in graph_list if g in per_graph]
            gm = [float(np.mean(per_graph[g])) for g in gnames]
            gmm, glo, ghi = RC.t_interval(gm) if len(gm) > 1 else (float("nan"),) * 3
            p_lo = p_hi = p_t = float("nan")
            if len(gm) > 1 and kind == "pct" and y == "rg64":
                p_lo, p_hi, p_t = tost_p(gm)
            unit = "percent" if kind == "pct" else "percentage_points"
            label_c = f"{x} vs {y}"
            out.append({"part": part, "set": label, "group": "ALL", "contrast": label_c, "unit": unit,
                        "n_jobs": len(all_d), "n_graphs": len(gm), "mean_job": m,
                        "job_ci95_lo": lo, "job_ci95_hi": hi, "graph_mean_of_means": gmm,
                        "graph_ci95_lo": glo, "graph_ci95_hi": ghi,
                        "tost_margin_pct": TOST_MARGIN if p_t == p_t else "",
                        "tost_p_lower": p_lo, "tost_p_upper": p_hi, "tost_p": p_t})
            for g in gnames:
                arr = per_graph[g]
                gm_m, glo_j, ghi_j = RC.t_interval(arr)
                out.append({"part": part, "set": label, "group": g, "contrast": label_c, "unit": unit,
                            "n_jobs": len(arr), "n_graphs": 1, "mean_job": gm_m,
                            "job_ci95_lo": glo_j, "job_ci95_hi": ghi_j, "graph_mean_of_means": "",
                            "graph_ci95_lo": "", "graph_ci95_hi": "", "tost_margin_pct": "",
                            "tost_p_lower": "", "tost_p_upper": "", "tost_p": ""})
    return out


PAIRED_FIELDS = ["part", "set", "group", "contrast", "unit", "n_jobs", "n_graphs", "mean_job",
                 "job_ci95_lo", "job_ci95_hi", "graph_mean_of_means", "graph_ci95_lo", "graph_ci95_hi",
                 "tost_margin_pct", "tost_p_lower", "tost_p_upper", "tost_p"]
JOB_FIELDS = ["graph", "beta", "q", "trial", "set", "regime", "algorithm", "source", "time_avg_spread",
              "min_group_reach", "runtime_s", "n_decisions", "gain_win_frac", "static_deficit_mean",
              "static_same_set_frac", "static_time_s"]


def write_rows(rows, path, fields=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    RC.write_csv(rows, path, fields)


def _flatten_jobs(per_job):
    return RC.flatten(per_job)


def _mean_runtime_table(rows):
    algos = sorted({r["algorithm"] for r in rows})
    out = []
    for a in algos:
        rt = [float(r["runtime_s"]) for r in rows if r["algorithm"] == a]
        out.append({"algorithm": a, "n_runs": len(rt), "mean_runtime_s": float(np.mean(rt)),
                    "median_runtime_s": float(np.median(rt))})
    return out


# ============================================================== part V

def repro_V(out):
    """Re-run ci_eb on the first 3 validation jobs; compare with the stored values exactly."""
    jobs = [(g, b, t) for g in V_GRAPHS for b in V_BETAS for t in V_TRIALS][:3]
    stored = {}
    for r in _read(VAL_JOBS):
        if r["algorithm"] == "ci_eb":
            stored[(r["graph"], round(float(r["beta"]), 9), int(r["trial"]))] = r
    rows = []
    for name, beta, trial in jobs:
        cfg, G = RB.get_graph(name)
        trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
        traj, rt, _ = V.run_algo("ci_eb", G, cfg, float(beta), (Q, Q), trial, trial_seed, False)
        go, gs = graphs.group_of_map(G), graphs.group_sizes(G)
        new = MC.metrics_row("beta", float(beta), "ci_eb", trial, traj, go, gs, rt)
        st = stored[(name, round(float(beta), 9), trial)]
        rec = {"graph": name, "beta": beta, "trial": trial,
               "rerun_time_avg_spread": repr(new["time_avg_spread"]),
               "stored_time_avg_spread": st["time_avg_spread"],
               "abs_diff_spread": abs(new["time_avg_spread"] - float(st["time_avg_spread"])),
               "rerun_min_group_reach": repr(new["min_group_reach"]),
               "stored_min_group_reach": st["min_group_reach"],
               "abs_diff_minr": abs(new["min_group_reach"] - float(st["min_group_reach"])),
               "rerun_runtime_s": rt, "stored_runtime_s": st["runtime_s"]}
        rows.append(rec)
        print(f"repro ci_eb {name} beta={beta} trial={trial}: |diff spread|={rec['abs_diff_spread']!r} "
              f"|diff minr|={rec['abs_diff_minr']!r}", flush=True)
    os.makedirs(out, exist_ok=True)
    write_rows(rows, os.path.join(out, "repro_ci_eb.csv"))
    exact = all(r["abs_diff_spread"] == 0.0 and r["abs_diff_minr"] == 0.0 for r in rows)
    print(f"reproduction of stored ci_eb on {len(rows)} jobs: exact={exact}", flush=True)
    return rows


def part_V(smoke, workers, out):
    jobs = [(V_GRAPHS[0], 0.0, 4)] if smoke else [(g, b, t) for g in V_GRAPHS for b in V_BETAS for t in V_TRIALS]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    per = RC.run_jobs(jobs, job_V, os.path.join(out, "checkpoint.jsonl"), workers=workers)
    new = _flatten_jobs(per)
    stored = stored_V(set(VAL_STORED)) if not smoke else []
    rows = new + stored
    write_rows(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    pr = paired_table("V", rows, [("V", lambda s: True)], CONTRASTS_PCT, V_GRAPHS)
    pr += paired_table("V", rows, [("V", lambda s: True)], CONTRASTS_MINR, V_GRAPHS)
    write_rows(pr, os.path.join(out, "paired.csv"), PAIRED_FIELDS)
    print(f"part V: {len(jobs)} jobs in {time.time() - t0:.0f}s -> {out}", flush=True)
    return rows


# ============================================================== part A

def part_A(smoke, workers, out):
    jobs_all, held_info = a_jobs()
    if smoke:
        jobs = [("er", "0.3", 0, "dev"), ("main_study_fullbudget", "0.0", 4, "heldout")]
    else:
        jobs = jobs_all
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    per = RC.run_jobs(jobs, job_A, os.path.join(out, "checkpoint.jsonl"), workers=workers)
    new = _flatten_jobs(per)
    if smoke:
        rows = new
    else:
        rows = new + stored_A_dev()
    write_rows(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    graph_list = AG.GRAPH_ORDER
    sets = [("dev", lambda s: s == "dev"), ("heldout", lambda s: s == "heldout"),
            ("both", lambda s: s in ("dev", "heldout"))]
    pr = paired_table("A", rows, sets, CONTRASTS_PCT, graph_list)
    pr += paired_table("A", rows, sets, CONTRASTS_MINR, graph_list)
    write_rows(pr, os.path.join(out, "paired.csv"), PAIRED_FIELDS)
    write_rows([{"graph": k, "n_heldout_trials_with_stored_refs": v} for k, v in held_info.items()],
               os.path.join(out, "heldout_coverage.csv"))
    print(f"part A: {len(jobs)} jobs in {time.time() - t0:.0f}s -> {out}", flush=True)
    return rows


# ============================================================== part S

def part_S(smoke, workers, out):
    regimes = ["hetero_q", "wc", "hetero_both"]
    jobs = [("er", 0.3, 4, r) for r in regimes] if smoke else [
        (g, b, t, r) for r in regimes for g in S_GRAPHS for b in S_BETAS for t in S_TRIALS]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    per = RC.run_jobs(jobs, job_S, os.path.join(out, "checkpoint.jsonl"), workers=workers)
    new = _flatten_jobs(per)
    rows = new if smoke else new + sum((stored_S(r) for r in regimes), [])
    write_rows(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    sets = [(r, (lambda rr: (lambda s: s == rr))(r)) for r in regimes]
    pr = paired_table("S", rows, sets, CONTRASTS_PCT, S_GRAPHS)
    pr += paired_table("S", rows, sets, CONTRASTS_MINR, S_GRAPHS)
    write_rows(pr, os.path.join(out, "paired.csv"), PAIRED_FIELDS)
    print(f"part S: {len(jobs)} jobs in {time.time() - t0:.0f}s -> {out}", flush=True)
    return rows


# ============================================================== part D (exact optimum)

def e2_mask_tables(inst, terminal):
    """Action-set tables of e2's planner with true parameters. Returns a list over decision rounds
    t (one table for terminal index_gap, DP.T tables for finite). Each table maps state -> mask.
    For finite, the planner is called with call index t at round t (fresh call index per round)."""
    n, N = inst["n"], 1 << inst["n"]
    p, qd = DP.true_params(inst["G"])
    if terminal == "index_gap":
        pol = E.E2True(inst["G"], p, qd, inst["beta"], budget=DP.B, alpha_fair=1.0, gamma=GAMMA_DP,
                       recompute_every=1, select="best2", terminal="index_gap")
        rounds = 1
    else:
        pol = E.E2True(inst["G"], p, qd, inst["beta"], budget=DP.B, alpha_fair=1.0, gamma=GAMMA_DP,
                       recompute_every=1, select="best2", terminal="finite", total_rounds=DP.T)
        rounds = DP.T
    rng = np.random.default_rng(0)  # unused by the planner
    tables = []
    for t in range(rounds):
        masks = []
        for s in range(N):
            pol._decision_index = t
            acts = pol.choose_actions(D2._state_dict(n, s), rng)
            masks.append(D2._mask_from_actions(n, s, acts))
        tables.append(masks)
    return tables


def evaluate_timed(tb, tables, x0):
    """Exact value from x0 of a round-dependent policy: tables[t] is the mask table at round t
    (t = 0..T-1). Backward recursion W_t = P_t (pop + W_{t+1}), W_T = 0; returns W_0(x0)."""
    W = np.zeros(tb.N)
    for masks in reversed(tables):
        Psel = np.zeros((tb.N, tb.N))
        for s in range(tb.N):
            r = tb.row_of[s].get(masks[s])
            if r is None:
                raise AssertionError(f"infeasible set at state {s}")
            Psel[s] = tb.P[s][r]
        W = Psel @ (tb.pop + W)
    return float(W[x0])


def job_D(job):
    n, idx = job
    t0 = time.time()
    inst = DP.make_instance(n, idx)
    tb = DP.Tables(inst)
    x0 = inst["x0"]
    vstar = DP.optimal_value(tb, x0)
    tab_ig = e2_mask_tables(inst, "index_gap")          # one stationary table
    v_ig = evaluate_timed(tb, tab_ig * DP.T, x0)        # the same table at every round
    v_ig_check = DP.evaluate_policy(tb, lambda s: tab_ig[0][s], x0)
    if abs(v_ig - v_ig_check) > 1e-9:
        raise AssertionError("timed evaluation disagrees with DP.evaluate_policy for a stationary table")
    tab_fin = e2_mask_tables(inst, "finite")
    v_fin = evaluate_timed(tb, tab_fin, x0)
    if v_fin > vstar + 1e-9 or v_ig > vstar + 1e-9:
        raise AssertionError(f"e2 value exceeds V* on n={n} idx={idx}")
    return [{"n": n, "idx": idx, "graph": inst["kind"], "beta": inst["beta"], "q": inst["q"],
             "V_star": vstar, "value_e2_index_gap": v_ig, "value_e2_finite": v_fin,
             "seconds": time.time() - t0}]


def _csv_by_nidx(path):
    return {(int(r["n"]), int(r["idx"])): r for r in _read(path)}


def part_D(smoke, workers, out):
    jobs = [(6, 0), (8, 0)] if smoke else [(n, i) for n in DP.N_VALUES for i in range(DP.N_INST)]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    per = RC.run_jobs(jobs, job_D, os.path.join(out, "checkpoint.jsonl"), workers=workers)
    rows = _flatten_jobs(per)
    rows.sort(key=lambda r: (r["n"], r["idx"]))
    cs = _csv_by_nidx(COSTATE_DP)
    ts2 = _csv_by_nidx(TS_DP2)
    ts3 = _csv_by_nidx(TS_DP3)
    full = []
    for r in rows:
        k = (r["n"], r["idx"])
        rec = dict(r)
        rec["pct_e2_index_gap"] = 100.0 * r["value_e2_index_gap"] / r["V_star"]
        rec["pct_e2_finite"] = 100.0 * r["value_e2_finite"] / r["V_star"]
        if k in cs:
            rec["pct_costate"] = float(cs[k]["pct_costate"])
            rec["pct_mf"] = float(cs[k]["pct_mf"])
            rec["pct_mf_s"] = float(cs[k]["pct_mf_s"])
            rec["pct_rg16"] = float(cs[k]["pct_rg16"])
        if k in ts2:
            rec["pct_ts_opt"] = float(ts2[k]["pct_ts_opt"])
        if k in ts3:
            rec["stored_value_best2_index_gap"] = float(ts3[k]["value_best2"])
            rec["abs_diff_index_gap_vs_stored_best2"] = abs(r["value_e2_index_gap"] - float(ts3[k]["value_best2"]))
        full.append(rec)
    write_rows(full, os.path.join(out, "jobs.csv"))
    summ = []
    cols = [("e2_finite", "pct_e2_finite"), ("e2_index_gap", "pct_e2_index_gap"), ("costate", "pct_costate"),
            ("mf_bwi_fair", "pct_mf"), ("mf_bwi_fair_S", "pct_mf_s"), ("rg16", "pct_rg16"), ("ts_opt", "pct_ts_opt")]
    for grp in ("n=6", "n=8", "ALL"):
        sub = [r for r in full if grp == "ALL" or f"n={r['n']}" == grp]
        for name, key in cols:
            vals = [r[key] for r in sub if key in r]
            if not vals:
                continue
            summ.append({"group": grp, "policy": name, "n_instances": len(vals),
                         "mean_pct_of_opt": float(np.mean(vals)), "worst_pct_of_opt": float(np.min(vals))})
    write_rows(summ, os.path.join(out, "summary.csv"))
    pairs = []
    for a, b in [("pct_e2_finite", "pct_costate"), ("pct_e2_finite", "pct_mf"), ("pct_e2_finite", "pct_mf_s"),
                 ("pct_e2_finite", "pct_rg16"), ("pct_e2_finite", "pct_ts_opt"),
                 ("pct_e2_finite", "pct_e2_index_gap"), ("pct_e2_index_gap", "pct_costate")]:
        for grp in ("n=6", "n=8", "ALL"):
            sub = [r for r in full if (grp == "ALL" or f"n={r['n']}" == grp) and a in r and b in r]
            d = [r[a] - r[b] for r in sub]
            if not d:
                continue
            m, lo, hi = RC.t_interval(d)
            pairs.append({"part": "D", "set": "exact_instances", "group": grp,
                          "contrast": f"{a[4:]} minus {b[4:]}", "unit": "percentage_points",
                          "n_jobs": len(d), "n_graphs": "", "mean_job": m, "job_ci95_lo": lo,
                          "job_ci95_hi": hi, "graph_mean_of_means": "", "graph_ci95_lo": "",
                          "graph_ci95_hi": "", "tost_margin_pct": "", "tost_p_lower": "",
                          "tost_p_upper": "", "tost_p": ""})
    write_rows(pairs, os.path.join(out, "paired.csv"), PAIRED_FIELDS)
    meta = {"n_instances": len(full), "T": DP.T, "B": DP.B, "gamma_planner": GAMMA_DP,
            "dp_objective": "undiscounted sum over T=6 decision rounds of the number of active nodes after each round",
            "planner_finite_convention": "call index t = round t (0..T-1), total_rounds = T, R = T-1-t",
            "max_abs_diff_index_gap_vs_stored_best2": max([r.get("abs_diff_index_gap_vs_stored_best2", 0.0) for r in full]),
            "seconds": time.time() - t0}
    with open(os.path.join(out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)
    return full


# ============================================================== part T (scaling)

def time_calls(fn, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def part_T(smoke, out):
    sizes = [100, 300] if smoke else SS.SIZES
    repeats_default = SS.REPEATS
    os.makedirs(out, exist_ok=True)
    rows = []
    t_all = time.time()
    for n in sizes:
        G = barabasi_albert_graph(n, SS.M_PARAM, num_groups=3, seed=SS.SEED)
        budget = max(20, n // 20)
        state = SS.make_state(list(G.nodes()), n)
        reps = 1 if smoke else (repeats_default if n <= 30000 else int(os.environ.get("E2_T_REPEATS_LARGE", repeats_default)))
        rng = np.random.default_rng(SS.SEED)
        e2 = E.e2_kwargs(reps)
        # e2 end to end (estimator + planner), as in the stored scaling protocol
        pol = E.E2DB(G, budget=budget, alpha_fair=0.0, **e2)
        t_e2 = time_calls(lambda: pol.choose_actions(state, rng=rng), reps)
        # estimator alone (pooled estimate, prior state as in the stored protocol)
        t_est = time_calls(lambda: pol.posterior_means(), reps)
        pinned = pol.posterior_means()
        pl = E.PinnedE2(G, pinned, budget=budget, alpha_fair=0.0, **e2)
        rng2 = np.random.default_rng(SS.SEED)
        t_e2_pl = time_calls(lambda: pl.choose_actions(state, rng=rng2), reps)
        del pol, pl
        # MF-BWI-Fair + S with the same learning
        mpol = E.MFSDB(G, budget=budget, alpha_fair=0.0, spillover=1.0)
        rng3 = np.random.default_rng(SS.SEED)
        t_mfs = time_calls(lambda: mpol.choose_actions(state, rng=rng3), reps)
        t_mfs_est = time_calls(lambda: mpol.posterior_means(), reps)
        mpinned = mpol.posterior_means()
        mpl = E.PinnedMF(G, mpinned, budget=budget, alpha_fair=0.0, spillover=1.0)
        rng4 = np.random.default_rng(SS.SEED)
        t_mfs_pl = time_calls(lambda: mpl.choose_actions(state, rng=rng4), reps)
        del mpol, mpl
        rec = {"n": n, "edges": G.number_of_edges(), "budget": budget, "repeats": reps,
               "e2_end_to_end_mean_s": float(np.mean(t_e2)), "e2_end_to_end_median_s": float(np.median(t_e2)),
               "e2_end_to_end_std_s": float(np.std(t_e2, ddof=1)) if reps > 1 else "",
               "e2_planner_only_median_s": float(np.median(t_e2_pl)),
               "e2_estimator_only_median_s": float(np.median(t_est)),
               "mfs_db_end_to_end_median_s": float(np.median(t_mfs)),
               "mfs_db_planner_only_median_s": float(np.median(t_mfs_pl)),
               "mfs_db_estimator_only_median_s": float(np.median(t_mfs_est))}
        rows.append(rec)
        print(f"n={n} m={G.number_of_edges()} budget={budget} reps={reps} "
              f"e2 e2e={rec['e2_end_to_end_median_s']:.3f}s planner={rec['e2_planner_only_median_s']:.3f}s "
              f"est={rec['e2_estimator_only_median_s']:.4f}s | mfs_db e2e={rec['mfs_db_end_to_end_median_s']:.4f}s",
              flush=True)
        write_rows(rows, os.path.join(out, "jobs.csv"))
    stored = {}
    if os.path.exists(SCALING_STORED):
        for r in _read(SCALING_STORED):
            stored[int(r["n"])] = r
    fits = []
    ns_all = [r["n"] for r in rows]
    for col in ["e2_end_to_end_median_s", "e2_planner_only_median_s", "e2_estimator_only_median_s",
                "mfs_db_end_to_end_median_s", "mfs_db_planner_only_median_s", "mfs_db_estimator_only_median_s"]:
        pts = [(r["n"], r[col]) for r in rows if r["n"] >= 1000]
        if len(pts) >= 2:
            slope = float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0])
        else:
            slope = float("nan")
        fits.append({"series": col, "exponent": slope, "n_points": len(pts), "n_min": 1000})
    write_rows(fits, os.path.join(out, "fits.csv"))
    print(f"part T done in {time.time() - t_all:.0f}s -> {out}", flush=True)
    return rows, fits


# ============================================================== part I (structure)

def two_hop_pairs(U):
    """All unordered pairs {u, v}, u != v, at distance 1 or 2 in the undirected projection U."""
    pairs = set()
    for u in U.nodes():
        ball = set(U.neighbors(u))
        for w in list(ball):
            ball.update(U.neighbors(w))
        ball.discard(u)
        for v in ball:
            if v != u:
                pairs.add((u, v) if str(u) < str(v) else (v, u))
    return sorted(pairs, key=lambda p: (str(p[0]), str(p[1])))


def structure_of(G, key, n_pairs=20000, seed=0):
    U = G.to_undirected()
    clust = float(__import__("networkx").average_clustering(U))
    mean_in = float(np.mean([d for _n, d in G.in_degree()]))
    pairs = two_hop_pairs(U)
    n_all = len(pairs)
    rng = np.random.default_rng(seed)
    if n_all > n_pairs:
        sel = rng.choice(n_all, size=n_pairs, replace=False)
        pairs = [pairs[i] for i in sel]
    jac = []
    for u, v in pairs:
        Iu, Iv = set(G.predecessors(u)), set(G.predecessors(v))
        un = Iu | Iv
        if un:
            jac.append(len(Iu & Iv) / len(un))
    return {"graph": key, "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(),
            "avg_clustering_undirected": clust, "mean_in_degree": mean_in,
            "mean_jaccard_in_neighbourhood_2hop": float(np.mean(jac)) if jac else float("nan"),
            "n_pairs_total_2hop": n_all, "n_pairs_used": len(pairs), "n_pairs_jaccard": len(jac)}


def part_I(smoke, out):
    a_path = os.path.join(BASE, "A", "jobs.csv")
    keys = AG.GRAPH_ORDER[:2] if smoke else AG.GRAPH_ORDER
    os.makedirs(out, exist_ok=True)
    struct = []
    for key in keys:
        G, _go, _gs = S._graph(key)
        struct.append(structure_of(G, key))
    # realised gap and planned static deficit per graph, from part A (both trial sets pooled)
    gaps = {k: [] for k in keys}
    deficits = {k: [] for k in keys}
    if os.path.exists(a_path) or smoke:
        if os.path.exists(a_path):
            rows = _read(a_path)
            idx = pair_index([{**r, "beta": r["beta"], "trial": r["trial"]} for r in rows])
            for kk, jr in idx.items():
                if kk[0] in gaps and "e2" in jr and "e2_static" in jr:
                    gaps[kk[0]].append(_diff("pct", jr["e2"], jr["e2_static"]))
            for r in rows:
                if r["algorithm"] == "e2" and r["static_deficit_mean"] not in ("", None) and r["graph"] in deficits:
                    v = float(r["static_deficit_mean"])
                    if v == v:
                        deficits[r["graph"]].append(100.0 * v)
    for row in struct:
        g = row["graph"]
        row["realised_gap_pct_e2_vs_static_mean"] = float(np.mean(gaps[g])) if gaps[g] else ""
        row["n_jobs_gap"] = len(gaps[g])
        row["planned_static_deficit_pct_mean"] = float(np.mean(deficits[g])) if deficits[g] else ""
        row["n_e2_runs"] = len(deficits[g])
    write_rows(struct, os.path.join(out, "structure.csv"))
    corr = []
    gsub = [r for r in struct if r["realised_gap_pct_e2_vs_static_mean"] != "" and r["planned_static_deficit_pct_mean"] != ""]
    if len(gsub) >= 3:
        y = np.array([r["realised_gap_pct_e2_vs_static_mean"] for r in gsub], dtype=float)
        for name, field in [("avg_clustering_undirected", "avg_clustering_undirected"),
                            ("mean_in_degree", "mean_in_degree"),
                            ("mean_jaccard_in_neighbourhood_2hop", "mean_jaccard_in_neighbourhood_2hop"),
                            ("planned_static_deficit_pct", "planned_static_deficit_pct_mean")]:
            x = np.array([r[field] for r in gsub], dtype=float)
            rho, p_s = stats.spearmanr(x, y)
            r_p, p_p = stats.pearsonr(x, y)
            corr.append({"measure": name, "vs": "realised_gap_pct_e2_vs_static", "n": len(gsub),
                         "spearman_rho": float(rho), "spearman_p": float(p_s),
                         "pearson_r": float(r_p), "pearson_p": float(p_p)})
    write_rows(corr, os.path.join(out, "correlations.csv"))
    print(json.dumps(corr, indent=1), flush=True)
    return struct, corr


# ============================================================== main

def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["V", "A", "S", "D", "T", "I"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repro-check", action="store_true", help="part V: 3-job ci_eb reproduction only")
    ap.add_argument("--workers", type=int, default=WORKERS, help="at most 3")
    args = ap.parse_args(argv)
    if args.workers > 3:
        raise SystemExit("at most 3 worker processes")
    root = SMOKE if args.smoke else BASE
    out = os.path.join(root, args.part)
    t0 = time.time()
    if args.part == "V":
        if args.repro_check:
            repro_V(out)
            return
        part_V(args.smoke, args.workers, out)
    elif args.part == "A":
        part_A(args.smoke, args.workers, out)
    elif args.part == "S":
        part_S(args.smoke, args.workers, out)
    elif args.part == "D":
        part_D(args.smoke, args.workers, out)
    elif args.part == "T":
        part_T(args.smoke, out)
    elif args.part == "I":
        part_I(args.smoke, out)
    print(f"part {args.part} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
