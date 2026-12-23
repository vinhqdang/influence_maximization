#!/usr/bin/env python3
"""Second pilot for TwoStepPolicy variants and the learning variants of im_lab/eb_pooling.py.

Graphs (10):
  SYN   the five graphs of run_twostep_pilot.py: er, ws_r0.2, ws_r0.01, cm_g2.5, main
        (main = main_study_fullbudget), q = 0.05, betas {0.0, 0.3}, trials 0..3 -> 40 jobs.
        Stored rg16 from experiments/results_revision/baselines/jobs.csv (as in the first pilot);
        stored rg64 from costate_allgraphs/jobs.csv for main only.
  REAL  the real-data graphs of run_costate_allgraphs.py with at most 5000 nodes:
        real_facebook_686_fullbudget (168), real_facebook_348_fullbudget (224),
        real_facebook_3437_fullbudget (532), email_eu_core (986), ca_grqc (4158);
        loader, budget, horizon, alpha_fair, q = cfg.BETA_SWEEP_Q and seeds exactly as the
        allgraphs driver (run_costate_allgraphs.job_fn / run_policy, via run_costate_validation.
        run_controller with the same seed convention); betas {0.0, 0.3} (the two stored values
        closest to 0.0 and 0.3), trials 0 and 1 -> 20 jobs.
        Stored rg16 and rg64 (where stored) from costate_allgraphs/jobs.csv.

Algorithms (per job, all with the same budget, horizon, trial parameters and seed):
  ts_eb              TwoStepEB, terminal="index_gap", recompute_every=1        (baseline)
  ts_fin_eb          terminal="finite", total_rounds = cfg.T + 1
  ts_ls_eb           local_search=True
  ts_static_eb       recompute_every=None
  ts_eb_beta         EBSharedBetaMixin
  ts_eb_deg          EBDegreeMixin
  ts_eb_degbeta      EBDegreeSharedBetaMixin
  ts_fin_eb_beta     terminal="finite" + EBSharedBetaMixin
  ts_fin_eb_degbeta  terminal="finite" + EBDegreeSharedBetaMixin
  ts_true            TwoStepTrue (true parameters), index_gap
  ts_fin_true        TwoStepTrue (true parameters), finite
  mf_s_eb            MFSEB(spillover=1.0)
  mf_s_eb_beta       MF-BWI-Fair spillover=1.0 with EBSharedBetaMixin
  rg16, rg64         stored references (not re-run)

Outputs (experiments/results_revision/twostep_pilot2/, or _smoke/twostep_pilot2/):
  checkpoint.jsonl  one record per job (resumable)
  jobs.csv          one row per (job, algorithm): time_avg_spread, min_group_reach, runtime_s,
                    mean_budget_per_round, MAE of final p_plus / p_minus / q (learning variants),
                    gap_pct_vs_ts_eb, gap_pct_vs_rg16, gap_pct_vs_rg64
  summary.csv       per graph and algorithm, plus SYN, REAL, ALL
  paired.csv        percent paired differences with 95% t-intervals over jobs; SYN/REAL/ALL rows
                    also carry the t-interval over per-graph means

Run:
  python3 experiments/run_twostep_pilot2.py --smoke          # one job: ws_r0.01, beta 0.3, trial 0
  python3 experiments/run_twostep_pilot2.py                  # full pilot (2 workers)
  python3 experiments/run_twostep_pilot2.py --repro-check    # ts_eb, mf_s_eb, ts_true vs the first pilot
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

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
import run_revision_baselines as RB  # noqa: E402
import run_costate_validation as RV  # noqa: E402  (run_controller, the frozen CS_KW convention)
import run_spillover_full as S  # noqa: E402  (TARGETS, _graph, config_value)
from eb_common import MFSEB  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.eb_pooling import EBDegreeMixin, EBDegreeSharedBetaMixin, EBSharedBetaMixin  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402
from im_lab.twostep_policy import TwoStepPolicy  # noqa: E402
from run_twostep_pilot import TwoStepEB, TwoStepTrue  # noqa: E402  (first pilot's classes)

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "twostep_pilot2")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "twostep_pilot2")
FIRST_PILOT_JOBS = os.path.join(EXP_DIR, "results_revision", "twostep_pilot", "jobs.csv")
BASELINES_JOBS = os.path.join(EXP_DIR, "results_revision", "baselines", "jobs.csv")
ALLGRAPHS_JOBS = os.path.join(EXP_DIR, "results_revision", "costate_allgraphs", "jobs.csv")
SYN_GRAPHS = ["er", "ws_r0.2", "ws_r0.01", "cm_g2.5", "main"]
REAL_GRAPHS = ["real_facebook_686_fullbudget", "real_facebook_348_fullbudget",
               "real_facebook_3437_fullbudget", "email_eu_core", "ca_grqc"]
ALLGRAPHS_NAME = {"main": "main_study_fullbudget"}
BETAS = ("0.0", "0.3")
Q_SYN = 0.05
ALGOS = ["ts_eb", "ts_fin_eb", "ts_ls_eb", "ts_static_eb", "ts_eb_beta", "ts_eb_deg",
         "ts_eb_degbeta", "ts_fin_eb_beta", "ts_fin_eb_degbeta", "ts_true", "ts_fin_true",
         "mf_s_eb", "mf_s_eb_beta"]
LEARNING = {"ts_eb", "ts_fin_eb", "ts_ls_eb", "ts_static_eb", "ts_eb_beta", "ts_eb_deg",
            "ts_eb_degbeta", "ts_fin_eb_beta", "ts_fin_eb_degbeta", "mf_s_eb", "mf_s_eb_beta"}
STORED_ALGOS = ["rg16", "rg64"]
JOB_FIELDS = ["graph", "kind", "n_nodes", "beta", "q", "trial", "algorithm", "source",
              "time_avg_spread", "min_group_reach", "runtime_s", "mean_budget_per_round",
              "mae_p_plus", "mae_p_minus", "mae_q", "gap_pct_vs_ts_eb", "gap_pct_vs_rg16",
              "gap_pct_vs_rg64"]


# ----------------------------------------------------------------- policies

class TwoStepEBBeta(EBSharedBetaMixin, TwoStepPolicy):
    pass


class TwoStepEBDeg(EBDegreeMixin, TwoStepPolicy):
    pass


class TwoStepEBDegBeta(EBDegreeSharedBetaMixin, TwoStepPolicy):
    pass


class MFSEBBeta(EBSharedBetaMixin, MFBWIFair):
    pass


IG = dict(terminal="index_gap", recompute_every=1)


def make_policy_factory(algo, G, cfg, beta):
    """Returns make(p_true, q_true) -> policy for the controller loop."""
    B, a0, T = cfg.B, cfg.DEFAULT_ALPHA_FAIR, cfg.T + 1   # T decisions, as the harness
    fin = dict(terminal="finite", total_rounds=T, recompute_every=1)
    table = {
        "ts_eb": lambda p, q: TwoStepEB(G, budget=B, alpha_fair=a0, **IG),
        "ts_fin_eb": lambda p, q: TwoStepEB(G, budget=B, alpha_fair=a0, **fin),
        "ts_ls_eb": lambda p, q: TwoStepEB(G, budget=B, alpha_fair=a0, local_search=True, **IG),
        "ts_static_eb": lambda p, q: TwoStepEB(G, budget=B, alpha_fair=a0, terminal="index_gap",
                                               recompute_every=None),
        "ts_eb_beta": lambda p, q: TwoStepEBBeta(G, budget=B, alpha_fair=a0, **IG),
        "ts_eb_deg": lambda p, q: TwoStepEBDeg(G, budget=B, alpha_fair=a0, **IG),
        "ts_eb_degbeta": lambda p, q: TwoStepEBDegBeta(G, budget=B, alpha_fair=a0, **IG),
        "ts_fin_eb_beta": lambda p, q: TwoStepEBBeta(G, budget=B, alpha_fair=a0, **fin),
        "ts_fin_eb_degbeta": lambda p, q: TwoStepEBDegBeta(G, budget=B, alpha_fair=a0, **fin),
        "ts_true": lambda p, q: TwoStepTrue(G, p, q, beta, budget=B, alpha_fair=a0, **IG),
        "ts_fin_true": lambda p, q: TwoStepTrue(G, p, q, beta, budget=B, alpha_fair=a0, **fin),
        "mf_s_eb": lambda p, q: MFSEB(G, budget=B, alpha_fair=a0, spillover=1.0),
        "mf_s_eb_beta": lambda p, q: MFSEBBeta(G, budget=B, alpha_fair=a0, spillover=1.0),
    }
    return table[algo]


# ----------------------------------------------------------------- stored references

_STORED = {}


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _load_stored():
    """rg16 for the SYN graphs from baselines/jobs.csv (as in the first pilot); rg16 and rg64
    for all graphs from costate_allgraphs/jobs.csv (keyed by that driver's graph name)."""
    if _STORED:
        return
    for r in _read(BASELINES_JOBS):
        if r["algorithm"] == "rg16":
            _STORED[("syn_rg16", r["graph"], round(float(r["beta"]), 9), int(r["trial"]))] = r
    for r in _read(ALLGRAPHS_JOBS):
        if r["algorithm"] in STORED_ALGOS:
            _STORED[(r["algorithm"], r["graph"], round(float(r["beta"]), 9), int(r["trial"]))] = r


def stored_ref(name, beta, trial, algo):
    """Stored rg16 / rg64 values for one job, or None where the stored battery has no row."""
    _load_stored()
    b, t = round(float(beta), 9), int(trial)
    if algo == "rg16" and name in SYN_GRAPHS:
        r = _STORED.get(("syn_rg16", name, b, t))
    else:
        r = _STORED.get((algo, ALLGRAPHS_NAME.get(name, name), b, t))
    if r is None:
        return None
    return {"time_avg_spread": float(r["time_avg_spread"]), "min_group_reach": float(r["min_group_reach"]),
            "runtime_s": float(r["runtime_s"])}


# ----------------------------------------------------------------- jobs

def graph_for(name, kind):
    if kind == "SYN":
        cfg, G = RB.get_graph(name)
        return cfg, G, graphs.group_of_map(G), graphs.group_sizes(G)
    cfg = S.TARGETS[name]["cfg"]
    G, go, gs = S._graph(name)
    return cfg, G, go, gs


def mae_of(policy, G, p_true, q_true, beta):
    pp, pm, qh = policy.posterior_means()
    edges = list(G.edges())
    mae_pp = float(np.mean([abs(pp[e] - p_true[e]) for e in edges])) if edges else float("nan")
    mae_pm = float(np.mean([abs(pm[e] - beta * p_true[e]) for e in edges])) if edges else float("nan")
    mae_q = float(np.mean([abs(qh[v] - q_true[v]) for v in G.nodes()]))
    return mae_pp, mae_pm, mae_q


def job_fn(job):
    name, kind, beta_str, trial = job
    cfg, G, go, gs = graph_for(name, kind)
    if kind == "SYN":
        v, qr = float(beta_str), (Q_SYN, Q_SYN)
    else:
        v, qr = S.config_value(cfg, "beta", beta_str), (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    rows = []
    for algo in ALGOS:
        learn = "trials" if algo in LEARNING else "none"
        make = make_policy_factory(algo, G, cfg, v)
        traj, rt, policy = RV.run_controller(G, cfg, v, qr, trial, trial_seed, False, make, learn=learn)
        row = MC.metrics_row("beta", v, algo, trial, traj, go, gs, rt)
        p_true, q_true = true_params_from_graph(G)
        if algo in LEARNING:
            mpp, mpm, mq = mae_of(policy, G, p_true, q_true, v)
        else:
            mpp = mpm = mq = None
        row.update({"graph": name, "kind": kind, "n_nodes": G.number_of_nodes(),
                    "beta": float(v), "q": qr[0], "trial": trial, "algorithm": algo, "source": "pilot2",
                    "mean_budget_per_round": float(np.mean(policy.budget_usage_log)),
                    "mae_p_plus": mpp, "mae_p_minus": mpm, "mae_q": mq})
        rows.append(row)
    for ref in STORED_ALGOS:
        s = stored_ref(name, beta_str, trial, ref)
        if s is None:
            continue
        rows.append({"graph": name, "kind": kind, "n_nodes": G.number_of_nodes(), "beta": float(beta_str),
                     "q": qr[0], "trial": trial, "algorithm": ref, "source": "stored",
                     "time_avg_spread": s["time_avg_spread"], "min_group_reach": s["min_group_reach"],
                     "runtime_s": s["runtime_s"], "mean_budget_per_round": None,
                     "mae_p_plus": None, "mae_p_minus": None, "mae_q": None})
    return rows


def all_jobs(smoke=False):
    if smoke:
        return [("ws_r0.01", "SYN", "0.3", 0)]
    jobs = [(g, "SYN", b, t) for g in SYN_GRAPHS for b in BETAS for t in range(4)]
    jobs += [(g, "REAL", b, t) for g in REAL_GRAPHS for b in BETAS for t in (0, 1)]
    return jobs


def add_gaps(rows):
    by_job = _by_job(rows)
    for jr in by_job.values():
        ts = jr["ts_eb"]["time_avg_spread"] if "ts_eb" in jr else None
        for r in jr.values():
            r["gap_pct_vs_ts_eb"] = RC.gap_pct(r["time_avg_spread"], ts) if ts is not None else ""
            for ref, col in (("rg16", "gap_pct_vs_rg16"), ("rg64", "gap_pct_vs_rg64")):
                if ref in jr and r["algorithm"] != ref:
                    r[col] = RC.gap_pct(r["time_avg_spread"], jr[ref]["time_avg_spread"])
                else:
                    r[col] = ""
    return rows


def _by_job(rows):
    out = {}
    for r in rows:
        out.setdefault((r["graph"], r["beta"], r["trial"]), {})[r["algorithm"]] = r
    return out


# ----------------------------------------------------------------- paired contrasts

CONTRASTS = (
    [(a, "ts_eb") for a in ALGOS if a != "ts_eb"]
    + [("ts_fin_true", "ts_true"), ("ts_eb_beta", "mf_s_eb_beta")]
    + [(a, "rg16") for a in ALGOS]
    + [(a, "rg64") for a in ALGOS]
)


def paired_rows(rows):
    by_job = _by_job(rows)
    group_of = {g: "SYN" for g in SYN_GRAPHS}
    group_of.update({g: "REAL" for g in REAL_GRAPHS})
    out = []
    for x, y in CONTRASTS:
        per_graph_means = {"SYN": [], "REAL": [], "ALL": []}
        for g in SYN_GRAPHS + REAL_GRAPHS:
            diffs = [RC.gap_pct(jr[x]["time_avg_spread"], jr[y]["time_avg_spread"])
                     for k, jr in by_job.items() if k[0] == g and x in jr and y in jr]
            if not diffs:
                continue
            m, lo, hi = RC.t_interval(diffs)
            per_graph_means[group_of[g]].append(m)
            per_graph_means["ALL"].append(m)
            out.append({"graph": g, "group": group_of[g], "contrast": f"{x} vs {y}", "unit": "percent",
                        "n_jobs": len(diffs), "mean_value": m, "ci95_lo": lo, "ci95_hi": hi,
                        "n_graphs": "", "graph_level_mean": "", "graph_level_ci95_lo": "",
                        "graph_level_ci95_hi": ""})
        for grp in ("SYN", "REAL", "ALL"):
            diffs = [RC.gap_pct(jr[x]["time_avg_spread"], jr[y]["time_avg_spread"])
                     for k, jr in by_job.items()
                     if (grp == "ALL" or group_of.get(k[0]) == grp) and x in jr and y in jr]
            if not diffs:
                continue
            m, lo, hi = RC.t_interval(diffs)
            gm, glo, ghi = RC.t_interval(per_graph_means[grp])
            out.append({"graph": grp, "group": grp, "contrast": f"{x} vs {y}", "unit": "percent",
                        "n_jobs": len(diffs), "mean_value": m, "ci95_lo": lo, "ci95_hi": hi,
                        "n_graphs": len(per_graph_means[grp]), "graph_level_mean": gm,
                        "graph_level_ci95_lo": glo, "graph_level_ci95_hi": ghi})
    return out


def summary_rows(rows):
    group_of = {g: "SYN" for g in SYN_GRAPHS}
    group_of.update({g: "REAL" for g in REAL_GRAPHS})
    out = []
    algos = ALGOS + STORED_ALGOS
    for name in SYN_GRAPHS + REAL_GRAPHS + ["SYN", "REAL", "ALL"]:
        for algo in algos:
            if name in ("SYN", "REAL", "ALL"):
                sub = [r for r in rows if r["algorithm"] == algo
                       and (name == "ALL" or group_of.get(r["graph"]) == name)]
            else:
                sub = [r for r in rows if r["algorithm"] == algo and r["graph"] == name]
            if not sub:
                continue
            budgets = [r["mean_budget_per_round"] for r in sub if r["mean_budget_per_round"] is not None]
            rec = {
                "graph": name, "algorithm": algo, "source": sub[0]["source"], "n_jobs": len(sub),
                "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub])),
                "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
                "mean_budget_per_round": float(np.mean(budgets)) if budgets else "",
            }
            for key in ("mae_p_plus", "mae_p_minus", "mae_q"):
                vals = [r[key] for r in sub if r.get(key) is not None]
                rec[f"mean_{key}"] = float(np.mean(vals)) if vals else ""
            out.append(rec)
    return out


# ----------------------------------------------------------------- main

def repro_check(out=OUT_DIR):
    """Compare ts_eb, mf_s_eb and ts_true on the 40 shared synthetic jobs with the first pilot."""
    pilot = {}
    for r in _read(FIRST_PILOT_JOBS):
        pilot[(r["graph"], round(float(r["beta"]), 9), int(r["trial"]), r["algorithm"])] = r
    new = {}
    for r in _read(os.path.join(out, "jobs.csv")):
        new[(r["graph"], round(float(r["beta"]), 9), int(r["trial"]), r["algorithm"])] = r
    rows = []
    for (g, b, t, algo), pr in sorted(pilot.items()):
        if algo not in ("ts_eb", "mf_s_eb", "ts_true"):
            continue
        key = (g, b, t, algo)
        nr = new.get(key)
        if nr is None:
            continue
        diff = abs(float(nr["time_avg_spread"]) - float(pr["time_avg_spread"]))
        rows.append({"graph": g, "beta": b, "trial": t, "algorithm": algo,
                     "first_pilot": float(pr["time_avg_spread"]), "pilot2": float(nr["time_avg_spread"]),
                     "abs_diff": diff})
    RC.write_csv(rows, os.path.join(out, "repro_check.csv"))
    for algo in ("ts_eb", "mf_s_eb", "ts_true"):
        sub = [r for r in rows if r["algorithm"] == algo]
        exact = sum(1 for r in sub if r["abs_diff"] < 1e-9)
        print(f"  {algo:>8}: {exact}/{len(sub)} exact vs first pilot (max |diff| "
              f"{max((r['abs_diff'] for r in sub), default=float('nan')):.3e})", flush=True)
    return rows


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (ws_r0.01, beta 0.3, trial 0)")
    ap.add_argument("--repro-check", action="store_true", help="compare with the first pilot")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE_DIR if args.smoke else OUT_DIR
    if args.repro_check:
        repro_check(OUT_DIR)
        return
    jobs = all_jobs(args.smoke)
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = add_gaps(RC.flatten(per_job))
    RC.write_csv(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    RC.write_csv(paired_rows(rows), os.path.join(out, "paired.csv"))
    RC.write_csv(summary_rows(rows), os.path.join(out, "summary.csv"))
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
