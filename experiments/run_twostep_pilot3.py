#!/usr/bin/env python3
"""Third pilot for the candidate rules and the terminal convention of TwoStepPolicy, on the
60 jobs of experiments/run_twostep_pilot2.py (same graphs, betas, trials, budgets, horizons,
trial parameters and seeds; job definitions, stored references and helpers are reused from it).

Algorithms (all TwoStepPolicy with EBDegreeSharedBetaMixin learning, recompute_every=1, unless
marked true = TwoStepTrue with the true parameters, learn="none"):
  a_ratio           terminal index_gap, select ratio      must reproduce the stored
                    ts_eb_degbeta of twostep_pilot2 exactly (checked, see repro_check.csv)
  a_best2           terminal index_gap, select best2
  a_fin             terminal finite (new convention), select ratio
  a_fin_b2          terminal finite, select best2
  a_fin_b2_true     true parameters, terminal finite, select best2
  rg16, rg64        stored references (not re-run), as in pilot 2

Per job, the number of decisions and the number of decisions won by each candidate are logged
(TwoStepPolicy.select_log). For ratio policies the winner is always "ratio".

Outputs (experiments/results_revision/twostep_pilot3/, or _smoke/twostep_pilot3/):
  checkpoint.jsonl  one record per job (resumable)
  jobs.csv          one row per (job, algorithm)
  paired.csv        percent paired differences (X - Y) / Y with 95% t-intervals over jobs; SYN, REAL,
                    ALL rows also carry the t-interval over per-graph means (graph_level_*)
  summary.csv       per graph and algorithm (and SYN, REAL, ALL): means, runtime, gain-win fraction
  repro_check.csv   a_ratio vs the stored ts_eb_degbeta of twostep_pilot2 on the same jobs

Run:
  python3 experiments/run_twostep_pilot3.py --smoke    # one job: ws_r0.01, beta 0.3, trial 0
  python3 experiments/run_twostep_pilot3.py            # full pilot (2 workers)
  python3 experiments/run_twostep_pilot3.py --repro-check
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
import run_costate_validation as RV  # noqa: E402
import run_spillover_full as S  # noqa: E402
import run_twostep_pilot2 as P2  # noqa: E402  (job definitions, stored references, helpers)
from im_lab.simulator import true_params_from_graph  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "twostep_pilot3")
SMOKE_DIR = os.path.join(EXP_DIR, "results_revision", "_smoke", "twostep_pilot3")
PILOT2_JOBS = os.path.join(EXP_DIR, "results_revision", "twostep_pilot2", "jobs.csv")
SYN_GRAPHS = P2.SYN_GRAPHS
REAL_GRAPHS = P2.REAL_GRAPHS
ALGOS = ["a_ratio", "a_best2", "a_fin", "a_fin_b2", "a_fin_b2_true"]
LEARNING = {"a_ratio", "a_best2", "a_fin", "a_fin_b2"}
STORED_ALGOS = ["rg16", "rg64"]
GROUP_OF = {**{g: "SYN" for g in SYN_GRAPHS}, **{g: "REAL" for g in REAL_GRAPHS}}
JOB_FIELDS = ["graph", "kind", "n_nodes", "beta", "q", "trial", "algorithm", "source",
              "time_avg_spread", "min_group_reach", "runtime_s", "mean_budget_per_round",
              "n_decisions", "n_gain_wins", "n_convert_wins",
              "mae_p_plus", "mae_p_minus", "mae_q", "gap_pct_vs_a_ratio", "gap_pct_vs_rg16",
              "gap_pct_vs_rg64"]
CONTRASTS = (
    [(a, "a_ratio") for a in ALGOS if a != "a_ratio"]
    + [("a_fin_b2", "rg16"), ("a_fin_b2", "rg64"),
       ("a_fin_b2_true", "rg16"), ("a_fin_b2_true", "rg64"),
       ("a_ratio", "rg16"), ("a_ratio", "rg64")]
)


# ----------------------------------------------------------------- policies

def make_policy_factory(algo, G, cfg, beta):
    """Returns make(p_true, q_true) -> policy for the controller loop."""
    B, a0, T = cfg.B, cfg.DEFAULT_ALPHA_FAIR, cfg.T + 1   # T decisions, as the harness
    ig = dict(terminal="index_gap", recompute_every=1)
    fin = dict(terminal="finite", total_rounds=T, recompute_every=1)
    table = {
        "a_ratio": lambda p, q: P2.TwoStepEBDegBeta(G, budget=B, alpha_fair=a0, select="ratio", **ig),
        "a_best2": lambda p, q: P2.TwoStepEBDegBeta(G, budget=B, alpha_fair=a0, select="best2", **ig),
        "a_fin": lambda p, q: P2.TwoStepEBDegBeta(G, budget=B, alpha_fair=a0, select="ratio", **fin),
        "a_fin_b2": lambda p, q: P2.TwoStepEBDegBeta(G, budget=B, alpha_fair=a0, select="best2", **fin),
        "a_fin_b2_true": lambda p, q: P2.TwoStepTrue(G, p, q, beta, budget=B, alpha_fair=a0,
                                                     select="best2", **fin),
    }
    return table[algo]


# ----------------------------------------------------------------- stored references

_PILOT2 = None


def _pilot2_ts_eb_degbeta():
    """{(graph, beta, trial): row} for the stored ts_eb_degbeta rows of twostep_pilot2."""
    global _PILOT2
    if _PILOT2 is None:
        out = {}
        for r in P2._read(PILOT2_JOBS):
            if r["algorithm"] == "ts_eb_degbeta":
                out[(r["graph"], round(float(r["beta"]), 9), int(r["trial"]))] = r
        _PILOT2 = out
    return _PILOT2


# ----------------------------------------------------------------- jobs

def job_fn(job):
    name, kind, beta_str, trial = job
    cfg, G, go, gs = P2.graph_for(name, kind)
    if kind == "SYN":
        v, qr = float(beta_str), (P2.Q_SYN, P2.Q_SYN)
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
            mpp, mpm, mq = P2.mae_of(policy, G, p_true, q_true, v)
        else:
            mpp = mpm = mq = None
        log = list(policy.select_log)
        row.update({"graph": name, "kind": kind, "n_nodes": G.number_of_nodes(),
                    "beta": float(v), "q": qr[0], "trial": trial, "algorithm": algo, "source": "pilot3",
                    "mean_budget_per_round": float(np.mean(policy.budget_usage_log)),
                    "n_decisions": len(log), "n_gain_wins": sum(1 for x in log if x == "gain"),
                    "n_convert_wins": sum(1 for x in log if x == "convert"),
                    "mae_p_plus": mpp, "mae_p_minus": mpm, "mae_q": mq})
        rows.append(row)
    for ref in STORED_ALGOS:
        s = P2.stored_ref(name, beta_str, trial, ref)
        if s is None:
            continue
        rows.append({"graph": name, "kind": kind, "n_nodes": G.number_of_nodes(), "beta": float(beta_str),
                     "q": qr[0], "trial": trial, "algorithm": ref, "source": "stored",
                     "time_avg_spread": s["time_avg_spread"], "min_group_reach": s["min_group_reach"],
                     "runtime_s": s["runtime_s"], "mean_budget_per_round": None,
                     "n_decisions": None, "n_gain_wins": None, "n_convert_wins": None,
                     "mae_p_plus": None, "mae_p_minus": None, "mae_q": None})
    return rows


def add_gaps(rows):
    by_job = _by_job(rows)
    for jr in by_job.values():
        base = jr["a_ratio"]["time_avg_spread"] if "a_ratio" in jr else None
        for r in jr.values():
            r["gap_pct_vs_a_ratio"] = RC.gap_pct(r["time_avg_spread"], base) if base is not None else ""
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


# ----------------------------------------------------------------- reproduction check

def repro_rows(rows):
    """a_ratio against the stored ts_eb_degbeta of twostep_pilot2 on the same jobs."""
    stored = _pilot2_ts_eb_degbeta()
    out = []
    for r in rows:
        if r["algorithm"] != "a_ratio":
            continue
        s = stored.get((r["graph"], round(float(r["beta"]), 9), int(r["trial"])))
        if s is None:
            continue
        rec = {"graph": r["graph"], "beta": r["beta"], "trial": r["trial"],
               "a_ratio_time_avg_spread": r["time_avg_spread"],
               "stored_ts_eb_degbeta": float(s["time_avg_spread"]),
               "abs_diff": abs(float(r["time_avg_spread"]) - float(s["time_avg_spread"])),
               "a_ratio_min_group_reach": r["min_group_reach"],
               "stored_min_group_reach": float(s["min_group_reach"]),
               "a_ratio_budget_per_round": r["mean_budget_per_round"],
               "stored_budget_per_round": float(s["mean_budget_per_round"]),
               "a_ratio_mae_p_plus": r["mae_p_plus"], "stored_mae_p_plus": float(s["mae_p_plus"]),
               "a_ratio_mae_q": r["mae_q"], "stored_mae_q": float(s["mae_q"])}
        out.append(rec)
    return out


def repro_summary(rec):
    if not rec:
        return "no a_ratio rows matched a stored ts_eb_degbeta row"
    exact = sum(1 for x in rec if x["abs_diff"] == 0.0)
    worst = max(x["abs_diff"] for x in rec)
    budget_ok = sum(1 for x in rec if abs(float(x["a_ratio_budget_per_round"]) -
                                          x["stored_budget_per_round"]) == 0.0)
    return (f"a_ratio vs stored ts_eb_degbeta: time_avg_spread exact in {exact}/{len(rec)} jobs "
            f"(max |diff| {worst:.3e}); budget per round exact in {budget_ok}/{len(rec)}")


# ----------------------------------------------------------------- paired contrasts and summary

def paired_rows(rows):
    by_job = _by_job(rows)
    out = []
    for x, y in CONTRASTS:
        per_graph_means = {"SYN": [], "REAL": [], "ALL": []}
        for g in SYN_GRAPHS + REAL_GRAPHS:
            diffs = [RC.gap_pct(jr[x]["time_avg_spread"], jr[y]["time_avg_spread"])
                     for k, jr in by_job.items() if k[0] == g and x in jr and y in jr]
            if not diffs:
                continue
            m, lo, hi = RC.t_interval(diffs)
            per_graph_means[GROUP_OF[g]].append(m)
            per_graph_means["ALL"].append(m)
            out.append({"graph": g, "group": GROUP_OF[g], "contrast": f"{x} vs {y}", "unit": "percent",
                        "n_jobs": len(diffs), "mean_value": m, "ci95_lo": lo, "ci95_hi": hi,
                        "n_graphs": "", "graph_level_mean": "", "graph_level_ci95_lo": "",
                        "graph_level_ci95_hi": ""})
        for grp in ("SYN", "REAL", "ALL"):
            diffs = [RC.gap_pct(jr[x]["time_avg_spread"], jr[y]["time_avg_spread"])
                     for k, jr in by_job.items()
                     if (grp == "ALL" or GROUP_OF.get(k[0]) == grp) and x in jr and y in jr]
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
    out = []
    for name in SYN_GRAPHS + REAL_GRAPHS + ["SYN", "REAL", "ALL"]:
        for algo in ALGOS + STORED_ALGOS:
            if name in ("SYN", "REAL", "ALL"):
                sub = [r for r in rows if r["algorithm"] == algo
                       and (name == "ALL" or GROUP_OF.get(r["graph"]) == name)]
            else:
                sub = [r for r in rows if r["algorithm"] == algo and r["graph"] == name]
            if not sub:
                continue
            budgets = [r["mean_budget_per_round"] for r in sub if r["mean_budget_per_round"] is not None]
            dec = sum(int(r["n_decisions"]) for r in sub if r["n_decisions"] not in (None, ""))
            gw = sum(int(r["n_gain_wins"]) for r in sub if r["n_gain_wins"] not in (None, ""))
            cw = sum(int(r["n_convert_wins"]) for r in sub if r["n_convert_wins"] not in (None, ""))
            rec = {
                "graph": name, "algorithm": algo, "source": sub[0]["source"], "n_jobs": len(sub),
                "mean_time_avg_spread": float(np.mean([r["time_avg_spread"] for r in sub])),
                "mean_min_group_reach": float(np.mean([r["min_group_reach"] for r in sub])),
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
                "mean_budget_per_round": float(np.mean(budgets)) if budgets else "",
                "decisions": dec if dec else "",
                "gain_win_fraction": gw / dec if dec else "",
                "convert_win_fraction": cw / dec if dec else "",
            }
            for key in ("mae_p_plus", "mae_p_minus", "mae_q"):
                vals = [r[key] for r in sub if r.get(key) is not None]
                rec[f"mean_{key}"] = float(np.mean(vals)) if vals else ""
            out.append(rec)
    return out


def runtime_rows(rows):
    """Mean runtime per algorithm over all jobs, and the same restricted to each group."""
    out = []
    for algo in ALGOS:
        for grp in ("SYN", "REAL", "ALL"):
            sub = [r for r in rows if r["algorithm"] == algo and (grp == "ALL" or GROUP_OF.get(r["graph"]) == grp)]
            if sub:
                out.append({"algorithm": algo, "group": grp, "n_jobs": len(sub),
                            "mean_runtime_s": float(np.mean([r["runtime_s"] for r in sub])),
                            "total_runtime_s": float(np.sum([r["runtime_s"] for r in sub]))})
    return out


# ----------------------------------------------------------------- main

def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="one job (ws_r0.01, beta 0.3, trial 0)")
    ap.add_argument("--repro-check", action="store_true",
                    help="only recompute the a_ratio reproduction from the checkpoint or jobs.csv")
    ap.add_argument("--workers", type=int, default=2, help="at most 2")
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE_DIR if args.smoke else OUT_DIR
    if args.repro_check:
        rows = P2._read(os.path.join(out, "jobs.csv"))
        rec = repro_rows(rows)
        RC.write_csv(rec, os.path.join(out, "repro_check.csv"))
        print(repro_summary(rec), flush=True)
        return
    jobs = P2.all_jobs(args.smoke)
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    per_job = RC.run_jobs(jobs, job_fn, os.path.join(out, "checkpoint.jsonl"), workers=args.workers)
    rows = add_gaps(RC.flatten(per_job))
    RC.write_csv(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    RC.write_csv(paired_rows(rows), os.path.join(out, "paired.csv"))
    RC.write_csv(summary_rows(rows), os.path.join(out, "summary.csv"))
    RC.write_csv(runtime_rows(rows), os.path.join(out, "runtime.csv"))
    rec = repro_rows(rows)
    RC.write_csv(rec, os.path.join(out, "repro_check.csv"))
    print(repro_summary(rec), flush=True)
    print(f"total runtime {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
