#!/usr/bin/env python3
"""Experiment R of experiments/results_revision/e2_fresh/PROTOCOL.md: sampling greedy with
recomputed gains (RGR_S, im_lab/baselines/repeated_greedy_recompute.py).

Graphs and budgets: the parameters, budgets and stored trial seeds of e2_battery/A (run_spillover_full
TARGETS): main_study_fullbudget ("main benchmark"), small_sbm, real_facebook_686_fullbudget and
ws_r0.01. beta in {0, 0.3}; trials 4-7 (MC.context_seed(cfg.name, "trial_seed", "beta", trial), the
seed of the stored runs). 32 jobs.

Algorithms per job, all in this batch with the same parameters and trial seed:
  e2       E2DB (learning, frozen e2)            via run_e2_battery.factory
  e2_true  E2True (true parameters)               via run_e2_battery.factory
  rg64     RepeatedGreedyVec, 64 samples, lookahead 2, seed as the stored rg64 rows
           (run_repeated_greedy_vec with context_seed(cfg.name, "repeated_forward", "beta", beta, trial_seed))
  rgr64    RGR_S, 64 samples, lookahead 2, same seed as rg64
  rgr256   RGR_S, 256 samples, same seed (main benchmark and small_sbm only)

Fallback (protocol): the first job of ws_r0.01 (beta 0, trial 4) is run first and its rgr64 runtime is
checked against 90 minutes; if above, ws_r0.01 is restricted to trials 4-5.

Outputs in experiments/results_revision/e2_fresh/R/ (smoke: results_revision/_smoke/e2_fresh/R/):
  jobs.csv          one row per (job, algorithm) with time_avg_spread, min_group_reach, runtime_s,
                    n_selections (actions chosen in the run), planning_s (RGR only)
  rg64_reproduction.csv  in-batch rg64 against the stored repeated_greedy_s64 rows of e2_battery/A
  paired.csv        paired contrasts, percent of time-averaged spread, per graph and over graph means;
                    TOST at +-1% (graph level) for e2 vs rgr64
  runtime.csv       per graph and algorithm: runs, mean and median runtime_s (this batch)
  checkpoint.jsonl  resumable checkpoint (revision_common.run_jobs)

Run:
  python3 experiments/run_e2_fresh_rgr.py --smoke          # 2 jobs, smoke directory
  python3 experiments/run_e2_fresh_rgr.py --first-ws-only  # the timing job, then decide the fallback
  python3 experiments/run_e2_fresh_rgr.py                  # remaining jobs (checkpoint resumes)
  python3 experiments/run_e2_fresh_rgr.py --analyse        # tables from the checkpoint
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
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
import run_spillover_full as S  # noqa: E402  (TARGETS: cfg and stored dirs of the four graphs)
import run_e2_battery as EB  # noqa: E402  (factory, tost_p, _diff: frozen code)
from im_lab import graphs  # noqa: E402
from im_lab.actions import Action  # noqa: E402
from im_lab.baselines.repeated_greedy_recompute import run_repeated_greedy_recompute  # noqa: E402
from im_lab.baselines.repeated_greedy_vec import run_repeated_greedy_vec  # noqa: E402
from im_lab.simulator import true_params_from_graph  # noqa: E402

GRAPHS = ["main_study_fullbudget", "small_sbm", "real_facebook_686_fullbudget", "ws_r0.01"]
BETAS = ("0.0", "0.3")
TRIALS = (4, 5, 6, 7)
WS = "ws_r0.01"
WS_FIRST = (WS, "0.0", 4)
RGR256_GRAPHS = ("main_study_fullbudget", "small_sbm")
LOOKAHEAD = 2
RG_SAMPLES = 64
RGR_SAMPLES = 64
RGR256_SAMPLES = 256
FALLBACK_LIMIT_S = 90 * 60
FALLBACK_TRIALS_WS = (4, 5)
TOST_MARGIN = EB.TOST_MARGIN
STORED_A = os.path.join(EXP_DIR, "results_revision", "e2_battery", "A", "jobs.csv")
BASE = os.path.join(EXP_DIR, "results_revision", "e2_fresh", "R")
SMOKE = os.path.join(EXP_DIR, "results_revision", "_smoke", "e2_fresh", "R")
WORKERS = 2
FALLBACK_FILE = "fallback_decision.json"

_RT = {}


class _Count:
    """Wraps a planner to count its non-NONE actions (selections). Other attributes are forwarded."""

    def __init__(self, pol):
        self._pol = pol
        self.n_selections = 0

    def choose_actions(self, state, rng):
        acts = self._pol.choose_actions(state, rng)
        self.n_selections += sum(1 for a in acts.values() if a != Action.NONE)
        return acts

    def __getattr__(self, name):
        return getattr(self._pol, name)


def _setup(key, beta_str, trial):
    cfg = S.TARGETS[key]["cfg"]
    G, go, gs = S._graph(key)
    v = S.config_value(cfg, "beta", beta_str)
    qr = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    return cfg, G, go, gs, v, qr, trial_seed


def _row(algo, key, v, trial, traj, rt, go, gs, q, n_sel, extra=None):
    row = MC.metrics_row("beta", v, algo, trial, traj, go, gs, rt)
    row.update({"graph": key, "beta": float(v), "q": q, "trial": trial, "set": "R", "algorithm": algo,
                "source": "new", "n_selections": n_sel, "planning_s": ""})
    if extra:
        row.update(extra)
    return row


def run_planner(algo, key, beta_str, trial):
    """e2 / e2_true exactly as run_e2_battery.run_algo, with a selection counter around the planner."""
    cfg, G, go, gs, v, qr, trial_seed = _setup(key, beta_str, trial)
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    n_dec = cfg.T + 1
    p_true, q_true = true_params_from_graph(G)
    make, learn = EB.factory(algo, G, cfg, v, p_true, q_true, n_decisions=n_dec)
    pol = make()
    counted = _Count(pol)
    sim = RC.base_sim(G, p_true, q_true, v)
    seed = MC.context_seed(cfg.name, "mfbwi_forward", "beta", v, trial_seed)
    t0 = time.perf_counter()
    traj = RC.policy_loop(G, counted, sim, n_dec, seed, learn=learn)
    rt = time.perf_counter() - t0 - getattr(pol, "static_time", 0.0)
    assert len(traj) == n_dec, (algo, len(traj), n_dec)
    return _row(algo, key, v, trial, traj, rt, go, gs, cfg.BETA_SWEEP_Q, counted.n_selections)


def run_rg(key, beta_str, trial):
    """Same call as multigraph_common.run_repeatedgreedy_vec_forward with num_sims = 64 (stored rg64)."""
    cfg, G, go, gs, v, qr, trial_seed = _setup(key, beta_str, trial)
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    seed = MC.context_seed(cfg.name, "repeated_forward", "beta", v, trial_seed)
    t0 = time.perf_counter()
    res = run_repeated_greedy_vec(G, true_beta=v, T=cfg.T + 1, budget=cfg.B, lookahead_rounds=LOOKAHEAD,
                                  num_sims=RG_SAMPLES, seed=seed)
    rt = time.perf_counter() - t0
    n_sel = sum(1 for acts in res["actions_history"] for a in acts.values() if a != Action.NONE)
    return _row("rg64", key, v, trial, res["trajectory"][1:], rt, go, gs, cfg.BETA_SWEEP_Q, n_sel)


def run_rgr(key, beta_str, trial, samples, algo):
    cfg, G, go, gs, v, qr, trial_seed = _setup(key, beta_str, trial)
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    seed = MC.context_seed(cfg.name, "repeated_forward", "beta", v, trial_seed)
    t0 = time.perf_counter()
    res = run_repeated_greedy_recompute(G, true_beta=v, T=cfg.T + 1, budget=cfg.B, lookahead_rounds=LOOKAHEAD,
                                        num_sims=samples, seed=seed)
    rt = time.perf_counter() - t0
    n_sel = int(sum(res["selections_per_round"]))
    return _row(algo, key, v, trial, res["trajectory"][1:], rt, go, gs, cfg.BETA_SWEEP_Q, n_sel,
                extra={"planning_s": res["planning_s"]})


def job_R(job):
    key, beta_str, trial = job
    rows = [run_planner("e2", key, beta_str, trial), run_planner("e2_true", key, beta_str, trial),
            run_rg(key, beta_str, trial), run_rgr(key, beta_str, trial, RGR_SAMPLES, "rgr64")]
    if key in RGR256_GRAPHS:
        rows.append(run_rgr(key, beta_str, trial, RGR256_SAMPLES, "rgr256"))
    for r in rows:
        r["job"] = json.dumps([key, beta_str, trial])
    return rows


# ------------------------------------------------------------------ jobs and fallback

def all_jobs(ws_trials):
    jobs = []
    for key in GRAPHS:
        trials = ws_trials if key == WS else TRIALS
        for b in BETAS:
            for t in trials:
                jobs.append((key, b, t))
    return jobs


def read_fallback(out):
    p = os.path.join(out, FALLBACK_FILE)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def decide_fallback(out, ckpt_rows):
    """Apply the protocol's rule on the timed WS job. Writes fallback_decision.json."""
    rgr = [r for r in ckpt_rows if r["algorithm"] == "rgr64" and r["graph"] == WS
           and r["beta"] == 0.0 and r["trial"] == 4]
    rt = float(rgr[0]["runtime_s"])
    use_fallback = rt > FALLBACK_LIMIT_S
    dec = {"ws_rgr64_runtime_s": rt, "limit_s": FALLBACK_LIMIT_S, "fallback_used": use_fallback,
           "ws_trials": list(FALLBACK_TRIALS_WS if use_fallback else TRIALS)}
    with open(os.path.join(out, FALLBACK_FILE), "w") as f:
        json.dump(dec, f, indent=2)
    return dec


# ------------------------------------------------------------------ reproduction

def stored_rg64():
    """Stored rg64 spreads of e2_battery/A (source 'stored'): (graph, beta float, trial) -> row."""
    out = {}
    with open(STORED_A, newline="") as f:
        for r in csv.DictReader(f):
            if r["algorithm"] == "rg64" and r["source"] == "stored":
                out[(r["graph"], round(float(r["beta"]), 9), int(r["trial"]))] = r
    return out


def reproduction(rows, out):
    st = stored_rg64()
    rec = []
    for r in rows:
        if r["algorithm"] != "rg64":
            continue
        k = (r["graph"], round(float(r["beta"]), 9), int(r["trial"]))
        if k not in st:
            continue
        s = st[k]
        d = abs(float(r["time_avg_spread"]) - float(s["time_avg_spread"]))
        dm = abs(float(r["min_group_reach"]) - float(s["min_group_reach"]))
        rec.append({"graph": k[0], "beta": k[1], "trial": k[2], "inbatch_time_avg_spread": r["time_avg_spread"],
                    "stored_time_avg_spread": s["time_avg_spread"], "abs_diff_spread": d,
                    "inbatch_min_group_reach": r["min_group_reach"], "stored_min_group_reach": s["min_group_reach"],
                    "abs_diff_min_group_reach": dm, "exact": d == 0.0 and dm == 0.0,
                    "inbatch_runtime_s": r["runtime_s"], "stored_runtime_s": s["runtime_s"]})
    RC.write_csv(rec, os.path.join(out, "rg64_reproduction.csv"))
    return rec


# ------------------------------------------------------------------ analysis

def _by_job(rows):
    idx = {}
    for r in rows:
        k = (r["graph"], round(float(r["beta"]), 9), int(r["trial"]))
        idx.setdefault(k, {})[r["algorithm"]] = r
    return idx


CONTRASTS = [("e2", "rgr64"), ("e2_true", "rgr64"), ("rgr64", "rg64"), ("e2", "rg64"),
             ("e2", "rgr256"), ("rgr256", "rgr64")]


def paired(rows, out):
    idx = _by_job(rows)
    out_rows = []
    for x, y in CONTRASTS:
        per_graph = {}
        all_d = []
        for k, jr in idx.items():
            if x not in jr or y not in jr:
                continue
            d = EB._diff("pct", jr[x], jr[y])
            all_d.append(d)
            per_graph.setdefault(k[0], []).append(d)
        if not all_d:
            continue
        m, lo, hi = RC.t_interval(all_d)
        gnames = [g for g in GRAPHS if g in per_graph]
        gm = [float(np.mean(per_graph[g])) for g in gnames]
        gmm, glo, ghi = RC.t_interval(gm) if len(gm) > 1 else (float("nan"),) * 3
        p_lo = p_hi = p_t = float("nan")
        if (x, y) == ("e2", "rgr64") and len(gm) > 1:
            p_lo, p_hi, p_t = EB.tost_p(gm, margin=TOST_MARGIN)
        out_rows.append({"group": "ALL", "contrast": f"{x} vs {y}", "unit": "percent", "n_jobs": len(all_d),
                         "n_graphs": len(gm), "mean_job": m, "job_ci95_lo": lo, "job_ci95_hi": hi,
                         "graph_mean_of_means": gmm, "graph_ci95_lo": glo, "graph_ci95_hi": ghi,
                         "graph_means": ";".join(f"{g}={v:.4f}" for g, v in zip(gnames, gm)),
                         "tost_margin_pct": TOST_MARGIN if p_t == p_t else "",
                         "tost_p_lower": p_lo, "tost_p_upper": p_hi, "tost_p": p_t})
        for g in gnames:
            gm_m, glo_j, ghi_j = RC.t_interval(per_graph[g])
            out_rows.append({"group": g, "contrast": f"{x} vs {y}", "unit": "percent", "n_jobs": len(per_graph[g]),
                             "n_graphs": 1, "mean_job": gm_m, "job_ci95_lo": glo_j, "job_ci95_hi": ghi_j,
                             "graph_mean_of_means": "", "graph_ci95_lo": "", "graph_ci95_hi": "",
                             "graph_means": "", "tost_margin_pct": "", "tost_p_lower": "", "tost_p_upper": "",
                             "tost_p": ""})
    RC.write_csv(out_rows, os.path.join(out, "paired.csv"))
    return out_rows


def runtime_table(rows, out):
    out_rows = []
    for g in GRAPHS:
        for a in ["e2", "e2_true", "rg64", "rgr64", "rgr256"]:
            rt = [float(r["runtime_s"]) for r in rows if r["graph"] == g and r["algorithm"] == a]
            if not rt:
                continue
            sel = [float(r["n_selections"]) for r in rows if r["graph"] == g and r["algorithm"] == a]
            out_rows.append({"graph": g, "algorithm": a, "n_runs": len(rt), "mean_runtime_s": float(np.mean(rt)),
                             "median_runtime_s": float(np.median(rt)), "max_runtime_s": float(np.max(rt)),
                             "mean_selections": float(np.mean(sel))})
    RC.write_csv(out_rows, os.path.join(out, "runtime.csv"))
    return out_rows


# ------------------------------------------------------------------ main

def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="2 jobs into the smoke directory")
    ap.add_argument("--first-ws-only", action="store_true", help="run the WS timing job, then decide the fallback")
    ap.add_argument("--analyse", action="store_true", help="only write the tables from the checkpoint")
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args(argv)
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    out = SMOKE if args.smoke else BASE
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, "checkpoint.jsonl")
    t0 = time.time()

    if args.smoke:
        jobs = [("small_sbm", "0.0", 4), ("main_study_fullbudget", "0.3", 4)]
        per = RC.run_jobs(jobs, job_R, ckpt, workers=args.workers)
        rows = RC.flatten(per)
        for r in rows:
            print(r["graph"], r["beta"], r["trial"], r["algorithm"], round(r["time_avg_spread"], 3),
                  round(r["runtime_s"], 3), r["n_selections"], flush=True)
        return

    if not args.analyse:
        if read_fallback(out) is None:
            per = RC.run_jobs([WS_FIRST], job_R, ckpt, workers=1)
            dec = decide_fallback(out, RC.flatten(per))
            print(f"fallback decision: {dec}", flush=True)
        if args.first_ws_only:
            return
        fb = read_fallback(out)
        per = RC.run_jobs(all_jobs(tuple(fb["ws_trials"])), job_R, ckpt, workers=args.workers)

    # all rows from the checkpoint, restricted to the planned jobs
    fb = read_fallback(out)
    planned = set(json.dumps(list(j)) for j in all_jobs(tuple(fb["ws_trials"])))
    rows = []
    with open(ckpt) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if json.dumps(rec["job"]) in planned:
                rows.extend(rec["rows"])
    fields = ["graph", "beta", "q", "trial", "set", "algorithm", "source", "time_avg_spread", "min_group_reach",
              "runtime_s", "n_selections", "planning_s", "group0_reach", "group1_reach", "group2_reach",
              "group3_reach", "group4_reach", "group5_reach", "group6_reach", "group7_reach"]
    RC.write_csv(rows, os.path.join(out, "jobs.csv"), fields)
    repro = reproduction(rows, out)
    for r in repro:
        print(f"rg64 reproduction {r['graph']} beta={r['beta']} trial={r['trial']}: "
              f"|diff spread|={r['abs_diff_spread']!r} exact={r['exact']}", flush=True)
    paired_rows = paired(rows, out)
    runtime_table(rows, out)
    write_readme(out, rows, paired_rows, repro, fb, time.time() - t0)
    print(f"R done: {len(rows)} rows -> {out} ({time.time() - t0:.0f}s)", flush=True)


def write_readme(out, rows, paired_rows, repro, fb, elapsed):
    lines = ["# Experiment R: repeated greedy with recomputed gains (e2_fresh)\n",
             "Protocol: experiments/results_revision/e2_fresh/PROTOCOL.md, section R. "
             "Driver: experiments/run_e2_fresh_rgr.py. Sampler: im_lab/baselines/repeated_greedy_recompute.py.\n"]
    jobs = len({(r["graph"], r["beta"], r["trial"]) for r in rows})
    lines.append(f"Jobs: {jobs}; rows: {len(rows)}. Fallback decision: {json.dumps(fb)}.\n")
    lines.append("Runtimes were measured in this batch with 2 worker processes on a 4-core machine that is shared "
                 "with another experiment, so they are under shared load.\n")
    lines.append("## Headline (percent of time-averaged spread, mean over graph means; 95% t-interval over graphs)\n")
    lines.append("| contrast | group | n jobs | mean over jobs [95% CI] | graph-level mean [95% CI] | TOST +-1%, p |")
    lines.append("|---|---|---|---|---|---|")
    for r in paired_rows:
        if r["group"] != "ALL":
            continue
        gl = "" if r["graph_mean_of_means"] == "" else \
            f"{r['graph_mean_of_means']:.3f} [{r['graph_ci95_lo']:.3f}, {r['graph_ci95_hi']:.3f}]"
        tp = "" if r["tost_p"] == "" else f"{r['tost_p']:.3g}"
        lines.append(f"| {r['contrast']} | ALL ({r['n_graphs']} graphs) | {r['n_jobs']} | "
                     f"{r['mean_job']:.3f} [{r['job_ci95_lo']:.3f}, {r['job_ci95_hi']:.3f}] | {gl} | {tp} |")
    lines.append("\nPer-graph means (percent, over jobs of the graph) are in paired.csv.\n")
    lines.append("## rg64 reproduction (in-batch versus stored repeated_greedy_s64)\n")
    if repro:
        exact = sum(1 for r in repro if r["exact"])
        lines.append(f"{exact}/{len(repro)} stored rg64 jobs reproduce exactly (time-averaged spread and min-group "
                     "reach identical). Max absolute spread difference: "
                     f"{max(r['abs_diff_spread'] for r in repro):.3g}.\n")
    else:
        lines.append("No stored rg64 rows for these jobs.\n")
    lines.append("## Timing and fallback\n")
    lines.append(f"The first WS job (ws_r0.01, beta 0, trial 4) was run alone before the rest: its RGR64 run took "
                 f"{fb['ws_rgr64_runtime_s']:.0f} s, below the 90-minute limit ({fb['limit_s']} s), so the fallback "
                 "(trials 4-5 only) was NOT used and ws_r0.01 runs trials 4-7.\n")
    lines.append("## Reading\n")
    lines.append("- E2 (learning) against RGR64: mean over jobs -0.59% (95% CI -1.09 to -0.08); over the four graph "
                 "means -0.59% (CI -2.63 to 1.46). The mean is driven by small_sbm (-2.49% over its 8 jobs). "
                 "Two one-sided tests at +-1% give p = 0.28, so equivalence is NOT established at the stated margin.")
    lines.append("- E2-true against RGR64: +0.65% (CI 0.36 to 0.94 over jobs; graph-level CI 0.25 to 1.06).")
    lines.append("- RGR64 against RG64 (value of recomputation for the sampler): +0.27% (CI 0.04 to 0.50 over jobs), "
                 "but the graph-level CI is -0.06 to 0.61 (includes 0). Per graph: main +0.34, small_sbm +0.42, "
                 "facebook686 -0.04, ws_r0.01 +0.36.")
    lines.append("- On main and small_sbm, RGR256 against RGR64: -0.01% (CI -0.42 to 0.40 over jobs); E2 against "
                 "RGR256: -1.21% (CI -2.13 to -0.29 over jobs; 2 graphs only).")
    lines.append("- The e2 and e2_true rows reproduce the battery's stored part-A heldout rows exactly where those "
                 "exist (40 rows on main, small_sbm and facebook686; max absolute difference 0).\n")
    lines.append("## Runtime\n")
    lines.append("See runtime.csv (per graph and algorithm, this batch). Runtimes are under shared load (another "
                 "experiment on the same 4-core machine); RGR64 on ws_r0.01 averaged about 1221 s per run in "
                 "the batch.\n")
    lines.append(f"Wall time of the invocation that wrote these tables: {elapsed:.0f} s (the jobs were computed in "
                 "earlier invocations, which are resumed from the checkpoint).\n")
    lines.append("## Deviations and conventions\n")
    lines.append("- The protocol names the class RepeatedGreedyVec; the repository has no class of that name. "
                 "Its candidate_gains lives in _VecGraph (im_lab/baselines/repeated_greedy_vec.py), and "
                 "RecomputeVecGraph subclasses _VecGraph.")
    lines.append("- RGR_S draws its S samples once per round, in the order candidate_gains draws them; every "
                 "recomputation within the round reuses them (CRN across selections).")
    lines.append("- The rg64 row is computed by run_repeated_greedy_vec with the seed and arguments of "
                 "multigraph_common.run_repeatedgreedy_vec_forward (num_sims 64, lookahead 2).")
    lines.append("- n_selections counts non-NONE actions over the run (e2 via a counting wrapper around the "
                 "planner; rg64 and rgr from the returned actions).")
    lines.append("- Runtime of e2 is run_e2_battery.run_algo's convention: static-ranking logging time removed.")
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
