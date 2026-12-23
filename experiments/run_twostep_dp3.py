#!/usr/bin/env python3
"""Exact-optimum comparison of the candidate rules of TwoStepPolicy (select = ratio, gain,
best2, best3) on the 80 tiny instances of experiments/run_revision_exact_dp.py (n in {6, 8},
T = 6, B = 5, gamma = 0.9, alpha_fair = 1, true parameters, terminal "index_gap"), the same
settings as experiments/run_twostep_dp2.py, whose helpers are reused.

Policies (stationary functions of the state, evaluated EXACTLY by run_revision_exact_dp.
evaluate_policy from the start state x0):
  ratio   TwoStepPolicy select="ratio" (the original rule); must reproduce the stored
          ts_greedy of run_twostep_dp2.py (mean 96.307 percent of V*)
  gain    select="gain"
  best2   select="best2"   (ratio and gain sets, the larger exact F wins)
  best3   select="best3"   (best2 plus convert-first, the largest exact F wins)
Stored comparators (read, not re-run) from results_revision/twostep_dp2/per_instance.csv:
  ts_opt  brute-force optimum of the exact two-round objective (pct_ts_opt), and
  mf      MF-BWI-Fair (pct_mf, from results_revision/exact_dp).

Win counts. For best2 and best3, every decision (one per state of the stationary table) records
which candidate won. Two shares are reported per rule: all_states (uniform over the 2^n states)
and on_path (weighted by the expected number of decision rounds the policy spends in each state
from x0 over the T rounds, the occupation measure used in run_twostep_dp2.worst_case_report).

Outputs (experiments/results_revision/twostep_dp3/):
  per_instance.csv  one row per instance: V*, value and percent of V* for each rule, stored
                    ts_opt and mf percents, the check against the stored ts_greedy value, and the
                    win counts of best2 and best3 over all states
  summary.csv       long format; for n=6, n=8 and ALL: mean and worst percent of V* per rule;
                    paired differences (percentage points, two-sided 95% t-intervals) best2 - ratio,
                    best3 - best2, ts_opt - best2, best2 - mf (stored), and gain - ratio (extra);
                    win shares of each candidate
  worst5_best2.csv  the 5 instances where best2 is furthest from V* (lowest percent), with the
                    percent of ts_opt on each
  run_meta.json

Run: python3 experiments/run_twostep_dp3.py [--workers 2]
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
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_revision_exact_dp as DP  # noqa: E402
import run_twostep_dp2 as D2  # noqa: E402  (table helpers, stored comparators, t_interval)

OUT_DIR = os.path.join(HERE, "results_revision", "twostep_dp3")
STORED_DP2 = os.path.join(HERE, "results_revision", "twostep_dp2", "per_instance.csv")
SELECTS = ["ratio", "gain", "best2", "best3"]
WIN_NAMES = {"best2": ["ratio", "gain"], "best3": ["ratio", "gain", "convert"]}
PAIRS = [("best2", "ratio"), ("best3", "best2"), ("ts_opt", "best2"), ("best2", "mf"),
         ("gain", "ratio")]
GROUPS = ["n=6", "n=8", "ALL"]


# ----------------------------------------------------------------- policies

def table(inst, select):
    """Mask table of TwoStepPolicy(select) at every state, and the winner name per state."""
    n, N = inst["n"], 1 << inst["n"]
    pol = D2._tp(inst, terminal="index_gap", select=select)
    rng = np.random.default_rng(0)  # unused by TwoStepPolicy.choose_actions
    masks = [D2._mask_from_actions(n, s, pol.choose_actions(D2._state_dict(n, s), rng)) for s in range(N)]
    assert len(pol.select_log) == N
    return masks, list(pol.select_log)


def occupancy(tb, masks, x0):
    """Expected number of decision rounds spent in each state from x0 (T rounds, masks fixed)."""
    mu = np.zeros(tb.N)
    mu[x0] = 1.0
    weight = np.zeros(tb.N)
    for _ in range(DP.T):
        weight += mu
        nxt = np.zeros(tb.N)
        for s in np.nonzero(mu)[0]:
            r = tb.row_of[s][masks[s]]
            nxt += mu[s] * tb.P[s][r]
        mu = nxt
    return weight


# ----------------------------------------------------------------- per instance

def run_instance(job):
    n, idx = job
    inst = DP.make_instance(n, idx)
    tb = DP.Tables(inst)
    x0 = inst["x0"]
    vstar = DP.optimal_value(tb, x0)
    row = {"n": n, "idx": idx, "graph": inst["kind"], "beta": inst["beta"], "q": inst["q"],
           "V_star": vstar}
    tables = {}
    for sel in SELECTS:
        masks, log = table(inst, sel)
        v = DP.evaluate_policy(tb, lambda s, mt=masks: mt[s], x0)
        if v > vstar + 1e-9:
            raise AssertionError(f"{sel} value exceeds V* on n={n} idx={idx}")
        row[f"value_{sel}"] = v
        row[f"pct_{sel}"] = 100.0 * v / vstar
        tables[sel] = (masks, log)
    for sel, names in WIN_NAMES.items():
        log = tables[sel][1]
        onpath = occupancy(tb, tables[sel][0], x0)
        for name in names:
            row[f"win_{sel}_{name}"] = sum(1 for x in log if x == name)
            row[f"winpath_{sel}_{name}"] = float(sum(onpath[s] for s in range(tb.N) if log[s] == name))
        row[f"winpath_{sel}_total"] = float(onpath.sum())
    row["n_states"] = tb.N
    row["gain_differs_ratio_states"] = sum(1 for s in range(tb.N) if tables["gain"][1][s] != "ratio")
    return row


# ----------------------------------------------------------------- output

def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def stored_dp2():
    out = {}
    with open(STORED_DP2, newline="") as f:
        for r in csv.DictReader(f):
            out[(int(r["n"]), int(r["idx"]))] = r
    return out


def in_group(r, group):
    return group == "ALL" or f"n={r['n']}" == group


def summarise(rows):
    out = []
    for group in GROUPS:
        sub = [r for r in rows if in_group(r, group)]
        for sel in SELECTS:
            vals = np.array([r[f"pct_{sel}"] for r in sub])
            out.append({"group": group, "metric": f"mean_pct_{sel}", "value": float(vals.mean()),
                        "ci95_lo": "", "ci95_hi": "", "n_instances": len(sub), "n_nonzero": "",
                        "n_pos": "", "n_neg": ""})
            out.append({"group": group, "metric": f"worst_pct_{sel}", "value": float(vals.min()),
                        "ci95_lo": "", "ci95_hi": "", "n_instances": len(sub), "n_nonzero": "",
                        "n_pos": "", "n_neg": ""})
        for a, b in PAIRS:
            ka = "pct_ts_opt" if a == "ts_opt" else ("pct_mf" if a == "mf" else f"pct_{a}")
            kb = "pct_ts_opt" if b == "ts_opt" else ("pct_mf" if b == "mf" else f"pct_{b}")
            diffs = [r[ka] - r[kb] for r in sub]
            m, lo, hi = D2.t_interval(diffs)
            out.append({"group": group, "metric": f"paired_{a}_minus_{b}_pp", "value": m,
                        "ci95_lo": lo, "ci95_hi": hi, "n_instances": len(sub),
                        "n_nonzero": int(sum(abs(d) > 1e-9 for d in diffs)),
                        "n_pos": int(sum(d > 1e-9 for d in diffs)),
                        "n_neg": int(sum(d < -1e-9 for d in diffs))})
        for sel, names in WIN_NAMES.items():
            tot_all = sum(r["n_states"] for r in sub)
            tot_path = sum(r[f"winpath_{sel}_total"] for r in sub)
            for name in names:
                cnt = sum(r[f"win_{sel}_{name}"] for r in sub)
                wp = sum(r[f"winpath_{sel}_{name}"] for r in sub)
                out.append({"group": group, "metric": f"win_share_all_states_{sel}_{name}",
                            "value": cnt / tot_all, "ci95_lo": "", "ci95_hi": "",
                            "n_instances": len(sub), "n_nonzero": cnt, "n_pos": "", "n_neg": ""})
                out.append({"group": group, "metric": f"win_share_on_path_{sel}_{name}",
                            "value": wp / tot_path, "ci95_lo": "", "ci95_hi": "",
                            "n_instances": len(sub), "n_nonzero": "", "n_pos": "", "n_neg": ""})
    return out


def worst5(rows):
    order = sorted(rows, key=lambda r: r["pct_best2"])[:5]
    return [{"n": r["n"], "idx": r["idx"], "graph": r["graph"], "beta": r["beta"], "q": r["q"],
             "pct_best2": r["pct_best2"], "pct_ratio": r["pct_ratio"], "pct_gain": r["pct_gain"],
             "pct_best3": r["pct_best3"], "pct_ts_opt_stored": r["pct_ts_opt"],
             "gap_best2_to_ts_opt_pp": r["pct_ts_opt"] - r["pct_best2"]} for r in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    stored = stored_dp2()
    jobs = [(n, i) for n in DP.N_VALUES for i in range(DP.N_INST)]
    with Pool(processes=args.workers) as pool:
        raw = pool.map(run_instance, jobs, chunksize=1)
    raw.sort(key=lambda r: (r["n"], r["idx"]))

    rows = []
    for r in raw:
        s = stored[(r["n"], r["idx"])]
        out = dict(r)
        out["abs_diff_V_star_vs_dp2"] = abs(r["V_star"] - float(s["V_star"]))
        out["abs_diff_ratio_vs_stored_ts_greedy"] = abs(r["value_ratio"] - float(s["value_ts_greedy"]))
        out["pct_ts_opt"] = float(s["pct_ts_opt"])
        out["pct_mf"] = float(s["pct_mf"])
        rows.append(out)

    if max(r["abs_diff_ratio_vs_stored_ts_greedy"] for r in rows) > 1e-9:
        raise AssertionError("select=ratio does not reproduce the stored ts_greedy values")

    fields = ["n", "idx", "graph", "beta", "q", "V_star", "abs_diff_V_star_vs_dp2",
              "value_ratio", "value_gain", "value_best2", "value_best3",
              "pct_ratio", "pct_gain", "pct_best2", "pct_best3", "pct_ts_opt", "pct_mf",
              "abs_diff_ratio_vs_stored_ts_greedy", "gain_differs_ratio_states", "n_states",
              "win_best2_ratio", "win_best2_gain", "win_best3_ratio", "win_best3_gain",
              "win_best3_convert", "winpath_best2_ratio", "winpath_best2_gain",
              "winpath_best3_ratio", "winpath_best3_gain", "winpath_best3_convert",
              "winpath_best2_total", "winpath_best3_total"]
    write_csv(os.path.join(args.out_dir, "per_instance.csv"), [{k: r[k] for k in fields} for r in rows])
    summ = summarise(rows)
    write_csv(os.path.join(args.out_dir, "summary.csv"), summ)
    write_csv(os.path.join(args.out_dir, "worst5_best2.csv"), worst5(rows))

    meta = {"n_instances": len(rows), "T": DP.T, "B": DP.B, "gamma": D2.GAMMA, "alpha_fair": 1.0,
            "selects": SELECTS, "workers": args.workers, "total_sec": time.time() - t0,
            "max_abs_diff_V_star_vs_dp2": max(r["abs_diff_V_star_vs_dp2"] for r in rows),
            "max_abs_diff_ratio_vs_stored_ts_greedy": max(r["abs_diff_ratio_vs_stored_ts_greedy"] for r in rows)}
    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    for rec in summ:
        print(rec["group"], rec["metric"], round(float(rec["value"]), 4),
              "" if rec["ci95_lo"] == "" else f"[{float(rec['ci95_lo']):.4f}, {float(rec['ci95_hi']):.4f}]")


if __name__ == "__main__":
    main()
