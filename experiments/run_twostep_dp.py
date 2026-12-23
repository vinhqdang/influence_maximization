#!/usr/bin/env python3
"""Exact-optimum benchmark for TwoStepPolicy on the 80 tiny instances of
experiments/run_revision_exact_dp.py (n in {6, 8}, T = 6, B = 5), mirroring
experiments/run_costate_dp.py.

TwoStepPolicy (alpha_fair = 1, gamma = 0.9, true parameters through TwoStepTrue, recompute_every
= 1) is run in two variants: terminal="index_gap" and terminal="none". It is a deterministic
function of the current state, so it is evaluated EXACTLY by the same backward recursion
(run_revision_exact_dp.evaluate_policy). The optimum, the stored MF-BWI-Fair, MF-BWI-Fair+S and
RG16 values come from run_revision_exact_dp's outputs (exact_dp/), and the stored costate values
from costate_dp/. The costate policy is recomputed here as a check of the stored values.

Outputs (experiments/results_revision/twostep_dp/):
  per_instance.csv    one row per instance: V*, values and percent of V* for both TwoStep variants,
                      stored costate, MF-BWI-Fair, MF-BWI-Fair+S, RG16 percents
  summary.csv         per n and ALL: mean and worst percent for every policy, and paired
                      differences (TwoStep variant minus costate, minus MF-BWI-Fair) in
                      percentage points with a two-sided 95% t-interval
  worst_instance.csv  the instance on which the stored costate policy is worst, with the percent
                      of V* attained by each TwoStep variant
  run_meta.json

Run:
  python3 experiments/run_twostep_dp.py            # all 80 instances (2 workers)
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

import run_costate_dp as CD  # noqa: E402
import run_revision_exact_dp as DP  # noqa: E402
from im_lab.actions import Action  # noqa: E402
from run_twostep_pilot import TwoStepTrue  # noqa: E402
from scipy import stats  # noqa: E402

OUT_DIR = os.path.join(HERE, "results_revision", "twostep_dp")
STORED_EXACT = os.path.join(HERE, "results_revision", "exact_dp", "per_instance.csv")
STORED_COSTATE = os.path.join(HERE, "results_revision", "costate_dp", "per_instance.csv")
GAMMA = 0.9
VARIANTS = {"ts_ig": "index_gap", "ts_none": "none"}
WORST_COSTATE_PCT = 72.13760542431206  # costate_dp/per_instance.csv, minimum of pct_costate


def twostep_mask_fn(inst, terminal):
    """choose_mask(s) for TwoStepPolicy with true parameters (as costate_mask_fn)."""
    G, n = inst["G"], inst["n"]
    p, qd = DP.true_params(G)
    pol = TwoStepTrue(G, p, qd, inst["beta"], budget=DP.B, alpha_fair=1.0, gamma=GAMMA,
                      terminal=terminal, recompute_every=1)
    rng = np.random.default_rng(0)  # unused by TwoStepPolicy.choose_actions

    def f(s):
        state = {v: bool((s >> v) & 1) for v in range(n)}
        acts = pol.choose_actions(state, rng)
        S = 0
        for v, a in acts.items():
            if a == Action.NONE:
                continue
            assert (a == Action.MAINTAIN) == bool((s >> v) & 1), "action type mismatch"
            S |= 1 << v
        return S

    return f


def stored_rows(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[(int(r["n"]), int(r["idx"]))] = r
    return out


def run_instance(job):
    n, idx = job
    t0 = time.time()
    inst = DP.make_instance(n, idx)
    tb = DP.Tables(inst)
    x0 = inst["x0"]
    vstar = DP.optimal_value(tb, x0)
    row = {"n": n, "idx": idx, "graph": inst["kind"], "beta": inst["beta"], "q": inst["q"],
           "V_star": vstar}
    for name, terminal in VARIANTS.items():
        v = DP.evaluate_policy(tb, twostep_mask_fn(inst, terminal), x0)
        if v > vstar + 1e-9:
            raise AssertionError(f"TwoStep ({terminal}) value exceeds V* on n={n} idx={idx}")
        row[f"value_{name}"] = v
    # Recompute the stored costate value as a harness check (same function as run_costate_dp).
    row["value_costate_recomputed"] = CD.run_instance((n, idx))["value_costate"]
    row["seconds"] = time.time() - t0
    return row


# ------------------------------------------------------------------ output

def t_interval(values, conf=0.95):
    x = np.asarray(values, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    half = stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - half, m + half


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


POLICY_KEYS = [("ts_ig", "pct_ts_index_gap"), ("ts_none", "pct_ts_none"), ("costate", "pct_costate"),
               ("mf", "pct_mf"), ("mf_s", "pct_mf_s"), ("rg16", "pct_rg16")]


def summarise(rows):
    out = []
    for group in ["n=6", "n=8", "ALL"]:
        sub = rows if group == "ALL" else [r for r in rows if f"n={r['n']}" == group]
        rec = {"group": group, "n_instances": len(sub)}
        for label, key in POLICY_KEYS:
            vals = np.array([r[key] for r in sub])
            rec[f"mean_pct_{label}"] = float(vals.mean())
            rec[f"worst_pct_{label}"] = float(vals.min())
        for variant, vkey in (("ts_index_gap", "pct_ts_index_gap"), ("ts_none", "pct_ts_none")):
            for other, okey in (("costate", "pct_costate"), ("mf", "pct_mf")):
                diffs = [r[vkey] - r[okey] for r in sub]
                m, lo, hi = t_interval(diffs)
                rec[f"diff_{variant}_minus_{other}_pp"] = m
                rec[f"diff_{variant}_minus_{other}_ci95_lo_pp"] = lo
                rec[f"diff_{variant}_minus_{other}_ci95_hi_pp"] = hi
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    os.makedirs(args.out_dir, exist_ok=True)

    t_start = time.time()
    exact = stored_rows(STORED_EXACT)
    costate = stored_rows(STORED_COSTATE)
    jobs = [(n, i) for n in DP.N_VALUES for i in range(DP.N_INST)]
    with Pool(processes=args.workers) as pool:
        raw = pool.map(run_instance, jobs, chunksize=1)
    raw.sort(key=lambda r: (r["n"], r["idx"]))

    rows = []
    for r in raw:
        s = exact[(r["n"], r["idx"])]
        c = costate[(r["n"], r["idx"])]
        v_star = r["V_star"]
        out = dict(r)
        out["V_star_stored"] = float(s["V_star"])
        out["abs_diff_V_star"] = abs(v_star - float(s["V_star"]))
        out["costate_recompute_abs_diff"] = abs(r["value_costate_recomputed"] - float(c["value_costate"]))
        out["pct_ts_index_gap"] = 100.0 * r["value_ts_ig"] / v_star
        out["pct_ts_none"] = 100.0 * r["value_ts_none"] / v_star
        out["pct_costate"] = float(c["pct_costate"])
        out["pct_mf"] = 100.0 * float(s["ratio_mf"])
        out["pct_mf_s"] = 100.0 * float(s["ratio_mf_s"])
        out["pct_rg16"] = 100.0 * float(s["ratio_rg16"])
        rows.append(out)

    fields = ["n", "idx", "graph", "beta", "q", "V_star", "V_star_stored", "abs_diff_V_star",
              "value_ts_ig", "value_ts_none", "pct_ts_index_gap", "pct_ts_none", "pct_costate",
              "pct_mf", "pct_mf_s", "pct_rg16", "costate_recompute_abs_diff", "seconds"]
    write_csv(os.path.join(args.out_dir, "per_instance.csv"), [{k: r[k] for k in fields} for r in rows])
    write_csv(os.path.join(args.out_dir, "summary.csv"), summarise(rows))

    worst = min(rows, key=lambda r: r["pct_costate"])
    wrow = {k: worst[k] for k in ["n", "idx", "graph", "beta", "q", "V_star", "pct_costate",
                                  "pct_ts_index_gap", "pct_ts_none", "pct_mf", "pct_mf_s", "pct_rg16"]}
    assert abs(worst["pct_costate"] - WORST_COSTATE_PCT) < 1e-6, worst["pct_costate"]
    write_csv(os.path.join(args.out_dir, "worst_instance.csv"), [wrow])

    meta = {
        "n_instances": len(rows), "T": DP.T, "B": DP.B, "gamma": GAMMA, "alpha_fair": 1.0,
        "variants": VARIANTS, "recompute_every": 1, "workers": args.workers,
        "total_sec": time.time() - t_start,
        "max_abs_diff_V_star_vs_stored": max(r["abs_diff_V_star"] for r in rows),
        "max_costate_recompute_abs_diff": max(r["costate_recompute_abs_diff"] for r in rows),
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    for rec in summarise(rows):
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}))
    print("worst costate instance:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                              for k, v in wrow.items()}))


if __name__ == "__main__":
    main()
