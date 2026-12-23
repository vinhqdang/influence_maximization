"""Exact-optimum benchmark for the costate planner on the 80 tiny instances of
experiments/run_revision_exact_dp.py (n in {6, 8}, T = 6, B = 5).

The costate policy (CostatePolicy, frozen configuration CS_KW from
run_costate_validation.py, true parameters, alpha_fair = 1, gamma = 0.9 as in the
stored MF-BWI-Fair rows) is a deterministic function of the current state, so it is
evaluated EXACTLY by the same backward recursion as the stored policies
(run_revision_exact_dp.evaluate_policy). Instances, the optimum V*, and the stored
MF-BWI-Fair, MF-BWI-Fair+S and RG16 values come from run_revision_exact_dp
(imported; its functions are reused, nothing is re-defined there).

Costate policy with known parameters: CostateTrue pins the posterior means to the
simulator's true p_plus, p_minus = beta * p_plus and q (same construction as
run_costate_validation.CostateTrue), so learn='none' is implied.

Outputs (experiments/results_revision/costate_dp/):
  per_instance.csv   one row per instance: V* (recomputed), costate value, percent of V*
                     for costate, MF-BWI-Fair, MF-BWI-Fair+S, RG16 (stored values)
  summary.csv        per n and ALL: mean, worst case (min) of each percent, and the paired
                     difference costate minus each of the three in percentage points
                     with a two-sided 95% t-interval
  repro_check.csv    recomputed V*, MF-BWI-Fair and MF-BWI-Fair+S values vs the stored
                     values for three instances (harness check)
  run_meta.json

Run:
  python3 experiments/run_costate_dp.py --repro-check     # 3 instances, harness check
  python3 experiments/run_costate_dp.py                    # all 80 instances (2 workers)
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
from im_lab.actions import Action  # noqa: E402
from im_lab.costate_policy import CostatePolicy  # noqa: E402
from scipy import stats  # noqa: E402

OUT_DIR = os.path.join(HERE, "results_revision", "costate_dp")
STORED_CSV = os.path.join(HERE, "results_revision", "exact_dp", "per_instance.csv")
GAMMA = 0.9
# Frozen configuration (experiments/run_costate_validation.py, CS_KW).
CS_KW = dict(horizon=2, sweeps=6, future_control=False, commit_batches=10, terminal="index_gap")
REPRO_JOBS = [(6, 0), (6, 7), (8, 3)]


class CostateTrue(CostatePolicy):
    """CostatePolicy with posterior means pinned to the true parameters."""

    def __init__(self, G, p_true: dict, q_true: dict, true_beta: float, **kwargs):
        super().__init__(G, **kwargs)
        self._pp = dict(p_true)
        self._pm = {e: float(true_beta) * p for e, p in p_true.items()}
        self._q = dict(q_true)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


def costate_mask_fn(inst):
    """choose_mask(s) for the costate planner (same adapter as run_revision_exact_dp.mf_mask_fn)."""
    G, n = inst["G"], inst["n"]
    p, qd = DP.true_params(G)
    pol = CostateTrue(G, p, qd, inst["beta"], budget=DP.B, alpha_fair=1.0, gamma=GAMMA, **CS_KW)
    rng = np.random.default_rng(0)  # unused by CostatePolicy.choose_actions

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


def mf_values(inst, tb, x0):
    """MF-BWI-Fair and MF-BWI-Fair+S recomputed with the stored harness (for the repro check)."""
    return {
        "mf": DP.evaluate_policy(tb, DP.mf_mask_fn(inst, 0.0, GAMMA), x0),
        "mf_s": DP.evaluate_policy(tb, DP.mf_mask_fn(inst, 1.0, GAMMA), x0),
    }


def stored_rows():
    out = {}
    with open(STORED_CSV, newline="") as f:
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
    v_cs = DP.evaluate_policy(tb, costate_mask_fn(inst), x0)
    if v_cs > vstar + 1e-9:
        raise AssertionError(f"costate value exceeds V* on n={n} idx={idx}")
    return {
        "n": n, "idx": idx, "graph": inst["kind"], "beta": inst["beta"], "q": inst["q"],
        "V_star": vstar, "value_costate": v_cs, "seconds": time.time() - t0,
    }


def repro_check():
    stored = stored_rows()
    rows = []
    for n, idx in REPRO_JOBS:
        inst = DP.make_instance(n, idx)
        tb = DP.Tables(inst)
        x0 = inst["x0"]
        vstar = DP.optimal_value(tb, x0)
        mv = mf_values(inst, tb, x0)
        s = stored[(n, idx)]
        rows.append({
            "n": n, "idx": idx,
            "V_star_recomputed": vstar, "V_star_stored": float(s["V_star"]),
            "value_mf_recomputed": mv["mf"], "value_mf_stored": float(s["value_mf"]),
            "value_mf_s_recomputed": mv["mf_s"], "value_mf_s_stored": float(s["value_mf_s"]),
            "abs_diff_mf": abs(mv["mf"] - float(s["value_mf"])),
            "abs_diff_mf_s": abs(mv["mf_s"] - float(s["value_mf_s"])),
            "abs_diff_V_star": abs(vstar - float(s["V_star"])),
        })
        print(f"repro n={n} idx={idx}: V*={vstar!r} (stored {float(s['V_star'])!r}), "
              f"mf={mv['mf']!r} (stored {float(s['value_mf'])!r}), "
              f"mf_s={mv['mf_s']!r} (stored {float(s['value_mf_s'])!r})", flush=True)
    return rows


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


def summarise(rows):
    """rows: per-instance dicts with pct_costate, pct_mf, pct_mf_s, pct_rg16."""
    out = []
    for group in ["n=6", "n=8", "ALL"]:
        sub = rows if group == "ALL" else [r for r in rows if f"n={r['n']}" == group]
        rec = {"group": group, "n_instances": len(sub)}
        for key, label in (("pct_costate", "costate"), ("pct_mf", "mf"),
                           ("pct_mf_s", "mf_s"), ("pct_rg16", "rg16")):
            vals = np.array([r[key] for r in sub])
            rec[f"mean_pct_{label}"] = float(vals.mean())
            rec[f"worst_pct_{label}"] = float(vals.min())
        for other, label in (("pct_mf", "mf"), ("pct_mf_s", "mf_s"), ("pct_rg16", "rg16")):
            diffs = [r["pct_costate"] - r[other] for r in sub]
            m, lo, hi = t_interval(diffs)
            rec[f"diff_costate_minus_{label}_pp"] = m
            rec[f"diff_ci95_lo_{label}_pp"] = lo
            rec[f"diff_ci95_hi_{label}_pp"] = hi
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro-check", action="store_true", help="3 instances: harness check only")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.repro_check:
        rows = repro_check()
        write_csv(os.path.join(args.out_dir, "repro_check.csv"), rows)
        return

    t_start = time.time()
    stored = stored_rows()
    jobs = [(n, i) for n in DP.N_VALUES for i in range(DP.N_INST)]
    with Pool(processes=args.workers) as pool:
        raw = pool.map(run_instance, jobs, chunksize=1)
    raw.sort(key=lambda r: (r["n"], r["idx"]))

    rows = []
    for r in raw:
        s = stored[(r["n"], r["idx"])]
        v_star = r["V_star"]
        out = dict(r)
        out["V_star_stored"] = float(s["V_star"])
        out["abs_diff_V_star"] = abs(v_star - float(s["V_star"]))
        out["pct_costate"] = 100.0 * r["value_costate"] / v_star
        out["pct_mf"] = 100.0 * float(s["ratio_mf"])
        out["pct_mf_s"] = 100.0 * float(s["ratio_mf_s"])
        out["pct_rg16"] = 100.0 * float(s["ratio_rg16"])
        out["rg16_se_pct"] = 100.0 * float(s["rg16_se_ratio"])
        rows.append(out)

    fields = ["n", "idx", "graph", "beta", "q", "V_star", "V_star_stored", "abs_diff_V_star",
              "value_costate", "pct_costate", "pct_mf", "pct_mf_s", "pct_rg16", "rg16_se_pct", "seconds"]
    write_csv(os.path.join(args.out_dir, "per_instance.csv"),
              [{k: r[k] for k in fields} for r in rows])
    summ = summarise(rows)
    write_csv(os.path.join(args.out_dir, "summary.csv"), summ)
    meta = {
        "n_instances": len(rows), "T": DP.T, "B": DP.B, "gamma": GAMMA, "alpha_fair": 1.0,
        "cs_kw": CS_KW, "workers": args.workers, "total_sec": time.time() - t_start,
        "max_abs_diff_V_star_vs_stored": max(r["abs_diff_V_star"] for r in rows),
        "stored_source": os.path.relpath(STORED_CSV, ROOT),
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    for r in summ:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))


if __name__ == "__main__":
    main()
