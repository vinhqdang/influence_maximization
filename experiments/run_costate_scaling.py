"""E7: runtime scaling of CostateEB.choose_actions (revision study).

Same graphs, sizes, budget rule, state construction, number of timed calls (REPEATS) and
seed as experiments/run_scaling_spillover.py, which it imports (SIZES, M_PARAM, REPEATS,
SEED, make_state, STORED paths). Graphs: Barabasi-Albert, m = 3, 3 groups, seed 42 (the
same builder, im_lab.graphs.barabasi_albert_graph). Budget max(20, n // 20). A random
n // 20 initially active set. alpha_fair = 0, the frozen CostateEB configuration CS_KW
from experiments/run_costate_validation.py, closed-form solver and field_mode "current"
(the constructor defaults, as in run_scaling_spillover.py).

Timing: single process, no warm-up call, REPEATS calls to choose_actions on the same
policy and state; mean, std (ddof = 1) and median of the call times are reported. The
stored MF-BWI-Fair and MF-BWI-Fair+S timings are read from
experiments/results_revision/scaling_spillover/runtime_scaling_spillover.csv (medians of
the same protocol, produced by run_scaling_spillover.py) and are not re-run here.

Outputs (experiments/results_revision/costate_scaling/):
  costate_scaling.csv  per n: edges, budget, repeats, CostateEB mean / std / median seconds per
                       decision, and the stored MF-BWI-Fair and MF-BWI-Fair+S medians
  fits.csv             log-log least-squares slope over n >= 1000 for CostateEB (this run) and
                       for the two stored series

Run:
  python3 experiments/run_costate_scaling.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_costate_validation as V  # noqa: E402  (frozen CS_KW)
import run_scaling_spillover as S  # noqa: E402  (sizes, graph builder inputs, state, stored CSV)
from eb_common import CostateEB  # noqa: E402
from im_lab.graphs import barabasi_albert_graph  # noqa: E402

OUT_DIR = os.path.join(EXP_DIR, "results_revision", "costate_scaling")
OUT_CSV = os.path.join(OUT_DIR, "costate_scaling.csv")
OUT_FITS = os.path.join(OUT_DIR, "fits.csv")
ALPHA_FAIR = 0.0
FIT_MIN_N = 1000


def time_costate(G, budget, state):
    """REPEATS calls to CostateEB.choose_actions; returns the list of call times (s)."""
    pol = CostateEB(G, budget=budget, alpha_fair=ALPHA_FAIR, **V.CS_KW)
    rng = np.random.default_rng(S.SEED)
    times = []
    for _ in range(S.REPEATS):
        t0 = time.perf_counter()
        pol.choose_actions(state, rng=rng)
        times.append(time.perf_counter() - t0)
    return times


def stored_series():
    """Stored MF-BWI-Fair (current) and MF-BWI-Fair+S medians, by n."""
    out = {"MF-BWI-Fair": {}, "MF-BWI-Fair+S": {}}
    with open(S.OUT_CSV, newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["n"])
            out["MF-BWI-Fair"][n] = float(r["current_s"])
            out["MF-BWI-Fair+S"][n] = float(r["current_S_s"])
    return out


def loglog_slope(ns, ts):
    mask = np.asarray(ns) >= FIT_MIN_N
    x = np.log(np.asarray(ns, dtype=float)[mask])
    y = np.log(np.asarray(ts, dtype=float)[mask])
    return float(np.polyfit(x, y, 1)[0]), int(mask.sum())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    stored = stored_series()
    rows = []
    t_all = time.time()
    for n in S.SIZES:
        G = barabasi_albert_graph(n, S.M_PARAM, num_groups=3, seed=S.SEED)
        budget = max(20, n // 20)
        state = S.make_state(list(G.nodes()), n)
        times = time_costate(G, budget, state)
        mean = float(np.mean(times))
        std = float(np.std(times, ddof=1))
        med = float(np.median(times))
        rows.append({
            "n": n, "edges": G.number_of_edges(), "budget": budget, "repeats": S.REPEATS,
            "costate_ci_eb_mean_s": mean, "costate_ci_eb_std_s": std, "costate_ci_eb_median_s": med,
            "mf_bwi_fair_stored_median_s": stored["MF-BWI-Fair"].get(n, float("nan")),
            "mf_bwi_fair_s_stored_median_s": stored["MF-BWI-Fair+S"].get(n, float("nan")),
            "per_call_s": ";".join(f"{t:.6f}" for t in times),
        })
        print(f"n={n:7d} m={G.number_of_edges():8d} budget={budget:5d} "
              f"ci_eb mean={mean:.4f}s std={std:.4f}s "
              f"(stored MF {stored['MF-BWI-Fair'].get(n, float('nan')):.4f}s, "
              f"MF+S {stored['MF-BWI-Fair+S'].get(n, float('nan')):.4f}s)", flush=True)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ns = [r["n"] for r in rows]
    fits = []
    slope, k = loglog_slope(ns, [r["costate_ci_eb_mean_s"] for r in rows])
    fits.append({"series": "CostateEB (ci_eb), this run, mean", "exponent": slope, "n_points": k,
                 "n_min": FIT_MIN_N})
    slope, k = loglog_slope(ns, [r["costate_ci_eb_median_s"] for r in rows])
    fits.append({"series": "CostateEB (ci_eb), this run, median", "exponent": slope, "n_points": k,
                 "n_min": FIT_MIN_N})
    for name in ("MF-BWI-Fair", "MF-BWI-Fair+S"):
        slope, k = loglog_slope(ns, [stored[name][n] for n in ns])
        fits.append({"series": f"{name}, stored median", "exponent": slope, "n_points": k,
                     "n_min": FIT_MIN_N})
    with open(OUT_FITS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["series", "exponent", "n_points", "n_min"])
        w.writeheader()
        w.writerows(fits)
    for r in fits:
        print(f"fit {r['series']}: exponent {r['exponent']:.3f} over {r['n_points']} points (n >= {FIT_MIN_N})")
    print(f"total {time.time() - t_all:.0f}s -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
