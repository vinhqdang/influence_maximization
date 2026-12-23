#!/usr/bin/env python3
"""Part T2: scaling of e2 with the incremental greedy (same protocol as part T of run_e2_battery.py).

Protocol (as part T): Barabasi-Albert graphs with m = 3, n in SS.SIZES (100 ... 100000), budget
max(20, n // 20), the state of run_scaling_spillover.make_state, the median of REPEATS = 5 calls of
choose_actions with one rng per timed object seeded at SS.SEED, one process, timed sequentially.

Timed series per n:
  e2_inc_*     E2DB with incremental=True: end to end (estimator + planner), planner alone (pinned
               posterior means), estimator alone (posterior_means);
  e2_full_*    the same e2 with incremental=False (the existing path), end to end and planner alone,
               for n <= 30000 only (the existing path is too slow above that);
  mfs_db_*     MFSDB end to end, planner alone, estimator alone (reference, same run).
Extra rows:
  fixed B=100  at n = 100000 with budget 100: e2 (incremental) end to end, and mfs_db end to end.
  identical    for n <= 30000: the first choose_actions call of the incremental and full e2 return the
               same actions (same state, same rng seed).
  profile      cProfile top 10 (cumulative and tottime) of one e2 (incremental) call at n = 100000.

Outputs in experiments/results_revision/e2_battery/T2/: times.csv, fits.csv, profile_n100000.txt.
Run:  OMP_NUM_THREADS=1 python3 experiments/run_e2_scaling.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import cProfile  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import pstats  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2_common as E  # noqa: E402
import run_scaling_spillover as SS  # noqa: E402
from im_lab.graphs import barabasi_albert_graph  # noqa: E402

BASE = os.path.join(EXP_DIR, "results_revision", "e2_battery")
OUT = os.path.join(BASE, "T2")
STORED_T = os.path.join(BASE, "T", "jobs.csv")
FULL_MAX_N = 30000
FIXED_B = 100
PROFILE_N = 100000


def time_calls(fn, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def _med(xs):
    return float(np.median(xs))


def measure_n(n, state_cache):
    G = barabasi_albert_graph(n, SS.M_PARAM, num_groups=3, seed=SS.SEED)
    budget = max(20, n // 20)
    reps = SS.REPEATS
    if n not in state_cache:
        state_cache[n] = SS.make_state(list(G.nodes()), n)
    state = state_cache[n]
    rec = {"protocol": "T2", "n": n, "edges": G.number_of_edges(), "budget": budget, "repeats": reps}

    # e2, incremental: end to end, estimator alone, planner alone (pinned means)
    e2 = E.e2_kwargs(reps)
    pol = E.E2DB(G, budget=budget, alpha_fair=0.0, incremental=True, **e2)
    rng = np.random.default_rng(SS.SEED)
    t_e2 = time_calls(lambda: pol.choose_actions(state, rng=rng), reps)
    t_est = time_calls(lambda: pol.posterior_means(), reps)
    pinned = pol.posterior_means()
    pl = E.PinnedE2(G, pinned, budget=budget, alpha_fair=0.0, incremental=True, **e2)
    rng2 = np.random.default_rng(SS.SEED)
    t_pl = time_calls(lambda: pl.choose_actions(state, rng=rng2), reps)
    del pol, pl
    rec.update({"e2_inc_end_to_end_median_s": _med(t_e2), "e2_inc_end_to_end_min_s": min(t_e2),
                "e2_inc_end_to_end_max_s": max(t_e2),
                "e2_inc_planner_median_s": _med(t_pl), "e2_inc_estimator_median_s": _med(t_est)})

    # e2, existing path (n <= FULL_MAX_N): end to end and planner alone
    if n <= FULL_MAX_N:
        fpol = E.E2DB(G, budget=budget, alpha_fair=0.0, incremental=False, **e2)
        rngf = np.random.default_rng(SS.SEED)
        t_full = time_calls(lambda: fpol.choose_actions(state, rng=rngf), reps)
        del fpol
        fpl = E.PinnedE2(G, pinned, budget=budget, alpha_fair=0.0, incremental=False, **e2)
        rngfp = np.random.default_rng(SS.SEED)
        t_full_pl = time_calls(lambda: fpl.choose_actions(state, rng=rngfp), reps)
        del fpl
        rec.update({"e2_full_end_to_end_median_s": _med(t_full), "e2_full_planner_median_s": _med(t_full_pl)})

        # same first decision for both paths
        a_inc = E.E2DB(G, budget=budget, alpha_fair=0.0, incremental=True, **e2)
        a_full = E.E2DB(G, budget=budget, alpha_fair=0.0, incremental=False, **e2)
        acts_i = a_inc.choose_actions(state, rng=np.random.default_rng(SS.SEED))
        acts_f = a_full.choose_actions(state, rng=np.random.default_rng(SS.SEED))
        rec["identical_first_decision"] = bool(acts_i == acts_f)
        del a_inc, a_full

    # mfs_db reference, same run
    mpol = E.MFSDB(G, budget=budget, alpha_fair=0.0, spillover=1.0)
    rng3 = np.random.default_rng(SS.SEED)
    t_m = time_calls(lambda: mpol.choose_actions(state, rng=rng3), reps)
    t_m_est = time_calls(lambda: mpol.posterior_means(), reps)
    mpinned = mpol.posterior_means()
    mpl = E.PinnedMF(G, mpinned, budget=budget, alpha_fair=0.0, spillover=1.0)
    rng4 = np.random.default_rng(SS.SEED)
    t_m_pl = time_calls(lambda: mpl.choose_actions(state, rng=rng4), reps)
    del mpol, mpl
    rec.update({"mfs_db_end_to_end_median_s": _med(t_m), "mfs_db_planner_median_s": _med(t_m_pl),
                "mfs_db_estimator_median_s": _med(t_m_est)})
    return rec, G, state


def fixed_budget_row(G, state, n):
    reps = SS.REPEATS
    rec = {"protocol": "fixed_B100", "n": n, "edges": G.number_of_edges(), "budget": FIXED_B, "repeats": reps}
    pol = E.E2DB(G, budget=FIXED_B, alpha_fair=0.0, incremental=True, **E.e2_kwargs(reps))
    rng = np.random.default_rng(SS.SEED)
    t_e2 = time_calls(lambda: pol.choose_actions(state, rng=rng), reps)
    mpol = E.MFSDB(G, budget=FIXED_B, alpha_fair=0.0, spillover=1.0)
    rng3 = np.random.default_rng(SS.SEED)
    t_m = time_calls(lambda: mpol.choose_actions(state, rng=rng3), reps)
    rec.update({"e2_inc_end_to_end_median_s": _med(t_e2), "e2_inc_end_to_end_min_s": min(t_e2),
                "e2_inc_end_to_end_max_s": max(t_e2), "mfs_db_end_to_end_median_s": _med(t_m)})
    return rec


def profile_n100k(G, state, path):
    # same workload as the timed calls: e2_kwargs(REPEATS), first decision (call index 0)
    pol = E.E2DB(G, budget=max(20, PROFILE_N // 20), alpha_fair=0.0, incremental=True,
                 **E.e2_kwargs(SS.REPEATS))
    rng = np.random.default_rng(SS.SEED)
    prof = cProfile.Profile()
    prof.enable()
    pol.choose_actions(state, rng=rng)
    prof.disable()
    buf = io.StringIO()
    for key in ("cumulative", "tottime"):
        buf.write(f"=== cProfile, one e2 (incremental) decision, n={PROFILE_N}, budget={max(20, PROFILE_N // 20)}, "
                  f"top 10 by {key} ===\n")
        st = pstats.Stats(prof, stream=buf).sort_stats(key)
        st.print_stats(10)
        buf.write("\n")
    with open(path, "w") as f:
        f.write(buf.getvalue())
    return buf.getvalue()


def fit_exponent(pts):
    xs = np.log([p[0] for p in pts])
    ys = np.log([p[1] for p in pts])
    return float(np.polyfit(xs, ys, 1)[0])


def main():
    os.makedirs(OUT, exist_ok=True)
    t_all = time.time()
    rows = []
    state_cache = {}
    big = None
    for n in SS.SIZES:
        rec, G, state = measure_n(n, state_cache)
        rows.append(rec)
        print(f"n={n} m={rec['edges']} budget={rec['budget']} "
              f"e2_inc e2e={rec['e2_inc_end_to_end_median_s']:.4f}s planner={rec['e2_inc_planner_median_s']:.4f}s "
              f"est={rec['e2_inc_estimator_median_s']:.4f}s | "
              f"e2_full e2e={rec.get('e2_full_end_to_end_median_s', float('nan')):.4f}s | "
              f"mfs_db e2e={rec['mfs_db_end_to_end_median_s']:.4f}s "
              f"identical={rec.get('identical_first_decision', '')}", flush=True)
        if n == PROFILE_N:
            big = (G, state)
        else:
            del G
        if n == PROFILE_N:
            fixed = fixed_budget_row(G, state, n)
            rows.append(fixed)
            print(f"fixed B={FIXED_B} n={n}: e2_inc e2e={fixed['e2_inc_end_to_end_median_s']:.4f}s "
                  f"mfs_db e2e={fixed['mfs_db_end_to_end_median_s']:.4f}s", flush=True)
        write_times(rows)
    G, state = big
    print("profiling n=100000 ...", flush=True)
    profile_text = profile_n100k(G, state, os.path.join(OUT, "profile_n100000.txt"))
    print(profile_text, flush=True)
    write_fits(rows)
    print(f"part T2 done in {time.time() - t_all:.0f}s -> {OUT}", flush=True)


def write_times(rows):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(os.path.join(OUT, "times.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_fits(rows):
    stored = {}
    if os.path.exists(STORED_T):
        with open(STORED_T, newline="") as f:
            for r in csv.DictReader(f):
                stored[int(r["n"])] = r
    main_rows = [r for r in rows if r["protocol"] == "T2"]
    series = [
        ("e2_inc_end_to_end_median_s", 1000, None), ("e2_inc_planner_median_s", 1000, None),
        ("e2_inc_estimator_median_s", 1000, None),
        ("e2_full_end_to_end_median_s", 1000, FULL_MAX_N), ("e2_full_planner_median_s", 1000, FULL_MAX_N),
        ("mfs_db_end_to_end_median_s", 1000, None), ("mfs_db_planner_median_s", 1000, None),
        ("mfs_db_estimator_median_s", 1000, None),
    ]
    fits = []
    for col, nmin, nmax in series:
        pts = [(r["n"], float(r[col])) for r in main_rows
               if col in r and r[col] != "" and r["n"] >= nmin and (nmax is None or r["n"] <= nmax)]
        exp = fit_exponent(pts) if len(pts) >= 2 else float("nan")
        fits.append({"series": col, "exponent": exp, "n_points": len(pts), "n_min": nmin,
                     "n_max": max(p[0] for p in pts) if pts else "", "note": "this run"})
    st_pts = [(n, float(r["e2_end_to_end_median_s"])) for n, r in stored.items() if n >= 1000]
    if len(st_pts) >= 2:
        fits.append({"series": "stored T e2_end_to_end_median_s (non-incremental, part T)",
                     "exponent": fit_exponent(sorted(st_pts)), "n_points": len(st_pts), "n_min": 1000,
                     "n_max": max(p[0] for p in st_pts), "note": "stored run, for reference"})
    with open(os.path.join(OUT, "fits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fits[0].keys()))
        w.writeheader()
        w.writerows(fits)


if __name__ == "__main__":
    main()
