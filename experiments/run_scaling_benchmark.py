"""Runtime-scaling benchmark: MF-BWI-Fair per-round wall-clock time vs. graph size n,
at fixed average degree (Theorem: Per-round complexity). Uses Barabasi-Albert graphs
(m=3, avg degree ~6) so average degree stays roughly constant as n grows.

Times one choose_actions call (median of REPEATS) for each belief field:
current (default, one evaluation of the kernel), transient (K-step forecast) and
stationary (fixed-point iteration). Writes
experiments/results_multigraph/diagnostics/runtime_scaling.csv and
paper/figures/runtime_scaling.png.
"""
import csv
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from im_lab.graphs import barabasi_albert_graph  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402

SIZES = [100, 300, 1000, 3000, 10000, 30000, 100000]
MODES = ("current", "transient", "stationary")
M_PARAM = 3
REPEATS = 5
SEED = 42
OUT_CSV = os.path.join(REPO, "experiments", "results_multigraph", "diagnostics", "runtime_scaling.csv")
OUT_PNG = os.path.join(REPO, "paper", "figures", "runtime_scaling.png")


def main():
    rows = []
    for n in SIZES:
        G = barabasi_albert_graph(n, M_PARAM, num_groups=3, seed=SEED)
        budget = max(20, n // 20)
        nodes = list(G.nodes())
        rng0 = np.random.default_rng(SEED)
        state = {v: False for v in nodes}
        for v in rng0.choice(nodes, size=max(1, n // 20), replace=False):
            state[v] = True
        for mode in MODES:
            policy = MFBWIFair(G, budget=budget, alpha_fair=0.0, solver="closed_form", field_mode=mode)
            rng = np.random.default_rng(SEED)
            times = []
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                policy.choose_actions(state, rng=rng)
                times.append(time.perf_counter() - t0)
            med = float(np.median(times))
            rows.append({"n": n, "m": G.number_of_edges(), "budget": budget, "field_mode": mode,
                         "median_round_time_s": med})
            print(f"n={n:7d} m={G.number_of_edges():8d} {mode:10s} median={med:.4f}s", flush=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    styles = {"current": ("o-", "#1f5aa6"), "transient": ("s--", "#c2571a"), "stationary": ("^:", "#3a8a3a")}
    fits = {}
    for mode in MODES:
        ns = np.array([r["n"] for r in rows if r["field_mode"] == mode], float)
        ts = np.array([r["median_round_time_s"] for r in rows if r["field_mode"] == mode])
        mask = ns >= 1000
        slope = np.polyfit(np.log(ns[mask]), np.log(ts[mask]), 1)[0]
        fits[mode] = slope
        mk, col = styles[mode]
        ax.loglog(ns, ts, mk, color=col, label=f"{mode} field (fit $n^{{{slope:.2f}}}$)")
    cur = [r for r in rows if r["field_mode"] == "current"]
    n0, t0 = cur[2]["n"], cur[2]["median_round_time_s"]
    ref = np.array(SIZES, float)
    ax.loglog(ref, t0 * ref / n0, color="0.6", lw=1, label="$O(n)$ reference")
    ax.set_xlabel("number of nodes $n$")
    ax.set_ylabel("per-round decision time (s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print("fitted exponents (n>=1000):", {k: round(v, 3) for k, v in fits.items()})


if __name__ == "__main__":
    main()
