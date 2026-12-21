"""E6: runtime scaling of the spillover correction (revision study).

Same graphs, sizes, budgets, state construction, repeats and timing method as
run_scaling_benchmark.py (Barabasi-Albert graphs m=3, 3 groups, seed 42, budget
max(20, n//20), a random n//20 initially active set, alpha_fair=0, closed-form solver,
median of REPEATS calls to one choose_actions call). Two variants are timed in the same
run, interleaved repeat by repeat so that they see the same machine state:

  current      MF-BWI-Fair, default belief field "current", spillover = 0 (no correction)
  current_S    the same, with spillover = 1.0, spillover_mode = "exact"

The stored three-field benchmark (experiments/results_multigraph/diagnostics/runtime_scaling.csv)
is not re-run and is only read by the figure step.

Outputs:
  experiments/results_revision/scaling_spillover/runtime_scaling_spillover.csv
  paper/eswa/figures/runtime_scaling.png   (overwritten; the three stored curves plus the
                                             new current_S curve, same style as the stored figure)

Run:
  python3 experiments/run_scaling_spillover.py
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
M_PARAM = 3
REPEATS = 5
SEED = 42
SPILLOVER = 1.0
SPILLOVER_MODE = "exact"

STORED_CSV = os.path.join(REPO, "experiments", "results_multigraph", "diagnostics", "runtime_scaling.csv")
OUT_CSV = os.path.join(REPO, "experiments", "results_revision", "scaling_spillover", "runtime_scaling_spillover.csv")
OUT_PNG = os.path.join(REPO, "paper", "eswa", "figures", "runtime_scaling.png")


def make_state(nodes, n):
    rng0 = np.random.default_rng(SEED)
    state = {v: False for v in nodes}
    for v in rng0.choice(nodes, size=max(1, n // 20), replace=False):
        state[v] = True
    return state


def time_policies(policies, state):
    """Median time of REPEATS choose_actions calls per policy; calls interleaved repeat by repeat.
    Each policy has its own rng seeded as in run_scaling_benchmark.py (one rng per policy, reused
    across its repeats)."""
    rngs = {k: np.random.default_rng(SEED) for k in policies}
    times = {k: [] for k in policies}
    for _ in range(REPEATS):
        for k, pol in policies.items():
            t0 = time.perf_counter()
            pol.choose_actions(state, rng=rngs[k])
            times[k].append(time.perf_counter() - t0)
    return {k: float(np.median(v)) for k, v in times.items()}


def run_timings():
    rows = []
    for n in SIZES:
        G = barabasi_albert_graph(n, M_PARAM, num_groups=3, seed=SEED)
        budget = max(20, n // 20)
        nodes = list(G.nodes())
        state = make_state(nodes, n)
        policies = {
            "current": MFBWIFair(G, budget=budget, alpha_fair=0.0, solver="closed_form", field_mode="current"),
            "current_S": MFBWIFair(G, budget=budget, alpha_fair=0.0, solver="closed_form", field_mode="current",
                                   spillover=SPILLOVER, spillover_mode=SPILLOVER_MODE),
        }
        med = time_policies(policies, state)
        ratio = med["current_S"] / med["current"]
        rows.append({"n": n, "m": G.number_of_edges(), "budget": budget, "repeats": REPEATS,
                     "current_s": med["current"], "current_S_s": med["current_S"], "ratio_S_over_current": ratio})
        print(f"n={n:7d} m={G.number_of_edges():8d} current={med['current']:.4f}s "
              f"current_S={med['current_S']:.4f}s ratio={ratio:.2f}", flush=True)
    return rows


def write_csv(rows):
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_stored():
    """Stored three-field benchmark: {mode: (ns, times)}."""
    out = {}
    with open(STORED_CSV, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["field_mode"], ([], []))
            out[r["field_mode"]][0].append(int(r["n"]))
            out[r["field_mode"]][1].append(float(r["median_round_time_s"]))
    return {k: (np.array(a, float), np.array(b)) for k, (a, b) in out.items()}


def make_figure(new_rows):
    stored = load_stored()
    # same style as run_scaling_benchmark.py for the three stored fields
    styles = {"current": ("o-", "#1f5aa6"), "transient": ("s--", "#c2571a"), "stationary": ("^:", "#3a8a3a")}
    s_style = ("D-.", "#8e2a8e")
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    fits = {}
    for mode in ("current", "transient", "stationary"):
        ns, ts = stored[mode]
        mask = ns >= 1000
        slope = np.polyfit(np.log(ns[mask]), np.log(ts[mask]), 1)[0]
        fits[mode] = slope
        mk, col = styles[mode]
        ax.loglog(ns, ts, mk, color=col, label=f"{mode} field (fit $n^{{{slope:.2f}}}$)")
    ns_s = np.array([r["n"] for r in new_rows], float)
    ts_s = np.array([r["current_S_s"] for r in new_rows])
    mask = ns_s >= 1000
    slope_s = np.polyfit(np.log(ns_s[mask]), np.log(ts_s[mask]), 1)[0]
    fits["current_S"] = slope_s
    mk, col = s_style
    ax.loglog(ns_s, ts_s, mk, color=col, label=f"current + spillover (+S) (fit $n^{{{slope_s:.2f}}}$)")
    # O(n) reference anchored at the stored current-field point with n = 1000, as before
    ns_c, ts_c = stored["current"]
    n0, t0 = ns_c[2], ts_c[2]
    ref = np.array(SIZES, float)
    ax.loglog(ref, t0 * ref / n0, color="0.6", lw=1, label="$O(n)$ reference")
    ax.set_xlabel("number of nodes $n$")
    ax.set_ylabel("per-round decision time (s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    return fits


def main():
    rows = run_timings()
    write_csv(rows)
    fits = make_figure(rows)
    print("fitted exponents (n>=1000):", {k: round(float(v), 3) for k, v in fits.items()})
    big = [r for r in rows if r["n"] == 100000][0]
    print(f"n=100000: current={big['current_s']:.3f}s current_S={big['current_S_s']:.3f}s "
          f"ratio={big['ratio_S_over_current']:.2f}")


if __name__ == "__main__":
    main()
