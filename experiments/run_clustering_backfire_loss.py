"""Backfire loss on a clustered versus a randomised Watts-Strogatz graph.

For each (q, p) pair and beta in {0.3, 0.9}, compares the relative loss
1 - rho(beta)/rho(0) of the stationary active fraction on ws_r0.01
(clustering about 0.58) and ws_r1.0 (clustering about 0.01). Both graphs have
n = 1000 and degree 6 (experiments/run_structural_dynamics.py builders).
The regime column says whether active in-neighbours are net harmful at small
counts (docs/structural_theory.md, Proposition S1) and gives m_c.
Output: experiments/results_structural/clustering_backfire_loss.csv
"""
import csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import run_structural_dynamics as S
from im_lab.graphs import _to_digraph_both_directions

REPS, T, REC = 6, 300, 151
G = {}
for fam in ("ws_r0.01", "ws_r1.0"):
    Gu, _, _ = S.build_undirected(fam)
    D = _to_digraph_both_directions(Gu)
    G[fam] = S.arc_arrays(D) + (D.number_of_nodes(),)


def stationary(fam, p, q, b):
    src, dst, n = G[fam]
    vals = []
    for r in range(REPS):
        rng = np.random.default_rng(S.stable_seed("clusloss", fam, p, q, b, r))
        res = S.simulate_uncontrolled(src, dst, n, np.full(len(src), p), np.full(n, q), b,
                                      np.ones(n, bool), T, rng, REC)
        frac = np.asarray(res[0] if isinstance(res, tuple) else res)
        vals.append(frac[REC:].mean())
    return float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(REPS))


def regime(p, b, q):
    L1, Lb = -np.log(1 - p), -np.log(1 - b * p)
    if not (1 - q) * Lb > q * L1:
        return "protective", 0.0
    m = np.linspace(0, 2000, 400001)
    f = (1 - p) ** m - (1 - q) * ((1 - p) * (1 - b * p)) ** m
    mp = np.log((1 - q) * (L1 + Lb) / L1) / Lb
    return "harmful", float(m[(m > mp) & (f < q)][0])


rows = []
for q, p in [(0.05, 0.03), (0.1, 0.06), (0.3, 0.15), (0.5, 0.25), (0.7, 0.35)]:
    base = {f: stationary(f, p, q, 0.0) for f in G}
    for b in (0.3, 0.9):
        reg, mc = regime(p, b, q)
        row = dict(q=q, p=p, beta=b, regime=reg, m_c=round(mc, 2))
        for f, tag in (("ws_r1.0", "random"), ("ws_r0.01", "clustered")):
            rb, se = stationary(f, p, q, b)
            row[f"rho0_{tag}"] = round(base[f][0], 4)
            row[f"rho_{tag}"] = round(rb, 4)
            row[f"loss_{tag}"] = round(1 - rb / base[f][0], 4)
        rows.append(row)
        print(row, flush=True)
out = os.path.join(HERE, "results_structural", "clustering_backfire_loss.csv")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
