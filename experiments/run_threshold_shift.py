"""Simulated invasion threshold as a function of beta (n = 1e5).

Random 6-regular and Erdos-Renyi G(n, 6/(n-1)) graphs (n = 100000, isolated
nodes removed, every edge giving two arcs), q = 0.1, beta in {0, 0.3, 0.6, 0.9},
p/p_c in {1.0, 1.1, ..., 2.0} with p_c = q <k>/<k^2>. Fully active start,
T = 800 rounds, mean active fraction over rounds 401..800, 2 replicates.
The simulated threshold is estimated by a linear fit of the stationary fraction
against p over the points with fraction in [0.02, 0.25], extrapolated to zero.

Output: experiments/results_structural/threshold_shift.csv (raw runs) and
        experiments/results_structural/threshold_shift_estimates.csv
Run from the repository root: python3 experiments/run_threshold_shift.py
"""
import csv
import os
import sys

import networkx as nx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import run_structural_dynamics as S  # noqa: E402

N = 100000
BETAS = (0.0, 0.3, 0.6, 0.9)
MULTS = tuple(round(1.0 + 0.1 * i, 1) for i in range(11))
Q, REPS, T, REC = 0.1, 2, 800, 401
RES = os.path.join(HERE, "results_structural")


def graph(fam):
    seed = S.stable_seed("thrshift", fam)
    if fam == "regular":
        G = nx.random_regular_graph(6, N, seed=seed)
    else:
        G = nx.fast_gnp_random_graph(N, 6.0 / (N - 1), seed=seed)
        G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])
    G = nx.convert_node_labels_to_integers(G)
    e = np.array(G.edges(), dtype=np.int64)
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    return src, dst, G.number_of_nodes()


def main():
    raw, est = [], []
    for fam in ("regular", "er"):
        src, dst, n = graph(fam)
        k = np.bincount(dst, minlength=n).astype(float)
        kappa = (k ** 2).mean() / k.mean()
        pc = Q / kappa
        for b in BETAS:
            xs, ys = [], []
            for m in MULTS:
                p = m * pc
                vals = []
                for r in range(REPS):
                    rng = np.random.default_rng(S.stable_seed("thrshift", fam, b, m, r))
                    frac = S.simulate_uncontrolled(src, dst, n, np.full(len(src), p), np.full(n, Q), b,
                                                   np.ones(n, bool), T, rng, REC)[0]
                    x = float(np.asarray(frac)[REC:].mean())
                    vals.append(x)
                    raw.append([fam, n, b, m, repr(float(p)), r, repr(x), repr(float(kappa))])
                y = float(np.mean(vals))
                print(fam, b, m, round(y, 4), flush=True)
                if 0.02 <= y <= 0.25:
                    xs.append(p)
                    ys.append(y)
            slope, icpt = np.polyfit(xs, ys, 1)
            p_star = -icpt / slope
            est.append([fam, b, repr(float(kappa)), repr(float(pc)), repr(float(p_star)),
                        repr(float(p_star / pc)), len(xs)])
    with open(os.path.join(RES, "threshold_shift.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "n", "beta", "p_over_pc", "p", "rep", "stationary_frac", "kappa"])
        w.writerows(raw)
    with open(os.path.join(RES, "threshold_shift_estimates.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "beta", "kappa", "pc_hmf", "p_star_sim", "p_star_over_pc", "n_fit_points"])
        w.writerows(est)
    print("done")


if __name__ == "__main__":
    main()
