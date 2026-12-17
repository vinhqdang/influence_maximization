"""Finite-size check of the invasion threshold near p_c (Proposition S3).

Erdos-Renyi graphs G(n, 6/(n-1)) with n in {1e3, 1e4, 1e5}, every edge giving
two arcs, homogeneous p = (p/p_c) * p_c with p_c = q <k>/<k^2> computed on each
graph, q = 0.1, beta in {0, 0.9}. Each run starts fully active, lasts T = 600
rounds and records the mean active fraction over rounds 301..600; 3 replicates.
The annealed (HMF) prediction is computed on each graph's degree sequence.

Output: experiments/results_structural/threshold_scaling.csv
Run from the repository root: python3 experiments/run_threshold_scaling.py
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

NS = (1000, 10000, 100000)
BETAS = (0.0, 0.9)
MULTS = (1.05, 1.1, 1.25, 1.5, 2.0)
Q, REPS, T, REC = 0.1, 3, 600, 301
OUT = os.path.join(HERE, "results_structural", "threshold_scaling.csv")


def main():
    rows = []
    for n in NS:
        G = nx.fast_gnp_random_graph(n, 6.0 / (n - 1), seed=S.stable_seed("thrscale", n))
        G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])
        G = nx.convert_node_labels_to_integers(G)
        n_eff = G.number_of_nodes()
        e = np.array(G.edges(), dtype=np.int64)
        src = np.concatenate([e[:, 0], e[:, 1]])
        dst = np.concatenate([e[:, 1], e[:, 0]])
        indeg = np.bincount(dst, minlength=n_eff)
        k = indeg.astype(float)
        pc = Q * k.mean() / (k ** 2).mean()
        for b in BETAS:
            for m in MULTS:
                p = m * pc
                hmf = S.predict_hmf(indeg, p, Q, b)[0]
                for r in range(REPS):
                    rng = np.random.default_rng(S.stable_seed("thrscale", n, b, m, r))
                    frac = S.simulate_uncontrolled(src, dst, n_eff, np.full(len(src), p), np.full(n_eff, Q),
                                                   b, np.ones(n_eff, bool), T, rng, REC)[0]
                    x = float(np.asarray(frac)[REC:].mean())
                    rows.append([n, n_eff, b, m, repr(float(p)), r, repr(x), repr(float(hmf)), repr(float(pc))])
                    print(n, b, m, r, round(x, 4), round(hmf, 4), flush=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "n_nonisolated", "beta", "p_over_pc", "p", "rep", "stationary_frac", "pred_hmf", "pc_hmf"])
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
