"""Numerical check of the beta-independent invasion threshold (Proposition S3).

For two graph families from run_structural_dynamics.py (er and cm_g2.5, n = 1000,
mean degree about 6) and recovery q = 0.1, sweeps the homogeneous edge
probability p across the annealed threshold p_c = q <k>/<k^2> for
beta in {0, 0.5, 0.9}. Each run starts with all nodes active, lasts T = 500
rounds, and records the mean active fraction over rounds 251..500; 4 replicates.
Also records the annealed (HMF) and quenched (QMF) predictions and the QMF
threshold q / lambda_max(A).

Output: experiments/results_structural/threshold_check.csv
        columns family, beta, p, p_over_pc, rep, stationary_frac, pred_hmf,
        pred_qmf, pc_hmf, pc_qmf
Run from the repository root: python3 experiments/run_threshold_check.py
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import run_structural_dynamics as S  # noqa: E402
from im_lab.graphs import _to_digraph_both_directions  # noqa: E402

FAMILIES = ("er", "cm_g2.5")
BETAS = (0.0, 0.5, 0.9)
Q = 0.1
MULTS = (0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0)
REPS, T, REC = 4, 500, 251
OUT = os.path.join(HERE, "results_structural", "threshold_check.csv")

GRAPHS = {}


def load(fam):
    Gu, _, _ = S.build_undirected(fam)
    D = _to_digraph_both_directions(Gu)
    src, dst = S.arc_arrays(D)
    n = D.number_of_nodes()
    indeg = np.bincount(dst, minlength=n)
    k = indeg.astype(float)
    pc_hmf = Q * k.mean() / (k ** 2).mean()
    A = np.zeros((n, n))
    A[dst, src] = 1.0
    lam = float(np.linalg.eigvalsh(A).max())
    return src, dst, n, indeg, pc_hmf, Q / lam


def run(task):
    fam, beta, mult, rep = task
    src, dst, n, indeg, pc_hmf, pc_qmf = GRAPHS[fam]
    p = mult * pc_hmf
    rng = np.random.default_rng(S.stable_seed("threshold", fam, beta, mult, rep))
    frac = S.simulate_uncontrolled(src, dst, n, np.full(len(src), p), np.full(n, Q), beta,
                                   np.ones(n, bool), T, rng, REC)[0]
    return fam, beta, mult, rep, float(np.asarray(frac)[REC:].mean())


def init(g):
    GRAPHS.update(g)


def main():
    g = {fam: load(fam) for fam in FAMILIES}
    tasks = [(f, b, m, r) for f in FAMILIES for b in BETAS for m in MULTS for r in range(REPS)]
    with Pool(4, initializer=init, initargs=(g,)) as pool:
        res = pool.map(run, tasks)
    preds = {}
    for f in FAMILIES:
        src, dst, n, indeg, pc_hmf, pc_qmf = g[f]
        for b in BETAS:
            for m in MULTS:
                p = m * pc_hmf
                hmf = S.predict_hmf(indeg, p, Q, b)[0]
                qmf = S.predict_qmf(src, dst, np.full(len(src), p), np.full(n, Q), b, n)[0]
                preds[(f, b, m)] = (hmf, qmf)
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "beta", "p", "p_over_pc", "rep", "stationary_frac",
                    "pred_hmf", "pred_qmf", "pc_hmf", "pc_qmf"])
        for f, b, m, r, x in sorted(res):
            pc_hmf, pc_qmf = g[f][4], g[f][5]
            w.writerow([f, b, repr(float(m * pc_hmf)), m, r, repr(x), repr(float(preds[(f, b, m)][0])),
                        repr(float(preds[(f, b, m)][1])), repr(float(pc_hmf)), repr(float(pc_qmf))])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
