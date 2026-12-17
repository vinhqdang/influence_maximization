"""Backfire loss at matched distance from the mean-field threshold.

For each family and graph instance the transmission probability is set to
p = R * q / kappa, with kappa = <k^2>/<k> of that instance and R in {3, 6},
so that all graphs sit at the same multiple of the annealed threshold
p_c = q / kappa.  Families: regular, er, tri3, clique4, ws_r0.2, ws_r0.01
(degree-homogeneous) and hk_t0.0, hk_t0.9, cm_g2.5 (heterogeneous); n = 1000,
three graph instances each (instance 0 is the graph used in
run_structural_dynamics.py / run_clique_dynamics.py), q = 0.1,
beta in {0, 0.9}, 5 replicates per instance, fully active start, T = 300,
mean active fraction over rounds 151..300.  For each run the fraction of
active node-rounds whose number of active in-neighbours m exceeds the
crossing point m_c(p, beta) of Eq. (fm) is also recorded (0 when there is no
crossing, e.g. beta = 0; the histogram cap of run_structural_dynamics.py is
raised to 1000 here so that no node is censored), the mean number of active
in-neighbours over active node-rounds, the maximum degree of the instance,
the mean active fraction over the two halves of the window (rounds 151..225
and 226..300, a stationarity check), and the quenched mean-field prediction
(Eq. (qmf)) of the stationary fraction for each (family, instance, R, beta).

Output: experiments/results_structural/matched_distance.csv
Run from the repository root: python3 experiments/run_matched_distance.py
"""
import csv
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import run_structural_dynamics as S  # noqa: E402
import run_clique_dynamics as C  # noqa: E402
from im_lab.graphs import _to_digraph_both_directions  # noqa: E402

S.MAX_M = 1000  # no censoring of the active-neighbour histogram


FAMILIES = ("regular", "er", "tri3", "clique4", "ws_r0.2", "ws_r0.01",
            "hk_t0.0", "hk_t0.9", "cm_g2.5")
INSTANCES = (0, 1, 2)
RS = (3.0, 6.0)
BETAS = (0.0, 0.9)
Q = 0.1
REPS = 5
T, REC = 300, 151
OUT = os.path.join(HERE, "results_structural", "matched_distance.csv")
_orig_seed = S.stable_seed


def build(fam, inst):
    if fam in ("tri3", "clique4"):
        seed = S.stable_seed("clique", fam) if inst == 0 else _orig_seed("clique", fam, "inst", inst)
        G = C.clique4(seed) if fam == "clique4" else C.tri3(seed)
    else:
        if inst > 0:
            S.stable_seed = lambda *parts: _orig_seed(*parts, "inst", inst)
        try:
            G = S.build_undirected(fam)[0]
        finally:
            S.stable_seed = _orig_seed
    return G


def m_crossing(p, b, q=Q):
    """Crossing point of f(m) = (1-p)^m - (1-q) eta^m with q (inf if none)."""
    f = lambda m: (1 - p) ** m - (1 - q) * ((1 - p) * (1 - b * p)) ** m - q
    ms = np.arange(1, 2000)
    v = f(ms)
    idx = np.flatnonzero((v[:-1] > 0) & (v[1:] <= 0))
    if b == 0 or len(idx) == 0:
        return np.inf
    lo, hi = float(ms[idx[0]]), float(ms[idx[0] + 1])
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


GRAPHS = {}


def init(g):
    GRAPHS.update(g)


def run(task):
    fam, inst, R, b, r = task
    src, dst, n, kappa, C_, kmax = GRAPHS[(fam, inst)]
    p = R * Q / kappa
    rng = np.random.default_rng(S.stable_seed("matched", fam, inst, R, f"{b:.2f}", r))
    frac, anr, _ = S.simulate_uncontrolled(src, dst, n, np.full(len(src), p), np.full(n, Q), b,
                                           np.ones(n, bool), T, rng, REC)
    mc = m_crossing(p, b)
    anr = np.asarray(anr, float)
    ms = np.arange(len(anr))
    above = float(anr[ms > mc].sum() / anr.sum()) if np.isfinite(mc) and anr.sum() > 0 else 0.0
    frac = np.asarray(frac)
    mean_m = float((anr * ms).sum() / anr.sum()) if anr.sum() > 0 else float("nan")
    return [fam, inst, R, b, r, repr(float(p)), repr(float(frac[REC:T + 1].mean())),
            repr(float(kappa)), repr(float(C_)), repr(float(mc)), repr(above), repr(mean_m),
            int(kmax), repr(float(frac[REC:226].mean())), repr(float(frac[226:T + 1].mean()))]


def main():
    g = {}
    for fam in FAMILIES:
        for inst in INSTANCES:
            G = build(fam, inst)
            D = _to_digraph_both_directions(G)
            src, dst = S.arc_arrays(D)
            deg = np.array([d for _, d in G.degree()], float)
            g[(fam, inst)] = (src, dst, D.number_of_nodes(), (deg ** 2).mean() / deg.mean(),
                              nx.average_clustering(G), int(deg.max()))
            print(fam, inst, round(deg.mean(), 3), round(g[(fam, inst)][3], 3),
                  round(g[(fam, inst)][4], 3), flush=True)
    tasks = [(f, i, R, b, r) for f in FAMILIES for i in INSTANCES for R in RS for b in BETAS
             for r in range(REPS)]
    with Pool(4, initializer=init, initargs=(g,)) as pool:
        rows = pool.map(run, tasks, chunksize=4)
    pred = {}
    for (fam, inst), (src, dst, n, kappa, _, _) in g.items():
        for R in RS:
            for b in BETAS:
                p = R * Q / kappa
                pred[(fam, inst, R, b)] = S.predict_qmf(src, dst, np.full(len(src), p),
                                                        np.full(n, Q), b, n)[0]
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "instance", "R", "beta", "rep", "p", "stationary_frac", "kappa",
                    "avg_clustering", "m_c", "frac_node_rounds_above_mc", "mean_m_active",
                    "max_degree", "frac_151_225", "frac_226_300", "pred_qmf"])
        for row in rows:
            w.writerow(row + [repr(float(pred[(row[0], row[1], row[2], row[3])]))])
    print("done")


if __name__ == "__main__":
    main()
