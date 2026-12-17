"""Follow-up threshold experiments: finite-size dependence of the simulated
threshold and the shift at high recovery rate.

Part A (finite size): Erdos-Renyi G(n, 6/(n-1)) with isolated nodes removed,
n in {1e3, 1e4, 1e5}, q = 0.1, beta in {0, 0.9}, p/p_c in {1.0, ..., 2.0}.
A new graph is drawn for every replicate at n = 1e3 (24 replicates) and
n = 1e4 (8 replicates); at n = 1e5 the graph of run_threshold_shift.py is
reused with replicates 2 and 3 (replicates 0 and 1 are in threshold_shift.csv).

Part B (high recovery): random 6-regular graph of run_threshold_shift.py
(n = 1e5), q = 0.5, beta in {0, 0.3, 0.6, 0.9}, p/p_c in {1.0, ..., 2.0},
2 replicates.

Every run starts fully active, lasts T = 800 rounds and records the mean
active fraction over rounds 401..800.

Output: experiments/results_structural/threshold_round2.csv
Run from the repository root: python3 experiments/run_threshold_round2.py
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
import run_threshold_shift as TS  # noqa: E402

MULTS = tuple(round(1.0 + 0.1 * i, 1) for i in range(11))
T, REC = 800, 401
OUT = os.path.join(HERE, "results_structural", "threshold_round2.csv")
_CACHE = {}


def arcs_from(G):
    G = nx.convert_node_labels_to_integers(G)
    e = np.array(G.edges(), dtype=np.int64)
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    return src, dst, G.number_of_nodes()


def get_graph(part, fam, n, rep):
    if n == 100000:
        key = (fam, n)
        if key not in _CACHE:
            _CACHE.clear()
            _CACHE[key] = TS.graph(fam)
        return _CACHE[key]
    G = nx.fast_gnp_random_graph(n, 6.0 / (n - 1), seed=S.stable_seed("thr2", fam, n, rep))
    G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])
    return arcs_from(G)


def run(task):
    part, fam, n, q, b, m, rep = task
    src, dst, nn = get_graph(part, fam, n, rep)
    k = np.bincount(dst, minlength=nn).astype(float)
    kappa = (k ** 2).mean() / k.mean()
    p = m * q / kappa
    rng = np.random.default_rng(S.stable_seed("thr2", part, fam, n, q, b, m, rep))
    frac = S.simulate_uncontrolled(src, dst, nn, np.full(len(src), p), np.full(nn, q), b,
                                   np.ones(nn, bool), T, rng, REC)[0]
    x = float(np.asarray(frac)[REC:].mean())
    return [part, fam, n, nn, q, b, m, repr(float(p)), rep, repr(x), repr(float(kappa))]


def main():
    tasks = []
    for n, reps in ((1000, range(24)), (10000, range(8)), (100000, range(2, 4))):
        for b in (0.0, 0.9):
            for m in MULTS:
                for r in reps:
                    tasks.append(("A", "er", n, 0.1, b, m, r))
    for b in (0.0, 0.3, 0.6, 0.9):
        for m in MULTS:
            for r in range(2):
                tasks.append(("B", "regular", 100000, 0.5, b, m, r))
    # group the n = 1e5 tasks by graph so each worker builds few graphs
    tasks.sort(key=lambda t: (t[2] != 100000, t[1]))
    rows = []
    with Pool(4) as pool:
        for i, row in enumerate(pool.imap_unordered(run, tasks, chunksize=1)):
            rows.append(row)
            if i % 20 == 0:
                print(i, len(tasks), row[:9], row[9], flush=True)
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[4], r[5], r[6], r[8]))
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "family", "n", "n_nonisolated", "q", "beta", "p_over_pc", "p", "rep",
                    "stationary_frac", "kappa"])
        w.writerows(rows)
    print("done")


if __name__ == "__main__":
    main()
