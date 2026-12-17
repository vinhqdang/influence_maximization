"""Clustering without lattice geometry: uncontrolled dynamics on random
clique graphs with homogeneous degree 6.

Families (n = 1000, every node of degree 6 apart from rare overlaps):
  clique4   each node belongs to two cliques of size 4 (500 cliques, random
            node-clique assignment, no node twice in a clique); C about 0.4.
  tri3      Newman's clustered random graph (networkx random_clustered_graph)
            with every node in three triangles and no single edges; C about 0.2.
Both are random at the clique level, so they have short paths and no lattice
geometry. The protocol matches run_structural_dynamics.py: settings p0.05 and
p0.1 (q = 0.1), beta in {0, 0.15, 0.3, 0.6, 0.9}, 5 replicates, fully active
start, T = 300, mean active fraction over rounds 151..300, plus the quenched
mean-field prediction. Average shortest path lengths of these and of the
Watts-Strogatz and Holme-Kim families are also recorded.

Outputs: experiments/results_structural/clique_dynamics.csv,
         experiments/results_structural/path_lengths.csv
Run from the repository root: python3 experiments/run_clique_dynamics.py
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
from im_lab.graphs import _to_digraph_both_directions  # noqa: E402

N = 1000
RES = os.path.join(HERE, "results_structural")
BETAS = (0.0, 0.15, 0.3, 0.6, 0.9)
SETTINGS = {"p0.05": 0.05, "p0.1": 0.1}
Q = 0.1
REPS = 5


def clique4(seed):
    rng = np.random.default_rng(seed)
    while True:
        stubs = rng.permutation(np.repeat(np.arange(N), 2))
        cl = stubs.reshape(-1, 4)
        if all(len(set(c)) == 4 for c in cl):
            break
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for c in cl:
        for i in range(4):
            for j in range(i + 1, 4):
                G.add_edge(int(c[i]), int(c[j]))
    return G


def tri3(seed):
    G = nx.random_clustered_graph([(0, 3)] * N, seed=seed)
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def build(fam):
    seed = S.stable_seed("clique", fam)
    return clique4(seed) if fam == "clique4" else tri3(seed)


GRAPHS = {}


def init(g):
    GRAPHS.update(g)


def run(task):
    fam, st, b, r = task
    src, dst, n = GRAPHS[fam]
    rng = np.random.default_rng(S.stable_seed("cliquedyn", fam, st, f"{b:.2f}", r))
    frac = S.simulate_uncontrolled(src, dst, n, np.full(len(src), SETTINGS[st]), np.full(n, Q), b,
                                   np.ones(n, bool), 300, rng, 151)[0]
    return fam, st, b, r, float(np.asarray(frac)[151:301].mean())


def main():
    g, stats = {}, []
    for fam in ("clique4", "tri3"):
        G = build(fam)
        D = _to_digraph_both_directions(G)
        src, dst = S.arc_arrays(D)
        g[fam] = (src, dst, D.number_of_nodes())
        deg = np.array([d for _, d in G.degree()], float)
        stats.append([fam, G.number_of_nodes(), G.number_of_edges(), deg.mean(),
                      (deg ** 2).mean() / deg.mean(), nx.average_clustering(G)])
        print(stats[-1], flush=True)
    tasks = [(f, s, b, r) for f in g for s in SETTINGS for b in BETAS for r in range(REPS)]
    with Pool(4, initializer=init, initargs=(g,)) as pool:
        res = pool.map(run, tasks)
    preds = {}
    for f in g:
        src, dst, n = g[f]
        indeg = np.bincount(dst, minlength=n)
        for s, p in SETTINGS.items():
            for b in BETAS:
                preds[(f, s, b)] = (S.predict_hmf(indeg, p, Q, b)[0],
                                    S.predict_qmf(src, dst, np.full(len(src), p), np.full(n, Q), b, n)[0])
    with open(os.path.join(RES, "clique_dynamics.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "setting", "beta", "rep", "stationary_frac", "pred_hmf", "pred_qmf",
                    "mean_degree", "k2_over_k", "avg_clustering"])
        st = {r[0]: r for r in stats}
        for f, s, b, r, x in sorted(res):
            w.writerow([f, s, b, r, repr(x), repr(float(preds[(f, s, b)][0])),
                        repr(float(preds[(f, s, b)][1])), repr(float(st[f][3])),
                        repr(float(st[f][4])), repr(float(st[f][5]))])
    # average shortest path lengths
    rows = []
    fams = ["ws_r1.0", "ws_r0.2", "ws_r0.05", "ws_r0.01", "hk_t0.0", "hk_t0.5", "hk_t0.9", "er", "regular"]
    for f in fams + ["clique4", "tri3"]:
        G = build(f) if f in ("clique4", "tri3") else S.build_undirected(f)[0]
        H = G.subgraph(max(nx.connected_components(G), key=len))
        rows.append([f, nx.average_shortest_path_length(H), nx.average_clustering(G)])
        print(rows[-1], flush=True)
    with open(os.path.join(RES, "path_lengths.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "avg_shortest_path_giant", "avg_clustering"])
        w.writerows([[a, repr(float(b)), repr(float(c))] for a, b, c in rows])
    print("done")


if __name__ == "__main__":
    main()
