"""Structural dynamics experiment: uncontrolled backfire dynamics on graph families,
compared against the degree-based (annealed) and individual-based (quenched) mean
field of docs/structural_theory.md, Sections 2 and 3.

Contents
--------
A. `simulate_uncontrolled`: vectorized numpy version of im_lab/simulator.simulate_step
   with every node on NONE. Same per-round semantics (see im_lab/simulator.py module
   docstring); equal in distribution, not draw-by-draw, to the reference simulator.
B. Graph families: 1000-node simple undirected graphs with mean degree about 6,
   converted to directed graphs with graphs._to_digraph_both_directions. Structural
   statistics are written to graph_stats.csv.
C. Runs: homogeneous p in {0.05, 0.1} (q = 0.1) and weighted cascade "wc"
   (p_arc = 1/indeg(v), q = 0.05); beta in {0, 0.15, 0.3, 0.6, 0.9}; all nodes active
   at t = 0; T = 300 rounds; stationary fraction = mean active fraction over rounds
   151..300; 5 replicates per (family, setting, beta) on the same graph.
D. Predictions per run: annealed degree-based mean field (homogeneous p only) and
   quenched individual-based mean field (actual per-arc p and per-node q).

Outputs (experiments/results_structural/): graph_stats.csv, dynamics.csv, fm.csv,
README.md.

Run from the repository root:  python experiments/run_structural_dynamics.py
"""

from __future__ import annotations

import os

# Each worker process runs single-threaded numpy; set before numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv  # noqa: E402
import hashlib  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from im_lab import graphs  # noqa: E402

OUT_DIR = REPO / "experiments" / "results_structural"

N = 1000
MEAN_DEG = 6.0
KMAX_CM = 77
N_REPS = 5
T_TOTAL = 300
RECORD_FROM = 151
MAX_M = 40  # bin MAX_M means ">= MAX_M"
WORKERS = 4

SETTINGS = {
    "p0.05": {"p": 0.05, "q": 0.1},
    "p0.1": {"p": 0.1, "q": 0.1},
    "wc": {"p": None, "q": 0.05},  # p_arc = 1 / indeg(v)
}
BETAS = [0.0, 0.15, 0.3, 0.6, 0.9]
FAMILIES = [
    "regular",
    "er",
    "cm_g2.5",
    "cm_g3.0",
    "ws_r0.01",
    "ws_r0.05",
    "ws_r0.2",
    "ws_r1.0",
    "hk_t0.0",
    "hk_t0.5",
    "hk_t0.9",
    "sbm_mu0.05",
    "sbm_mu0.2",
    "sbm_mu0.5",
    "sbm_mu0.75",
]


def stable_seed(*parts) -> int:
    """Process-independent 32-bit seed from a sequence of printable parts."""
    key = "|".join(str(x) for x in parts).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


# ---------------------------------------------------------------------------
# A. Vectorized uncontrolled simulator
# ---------------------------------------------------------------------------


def simulate_uncontrolled(
    arcs_src,
    arcs_dst,
    n,
    p_arc,
    q_node,
    beta,
    active0,
    T,
    rng,
    record_from,
):
    """Vectorized simulation of the layered diffusion with all nodes on NONE.

    Per round, for each arc (u, v) with u active: positive trial X ~ Bern(p_arc) and
    backfire trial Y ~ Bern(beta * p_arc). For each active v: recovery R_v ~ Bern(q_v).
    Transition:
        inactive v -> active  iff  some X_uv = 1 over active in-neighbours u;
        active v   -> active  iff  (R_v = 0 and no Y_uv = 1) or some X_uv = 1.

    Parameters
    ----------
    arcs_src, arcs_dst : int arrays of length m (arc u -> v is src -> dst).
    n : number of nodes.
    p_arc : float array of length m, positive-trial probability per arc.
    q_node : float array of length n (or scalar), recovery probability per node.
    beta : backfire factor (scalar).
    active0 : bool array of length n (or integer index array) with the initial state.
    T : number of rounds.
    rng : numpy Generator.
    record_from : rounds t with record_from <= t <= T contribute to the counts.

    Returns
    -------
    frac : float array of length T + 1; frac[t] is the active fraction after t rounds
           (frac[0] is the initial fraction).
    active_node_rounds : int64 array of length MAX_M + 1. For each bin m (number of
           active in-neighbours at the start of the round, capped at MAX_M), the
           number of (active node, round) pairs over rounds t >= record_from.
    deactivations : int64 array of length MAX_M + 1, the number of those pairs in
           which the node was inactive after the round.
    """
    src = np.asarray(arcs_src, dtype=np.intp)
    dst = np.asarray(arcs_dst, dtype=np.intp)
    p = np.asarray(p_arc, dtype=np.float64)
    q = np.broadcast_to(np.asarray(q_node, dtype=np.float64), (n,))
    pb = beta * p
    m_arcs = src.shape[0]

    a0 = np.asarray(active0)
    if a0.dtype == bool:
        active = a0.copy()
    else:
        active = np.zeros(n, dtype=bool)
        active[a0.astype(np.intp)] = True

    frac = np.empty(T + 1, dtype=np.float64)
    frac[0] = active.mean()
    active_node_rounds = np.zeros(MAX_M + 1, dtype=np.int64)
    deactivations = np.zeros(MAX_M + 1, dtype=np.int64)

    for t in range(1, T + 1):
        act_src = active[src]
        record = t >= record_from
        if record:
            m_in = np.bincount(dst[act_src], minlength=n)
        X = (rng.random(m_arcs) < p) & act_src
        Y = (rng.random(m_arcs) < pb) & act_src
        pos = np.bincount(dst[X], minlength=n) > 0
        back = np.bincount(dst[Y], minlength=n) > 0
        R = rng.random(n) < q
        new = pos | (active & ~R & ~back)
        if record:
            bins = np.minimum(m_in[active], MAX_M)
            active_node_rounds += np.bincount(bins, minlength=MAX_M + 1)
            gone = active & ~new
            deactivations += np.bincount(np.minimum(m_in[gone], MAX_M), minlength=MAX_M + 1)
        active = new
        frac[t] = active.mean()

    return frac, active_node_rounds, deactivations


# ---------------------------------------------------------------------------
# B. Graph families
# ---------------------------------------------------------------------------


def _cm_degree_mixture(gamma: float, kmin_search_max: int = 50):
    """Power-law pmf p(k) ~ k^-gamma on [kmin, KMAX_CM]. Returns (support, pmf) for a
    mixture of two adjacent kmin values chosen so that the exact mean is MEAN_DEG."""

    def pmf(a):
        ks = np.arange(a, KMAX_CM + 1)
        w = ks.astype(np.float64) ** (-gamma)
        return ks, w / w.sum()

    def mean(a):
        ks, pk = pmf(a)
        return float((ks * pk).sum())

    a = 1
    while a < kmin_search_max and mean(a + 1) <= MEAN_DEG:
        a += 1
    ma, mb = mean(a), mean(a + 1)
    assert ma <= MEAN_DEG < mb, (gamma, a, ma, mb)
    w = (MEAN_DEG - ma) / (mb - ma)
    ks, pa = pmf(a)
    _, pb = pmf(a + 1)
    P = (1.0 - w) * pa
    P[1:] += w * pb
    return ks, P, a, w


def build_undirected(family: str):
    """Return (G_und, blocks, note). G_und is a simple undirected nx.Graph on N nodes.
    blocks is the list of planted blocks for SBM families, else None."""
    seed = stable_seed("graph", family)
    blocks = None
    note = ""
    if family == "regular":
        G = nx.random_regular_graph(6, N, seed=seed)
    elif family == "er":
        G = nx.gnp_random_graph(N, MEAN_DEG / (N - 1), seed=seed)
    elif family.startswith("cm_g"):
        gamma = float(family[len("cm_g"):])
        ks, P, a, w = _cm_degree_mixture(gamma)
        rng = np.random.default_rng(seed)
        deg = rng.choice(ks, size=N, p=P).astype(np.int64)
        target_sum = int(MEAN_DEG * N)
        total = int(deg.sum())
        while total != target_sum:
            step = 1 if total < target_sum else -1
            cand = np.flatnonzero(deg < KMAX_CM) if step == 1 else np.flatnonzero(deg > a)
            i = int(rng.choice(cand))
            deg[i] += step
            total += step
        M = nx.configuration_model(deg.tolist(), seed=seed)
        G = nx.Graph(M)
        G.remove_edges_from(list(nx.selfloop_edges(G)))
        note = f"kmin mix a={a} w={w:.4f}"
    elif family.startswith("ws_r"):
        G = nx.watts_strogatz_graph(N, 6, float(family[len("ws_r"):]), seed=seed)
    elif family.startswith("hk_t"):
        G = nx.powerlaw_cluster_graph(N, 3, float(family[len("hk_t"):]), seed=seed)
    elif family.startswith("sbm_mu"):
        mu = float(family[len("sbm_mu"):])
        B = 4
        size = N // B
        sizes = [size] * B
        p_in = MEAN_DEG * (1.0 - mu) / (size - 1)
        p_out = MEAN_DEG * mu / (size * (B - 1))
        probs = [[p_in if i == j else p_out for j in range(B)] for i in range(B)]
        G = nx.stochastic_block_model(sizes, probs, seed=seed)
        blocks = [set() for _ in range(B)]
        for v in G.nodes():
            blocks[int(G.nodes[v]["block"])].add(v)
        note = f"p_in={p_in:.5f} p_out={p_out:.6f}"
    else:
        raise ValueError(family)
    G = nx.Graph(G)
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    assert sorted(G.nodes()) == list(range(N))
    return G, blocks, note


def graph_stats(family: str, G: nx.Graph, blocks) -> dict:
    deg = np.array([d for _, d in G.degree()], dtype=np.float64)
    mean_deg = float(deg.mean())
    if blocks is not None:
        communities = blocks
        mod_source = "planted_blocks"
    else:
        communities = nx.community.greedy_modularity_communities(G)
        mod_source = "greedy_modularity"
    modularity = nx.community.modularity(G, communities)
    return {
        "family": family,
        "n": G.number_of_nodes(),
        "undirected_edges": G.number_of_edges(),
        "mean_degree": mean_deg,
        "k2_over_k": float((deg ** 2).mean() / mean_deg),
        "max_degree": int(deg.max()),
        "avg_clustering": float(nx.average_clustering(G)),
        "transitivity": float(nx.transitivity(G)),
        "degree_assortativity": float(nx.degree_assortativity_coefficient(G)),
        "modularity": float(modularity),
        "modularity_partition": mod_source,
        "n_communities": len(communities),
    }


def arc_arrays(D: nx.DiGraph):
    """(src, dst) int arrays of all directed arcs, sorted by dst (stable)."""
    arcs = np.array(list(D.edges()), dtype=np.int64).reshape(-1, 2)
    order = np.argsort(arcs[:, 1], kind="stable")
    arcs = arcs[order]
    return arcs[:, 0].copy(), arcs[:, 1].copy()


def arc_params(setting: str, src, dst, indeg):
    cfg = SETTINGS[setting]
    if setting == "wc":
        p_arc = 1.0 / indeg[dst].astype(np.float64)
    else:
        p_arc = np.full(src.shape[0], cfg["p"], dtype=np.float64)
    q_node = np.full(N, cfg["q"], dtype=np.float64)
    return p_arc, q_node


# ---------------------------------------------------------------------------
# D. Predictions
# ---------------------------------------------------------------------------


def predict_hmf(indeg: np.ndarray, p: float, q: float, beta: float):
    """Annealed degree-based mean field (theory Section 2), fixed-point iteration
    Theta <- sum_k k P(k) rho_k(Theta) / <k> from Theta = 1. Returns
    (sum_k P(k) rho_k, iterations, converged)."""
    counts = np.bincount(indeg)
    Pk = counts / counts.sum()
    k = np.arange(len(Pk), dtype=np.float64)
    kbar = float((k * Pk).sum())
    r = (1.0 - p) * (1.0 - beta * p)

    def rho_of(theta):
        x = 1.0 - p * theta
        A = 1.0 - x ** k
        F = x ** k - (1.0 - q) * (1.0 - theta * (1.0 - r)) ** k
        denom = A + F
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denom > 0, A / denom, 0.0)

    theta = 1.0
    converged = False
    it = 0
    for it in range(1, 10001):
        new = float((k * Pk * rho_of(theta)).sum() / kbar)
        if abs(new - theta) < 1e-12:
            theta = new
            converged = True
            break
        theta = new
    rho = rho_of(theta)
    return float((Pk * rho).sum()), it, converged


def predict_qmf(src, dst, p_arc, q_node, beta: float, n: int):
    """Quenched individual-based mean field (theory Section 3), damped iteration
    rho <- 0.5 rho + 0.5 A/(A+F) from rho = 1 until max change < 1e-10.
    Returns (mean rho, iterations, converged)."""
    r_arc = (1.0 - p_arc) * (1.0 - beta * p_arc)
    has_in = np.zeros(n, dtype=bool)
    has_in[dst] = True
    starts = np.flatnonzero(np.r_[True, dst[1:] != dst[:-1]])
    seg_nodes = dst[starts]
    rho = np.ones(n, dtype=np.float64)
    converged = False
    it = 0
    for it in range(1, 5001):
        rs = rho[src]
        t1 = 1.0 - p_arc * rs
        t2 = 1.0 - rs * (1.0 - r_arc)
        P1 = np.ones(n)
        P2 = np.ones(n)
        P1[seg_nodes] = np.multiply.reduceat(t1, starts)
        P2[seg_nodes] = np.multiply.reduceat(t2, starts)
        A = 1.0 - P1
        F = P1 - (1.0 - q_node) * P2
        denom = A + F
        with np.errstate(divide="ignore", invalid="ignore"):
            target = np.where(denom > 0, A / denom, 0.0)
        new = 0.5 * rho + 0.5 * target
        delta = float(np.max(np.abs(new - rho)))
        rho = new
        if delta < 1e-10:
            converged = True
            break
    return float(rho.mean()), it, converged


# ---------------------------------------------------------------------------
# C. Worker
# ---------------------------------------------------------------------------

_GRAPH_DATA: dict = {}


def _init_worker(graph_data):
    global _GRAPH_DATA
    _GRAPH_DATA = graph_data


def _run_one(task):
    family, setting, beta, rep = task
    src, dst, indeg = _GRAPH_DATA[family]
    p_arc, q_node = arc_params(setting, src, dst, indeg)
    rng = np.random.default_rng(stable_seed("dyn", family, setting, f"{beta:.2f}", rep))
    active0 = np.ones(N, dtype=bool)
    frac, anr, dea = simulate_uncontrolled(
        src, dst, N, p_arc, q_node, beta, active0, T_TOTAL, rng, RECORD_FROM
    )
    stat = float(frac[RECORD_FROM : T_TOTAL + 1].mean())
    return family, setting, beta, rep, stat, anr, dea


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _fmt(x):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else repr(float(x))


def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # B. graphs and structural statistics
    graph_data = {}
    stats_rows = []
    for fam in FAMILIES:
        t0 = time.time()
        G_und, blocks, note = build_undirected(fam)
        D = graphs._to_digraph_both_directions(G_und)
        src, dst = arc_arrays(D)
        indeg = np.bincount(dst, minlength=N).astype(np.int64)
        graph_data[fam] = (src, dst, indeg)
        row = graph_stats(fam, G_und, blocks)
        stats_rows.append(row)
        print(
            f"[graph] {fam:12s} E={row['undirected_edges']} <k>={row['mean_degree']:.3f} "
            f"Q={row['modularity']:.3f} C={row['avg_clustering']:.3f} "
            f"({time.time() - t0:.1f}s) {note}",
            flush=True,
        )

    stat_cols = list(stats_rows[0].keys())
    with open(OUT_DIR / "graph_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(stat_cols)
        for row in stats_rows:
            w.writerow([_fmt(row[c]) if isinstance(row[c], float) else row[c] for c in stat_cols])

    # D. predictions (once per family, setting, beta)
    preds = {}
    for fam in FAMILIES:
        src, dst, indeg = graph_data[fam]
        for setting in SETTINGS:
            p_arc, q_node = arc_params(setting, src, dst, indeg)
            for beta in BETAS:
                if setting == "wc":
                    hmf, hmf_it, hmf_ok = float("nan"), 0, None
                else:
                    hmf, hmf_it, hmf_ok = predict_hmf(
                        indeg, SETTINGS[setting]["p"], SETTINGS[setting]["q"], beta
                    )
                qmf, qmf_it, qmf_ok = predict_qmf(src, dst, p_arc, q_node, beta, N)
                preds[(fam, setting, beta)] = (hmf, qmf)
                if hmf_ok is False or qmf_ok is False:
                    print(
                        f"[warn] no convergence fam={fam} setting={setting} beta={beta} "
                        f"hmf_ok={hmf_ok} qmf_ok={qmf_ok}",
                        flush=True,
                    )
    print(f"[pred] computed {len(preds)} prediction sets", flush=True)

    # C. dynamics runs
    tasks = [
        (fam, setting, beta, rep)
        for fam in FAMILIES
        for setting in SETTINGS
        for beta in BETAS
        for rep in range(N_REPS)
    ]
    print(f"[run] {len(tasks)} runs on {WORKERS} workers", flush=True)
    results = {}
    t_runs = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(WORKERS, initializer=_init_worker, initargs=(graph_data,)) as pool:
        for i, res in enumerate(pool.imap_unordered(_run_one, tasks, chunksize=4), 1):
            fam, setting, beta, rep, stat, anr, dea = res
            results[(fam, setting, beta, rep)] = (stat, anr, dea)
            if i % 100 == 0 or i == len(tasks):
                print(f"[run] {i}/{len(tasks)} done ({time.time() - t_runs:.1f}s)", flush=True)

    # outputs
    with open(OUT_DIR / "dynamics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "setting", "beta", "rep", "stationary_frac", "pred_hmf", "pred_qmf"])
        for fam in FAMILIES:
            for setting in SETTINGS:
                for beta in BETAS:
                    hmf, qmf = preds[(fam, setting, beta)]
                    for rep in range(N_REPS):
                        stat = results[(fam, setting, beta, rep)][0]
                        w.writerow([fam, setting, f"{beta:g}", rep, repr(stat), _fmt(hmf), _fmt(qmf)])

    fm_act = {}
    fm_deact = {}
    for fam in FAMILIES:
        for setting in SETTINGS:
            for beta in BETAS:
                a_tot = np.zeros(MAX_M + 1, dtype=np.int64)
                d_tot = np.zeros(MAX_M + 1, dtype=np.int64)
                for rep in range(N_REPS):
                    _, anr, dea = results[(fam, setting, beta, rep)]
                    a_tot += anr
                    d_tot += dea
                fm_act[(fam, setting, beta)] = a_tot
                fm_deact[(fam, setting, beta)] = d_tot
    with open(OUT_DIR / "fm.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "setting", "beta", "m", "active_node_rounds", "deactivations"])
        for fam in FAMILIES:
            for setting in SETTINGS:
                for beta in BETAS:
                    a_tot = fm_act[(fam, setting, beta)]
                    d_tot = fm_deact[(fam, setting, beta)]
                    for m in range(MAX_M + 1):
                        w.writerow([fam, setting, f"{beta:g}", m if m < MAX_M else f">={MAX_M}",
                                    int(a_tot[m]), int(d_tot[m])])

    # sanity prints
    er_b0 = np.mean([results[("er", "p0.1", 0.0, r)][0] for r in range(N_REPS)])
    a0 = fm_act[("er", "p0.1", 0.0)][0]
    d0 = fm_deact[("er", "p0.1", 0.0)][0]
    print(f"[check] er p0.1 beta=0 stationary mean = {er_b0:.4f}", flush=True)
    print(
        f"[check] er p0.1 beta=0 m=0: deactivations/active_node_rounds = "
        f"{d0}/{a0} = {d0 / max(a0, 1):.4f} (q=0.1)",
        flush=True,
    )
    print(f"[done] total runtime {time.time() - t_start:.1f}s; outputs in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
