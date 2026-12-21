"""Exact-optimality benchmark on tiny instances (n in {6, 8}, T = 6, B = 5).

For each instance the optimal finite-horizon value V* is computed by backward
induction over all 2^n states and all feasible action sets. Each policy is then
evaluated EXACTLY by the same DP (its action is a deterministic function of the
current state), except rg16 (randomized), which is estimated by Monte Carlo.

Model (replicates im_lab/simulator.py simulate_step analytically). Given state A
and action set S, nodes move independently:
  - v in S (CONVERT if inactive, MAINTAIN if active)      -> next active w.p. 1
  - inactive v, NONE:  next active w.p. 1 - prod_{u in A, u->v} (1 - p_uv)
  - active v,   NONE:  next active w.p. 1 - prod_u (1-p_uv)
                              + (1-q_v) * prod_u (1-p_uv)(1-beta p_uv)
    (product over active in-neighbours u).
Objective: E[ sum_{t=1..T} |A_t| ] from the fixed initial set A_0.
Backward induction: V_0 = 0, V_k(s) = max_{S feasible} sum_x P(x|s,S) (|x| + V_{k-1}(x)).

Feasible action set: cost sum (CONVERT=5 on inactive, MAINTAIN=1 on active) <= B.

Outputs go to experiments/results_revision/exact_dp/ only:
  per_instance.csv, summary.csv, transition_check.csv, run_meta.json

Run: python experiments/run_revision_exact_dp.py [--smoke] [--workers 2]
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from im_lab.actions import ACTION_COST, Action  # noqa: E402
from im_lab.baselines.repeated_greedy_vec import _VecGraph  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.simulator import simulate_step  # noqa: E402

OUT_DIR = os.path.join(HERE, "results_revision", "exact_dp")

T = 6
B = 5
N_VALUES = (6, 8)
N_INST = 40
INIT_K = 2
BETAS = (0.0, 0.3, 0.6)
QS = (0.05, 0.2)
GRAPH_KINDS = ("er", "ws", "star", "clique")
P_RANGE = (0.05, 0.3)
C_CONV = float(ACTION_COST[Action.CONVERT])
C_MAINT = float(ACTION_COST[Action.MAINTAIN])
RG_EPISODES = 2000
RG_SIMS = 16
RG_LOOK = 2
POLICIES = ("mf", "mf_s", "myopic", "degree", "none", "rg16")


# ----------------------------------------------------------------- instances

def make_graph(kind: str, n: int, seed: int) -> nx.DiGraph:
    if kind == "er":
        s = seed
        while True:
            U = nx.erdos_renyi_graph(n, 3.0 / (n - 1), seed=s)
            if U.number_of_edges() > 0:
                break
            s += 1000
    elif kind == "ws":
        U = nx.watts_strogatz_graph(n, 4, 0.1, seed=seed)
    elif kind == "star":
        U = nx.star_graph(n - 1)  # n nodes, centre 0
    elif kind == "clique":
        k = n // 2  # two K_k joined by one edge (K4+K4 for n=8, K3+K3 for n=6)
        U = nx.Graph()
        U.add_nodes_from(range(n))
        U.add_edges_from(itertools.combinations(range(k), 2))
        U.add_edges_from(itertools.combinations(range(k, 2 * k), 2))
        U.add_edge(k - 1, k)
    else:
        raise ValueError(kind)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(list(U.edges()) + [(v, u) for u, v in U.edges()])
    return G


def make_instance(n: int, idx: int) -> dict:
    kind = GRAPH_KINDS[idx % len(GRAPH_KINDS)]
    combo = idx % 6
    beta = BETAS[combo % 3]
    q = QS[combo // 3]
    seed = 100000 * n + idx
    G = make_graph(kind, n, seed)
    rng = np.random.default_rng(seed)
    for u, v in sorted(G.edges()):
        G.edges[u, v]["p_plus"] = float(rng.uniform(*P_RANGE))
    for v in G.nodes():
        G.nodes[v]["q"] = q
        G.nodes[v]["group"] = 0
    init = sorted(int(x) for x in rng.choice(n, size=INIT_K, replace=False))
    x0 = sum(1 << v for v in init)
    return {"n": n, "idx": idx, "kind": kind, "beta": beta, "q": q, "G": G,
            "init": init, "x0": x0, "seed": seed}


def true_params(G):
    p = {(u, v): G.edges[u, v]["p_plus"] for u, v in G.edges()}
    qd = {v: G.nodes[v]["q"] for v in G.nodes()}
    return p, qd


# ------------------------------------------------------------ transition model

def node_none_probs(G, n: int, s: int, beta: float) -> np.ndarray:
    """b[v] = P(v active at t+1 | state s, v gets NONE), analytic per-node law."""
    act = [(s >> v) & 1 for v in range(n)]
    b = np.zeros(n)
    for v in range(n):
        ps = [G.edges[u, v]["p_plus"] for u in G.predecessors(v) if act[u]]
        q = G.nodes[v]["q"]
        pos_none = 1.0 - math.prod(1.0 - p for p in ps)
        if not act[v]:
            b[v] = pos_none
        else:
            both = math.prod((1.0 - p) * (1.0 - beta * p) for p in ps)
            b[v] = pos_none + (1.0 - q) * both
    return b


class Tables:
    """Per-instance precomputation: for every state s, the feasible action sets
    (as node bitmasks S; forced action on v in S is CONVERT/MAINTAIN depending on
    state) and the matrix P[row, x] = P(next state = x | s, S_row)."""

    def __init__(self, inst):
        G, n, beta = inst["G"], inst["n"], inst["beta"]
        self.n, self.N = n, 1 << n
        N = self.N
        self.bits = ((np.arange(N)[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)
        self.pop = self.bits.sum(axis=1).astype(float)
        self.b = [node_none_probs(G, n, s, beta) for s in range(N)]
        self.masks = []
        self.P = []
        self.row_of = []
        for s in range(N):
            state_bits = self.bits[s]
            cost_v = np.where(state_bits, C_MAINT, C_CONV)
            cost = self.bits.astype(float) @ cost_v  # cost of each candidate S
            feas = np.nonzero(cost <= B + 1e-9)[0]
            Pn = np.where(self.bits[feas], 1.0, self.b[s][None, :])  # (A, n)
            P = np.ones((len(feas), N))
            for v in range(n):
                pv = Pn[:, v][:, None]
                P *= np.where(self.bits[None, :, v], pv, 1.0 - pv)
            self.masks.append(feas)
            self.P.append(P)
            self.row_of.append({int(m): r for r, m in enumerate(feas)})

    def forced_actions_of(self, s: int, S: int) -> dict:
        return {v: (Action.MAINTAIN if (s >> v) & 1 else Action.CONVERT)
                for v in range(self.n) if (S >> v) & 1}


def optimal_value(tb: Tables, x0: int) -> float:
    V = np.zeros(tb.N)
    for _ in range(T):
        f = tb.pop + V
        V = np.array([np.max(tb.P[s] @ f) for s in range(tb.N)])
    return float(V[x0])


def evaluate_policy(tb: Tables, choose_mask, x0: int) -> float:
    """choose_mask(s) -> action-set bitmask S for state s (must be feasible)."""
    Psel = np.zeros((tb.N, tb.N))
    for s in range(tb.N):
        S = choose_mask(s)
        r = tb.row_of[s].get(S)
        if r is None:
            raise AssertionError(f"infeasible action set S={S} at state {s}")
        Psel[s] = tb.P[s][r]
    V = np.zeros(tb.N)
    for _ in range(T):
        V = Psel @ (tb.pop + V)
    return float(V[x0])


# ----------------------------------------------------------------- policies

class TruePolicy(MFBWIFair):
    """MFBWIFair with posterior means pinned to the simulator's true parameters
    (same construction as experiments/run_true_param_ablation.py)."""

    def __init__(self, G, true_pp, true_q, true_beta, **kwargs):
        super().__init__(G, **kwargs)
        self._true_pp = dict(true_pp)
        self._true_q = dict(true_q)
        self._true_beta = float(true_beta)

    def posterior_means(self):
        pp = dict(self._true_pp)
        pm = {e: self._true_beta * p for e, p in self._true_pp.items()}
        return pp, pm, dict(self._true_q)


def mf_mask_fn(inst, spillover: float, gamma: float):
    G, n = inst["G"], inst["n"]
    p, qd = true_params(G)
    pol = TruePolicy(G, p, qd, inst["beta"], budget=B, alpha_fair=1.0,
                     gamma=gamma, spillover=spillover)
    rng = np.random.default_rng(0)  # unused by MFBWIFair.choose_actions

    def f(s):
        state = {v: bool((s >> v) & 1) for v in range(n)}
        acts = pol.choose_actions(state, rng)
        S = 0
        for v, a in acts.items():
            if a == Action.NONE:
                continue
            assert (a == Action.MAINTAIN) == bool((s >> v) & 1), "action type mismatch"
            S |= 1 << v
        return S

    return f


def degree_mask_fn(inst):
    G, n = inst["G"], inst["n"]
    order = sorted(range(n), key=lambda v: (-G.out_degree(v), v))

    def f(s):
        rem = float(B)
        S = 0
        for v in order:  # MAINTAIN active nodes, highest out-degree first
            if (s >> v) & 1 and C_MAINT <= rem + 1e-9:
                S |= 1 << v
                rem -= C_MAINT
        for v in order:  # then CONVERT inactive nodes, highest out-degree first
            if not (s >> v) & 1 and C_CONV <= rem + 1e-9:
                S |= 1 << v
                rem -= C_CONV
        return S

    return f


# ------------------------------------------------------------ RG Monte Carlo

def rg16_mc(inst, episodes: int, rng: np.random.Generator):
    G, n, beta = inst["G"], inst["n"], inst["beta"]
    p, qd = true_params(G)
    vg = _VecGraph(G, p, qd)
    bcache = {}
    pop = lambda s: bin(s).count("1")  # noqa: E731
    totals = np.zeros(episodes)
    for e in range(episodes):
        s = inst["x0"]
        tot = 0
        for _t in range(T):
            state = {v: bool((s >> v) & 1) for v in range(n)}
            acts, _spend = vg.choose_actions(state, beta, B, rng, RG_LOOK, RG_SIMS)
            S = 0
            for v, a in acts.items():
                if a != Action.NONE:
                    S |= 1 << v
            if s not in bcache:
                bcache[s] = node_none_probs(G, n, s, beta)
            pn = bcache[s].copy()
            for v in range(n):
                if (S >> v) & 1:
                    pn[v] = 1.0
            u = rng.random(n)
            s = sum(1 << v for v in range(n) if u[v] < pn[v])
            tot += pop(s)
        totals[e] = tot
    return float(totals.mean()), float(totals.std(ddof=1) / math.sqrt(episodes))


# ------------------------------------------------------------- one instance

def run_instance(job):
    n, idx, rg_episodes = job
    t0 = time.time()
    inst = make_instance(n, idx)
    tb = Tables(inst)
    x0 = inst["x0"]
    vstar = optimal_value(tb, x0)
    vals = {
        "mf": evaluate_policy(tb, mf_mask_fn(inst, 0.0, 0.9), x0),
        "mf_s": evaluate_policy(tb, mf_mask_fn(inst, 1.0, 0.9), x0),
        "myopic": evaluate_policy(tb, mf_mask_fn(inst, 0.0, 0.01), x0),
        "degree": evaluate_policy(tb, degree_mask_fn(inst), x0),
        "none": evaluate_policy(tb, lambda s: 0, x0),
    }
    rg_mean, rg_se = rg16_mc(inst, rg_episodes, np.random.default_rng(inst["seed"] + 7))
    vals["rg16"] = rg_mean
    for k in ("mf", "mf_s", "myopic", "degree", "none"):
        assert vals[k] <= vstar + 1e-9, f"exact policy {k} exceeds V* on n={n} idx={idx}"
    row = {
        "n": n, "idx": idx, "graph": inst["kind"], "beta": inst["beta"], "q": inst["q"],
        "init_active": " ".join(map(str, inst["init"])), "n_edges": inst["G"].number_of_edges(),
        "V_star": vstar,
    }
    for k in POLICIES:
        row[f"value_{k}"] = vals[k]
        row[f"ratio_{k}"] = vals[k] / vstar if vstar > 0 else 1.0
    row["rg16_se"] = rg_se
    row["rg16_se_ratio"] = rg_se / vstar if vstar > 0 else 0.0
    row["seconds"] = time.time() - t0
    return row


# ---------------------------------------------------------- transition check

def transition_check(n_mc: int = 50000):
    rows = []
    rng = np.random.default_rng(12345)
    for idx in range(4):
        inst = make_instance(8, idx)
        G, beta = inst["G"], inst["beta"]
        p, qd = true_params(G)
        n = inst["n"]
        tb = Tables(inst)
        states = [inst["x0"]] + [int(x) for x in rng.integers(1, (1 << n) - 1, size=2)]
        for s in states:
            feas = tb.masks[s]
            S_list = [0, int(feas[rng.integers(1, len(feas))])] if len(feas) > 1 else [0]
            for S in S_list:
                acts = tb.forced_actions_of(s, S)
                state = {v: bool((s >> v) & 1) for v in range(n)}
                full_acts = {v: acts.get(v, Action.NONE) for v in range(n)}
                pn = node_none_probs(G, n, s, beta)
                for v in range(n):
                    if (S >> v) & 1:
                        pn[v] = 1.0
                counts = np.zeros(n)
                for _ in range(n_mc):
                    new_state, _obs = simulate_step(G, state, p, qd, beta, full_acts, rng)
                    counts += np.array([new_state[v] for v in range(n)], dtype=float)
                freq = counts / n_mc
                se = np.sqrt(np.clip(pn * (1 - pn), 1e-12, None) / n_mc)
                dev = np.abs(freq - pn)
                rows.append({
                    "instance_idx": idx, "graph": inst["kind"], "beta": beta, "q": inst["q"],
                    "state": s, "action_set": S, "n_mc": n_mc,
                    "max_abs_dev": float(dev.max()),
                    "max_abs_dev_over_se": float((dev / np.maximum(se, 1e-12)).max()),
                })
    return rows


# ------------------------------------------------------------------ summary

def summarize(rows):
    out = []
    for n in N_VALUES:
        sub_n = [r for r in rows if r["n"] == n]
        for group in ["all"] + [str(b) for b in BETAS]:
            sub = sub_n if group == "all" else [r for r in sub_n if str(r["beta"]) == group]
            for pol in POLICIES:
                rat = np.array([r[f"ratio_{pol}"] for r in sub])
                if rat.size == 0:
                    continue
                out.append({
                    "n": n, "beta": group, "policy": pol, "n_instances": int(rat.size),
                    "mean_ratio": float(rat.mean()), "min_ratio": float(rat.min()),
                    "p10_ratio": float(np.percentile(rat, 10)),
                    "frac_within_1pct": float(np.mean(rat >= 0.99)),
                })
    return out


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 instances only (n=6 idx0, n=8 idx0)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rg-episodes", type=int, default=RG_EPISODES)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--skip-transition-check", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    if args.smoke:
        jobs = [(6, 0, args.rg_episodes), (8, 0, args.rg_episodes)]
    else:
        jobs = [(n, i, args.rg_episodes) for n in N_VALUES for i in range(N_INST)]

    tc_rows = []
    t_tc = 0.0
    if not args.skip_transition_check:
        t0 = time.time()
        tc_rows = transition_check()
        t_tc = time.time() - t0
        write_csv(os.path.join(args.out_dir, "transition_check.csv"), tc_rows)
        print(f"transition check: max dev = {max(r['max_abs_dev'] for r in tc_rows):.4f} "
              f"({t_tc:.1f}s)", flush=True)

    rows = []
    t0 = time.time()
    with Pool(processes=args.workers) as pool:
        for row in pool.imap_unordered(run_instance, jobs):
            rows.append(row)
            print(f"n={row['n']} idx={row['idx']:2d} graph={row['graph']:6s} beta={row['beta']} "
                  f"q={row['q']} V*={row['V_star']:.4f} mf={row['ratio_mf']:.4f} "
                  f"mf_s={row['ratio_mf_s']:.4f} myo={row['ratio_myopic']:.4f} "
                  f"deg={row['ratio_degree']:.4f} rg16={row['ratio_rg16']:.4f} "
                  f"({row['seconds']:.1f}s)", flush=True)
    rows.sort(key=lambda r: (r["n"], r["idx"]))
    runtime = time.time() - t0

    write_csv(os.path.join(args.out_dir, "per_instance.csv"), rows)
    summ = summarize(rows)
    write_csv(os.path.join(args.out_dir, "summary.csv"), summ)
    meta = {
        "smoke": args.smoke, "n_instances": len(rows), "T": T, "B": B,
        "rg_episodes": args.rg_episodes, "rg_sims": RG_SIMS, "rg_lookahead": RG_LOOK,
        "workers": args.workers, "bench_runtime_sec": runtime,
        "transition_check_sec": t_tc, "total_sec": time.time() - t_start,
        "python": sys.version.split()[0], "numpy": np.__version__, "networkx": nx.__version__,
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    print("SUMMARY")
    for r in summ:
        print(f"{r['n']},{r['beta']},{r['policy']},{r['n_instances']},{r['mean_ratio']:.4f},"
              f"{r['min_ratio']:.4f},{r['p10_ratio']:.4f},{r['frac_within_1pct']:.3f}")


if __name__ == "__main__":
    main()
