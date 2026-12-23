"""Experiment F of experiments/results_revision/e2_fresh/PROTOCOL.md: fresh exact-optimum validation.

Fresh instances (seed base 20261224, instance i of size n uses numpy default_rng([20261224, n, i]))
with heterogeneous costs, budgets, horizons, graph families and parameters. For each instance the
optimal undiscounted T-round value V* (expected number of active nodes summed over the T rounds)
is computed by exact backward induction over all 2^n states and all feasible action sets. Every
policy is then evaluated EXACTLY from the instance's initial state by backward recursion over the
same transition law. Nothing is simulated except for the transition check.

Policies (true parameters, gamma = 0.9, alpha_fair = 1):
  e2     E2 frozen: TwoStepPolicy(terminal="finite", total_rounds=T, select="best2", recompute_every=1)
  ratio  the same with select="ratio"
  gain   the same with select="gain"
  fopt   F-opt: at every (round, state), the feasible set maximising the two-round objective F of
         im_lab/twostep_policy.py with the terminal weights omega = Tmap^R(0) and the price of E2 in
         that state and round (R = T - 1 - round); enumeration over all feasible sets
  index  MFBWIFair spillover=0 (true parameters), stationary
  index_s MFBWIFair spillover=1.0, stationary
  ci     CostatePolicy with CS_KW (run_costate_validation.py), true parameters, stationary

Transition law (im_lab/simulator.py, layered semantics): given state s and action set S, nodes move
independently. A node in S is active next round with probability 1. A node not in S is active with
probability b_v(s): for inactive v, 1 - prod_{u active, u->v}(1 - p_uv); for active v,
1 - prod_{u active}(1 - p_uv) + (1 - q_v) prod_{u active}(1 - p_uv)(1 - beta p_uv).
The next-state law is therefore a product over nodes, and the Bellman backup for all action sets at
once is an axis-by-axis contraction of the 2^n-vector of continuation values (function exp_all).
Only b(s) (2^n x n numbers) is stored; no transition rows are materialised.

Costs: the planners read the action costs as module-level names (costate_policy._C_COST/_M_COST,
twostep_policy and e2_common copies) and MFBWIFair reads the dict mf_bwi_fair.ACTION_COST. The
context manager patched_costs replaces exactly these names for the duration of one instance and
restores them. The DP enforces the instance's own cost function and every policy set is asserted
feasible under it, which checks that the planners used the patched costs.

Usage:
  python3 experiments/run_e2_fresh_dp.py --checks --out DIR            # transition/cross-checks
  python3 experiments/run_e2_fresh_dp.py --jobs-spec 6:0,8:0 --out DIR  # smoke test
  python3 experiments/run_e2_fresh_dp.py                                # full protocol run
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
from contextlib import contextmanager  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2_common as E  # noqa: E402
import revision_common as RC  # noqa: E402
import run_costate_validation as CV  # noqa: E402
import run_revision_exact_dp as DP  # noqa: E402  (cross-checks only)
from im_lab import costate_policy as CP  # noqa: E402
from im_lab import mf_bwi_fair as MF  # noqa: E402
from im_lab import twostep_policy as TP  # noqa: E402
from im_lab.actions import Action  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair, _GraphArrays  # noqa: E402
from im_lab.simulator import simulate_step  # noqa: E402

OUT_DIR = os.path.join(HERE, "results_revision", "e2_fresh", "F")
SEED_BASE = 20261224
GAMMA = 0.9
ALPHA = 1.0
TIME_LIMIT_S = 20 * 60
TOL_REL = 1e-9
TIE_ABS = 1e-12
FAMILIES = ("er03", "er06", "star", "ring_chords", "shared_target")
P_OPTS = (0.1, 0.3, 0.5, "het")
Q_OPTS = (0.05, 0.2, 0.4, "het")
BETAS = (0.0, 0.3, 0.6, 0.9)
COST_PAIRS = ((5, 1), (3, 1), (2, 1), (1, 1))
BUDGETS = (3, 5, 7, 10)
HORIZONS = (6, 10)
POLICY_KEYS = ("e2", "ratio", "gain", "fopt", "index", "index_s", "ci")
POLICY_LABEL = {"e2": "E2 (frozen, best2)", "ratio": "ratio pass alone", "gain": "gain pass alone",
                "fopt": "F-opt", "index": "Index (MF-BWI-Fair)", "index_s": "Index+S (spillover 1.0)",
                "ci": "CI (costate)"}


# ============================================================== instances

def _graph(fam: str, n: int, rng: np.random.Generator) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    if fam in ("er03", "er06"):
        pa = 0.3 if fam == "er03" else 0.6
        pairs = [(u, v) for u in range(n) for v in range(n) if u != v]
        draws = rng.random(len(pairs))
        G.add_edges_from(e for e, d in zip(pairs, draws) if d < pa)
    elif fam == "star":  # bidirected star, centre 0
        for v in range(1, n):
            G.add_edge(0, v)
            G.add_edge(v, 0)
    elif fam == "ring_chords":  # bidirected ring plus two random non-ring chords (bidirected)
        for v in range(n):
            u = (v + 1) % n
            G.add_edge(v, u)
            G.add_edge(u, v)
        ring = {frozenset((v, (v + 1) % n)) for v in range(n)}
        cand = [tuple(p) for p in itertools.combinations(range(n), 2) if frozenset(p) not in ring]
        for k in rng.choice(len(cand), size=2, replace=False):
            u, v = cand[int(k)]
            G.add_edge(u, v)
            G.add_edge(v, u)
    elif fam == "shared_target":  # hubs 0 and 1; every other node -> both hubs; hubs -> 2 random nodes
        hubs = (0, 1)
        for v in range(2, n):
            for h in hubs:
                G.add_edge(v, h)
        for h in hubs:
            others = [v for v in range(n) if v != h]
            for v in rng.choice(others, size=2, replace=False):
                G.add_edge(h, int(v))
    else:
        raise ValueError(fam)
    assert all(u != v for u, v in G.edges()), "self-loop"
    return G


def make_instance(n: int, idx: int) -> dict:
    """Draw order (one generator per instance): graph family, graph structure, p option (and p values
    per arc in sorted edge order if heterogeneous), q option (and q per node if heterogeneous), beta,
    (costs, budget) pair redrawn until c_C <= B, horizon T, initial active set (2 nodes)."""
    rng = np.random.default_rng([SEED_BASE, n, idx])
    fam = FAMILIES[int(rng.integers(len(FAMILIES)))]
    G = _graph(fam, n, rng)
    edges = sorted(G.edges())
    p_opt = P_OPTS[int(rng.integers(len(P_OPTS)))]
    if p_opt == "het":
        pv = rng.uniform(0.05, 0.6, size=len(edges))
    else:
        pv = np.full(len(edges), float(p_opt))
    for (u, v), p in zip(edges, pv):
        G.edges[u, v]["p_plus"] = float(p)
    q_opt = Q_OPTS[int(rng.integers(len(Q_OPTS)))]
    if q_opt == "het":
        qv = rng.uniform(0.02, 0.5, size=n)
    else:
        qv = np.full(n, float(q_opt))
    for v in range(n):
        G.nodes[v]["q"] = float(qv[v])
        G.nodes[v]["group"] = 0
    beta = BETAS[int(rng.integers(len(BETAS)))]
    while True:
        cC, cM = COST_PAIRS[int(rng.integers(len(COST_PAIRS)))]
        B = BUDGETS[int(rng.integers(len(BUDGETS)))]
        if cC <= B:
            break
    T = HORIZONS[int(rng.integers(len(HORIZONS)))]
    init = sorted(int(v) for v in rng.choice(n, size=2, replace=False))
    x0 = sum(1 << v for v in init)
    return {"n": n, "idx": idx, "family": fam, "G": G, "p_opt": p_opt, "q_opt": q_opt,
            "p_mean": float(np.mean(pv)), "q_mean": float(np.mean(qv)), "n_arcs": len(edges),
            "beta": float(beta), "cC": int(cC), "cM": int(cM), "B": int(B), "T": int(T),
            "init": init, "x0": int(x0)}


def true_params(G):
    p = {(u, v): G.edges[u, v]["p_plus"] for u, v in G.edges()}
    qd = {v: G.nodes[v]["q"] for v in G.nodes()}
    return p, qd


# ============================================================== costs

@contextmanager
def patched_costs(cC: int, cM: int):
    """Replace the action costs read by the planners (and only those) for the duration of the block."""
    mods = (CP, TP, E)
    saved = [(m, m._C_COST, m._M_COST) for m in mods]
    saved_action_cost = MF.ACTION_COST
    try:
        for m in mods:
            m._C_COST = float(cC)
            m._M_COST = float(cM)
        MF.ACTION_COST = {Action.NONE: 0, Action.MAINTAIN: cM, Action.CONVERT: cC}
        for m in mods:
            assert m._C_COST == float(cC) and m._M_COST == float(cM)
        assert float(MF.ACTION_COST[Action.CONVERT]) == float(cC)
        yield
    finally:
        for m, c, mm in saved:
            m._C_COST = c
            m._M_COST = mm
        MF.ACTION_COST = saved_action_cost


# ============================================================== transition law and DP

def node_none_probs_all(G, n: int, beta: float) -> np.ndarray:
    """b[s, v] = P(v active next round | state s, v not forced), per node, for every state s."""
    N = 1 << n
    P = np.zeros((n, n))
    Q = np.zeros(n)
    for u, v in G.edges():
        P[u, v] = G.edges[u, v]["p_plus"]
    for v in range(n):
        Q[v] = G.nodes[v]["q"]
    bits = ((np.arange(N)[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)  # (N, n)
    M1 = np.where(bits[:, :, None], 1.0 - P[None], 1.0)                      # (N, u, v)
    M2 = np.where(bits[:, :, None], (1.0 - P[None]) * (1.0 - beta * P[None]), 1.0)
    prodA = np.prod(M1, axis=1)   # (N, v)
    prodAB = np.prod(M2, axis=1)
    inactive = 1.0 - prodA
    active = 1.0 - prodA + (1.0 - Q[None, :]) * prodAB
    return np.where(bits, active, inactive)


class Dyn:
    """Exact dynamics of one instance with its own cost function."""

    def __init__(self, inst):
        G, n = inst["G"], inst["n"]
        self.n, self.N = n, 1 << n
        N = self.N
        self.bits = ((np.arange(N)[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)
        self.pop = self.bits.sum(axis=1).astype(float)
        self.b = node_none_probs_all(G, n, inst["beta"])
        cost_v = np.where(self.bits, float(inst["cM"]), float(inst["cC"]))   # (N_s, n)
        allc = self.bits.astype(float)                                        # candidate sets
        self.feas = np.zeros((N, N), dtype=bool)
        for s in range(N):
            cost = allc @ cost_v[s]
            self.feas[s] = cost <= inst["B"] + 1e-9
        self.feas_lists = [np.nonzero(self.feas[s])[0] for s in range(N)]
        self.x0 = inst["x0"]
        self.T = inst["T"]
        self.B = inst["B"]

    def all_H(self, f: np.ndarray) -> np.ndarray:
        """H[s, S] = E_s[f(X^S)] where X^S_v = 1 for v in S and Bernoulli(b[s, v]) otherwise."""
        N, n = self.N, self.n
        C = np.repeat(f[None, :], N, axis=0).reshape((N,) + (2,) * n)
        for a in range(n):
            v = n - 1 - a                       # axis a+1 of C is node v (bit v of the index)
            bv = self.b[:, v].reshape((N,) + (1,) * (n - 1))
            C1 = np.take(C, 1, axis=a + 1)
            C0 = np.take(C, 0, axis=a + 1)
            C = np.stack([(1.0 - bv) * C0 + bv * C1, C1], axis=a + 1)
        return C.reshape(N, N)

    def optimal_values(self) -> np.ndarray:
        W = np.zeros(self.N)
        for _ in range(self.T):
            H = self.all_H(self.pop + W)
            W = np.where(self.feas, H, -np.inf).max(axis=1)
        return W

    def policy_value(self, tables) -> float:
        """tables[t]: int array (length N) of action-set masks, t = 0..T-1 (round-dependent allowed)."""
        W = np.zeros(self.N)
        rows = np.arange(self.N)
        for t in reversed(range(self.T)):
            m = np.asarray(tables[t], dtype=np.int64)
            if not self.feas[rows, m].all():
                raise AssertionError("policy chose an infeasible set under the instance's costs")
            H = self.all_H(self.pop + W)
            W = H[rows, m]
        return float(W[self.x0])


def exp_all_bruteforce(n: int, f: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reference for Dyn.all_H (one state): explicit sum over outcomes."""
    N = 1 << n
    out = np.zeros(N)
    for S in range(N):
        tot = 0.0
        for x in range(N):
            pr = 1.0
            for v in range(n):
                xv = (x >> v) & 1
                if (S >> v) & 1:
                    pr *= 1.0 if xv == 1 else 0.0
                else:
                    pr *= b[v] if xv == 1 else 1.0 - b[v]
            tot += pr * f[x]
        out[S] = tot
    return out


# ============================================================== policies

def state_dict(n, s):
    return {v: bool((s >> v) & 1) for v in range(n)}


def mask_from_actions(n, s, acts):
    S = 0
    for v in range(n):
        a = acts.get(v, Action.NONE)
        if a == Action.NONE:
            continue
        assert (a == Action.MAINTAIN) == bool((s >> v) & 1), "action type mismatch"
        S |= 1 << v
    return S


class TruePolicy(MFBWIFair):
    """MFBWIFair with posterior means pinned to the true parameters (as run_revision_exact_dp)."""

    def __init__(self, G, true_pp, true_q, true_beta, **kwargs):
        super().__init__(G, **kwargs)
        self._true_pp = dict(true_pp)
        self._true_q = dict(true_q)
        self._true_beta = float(true_beta)

    def posterior_means(self):
        pp = dict(self._true_pp)
        pm = {e: self._true_beta * p for e, p in self._true_pp.items()}
        return pp, pm, dict(self._true_q)


def make_planner(kind: str, inst: dict):
    G = inst["G"]
    p, qd = true_params(G)
    B, beta, T = inst["B"], inst["beta"], inst["T"]
    if kind in ("e2", "ratio", "gain"):
        sel = {"e2": "best2", "ratio": "ratio", "gain": "gain"}[kind]
        return E.E2True(G, p, qd, beta, budget=B, alpha_fair=ALPHA, gamma=GAMMA, recompute_every=1,
                        select=sel, terminal="finite", total_rounds=T)
    if kind == "index":
        return TruePolicy(G, p, qd, beta, budget=B, alpha_fair=ALPHA, gamma=GAMMA, spillover=0.0)
    if kind == "index_s":
        return TruePolicy(G, p, qd, beta, budget=B, alpha_fair=ALPHA, gamma=GAMMA, spillover=1.0)
    if kind == "ci":
        return CV.CostateTrue(G, p, qd, beta, budget=B, alpha_fair=ALPHA, gamma=GAMMA, **CV.CS_KW)
    raise ValueError(kind)


def planner_round_tables(kind: str, inst: dict, n: int, N: int):
    """Round-dependent tables (call index = round) for e2 / ratio / gain; stationary tables for the rest."""
    rng = np.random.default_rng(0)  # unused by the planners
    pol = make_planner(kind, inst)
    if kind in ("e2", "ratio", "gain"):
        tables = []
        for t in range(inst["T"]):
            masks = []
            for s in range(N):
                pol._decision_index = t  # reset per call: choose_actions increments the index
                masks.append(mask_from_actions(n, s, pol.choose_actions(state_dict(n, s), rng)))
            tables.append(masks)
        return tables, pol
    stat = [mask_from_actions(n, s, pol.choose_actions(state_dict(n, s), rng)) for s in range(N)]
    return [stat] * inst["T"], pol


def batch_F(X1, ga, pp, r, qv, w, omega, gamma):
    """twostep_objective for every row of X1 (M, n); identical formula to im_lab/twostep_policy."""
    Inc = np.zeros((len(ga.src), ga.n))
    Inc[np.arange(len(ga.src)), ga.dst] = 1.0

    def prod_in(p):
        with np.errstate(divide="ignore"):
            logs = np.log1p(-np.clip(p[None, :] * X1[:, ga.src], 0.0, 1.0))
        return np.exp(logs @ Inc)

    A = prod_in(pp)
    J = prod_in(r)
    phi = 1.0 - A
    sig = 1.0 - A + (1.0 - qv[None, :]) * J
    x2 = X1 * sig + (1.0 - X1) * phi
    return X1 @ w + gamma * (x2 @ omega)


def fopt_round_table(pol, inst: dict, t: int, N: int, n: int, dyn: Dyn, e2_masks, stats: dict):
    """F-opt for round t: at each state, the feasible set maximising F with the planner's omega
    (finite terminal, R = T-1-t) and w. Also returns the F values of F-opt and of E2 at each state
    and the planner-checked F values (for the vectorisation check)."""
    ga = pol._ga
    pp_d, pm_d, q_d = pol.posterior_means()
    pp = ga.edge_vec(pp_d)
    pm = ga.edge_vec(pm_d)
    qv = ga.node_vec(q_d)
    r = TP._joint_rate(pp, pm)
    R = inst["T"] - 1 - t
    table = np.zeros(N, dtype=np.int64)
    matched = np.zeros(N, dtype=bool)
    worst_planner_err = 0.0
    for s in range(N):
        state = state_dict(n, s)
        sv = ga.node_vec(state)
        w1 = pol._weights(state)
        omega = pol._omega_finite(ga, sv, w1, pp, pm, qv, R)
        natural = TP.first_round_probs(ga, sv, np.zeros(n, dtype=bool), pp, pm, qv)
        feasS = dyn.feas_lists[s]
        X1 = np.where(dyn.bits[feasS], 1.0, natural[None, :])
        F = batch_F(X1, ga, pp, r, qv, w1, omega, GAMMA)
        Fmax = float(F.max())
        tol = TIE_ABS * max(1.0, abs(Fmax))
        cands = feasS[F >= Fmax - tol]
        best = min(cands, key=lambda S: (bin(int(S)).count("1"),
                                         tuple(v for v in range(n) if (int(S) >> v) & 1)))
        table[s] = int(best)
        # E2 set: F of the batch row and of the planner objective (independent check)
        S_e2 = int(e2_masks[s])
        row = np.where(dyn.bits[S_e2], 1.0, natural)[None, :]
        F_e2_batch = float(batch_F(row, ga, pp, r, qv, w1, omega, GAMMA)[0])
        F_e2_plan = pol._objective(ga, sv, dyn.bits[S_e2], pp, pm, qv, w1, omega)
        F_b_plan = pol._objective(ga, sv, dyn.bits[int(best)], pp, pm, qv, w1, omega)
        worst_planner_err = max(worst_planner_err,
                                abs(F_e2_batch - F_e2_plan) / max(1.0, abs(F_e2_plan)),
                                abs(float(batch_F(np.where(dyn.bits[int(best)], 1.0, natural)[None, :],
                                                  ga, pp, r, qv, w1, omega, GAMMA)[0]) - F_b_plan)
                                / max(1.0, abs(F_b_plan)))
        if F_b_plan < F_e2_plan - TOL_REL * max(1.0, abs(F_b_plan)):
            raise AssertionError(f"F-opt F below E2 F at round {t} state {s}")
        matched[s] = (F_b_plan - F_e2_plan) <= TOL_REL * max(1.0, abs(F_b_plan))
    stats["vecF_max_rel_err"] = max(stats.get("vecF_max_rel_err", 0.0), worst_planner_err)
    return table, matched


# ============================================================== checks inside a job

def _pct(v, vstar):
    return 100.0 * v / vstar


def evaluate_instance(inst: dict, details: bool = False) -> dict:
    n, N, T = inst["n"], 1 << inst["n"], inst["T"]
    dyn = Dyn(inst)
    x0 = inst["x0"]
    stats: dict = {}
    t_start = time.time()
    vstar_all = dyn.optimal_values()
    vstar = float(vstar_all[x0])
    timings = {}

    t0 = time.time()
    tabs = {}
    for kind in ("e2", "ratio", "gain"):
        tabs[kind], pol_k = planner_round_tables(kind, inst, n, N)
        if kind == "e2":
            pol_e2 = pol_k
            e2_pick = list(pol_k.select_log)
    timings["planner_e2_ratio_gain"] = time.time() - t0

    t0 = time.time()
    fopt_tables, matched_all, fopt_F_stats = [], [], {}
    pol_f = make_planner("e2", inst)
    for t in range(T):
        pol_f._decision_index = t
        e2_masks_t = tabs["e2"][t]
        tab, matched = fopt_round_table(pol_f, inst, t, N, n, dyn, e2_masks_t, fopt_F_stats)
        fopt_tables.append(tab)
        matched_all.append(matched)
    timings["fopt_enumeration"] = time.time() - t0
    matched_frac = float(np.mean(np.concatenate(matched_all)))
    pick_ratio = float(np.mean([p == "ratio" for p in e2_pick])) if e2_pick else float("nan")

    t0 = time.time()
    tabs["fopt"] = fopt_tables
    for kind in ("index", "index_s", "ci"):
        tabs[kind], _ = planner_round_tables(kind, inst, n, N)
    timings["stationary_planners"] = time.time() - t0

    vals = {k: dyn.policy_value(tabs[k]) for k in POLICY_KEYS}
    for k in POLICY_KEYS:
        if vals[k] > vstar + 1e-9:
            raise AssertionError(f"{k} value {vals[k]} exceeds V* {vstar} on n={n} idx={inst['idx']}")
    # surrogate error (V* - V(F-opt)) and selection error (V(F-opt) - V(E2)), in percent of V*
    sur = 100.0 * (vstar - vals["fopt"]) / vstar
    sel = 100.0 * (vals["fopt"] - vals["e2"]) / vstar
    eq_value = abs(vals["fopt"] - vals["e2"]) <= TOL_REL * vstar

    row = {
        "n": n, "idx": inst["idx"], "family": inst["family"], "p_opt": str(inst["p_opt"]),
        "q_opt": str(inst["q_opt"]), "p_mean": inst["p_mean"], "q_mean": inst["q_mean"],
        "n_arcs": inst["n_arcs"], "beta": inst["beta"], "cC": inst["cC"], "cM": inst["cM"],
        "B": inst["B"], "cC_over_cM": inst["cC"] / inst["cM"], "floor_B_over_cC": inst["B"] // inst["cC"],
        "T": T, "init": " ".join(map(str, inst["init"])), "x0": x0, "V_star": vstar,
    }
    for k in POLICY_KEYS:
        row[f"value_{k}"] = vals[k]
        row[f"pct_{k}"] = _pct(vals[k], vstar)
    row.update({
        "surrogate_err_pct": sur, "selection_err_pct": sel, "gap_e2_pct": 100.0 * (vstar - vals["e2"]) / vstar,
        "e2_eq_fopt_value": bool(eq_value), "frac_states_matched": matched_frac,
        "frac_e2_picks_ratio": pick_ratio,
        "vecF_max_rel_err": stats_get(fopt_F_stats, "vecF_max_rel_err"),
        "seconds": time.time() - t_start,
    })
    for k, v in timings.items():
        row[f"sec_{k}"] = v
    if details:
        row["_details"] = mismatch_details(inst, dyn, tabs, matched_all)
    return row


def stats_get(d, k):
    return float(d.get(k, 0.0))


def mismatch_details(inst, dyn, tabs, matched_all):
    """For inspection: every (round, state) where E2 is not an F-maximiser."""
    n, N = inst["n"], 1 << inst["n"]
    out = []
    for t in range(inst["T"]):
        for s in range(N):
            if not matched_all[t][s]:
                out.append({"round": t, "state": s, "active": [v for v in range(n) if (s >> v) & 1],
                            "e2_set": [v for v in range(n) if (int(tabs["e2"][t][s]) >> v) & 1],
                            "fopt_set": [v for v in range(n) if (int(tabs["fopt"][t][s]) >> v) & 1],
                            "index_set": [v for v in range(n) if (int(tabs["index"][t][s]) >> v) & 1]})
    return out


def job_F(job):
    n, idx = job
    t0 = time.time()
    inst = make_instance(n, idx)
    with patched_costs(inst["cC"], inst["cM"]):
        row = evaluate_instance(inst)
    row["seconds"] = time.time() - t0
    row.pop("_details", None)
    return [row]


def _law_of(dyn, s, S):
    """P(X = x | state s, action set S) for every outcome x (length N), node-product form."""
    n = dyn.n
    out = np.ones(dyn.N)
    for v in range(n):
        if (S >> v) & 1:
            out = out * dyn.bits[:, v]
        else:
            bv = dyn.b[s, v]
            out = out * np.where(dyn.bits[:, v], bv, 1.0 - bv)
    return out


def inspect_instance(n: int, idx: int) -> dict:
    """Decision-level breakdown of E2's gap on one instance (used for the worst cases).

    Exact performance-difference identity: V* - V(E2) = sum_t sum_s mass_t(s) * regret_t(s), where
    mass_t is the occupancy of E2 at round t and regret_t(s) = V*_t(s) - Q*_t(s, E2's set), with
    V*_t the optimal continuation values. Both sides are computed and compared."""
    inst = make_instance(n, idx)
    N, T, x0 = 1 << n, inst["T"], inst["x0"]
    with patched_costs(inst["cC"], inst["cM"]):
        dyn = Dyn(inst)
        tabs_e2, pol_e2 = planner_round_tables("e2", inst, n, N)
        picks = list(pol_e2.select_log)          # call order: round-major, state-minor
        tabs_r, _ = planner_round_tables("ratio", inst, n, N)
        tabs_g, _ = planner_round_tables("gain", inst, n, N)
        pol_f = make_planner("e2", inst)
        tabs_f, matched_all = [], []
        for t in range(T):
            tab, matched = fopt_round_table(pol_f, inst, t, N, n, dyn, tabs_e2[t], {})
            tabs_f.append(tab)
            matched_all.append(matched)
        V_v = [None] * (T + 1)
        V_v[T] = np.zeros(N)
        Q_v = [None] * T
        for t in reversed(range(T)):
            H = dyn.all_H(dyn.pop + V_v[t + 1])
            V_v[t] = np.where(dyn.feas, H, -np.inf).max(axis=1)
            Q_v[t] = H
        vstar = float(V_v[0][x0])
        v_e2 = dyn.policy_value(tabs_e2)
        mass = np.zeros((T, N))
        mass[0, x0] = 1.0
        regret = np.zeros((T, N))
        for t in range(T):
            S2 = np.asarray(tabs_e2[t], dtype=np.int64)
            regret[t] = V_v[t] - Q_v[t][np.arange(N), S2]
            if t + 1 < T:
                for s in np.nonzero(mass[t] > 0)[0]:
                    mass[t + 1] += mass[t, s] * _law_of(dyn, int(s), int(S2[s]))
        pd_sum = float(np.sum(mass * regret))
        assert abs((vstar - v_e2) - pd_sum) <= 1e-8 * max(1.0, vstar), (vstar - v_e2, pd_sum)
        sur_w = 0.0
        sel_w = 0.0
        for t in range(T):
            QF = Q_v[t][np.arange(N), np.asarray(tabs_f[t], dtype=np.int64)]
            QE = Q_v[t][np.arange(N), np.asarray(tabs_e2[t], dtype=np.int64)]
            sur_w += float(np.sum(mass[t] * (V_v[t] - QF)))
            sel_w += float(np.sum(mass[t] * (QF - QE)))
        assert abs(sur_w + sel_w - pd_sum) <= 1e-8 * max(1.0, vstar)
        items = []
        for t in range(T):
            for s in range(N):
                if mass[t, s] <= 1e-15 or regret[t, s] <= 1e-12:
                    continue
                ids = t * N + s
                items.append({
                    "round": t, "state_active": [v for v in range(n) if (s >> v) & 1],
                    "mass_under_E2": float(mass[t, s]), "regret_vs_Vstar": float(regret[t, s]),
                    "loss_contribution": float(mass[t, s] * regret[t, s]),
                    "E2_pick": picks[ids], "E2_set": [v for v in range(n) if (int(tabs_e2[t][s]) >> v) & 1],
                    "ratio_only_set": [v for v in range(n) if (int(tabs_r[t][s]) >> v) & 1],
                    "gain_only_set": [v for v in range(n) if (int(tabs_g[t][s]) >> v) & 1],
                    "Fopt_set": [v for v in range(n) if (int(tabs_f[t][s]) >> v) & 1],
                    "F_matched": bool(matched_all[t][s]),
                    "Q_star_E2_set": float(Q_v[t][s, int(tabs_e2[t][s])]),
                    "Q_star_Fopt_set": float(Q_v[t][s, int(tabs_f[t][s])]),
                    "V_star_state": float(V_v[t][s]),
                    # regret = surrogate part (V* - Q*(F-opt set)) + selection part (Q*(F-opt) - Q*(E2))
                    "surrogate_part": float(V_v[t][s] - Q_v[t][s, int(tabs_f[t][s])]),
                    "selection_part": float(Q_v[t][s, int(tabs_f[t][s])] - Q_v[t][s, int(tabs_e2[t][s])]),
                    "E2_leftover_budget": float(inst["B"] - sum(inst["cM"] if (s >> v) & 1 else inst["cC"]
                                                                 for v in range(n) if (int(tabs_e2[t][s]) >> v) & 1)),
                })
        items.sort(key=lambda d: -d["loss_contribution"])
    return {"n": n, "idx": idx, "family": inst["family"], "p_opt": str(inst["p_opt"]),
            "q_opt": str(inst["q_opt"]), "beta": inst["beta"], "cC": inst["cC"], "cM": inst["cM"],
            "B": inst["B"], "T": T, "init": inst["init"], "V_star": vstar, "V_E2": v_e2,
            "gap_E2": vstar - v_e2, "performance_difference_sum": pd_sum,
            "occupancy_weighted_surrogate_part": sur_w, "occupancy_weighted_selection_part": sel_w,
            "n_mismatch_decisions_on_E2_trajectory": int(sum(1 for d in items if not d["F_matched"])),
            "n_decisions_with_loss": len(items),
            "top_decisions": items[:12]}


# ============================================================== checks

def run_checks(out_dir):
    checks = {}
    # 1. transition law vs the real simulator (3 instances, 20000 samples per (state, action set))
    rng = np.random.default_rng(12345)
    mc_rows = []
    for idx in range(3):
        inst = make_instance(6, idx)
        G, n = inst["G"], inst["n"]
        dyn = Dyn(inst)
        p, qd = true_params(G)
        states = [inst["x0"]] + [int(x) for x in rng.integers(1, (1 << n) - 1, size=2)]
        worst = 0.0
        for s in states:
            feas = dyn.feas_lists[s]
            S_list = [0, int(feas[rng.integers(1, len(feas))])]
            for S in S_list:
                law = np.ones(1 << n)
                for x in range(1 << n):
                    pr = 1.0
                    for v in range(n):
                        xv = (x >> v) & 1
                        if (S >> v) & 1:
                            pr *= 1.0 if xv else 0.0
                        else:
                            pr *= dyn.b[s, v] if xv else 1.0 - dyn.b[s, v]
                    law[x] = pr
                acts = {v: (Action.MAINTAIN if (s >> v) & 1 else Action.CONVERT) if (S >> v) & 1
                        else Action.NONE for v in range(n)}
                state = state_dict(n, s)
                counts = np.zeros(1 << n)
                for _ in range(20000):
                    new_state, _obs = simulate_step(G, state, p, qd, inst["beta"], acts, rng)
                    counts[sum(1 << v for v in range(n) if new_state[v])] += 1
                err = float(np.max(np.abs(counts / 20000 - law)))
                worst = max(worst, err)
                mc_rows.append({"instance": f"n6 idx{idx}", "family": inst["family"], "state": s,
                                "action_set": S, "max_abs_err_over_outcomes": err})
        checks[f"mc_transition_n6_idx{idx}_family_{inst['family']}"] = worst
    checks["mc_transition_max_abs_err"] = max(v for k, v in checks.items() if k.startswith("mc_transition_n6"))
    # 2. all-H contraction vs brute force on random functions
    inst = make_instance(6, 3)
    dyn = Dyn(inst)
    f = rng.random(1 << 6)
    err = 0.0
    for s in (0, 5, 37, 63):
        err = max(err, float(np.max(np.abs(dyn.all_H(f)[s] - exp_all_bruteforce(6, f, dyn.b[s])))))
    checks["contraction_vs_bruteforce_max_abs_err"] = err
    # 3. old instance with default costs: compare with run_revision_exact_dp.Tables and stored values
    old = DP.make_instance(6, 0)
    old_inst = {"n": 6, "idx": 0, "G": old["G"], "beta": old["beta"], "cC": 5, "cM": 1, "B": 5,
                "T": 6, "x0": old["x0"], "family": "old", "init": old["init"], "p_opt": "old",
                "q_opt": "old", "p_mean": float("nan"), "q_mean": float("nan"),
                "n_arcs": old["G"].number_of_edges()}
    tb = DP.Tables(old)
    dyn_old = Dyn(old_inst)
    diffs = []
    for s in range(64):
        for r_i, S in enumerate(tb.masks[s]):
            ours = np.ones(64)
            for x in range(64):
                pr = 1.0
                for v in range(6):
                    xv = (x >> v) & 1
                    if (int(S) >> v) & 1:
                        pr *= 1.0 if xv else 0.0
                    else:
                        pr *= dyn_old.b[s, v] if xv else 1.0 - dyn_old.b[s, v]
                ours[x] = pr
            diffs.append(float(np.max(np.abs(ours - tb.P[s][r_i]))))
    checks["old_instance_transition_rows_max_abs_diff"] = max(diffs)
    checks["old_instance_feasible_sets_equal"] = bool(all(np.array_equal(np.nonzero(dyn_old.feas[s])[0],
                                                                         tb.masks[s]) for s in range(64)))
    vstar_old = float(dyn_old.optimal_values()[old["x0"]])
    checks["old_instance_V_star_ours"] = vstar_old
    checks["old_instance_V_star_DP"] = float(DP.optimal_value(tb, old["x0"]))
    checks["old_instance_V_star_abs_diff"] = abs(vstar_old - checks["old_instance_V_star_DP"])
    # E2 and Index on the old instance, default costs, versus stored values
    with patched_costs(5, 1):
        row = evaluate_instance(old_inst)
    checks["old_instance_e2_ours"] = row["value_e2"]
    checks["old_instance_index_ours"] = row["value_index"]
    jobsD = os.path.join(HERE, "results_revision", "e2_battery", "D", "jobs.csv")
    with open(jobsD) as f:
        for r in csv.DictReader(f):
            if int(r["n"]) == 6 and int(r["idx"]) == 0:
                e2_stored = float(r["value_e2_finite"])
                vstar_stored = float(r["V_star"])
    mf_path = os.path.join(HERE, "results_revision", "exact_dp", "per_instance.csv")
    with open(mf_path) as f:
        for r in csv.DictReader(f):
            if int(r["n"]) == 6 and int(r["idx"]) == 0:
                mf_stored = float(r["value_mf"])
    checks["old_instance_e2_stored_e2battery_D"] = e2_stored
    checks["old_instance_e2_abs_diff"] = abs(row["value_e2"] - e2_stored)
    checks["old_instance_Vstar_stored_e2battery_D"] = vstar_stored
    checks["old_instance_index_stored_exact_dp"] = mf_stored
    checks["old_instance_index_abs_diff"] = abs(row["value_index"] - mf_stored)
    # 3b. vectorised F (batch_F) vs the planner's objective, every feasible set, sampled states
    worst_F = 0.0
    n_F = 0
    for idx, n_ in ((2, 6), (4, 8), (7, 8)):
        inst = make_instance(n_, idx)
        with patched_costs(inst["cC"], inst["cM"]):
            pol = make_planner("e2", inst)
            ga = pol._ga
            pp_d, pm_d, q_d = pol.posterior_means()
            pp, pm, qv = ga.edge_vec(pp_d), ga.edge_vec(pm_d), ga.node_vec(q_d)
            r = TP._joint_rate(pp, pm)
            dyn = Dyn(inst)
            for s in rng.integers(0, 1 << n_, size=6):
                s = int(s)
                sv = ga.node_vec(state_dict(n_, s))
                w1 = pol._weights(state_dict(n_, s))
                omega = pol._omega_finite(ga, sv, w1, pp, pm, qv, inst["T"] - 1)
                natural = TP.first_round_probs(ga, sv, np.zeros(n_, dtype=bool), pp, pm, qv)
                feasS = dyn.feas_lists[s]
                Fv = batch_F(np.where(dyn.bits[feasS], 1.0, natural[None, :]), ga, pp, r, qv, w1, omega, GAMMA)
                for S, fv in zip(feasS, Fv):
                    fp = pol._objective(ga, sv, dyn.bits[int(S)], pp, pm, qv, w1, omega)
                    worst_F = max(worst_F, abs(fv - fp) / max(1.0, abs(fp)))
                    n_F += 1
    checks["batch_F_vs_planner_objective_max_rel_err"] = worst_F
    checks["batch_F_vs_planner_objective_n_sets"] = n_F
    # 4. patch sanity: default costs leave the module constants unchanged
    checks["default_cost_patch_is_identity"] = bool(
        (CP._C_COST, CP._M_COST, TP._C_COST, TP._M_COST, E._C_COST, E._M_COST) == (5.0, 1.0, 5.0, 1.0, 5.0, 1.0))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "checks.json"), "w") as f:
        json.dump(checks, f, indent=2)
    RC.write_csv(mc_rows, os.path.join(out_dir, "transition_mc_checks.csv"))
    print(json.dumps(checks, indent=2), flush=True)
    return checks


# ============================================================== aggregation

def _groups(rows):
    def key(r, g):
        return {"ALL": "all", "n": f"n={r['n']}", "beta": f"beta={r['beta']:g}",
                "cost_ratio": f"cC/cM={r['cC_over_cM']:g}", "B_over_cC": f"floor(B/cC)={r['floor_B_over_cC']}",
                "family": r["family"], "T": f"T={r['T']}"}[g]
    specs = ["ALL", "n", "beta", "cost_ratio", "B_over_cC", "family", "T"]
    for g in specs:
        labels = sorted({key(r, g) for r in rows})
        for lab in labels:
            sub = [r for r in rows if (g == "ALL" or key(r, g) == lab)]
            yield g, lab, sub


def summary_rows(rows):
    out = []
    for g, lab, sub in _groups(rows):
        for k in POLICY_KEYS:
            vals = [r[f"pct_{k}"] for r in sub]
            m, lo, hi = RC.t_interval(vals)
            out.append({"group_type": g, "group": lab, "policy": k, "label": POLICY_LABEL[k],
                        "n_instances": len(vals), "mean_pct_of_opt": m, "ci95_lo": lo, "ci95_hi": hi,
                        "worst_pct_of_opt": float(np.min(vals))})
    return out


def decomposition_rows(rows):
    out = []
    for g, lab, sub in _groups(rows):
        sur = [r["surrogate_err_pct"] for r in sub]
        sel = [r["selection_err_pct"] for r in sub]
        gap = [r["gap_e2_pct"] for r in sub]
        ms, slo, shi = RC.t_interval(sur)
        mx, xlo, xhi = RC.t_interval(sel)
        mg, glo, ghi = RC.t_interval(gap)
        out.append({"group_type": g, "group": lab, "n_instances": len(sub),
                    "surrogate_err_mean_pct": ms, "surrogate_ci95_lo": slo, "surrogate_ci95_hi": shi,
                    "selection_err_mean_pct": mx, "selection_ci95_lo": xlo, "selection_ci95_hi": xhi,
                    "e2_gap_mean_pct": mg, "e2_gap_ci95_lo": glo, "e2_gap_ci95_hi": ghi,
                    "frac_instances_E2_eq_Fopt_value": float(np.mean([r["e2_eq_fopt_value"] for r in sub])),
                    "mean_frac_states_E2_attains_Fopt": float(np.mean([r["frac_states_matched"] for r in sub])),
                    "min_frac_states_E2_attains_Fopt": float(np.min([r["frac_states_matched"] for r in sub])),
                    "worst_selection_err_pct": float(np.min(sel)), "worst_surrogate_err_pct": float(np.max(sur))})
    return out


def write_summaries(rows, out_dir):
    RC.write_csv(summary_rows(rows), os.path.join(out_dir, "summary.csv"))
    RC.write_csv(decomposition_rows(rows), os.path.join(out_dir, "decomposition.csv"))


# ============================================================== main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--jobs-spec", default="", help="e.g. 6:0,8:0 (runs only these, no aggregation)")
    ap.add_argument("--inspect", default="", help="e.g. 6:5,8:3 (writes mismatch details of these instances)")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, "checkpoint.jsonl")
    if args.checks:
        run_checks(out)
        return
    if args.jobs_spec:
        jobs = [tuple(int(x) for x in s.split(":")) for s in args.jobs_spec.split(",")]
        per = RC.run_jobs(jobs, job_F, ckpt, workers=args.workers)
        rows = [r for rs in per for r in rs]
        RC.write_csv(rows, os.path.join(out, "smoke_jobs.csv"))
        for r in rows:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                   if k in ("n", "idx", "family", "T", "V_star", "pct_e2", "pct_fopt", "pct_index",
                            "pct_index_s", "pct_ci", "pct_ratio", "pct_gain", "frac_states_matched",
                            "vecF_max_rel_err", "seconds", "sec_planner_e2_ratio_gain",
                            "sec_fopt_enumeration", "sec_stationary_planners")}, flush=True)
        return

    t_all = time.time()
    # ---- stage A: timing of the first two n=10 instances, then the fallback rule
    decision_path = os.path.join(out, "fallback_decision.json")
    if os.path.exists(decision_path):
        with open(decision_path) as f:
            decision = json.load(f)
    else:
        jobsA = [(10, 0), (10, 1)]
        perA = RC.run_jobs(jobsA, job_F, ckpt, workers=min(args.workers, 2))
        timesA = {f"n10_idx{j[1]}": rs[0]["seconds"] for j, rs in zip(jobsA, perA)}
        fallback = any(t > TIME_LIMIT_S for t in timesA.values())
        decision = {"rule": "n=10 is replaced by n=9 if either of the first two n=10 instances takes more "
                            "than 20 minutes (1200 s) on one core",
                    "timings_seconds": timesA, "time_limit_seconds": TIME_LIMIT_S,
                    "fallback_to_n9": bool(fallback), "n_big": 9 if fallback else 10}
        with open(decision_path, "w") as f:
            json.dump(decision, f, indent=2)
        print("fallback decision:", decision, flush=True)
    n_big = decision["n_big"]

    # ---- stage B: the remaining instances
    jobs = [(6, i) for i in range(150)] + [(8, i) for i in range(150)] + [(n_big, i) for i in range(60)]
    per = RC.run_jobs(jobs, job_F, ckpt, workers=args.workers)
    rows_all = [r for rs in per for r in rs]
    # timing-only n=10 instances are excluded when the fallback is used
    keep = set(jobs)
    rows = [r for r in rows_all if (r["n"], r["idx"]) in keep]
    rows.sort(key=lambda r: (r["n"], r["idx"]))
    assert len(rows) == 360, len(rows)
    RC.write_csv(rows, os.path.join(out, "jobs.csv"))
    write_summaries(rows, out)
    # timing file (all n=10 timing jobs, including those excluded by fallback)
    timing = [{"n": r["n"], "idx": r["idx"], "seconds": r["seconds"]} for r in rows_all
              if r["n"] == 10]
    if timing:
        RC.write_csv(timing, os.path.join(out, "timing_n10.csv"))
    meta = {"protocol": "experiments/results_revision/e2_fresh/PROTOCOL.md section F",
            "seed_base": SEED_BASE, "n_instances": len(rows),
            "n_counts": {str(k): sum(1 for r in rows if r["n"] == k) for k in sorted({r["n"] for r in rows})},
            "fallback": decision, "gamma": GAMMA, "alpha_fair": ALPHA, "tol_rel": TOL_REL,
            "workers": args.workers, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "total_seconds_this_invocation": time.time() - t_all,
            "python": sys.version.split()[0], "numpy": np.__version__, "networkx": nx.__version__}
    with open(os.path.join(out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)

    if args.inspect:
        for spec in args.inspect.split(","):
            n, i = (int(x) for x in spec.split(":"))
            det = inspect_instance(n, i)
            with open(os.path.join(out, f"inspect_n{n}_idx{i}.json"), "w") as f:
                json.dump(det, f, indent=1)
            print(f"inspect n={n} idx={i}: gap {det['gap_E2']:.4f} (perf-diff sum {det['performance_difference_sum']:.4f}), "
                  f"{det['n_mismatch_decisions_on_E2_trajectory']} non-F-max decisions with loss", flush=True)


if __name__ == "__main__":
    main()
