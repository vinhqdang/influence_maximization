"""Vectorized repeated-greedy baseline.

This is a numpy re-implementation of `repeated_greedy.choose_actions_repeated_greedy`
with the SAME decision rule (cost-effective ratio greedy over a Monte Carlo
forward-rollout estimate of each candidate's marginal gain, accepted in
descending ratio order, stopping at the first non-positive ratio and skipping
candidates that are unaffordable). Two things differ from the scalar version,
and neither changes the decision rule:

1. All candidate rollouts are batched. Each candidate node is one row of a
   state matrix X (R x n bool); a single numpy pass advances every row one
   round at once.

2. Common random numbers (CRN). Within one Monte Carlo sample, the uniforms
   that drive the transition (U1 per edge for positive trials, U2 per edge for
   backfire trials, U3 per node for recovery trials) are drawn once and shared
   by all rows, so the baseline and every candidate see the same randomness.
   This reduces the variance of the estimated marginal gains (differences
   between rows) at no cost in bias.

The batched transition law is identical to simulator.simulate_step:

  inactive v:  next active  iff  CONVERT(v) or some active in-neighbour's
               positive trial succeeds (U1 < p_plus[u, v]);
  active v:    next active  iff  MAINTAIN(v) or some active in-neighbour's
               positive trial succeeds, or none of {recovery (U3 < q[v]),
               backfire from an active in-neighbour (U2 < beta * p_plus[u, v])}
               fires.

Forced CONVERT only affects inactive nodes and forced MAINTAIN only active
nodes; the `np.where` on the current state implements this automatically.

The environment transition used by run_repeated_greedy_vec is the REAL
simulator.simulate_step, not the vectorized step.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from ..actions import ACTION_COST, Action
from ..simulator import simulate_step, true_params_from_graph

LOOKAHEAD_ROUNDS = 2
NUM_SIMS = 2

# Upper bound on chunk * E (candidate rows times edges) for one batched pass,
# so that the (chunk, E) boolean intermediates stay around 20 MB.
_MAX_CHUNK_ELEMENTS = 2 * 10**7


class _VecGraph:
    """Per-graph precomputation for the vectorized rollouts.

    Node order is list(G.nodes()). Edges are sorted by destination node index so
    that the in-edges of every node form one contiguous segment; segment-OR over
    in-edges is then a single np.logical_or.reduceat. Only nodes with at least
    one in-edge participate in the reduction (reduceat over an empty segment
    would return the element at the segment start rather than False), so nodes
    without in-edges are left False explicitly.
    """

    def __init__(self, G: nx.DiGraph, p_plus: dict | None = None, q: dict | None = None):
        if p_plus is None or q is None:
            p_true, q_true = true_params_from_graph(G)
            p_plus = p_true if p_plus is None else p_plus
            q = q_true if q is None else q

        self.nodes = list(G.nodes())
        self.index = {v: i for i, v in enumerate(self.nodes)}
        self.n = len(self.nodes)

        edges = sorted(G.edges(), key=lambda e: self.index[e[1]])  # stable by dst
        self.E = len(edges)
        self.src = np.array([self.index[u] for u, _ in edges], dtype=np.intp)
        self.dst = np.array([self.index[v] for _, v in edges], dtype=np.intp)
        self.p = np.array([float(p_plus[(u, v)]) for u, v in edges], dtype=float)
        self.q = np.array([float(q[v]) for v in self.nodes], dtype=float)

        if self.E > 0:
            boundary = np.r_[True, self.dst[1:] != self.dst[:-1]]
            self._seg_starts = np.flatnonzero(boundary)
            self._seg_nodes = self.dst[self._seg_starts]  # node index per segment
        else:
            self._seg_starts = np.zeros(0, dtype=np.intp)
            self._seg_nodes = np.zeros(0, dtype=np.intp)

    # ------------------------------------------------------------------ helpers

    def state_vector(self, state: dict) -> np.ndarray:
        return np.array([bool(state[v]) for v in self.nodes], dtype=bool)

    def _segment_or(self, x: np.ndarray) -> np.ndarray:
        """OR over each node's in-edges. x: (R, E) bool -> (R, n) bool."""
        out = np.zeros((x.shape[0], self.n), dtype=bool)
        if self._seg_starts.size:
            out[:, self._seg_nodes] = np.logical_or.reduceat(x, self._seg_starts, axis=1)
        return out

    # --------------------------------------------------------------- transition

    def step(self, X, conv, maint, U1, U2, U3, beta):
        """One batched transition.

        X, conv, maint: (R, n) bool. conv marks rows/nodes forced to CONVERT,
        maint marks rows/nodes forced to MAINTAIN (both ignored where they do
        not apply to the node's current state).
        U1, U2: (E,) shared, or (R, E) for independent draws per row.
        U3: (n,) shared, or (R, n).
        """
        act_src = X[:, self.src]                              # (R, E)
        pos_e = act_src & (U1 < self.p)                       # positive trials
        bf_e = act_src & (U2 < beta * self.p)                 # backfire trials
        pos_v = self._segment_or(pos_e)                       # (R, n)
        bf_v = self._segment_or(bf_e)                         # (R, n)
        rec_v = U3 < self.q                                   # (n,) or (R, n)

        inactive_next = conv | pos_v
        active_next = maint | ~(rec_v | bf_v) | pos_v
        return np.where(X, active_next, inactive_next)

    # ------------------------------------------------------------------- gains

    def _draw_uniforms(self, rng, lookahead_rounds):
        """Fresh uniforms for each lookahead step, shared by all rows."""
        return [
            (rng.random(self.E), rng.random(self.E), rng.random(self.n))
            for _ in range(lookahead_rounds)
        ]

    def _roll(self, X, first_conv, first_maint, uniforms, beta):
        """Advance X through len(uniforms) rounds. Forced masks apply only to the
        first round; later rounds are natural dynamics. Returns final X."""
        zeros = np.zeros_like(X)
        for t, (U1, U2, U3) in enumerate(uniforms):
            if t == 0:
                X = self.step(X, first_conv, first_maint, U1, U2, U3, beta)
            else:
                X = self.step(X, zeros, zeros, U1, U2, U3, beta)
        return X

    def candidate_gains(self, x0, beta, lookahead_rounds, num_sims, rng, chunk_size=None):
        """Estimate (base_value, gains) for one state vector x0 (n,) bool.

        base_value is the mean active count after `lookahead_rounds` rounds with
        no forced action; gains[i] is the mean-count increase when node i's
        candidate action (CONVERT if inactive, MAINTAIN if active) is forced at
        the first round only. Estimates use `num_sims` independent samples of the
        uniforms; every row in a sample sees the same uniforms.
        """
        if lookahead_rounds < 1:
            raise ValueError("lookahead_rounds must be >= 1")
        if num_sims < 1:
            raise ValueError("num_sims must be >= 1")
        n, E = self.n, self.E
        if chunk_size is None:
            chunk_size = max(1, min(max(n, 1), _MAX_CHUNK_ELEMENTS // max(E, 1)))
        chunk_size = max(1, int(chunk_size))

        x0 = np.asarray(x0, dtype=bool)
        base_counts = 0
        cand_counts = np.zeros(n, dtype=np.int64)
        none_row = np.zeros((1, n), dtype=bool)
        x0_row = x0[None, :]

        for _ in range(num_sims):
            uniforms = self._draw_uniforms(rng, lookahead_rounds)

            # Baseline row: no forced action.
            Xb = self._roll(x0_row, none_row, none_row, uniforms, beta)
            base_counts += int(Xb.sum())

            # Candidate rows, in chunks, reusing the same uniforms.
            for start in range(0, n, chunk_size):
                stop = min(start + chunk_size, n)
                c = stop - start
                idx = np.arange(start, stop)
                rows = np.arange(c)
                X = np.broadcast_to(x0, (c, n)).copy()
                conv = np.zeros((c, n), dtype=bool)
                maint = np.zeros((c, n), dtype=bool)
                conv[rows, idx] = ~x0[idx]
                maint[rows, idx] = x0[idx]
                Xc = self._roll(X, conv, maint, uniforms, beta)
                cand_counts[start:stop] += Xc.sum(axis=1)

        base_value = base_counts / num_sims
        values = cand_counts / num_sims
        return base_value, values - base_value

    # ----------------------------------------------------------------- policy

    def choose_actions(self, state: dict, beta: float, budget: float, rng, lookahead_rounds=LOOKAHEAD_ROUNDS,
                       num_sims=NUM_SIMS, chunk_size=None):
        """One round of action selection, same decision rule as
        repeated_greedy.choose_actions_repeated_greedy.

        Returns (actions: dict[node, Action], total_spend: float).
        """
        x0 = self.state_vector(state)
        _base, gains = self.candidate_gains(x0, beta, lookahead_rounds, num_sims, rng, chunk_size)

        cost = np.where(x0, ACTION_COST[Action.MAINTAIN], ACTION_COST[Action.CONVERT]).astype(float)
        ratio = gains / cost
        order = np.argsort(-ratio, kind="stable")

        actions = {v: Action.NONE for v in self.nodes}
        remaining = float(budget)
        total_spend = 0.0
        for i in order:
            if ratio[i] <= 0:
                break
            c = float(cost[i])
            if c > remaining:
                continue
            actions[self.nodes[i]] = Action.MAINTAIN if x0[i] else Action.CONVERT
            remaining -= c
            total_spend += c

        assert total_spend <= budget + 1e-9, "repeated_greedy_vec budget invariant violated"
        return actions, total_spend


def run_repeated_greedy_vec(
    G: nx.DiGraph,
    true_beta: float,
    T: int,
    budget: float,
    init_active=(),
    lookahead_rounds: int = LOOKAHEAD_ROUNDS,
    num_sims: int = NUM_SIMS,
    seed=None,
    chunk_size=None,
) -> dict:
    """End-to-end vectorized repeated-greedy run over T rounds of the REAL
    simulator (simulator.simulate_step), using the TRUE parameters of G.
    Mirrors repeated_greedy.run_repeated_greedy's loop and return shape."""
    rng = np.random.default_rng(seed)
    p_plus, q = true_params_from_graph(G)
    vg = _VecGraph(G, p_plus, q)

    active = set(init_active)
    state = {v: (v in active) for v in G.nodes()}

    trajectory = [state]
    actions_history = []
    budget_usage_log = []
    for _t in range(T):
        actions, spend = vg.choose_actions(
            state, true_beta, budget, rng, lookahead_rounds, num_sims, chunk_size
        )
        assert spend <= budget + 1e-9, "repeated_greedy_vec budget invariant violated"
        budget_usage_log.append(spend)
        new_state, _obs = simulate_step(G, state, p_plus, q, true_beta, actions, rng)
        trajectory.append(new_state)
        actions_history.append(actions)
        state = new_state

    return {
        "trajectory": trajectory,
        "actions_history": actions_history,
        "budget_usage_log": budget_usage_log,
    }
