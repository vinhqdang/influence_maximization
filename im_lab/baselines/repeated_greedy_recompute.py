"""Repeated greedy with recomputed gains (RGR_S), vectorized.

Protocol (experiments/results_revision/e2_fresh/PROTOCOL.md, section R): each round, with the
true parameters, S common-random-number samples and a two-round lookahead, repeat: estimate the
gain in active nodes of every remaining candidate action added to the actions already selected,
select the affordable candidate with the largest positive gain per unit cost, stop when none is
positive or affordable.

This module reuses the estimator of im_lab.baselines.repeated_greedy_vec unchanged: the same
rollout step (_VecGraph.step / _roll), the same per-sample uniforms (_VecGraph._draw_uniforms),
the same CONVERT/MAINTAIN rule for a candidate (CONVERT if inactive, MAINTAIN if active, forced
in the first round only), the same costs and the same objective (mean active count after the
lookahead). The only new thing is the baseline: the already selected actions of the current
round are forced in the first round of the baseline row and of every candidate row, so the gain
of a candidate v is F(S + v) - F(S) with F(S) the estimated value of the selected set S.

Within a round the S samples are drawn once and reused by every recomputation (CRN across
selections). Their draws are made in the same order as _VecGraph.candidate_gains draws them, so
the first selection of a round is exactly the ranking that RepeatedGreedyVec computes with the
same generator.
"""

from __future__ import annotations

import time

import networkx as nx
import numpy as np

from ..actions import ACTION_COST, Action
from ..simulator import simulate_step, true_params_from_graph
from .repeated_greedy_vec import LOOKAHEAD_ROUNDS, NUM_SIMS, _MAX_CHUNK_ELEMENTS, _VecGraph


class RecomputeVecGraph(_VecGraph):
    """_VecGraph with a forced baseline (the already selected actions of the round)."""

    def draw_samples(self, rng, lookahead_rounds, num_sims):
        """num_sims lists of per-lookahead-step uniforms. Same draw order as candidate_gains."""
        return [self._draw_uniforms(rng, lookahead_rounds) for _ in range(num_sims)]

    def forced_gains(self, x0, forced, cand, beta, samples, lookahead_rounds):
        """Estimate F(S) and F(S + c) - F(S) for every candidate c in `cand`.

        x0: (n,) bool current state. forced: (n,) bool, the nodes that already carry an action this
        round (S). cand: 1-d int array of node indices not in S. samples: from draw_samples.
        Returns (base_value, gains) with gains aligned with cand.
        """
        x0 = np.asarray(x0, dtype=bool)
        forced = np.asarray(forced, dtype=bool)
        cand = np.asarray(cand, dtype=np.intp)
        n, E = self.n, self.E
        m = cand.size
        if m == 0:
            return float("nan"), np.zeros(0)
        chunk = max(1, min(max(m, 1), _MAX_CHUNK_ELEMENTS // max(E, 1)))
        S = len(samples)
        base_counts = 0
        cand_counts = np.zeros(m, dtype=np.int64)
        base_conv = (forced & ~x0)[None, :]
        base_maint = (forced & x0)[None, :]
        x0_row = x0[None, :]
        for uniforms in samples:
            Xb = self._roll(x0_row, base_conv, base_maint, uniforms, beta)
            base_counts += int(Xb.sum())
            for start in range(0, m, chunk):
                stop = min(start + chunk, m)
                c = stop - start
                idx = cand[start:stop]
                rows = np.arange(c)
                fc = np.broadcast_to(forced, (c, n)).copy()
                fc[rows, idx] = True                       # the candidate is forced too
                conv = fc & ~x0[None, :]
                maint = fc & x0[None, :]
                X = np.broadcast_to(x0, (c, n)).copy()
                Xc = self._roll(X, conv, maint, uniforms, beta)
                cand_counts[start:stop] += Xc.sum(axis=1)
        base_value = base_counts / S
        values = cand_counts / S
        return base_value, values - base_value

    def choose_actions_recompute(self, state: dict, beta: float, budget: float, rng,
                                 lookahead_rounds=LOOKAHEAD_ROUNDS, num_sims=NUM_SIMS):
        """One round of RGR_S. Returns (actions dict, total_spend, selections list).

        selections is the list of (node index, gain, ratio) in the order they were selected.
        """
        x0 = self.state_vector(state)
        samples = self.draw_samples(rng, lookahead_rounds, num_sims)
        cost = np.where(x0, ACTION_COST[Action.MAINTAIN], ACTION_COST[Action.CONVERT]).astype(float)
        forced = np.zeros(self.n, dtype=bool)
        actions = {v: Action.NONE for v in self.nodes}
        remaining = float(budget)
        total_spend = 0.0
        selections = []
        while True:
            cand = np.flatnonzero(~forced)
            if cand.size == 0:
                break
            _base, gains = self.forced_gains(x0, forced, cand, beta, samples, lookahead_rounds)
            ratio = gains / cost[cand]
            ok = (ratio > 0) & (cost[cand] <= remaining)
            if not ok.any():
                break
            j = int(np.flatnonzero(ok)[np.argmax(ratio[ok])])   # ties: lowest node index, as RG
            i = int(cand[j])
            actions[self.nodes[i]] = Action.MAINTAIN if x0[i] else Action.CONVERT
            forced[i] = True
            remaining -= float(cost[i])
            total_spend += float(cost[i])
            selections.append((i, float(gains[j]), float(ratio[j])))
        assert total_spend <= budget + 1e-9, "repeated_greedy_recompute budget invariant violated"
        return actions, total_spend, selections


def run_repeated_greedy_recompute(
    G: nx.DiGraph,
    true_beta: float,
    T: int,
    budget: float,
    init_active=(),
    lookahead_rounds: int = LOOKAHEAD_ROUNDS,
    num_sims: int = NUM_SIMS,
    seed=None,
) -> dict:
    """End-to-end RGR_S run over T rounds of the REAL simulator (simulator.simulate_step) with the
    TRUE parameters of G. Mirrors run_repeated_greedy_vec's loop and return shape, and adds the
    per-round selection counts and the wall-clock time of the planning steps."""
    rng = np.random.default_rng(seed)
    p_plus, q = true_params_from_graph(G)
    vg = RecomputeVecGraph(G, p_plus, q)

    active = set(init_active)
    state = {v: (v in active) for v in G.nodes()}
    trajectory = [state]
    actions_history = []
    budget_usage_log = []
    selections_per_round = []
    planning_s = 0.0
    for _t in range(T):
        t0 = time.perf_counter()
        actions, spend, sel = vg.choose_actions_recompute(
            state, true_beta, budget, rng, lookahead_rounds, num_sims)
        planning_s += time.perf_counter() - t0
        assert spend <= budget + 1e-9, "repeated_greedy_recompute budget invariant violated"
        budget_usage_log.append(spend)
        selections_per_round.append(len(sel))
        new_state, _obs = simulate_step(G, state, p_plus, q, true_beta, actions, rng)
        trajectory.append(new_state)
        actions_history.append(actions)
        state = new_state

    return {
        "trajectory": trajectory,
        "actions_history": actions_history,
        "budget_usage_log": budget_usage_log,
        "selections_per_round": selections_per_round,
        "planning_s": planning_s,
    }
