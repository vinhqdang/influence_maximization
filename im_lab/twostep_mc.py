"""TwoStepMC: the two-round planner of twostep_policy.TwoStepPolicy with Monte Carlo estimates.

Everything except the gain evaluation and the evaluation of F is inherited unchanged: weights,
terminal weights omega (exact, as in TwoStepPolicy), costs, budget, the candidate rules of select
("ratio", "gain", "best2", ...), the ratio and gain passes, the choice between candidate sets by
the larger estimated F, the tie rule (SELECT_TIE) and the call-index convention. Only recompute_every=1
is supported, which is the frozen e2 configuration.

Sampling. At every decision S simulated two-round outcomes are drawn once, with uniforms from a
separate generator:
    X1, Y1 [S, A]  round-1 positive and backfire uniforms per arc, L1 [S, n] round-1 lapse uniforms,
    X2, Y2 [S, A], L2 [S, n]  the same for round 2.
Sample k of a set Z of first-round actions (z = 1 on Z):
    round 1:  x1_v = 1 if v in Z; else an inactive v is active iff some active in-neighbour u has
              X1_uv < p+_uv; an active v stays active iff it has a positive success, or no lapse
              (L1_v >= q_v) and no backfire success (Y1_uv < p-_uv) from an active in-neighbour.
    round 2:  P_j = #{u : x1_u = 1, X2_uj < p+_uj}, N_j = #{u : x1_u = 1, Y2_uj < p-_uj}, and
              x2_j = 1 iff P_j > 0, or (x1_j = 1 and L2_j >= q_j and N_j = 0).
    F_hat(Z) = mean_k [ w . x1_k + gamma omega . x2_k ].
The marginal gain of v in sample k is 0 if x1_kv = 1; otherwise w_v + gamma [ omega_v (x2_v with
x1_v = 1 minus x2_v with x1_v = 0) + sum over out-arcs (v, j) of omega_j (x2_j with P_j += X2_vj,
N_j += Y2_vj minus x2_j before) ]. The gain vector for all candidates is one vectorised pass over arcs
and samples; the estimate is its mean over samples. Because the round-1 states of distinct nodes use
disjoint uniforms, these gains estimate the exact gains of TwoStepPolicy (checked in the tests).

Logging (log_exact=True). At each decision the exact F (TwoStepPolicy._objective) of the chosen set
and of the set that TwoStepPolicy would choose at the same state are recorded. This logging is
excluded from the planning time (plan_time).
"""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse import csr_matrix

from .costate_policy import _C_COST, _M_COST
from .twostep_policy import TwoStepPolicy, _order


class TwoStepMC(TwoStepPolicy):
    def __init__(self, G, budget, alpha_fair, *, n_samples: int, mc_rng: np.random.Generator,
                 log_exact: bool = False, **kwargs):
        super().__init__(G, budget=budget, alpha_fair=alpha_fair, **kwargs)
        if self.recompute_every != 1:
            raise ValueError("TwoStepMC supports recompute_every=1 only")
        if int(n_samples) < 1:
            raise ValueError("n_samples must be >= 1")
        self.n_samples = int(n_samples)
        self.mc_rng = mc_rng
        self.log_exact = bool(log_exact)
        self.mc_log: list = []
        self.plan_time = 0.0
        self.log_time = 0.0
        self._mc_on = False
        self._U = None
        ga = self._ga
        A, n = len(ga.src), ga.n
        ar = np.arange(A)
        self._inc = csr_matrix((np.ones(A), (ga.dst, ar)), shape=(n, A))   # (n, A): arcs into each node
        self._out = csr_matrix((np.ones(A), (ga.src, ar)), shape=(n, A))   # (n, A): arcs out of each node

    # ------------------------------------------------------------ decision

    def _draw_samples(self):
        S = self.n_samples
        A, n = len(self._ga.src), self._ga.n
        r = self.mc_rng
        self._U = {
            "X1": r.random((S, A)), "Y1": r.random((S, A)), "L1": r.random((S, n)),
            "X2": r.random((S, A)), "Y2": r.random((S, A)), "L2": r.random((S, n)),
        }

    def choose_actions(self, state: dict, rng: np.random.Generator = None) -> dict:
        t0 = time.perf_counter()
        self._log_time_before = self.log_time
        self._draw_samples()
        self._mc_on = True
        try:
            actions = super().choose_actions(state, rng)
        finally:
            self._mc_on = False
        total = time.perf_counter() - t0
        self.plan_time += total - (self.log_time - self._log_time_before)
        return actions

    # ------------------------------------------------------------ sample state

    def _mc_state(self, ga, s, Z, pp, pm, qv):
        """Round-1 and round-2 sample states for first-round set Z (boolean mask over nodes).
        Returns x1, x2 (bool [S, n]), P2, N2 (float [S, n]) and L2 (bool [S, n])."""
        U = self._U
        src = ga.src
        act = s > 0.5
        sa = act[src]
        pos1 = ((U["X1"] < pp) & sa).astype(float)
        bf1 = ((U["Y1"] < pm) & sa).astype(float)
        P1 = (self._inc @ pos1.T).T
        N1 = (self._inc @ bf1.T).T
        L1 = U["L1"] < qv
        nat1 = np.where(act, (P1 > 0.5) | (~L1 & (N1 < 0.5)), P1 > 0.5)
        x1 = nat1
        Zb = np.asarray(Z, dtype=bool)
        if Zb.any():
            x1 = nat1.copy()
            x1[:, Zb] = True
        x1src = x1[:, src]
        pos2 = ((U["X2"] < pp) & x1src).astype(float)
        bf2 = ((U["Y2"] < pm) & x1src).astype(float)
        P2 = (self._inc @ pos2.T).T
        N2 = (self._inc @ bf2.T).T
        L2 = U["L2"] < qv
        x2 = (P2 > 0.5) | (x1 & ~L2 & (N2 < 0.5))
        return x1, x2, P2, N2, L2

    def _mc_objective(self, ga, s, Z, pp, pm, qv, w1, omega) -> float:
        x1, x2, _P2, _N2, _L2 = self._mc_state(ga, s, Z, pp, pm, qv)
        return float(np.mean(x1.astype(float) @ w1 + self.gamma * (x2.astype(float) @ omega)))

    def _mc_gain_matrix(self, ga, s, Z, pp, pm, qv, w1, omega):
        """[S, n] sample gains of adding each node (0 where the node is already active in the sample)."""
        U = self._U
        src, dst = ga.src, ga.dst
        x1, x2, P2, N2, L2 = self._mc_state(ga, s, Z, pp, pm, qv)
        own = (P2 < 0.5) & ~L2 & (N2 < 0.5)
        X2a = U["X2"] < pp
        Y2a = U["Y2"] < pm
        Pn = P2[:, dst] + X2a
        Nn = N2[:, dst] + Y2a
        x2n = (Pn > 0.5) | (x1[:, dst] & ~L2[:, dst] & (Nn < 0.5))
        d = omega[dst] * (x2n.astype(float) - x2[:, dst].astype(float))     # [S, A]
        B = (self._out @ d.T).T                                             # [S, n]
        g = w1 + self.gamma * (omega * own + B)
        return np.where(x1, 0.0, g)

    # ------------------------------------------------------------ overrides

    def _objective(self, ga, s, selected, pp, pm, qv, w1, omega):
        if not self._mc_on:
            return super()._objective(ga, s, selected, pp, pm, qv, w1, omega)
        return self._mc_objective(ga, s, selected, pp, pm, qv, w1, omega)

    def _fill(self, ga, s, selected, spend, pp, pm, qv, w1, omega, cost, mode="ratio", allowed=None):
        if not self._mc_on:
            return super()._fill(ga, s, selected, spend, pp, pm, qv, w1, omega, cost, mode, allowed)
        selected = selected.copy()
        while True:
            gain = self._mc_gain_matrix(ga, s, selected, pp, pm, qv, w1, omega).mean(axis=0)
            remaining = self.budget - spend
            ok = (~selected) & (gain > 0.0) & (cost <= remaining + 1e-9)
            if allowed is not None:
                ok = ok & allowed
            cand = np.nonzero(ok)[0]
            if cand.size == 0:
                break
            picked = False
            for i in _order(cand, gain, cost, mode).tolist():
                if spend + cost[i] <= self.budget + 1e-9:
                    selected[i] = True
                    spend += float(cost[i])
                    picked = True
                    break
            if not picked:
                break
        return selected, spend

    def _pick(self, cands, ga, s, pp, pm, qv, w1, omega):
        best = super()._pick(cands, ga, s, pp, pm, qv, w1, omega)   # MC choice between candidates
        if self.log_exact:
            t1 = time.perf_counter()
            self._mc_on = False
            try:
                is_active = s > 0.5
                cost = np.where(is_active, _M_COST, _C_COST)
                e2c = TwoStepPolicy._candidates(self, ga, s, is_active, cost, pp, pm, qv, w1, omega)
                e2best = TwoStepPolicy._pick(self, e2c, ga, s, pp, pm, qv, w1, omega)
                F_mc = TwoStepPolicy._objective(self, ga, s, best[1], pp, pm, qv, w1, omega)
                F_e2 = TwoStepPolicy._objective(self, ga, s, e2best[1], pp, pm, qv, w1, omega)
            finally:
                self._mc_on = True
            self.mc_log.append({
                "decision": len(self.mc_log), "n_active": int(is_active.sum()),
                "mc_select": best[0], "e2_select": e2best[0],
                "mc_size": int(best[1].sum()), "e2_size": int(e2best[1].sum()),
                "same_set": bool(np.array_equal(best[1], e2best[1])),
                "F_mc_exact": F_mc, "F_e2_exact": F_e2,
                "loss_pct": (100.0 * (F_e2 - F_mc) / F_e2) if F_e2 > 0 else float("nan"),
            })
            self.log_time += time.perf_counter() - t1
        return best
