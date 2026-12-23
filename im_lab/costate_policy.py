"""CostatePolicy: costate-guided Frank-Wolfe control of the mean-field relaxation.

The policy relaxes every node's action into continuous controls and optimises them
against the mean-field model of im_lab/mf_bwi_fair.py over a lookahead of H rounds.

Relaxed one-round map (x = activation probabilities, c = CONVERT prob applied to
inactive nodes, m = MAINTAIN prob applied to active nodes). With A_v, D_v the
products of (1 - p_plus x_u) and (1 - p_minus x_u) over in-neighbours, R_v = 1 - A_v,
S_v = 1 - A_v + (1 - q_v) D_v A_v:

    x'_v = x_v [m_v + (1 - m_v) S_v] + (1 - x_v) [c_v + (1 - c_v) R_v].

Objective over the lookahead:  J = sum_{t=1..H} gamma_plan^(t-1) sum_v w_v x_v(t).

The adjoint lam_t = dJ/dx(t) is propagated backwards with the Jacobian of one step,
which gives the exact gradients dJ/dC[t] and dJ/dM[t]. Each Frank-Wolfe iteration
maximises the linear function of the gradient over the expected-budget polytope
(separately for every step t), and the first-step controls are then committed as
integral actions, optionally in several stages.

Everything except the round-0 commit is vectorised over nodes and edges; loops run
over the horizon, the sweeps and the commit stages. The round-0 commit is a greedy:
in each stage the ranked candidates are walked in descending ratio, a candidate is
added if it fits in the remaining total budget (skipped otherwise), and the stage
ends as soon as cumulative spend reaches the stage target (the crossing candidate is
included). The last stage runs until nothing fits. It is a sequential loop over the
ranked candidate list (at most 2n items per stage).

During the commit the gradients are recomputed with the fractional Frank-Wolfe
controls still in place on the nodes not yet selected, and the selected nodes set to
1 on top of them. The linearisation point therefore carries more than the budget in
expected spend. This is part of the algorithm as evaluated: zeroing the fractional
first-step controls before the commit lowered spread by about 0.5% in the validation
runs (experiments/results_revision/costate_validation/README.md).
"""

from __future__ import annotations

import math

import numpy as np

from .actions import Action, ACTION_COST
from .closed_form_index import solve_lambda_closed_form
from .fairness import group_welfare_weights
from .mf_bwi_fair import MFBWIFair, _field_probs, _products

_EPS = 1e-12
_C_COST = float(ACTION_COST[Action.CONVERT])
_M_COST = float(ACTION_COST[Action.MAINTAIN])
TERMINAL_MODES = ("none", "index_gap")


def forward(ga, s, C, M, pp, pm, qv):
    """Relaxed mean-field forward pass.

    s: observed 0/1 state (length n). C, M: control arrays of shape (H, n); step t
    maps x(t) to x(t+1) with controls C[t], M[t].
    Returns (X of shape (H+1, n), A of shape (H, n), D of shape (H, n)) where A[t], D[t]
    are the products evaluated at the pre-action state x(t).
    """
    H, n = C.shape
    X = np.zeros((H + 1, n))
    A = np.zeros((H, n))
    D = np.zeros((H, n))
    X[0] = s
    for t in range(H):
        x = X[t]
        a, d = _products(ga, x, pp, pm)
        A[t] = a
        D[t] = d
        R = 1.0 - a
        S = R + (1.0 - qv) * d * a
        c = C[t]
        m = M[t]
        X[t + 1] = x * (m + (1.0 - m) * S) + (1.0 - x) * (c + (1.0 - c) * R)
    return X, A, D


def index_gap(w, a, b, lam, gamma, c_C, c_M):
    """Terminal value D of the index-gap recursion, by fixed-point iteration from D = w.

        D = w + max(g (1-b) D, g D - lam c_M) - max(g a D, g D - lam c_C),  g = gamma.

    a = p01 and b = p10 are the per-node no-action kernels at the observed state, lam
    the budget price. The right-hand side is a contraction with modulus gamma (each
    max has slope in [0, g]), so the iteration stops at max change < 1e-10 or after
    500 sweeps. Returns the unclipped fixed point, vectorised over nodes.
    """
    w = np.asarray(w, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    g = float(gamma)
    D = w.copy()
    for _ in range(500):
        new = (
            w
            + np.maximum(g * (1.0 - b) * D, g * D - lam * c_M)
            - np.maximum(g * a * D, g * D - lam * c_C)
        )
        diff = float(np.max(np.abs(new - D))) if D.size else 0.0
        D = new
        if diff < 1e-10:
            break
    return D


def objective_and_grads(ga, X, A, D, C, M, pp, pm, qv, w, gamma_plan, w_terminal=None):
    """Objective J, its gradients w.r.t. the controls, and the costates.

    J = sum_{t=1..H-1} gamma_plan^(t-1) w . x(t) + gamma_plan^(H-1) w_terminal . x(H),
    where w_terminal defaults to w (the plain objective sum_{t=1..H} gamma^(t-1) w.x(t)).
    The backward pass starts from lam[H] = gamma_plan^(H-1) w_terminal.

    Returns (J, gC, gM, lam) with gC, gM of shape (H, n) (gradient for step t) and
    lam of shape (H+1, n), where lam[t] = dJ/dx(t) for t = 1..H (row 0 is unused).
    """
    H = C.shape[0]
    n = ga.n
    src, dst = ga.src, ga.dst
    q_dst = qv[dst]
    w_T = w if w_terminal is None else np.asarray(w_terminal, dtype=float)

    J = 0.0
    for t in range(1, H + 1):
        wt = w_T if t == H else w
        J += gamma_plan ** (t - 1) * float(np.dot(wt, X[t]))

    lam = np.zeros((H + 1, n))
    lam[H] = gamma_plan ** (H - 1) * w_T
    for t in range(H - 1, 0, -1):
        x = X[t]
        a = A[t]
        d = D[t]
        c = C[t]
        m = M[t]
        R = 1.0 - a
        S = R + (1.0 - qv) * d * a
        diag = (m + (1.0 - m) * S) - (c + (1.0 - c) * R)

        a_dst = a[dst]
        d_dst = d[dst]
        dA = -pp * a_dst / np.maximum(1.0 - pp * x[src], _EPS)
        dD = -pm * d_dst / np.maximum(1.0 - pm * x[src], _EPS)
        dS = (-1.0 + (1.0 - q_dst) * d_dst) * dA + (1.0 - q_dst) * a_dst * dD
        dR = -dA
        x_dst = x[dst]
        dxdu = x_dst * (1.0 - m[dst]) * dS + (1.0 - x_dst) * (1.0 - c[dst]) * dR
        back = np.bincount(src, weights=lam[t + 1][dst] * dxdu, minlength=n)
        lam[t] = gamma_plan ** (t - 1) * w + diag * lam[t + 1] + back

    gC = np.zeros((H, n))
    gM = np.zeros((H, n))
    for t in range(H):
        a = A[t]
        d = D[t]
        S = (1.0 - a) + (1.0 - qv) * d * a
        gC[t] = lam[t + 1] * (1.0 - X[t]) * a          # (1 - R) = A
        gM[t] = lam[t + 1] * X[t] * (1.0 - S)
    return J, gC, gM, lam


def _linear_maximisation(value_c, value_m, x, budget):
    """Maximise <value, control> over {controls in [0,1]: sum expected cost <= budget}
    for one step, where CONVERT on v has expected cost 5(1 - x_v) and MAINTAIN on v has
    expected cost 1 * x_v. Fractional knapsack by ratio value/cost, vectorised with a
    cumulative sum. Returns (Cbar, Mbar)."""
    n = x.shape[0]
    cost_c = _C_COST * (1.0 - x)
    cost_m = _M_COST * x
    value = np.concatenate([value_c, value_m])
    cost = np.concatenate([cost_c, cost_m])
    frac = np.zeros(2 * n)
    valid = np.nonzero((value > 0.0) & (cost > _EPS))[0]
    if valid.size and budget > 0.0:
        order = valid[np.argsort(-(value[valid] / cost[valid]), kind="stable")]
        c_ord = cost[order]
        before = np.cumsum(c_ord) - c_ord
        frac[order] = np.clip((budget - before) / c_ord, 0.0, 1.0)
    return frac[:n], frac[n:]


def _stage_stop(budget, j, n_stages):
    """Spend level at which commit stage j (1-based) ends: budget * j / n_stages, or
    infinity for the last stage, which continues until nothing fits."""
    return math.inf if j == n_stages else budget * j / n_stages


def _commit_stage(order, cost0, stage_new, spend, budget, stop_at):
    """One commit stage of the round-0 greedy.

    Walks the ranked candidate indices in `order` (descending ratio). A candidate is
    added (marked in stage_new) if its cost fits in the remaining TOTAL budget and is
    skipped otherwise. The stage ends as soon as cumulative spend >= stop_at, so the
    candidate that crosses the stage target is included. Returns the updated spend.
    """
    for i in order.tolist():
        if spend >= stop_at - 1e-9:
            break
        c = cost0[i]
        if spend + c <= budget + 1e-9:
            stage_new[i] = True
            spend += c
    return spend


class CostatePolicy(MFBWIFair):
    """Costate-guided Frank-Wolfe policy on the relaxed mean-field model.

    horizon: lookahead H (rounds). sweeps: Frank-Wolfe iterations. future_control:
    whether steps t >= 1 also receive controls (otherwise only step 0 is optimised).
    gamma_plan: discount of the lookahead objective (defaults to the parent's gamma).
    commit_batches: number of stages in which round-0 actions are committed.
    terminal: "none" (plain objective) or "index_gap": the last step's weight is
    replaced by w_terminal = terminal_scale * max(D, 0), where D is the fixed point of
    index_gap() at the observed state (see choose_actions).
    """

    def __init__(
        self,
        G,
        budget,
        alpha_fair,
        horizon: int = 5,
        sweeps: int = 6,
        future_control: bool = True,
        gamma_plan=None,
        commit_batches: int = 1,
        terminal: str = "none",
        terminal_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__(G, budget=budget, alpha_fair=alpha_fair, **kwargs)
        if int(horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon!r}")
        if int(sweeps) < 0:
            raise ValueError(f"sweeps must be >= 0, got {sweeps!r}")
        if int(commit_batches) < 1:
            raise ValueError(f"commit_batches must be >= 1, got {commit_batches!r}")
        if terminal not in TERMINAL_MODES:
            raise ValueError(f"terminal must be one of {TERMINAL_MODES}, got {terminal!r}")
        if not (math.isfinite(float(terminal_scale)) and float(terminal_scale) >= 0.0):
            raise ValueError(f"terminal_scale must be finite and >= 0, got {terminal_scale!r}")
        if terminal == "none" and float(terminal_scale) != 1.0:
            raise ValueError("terminal_scale only applies with terminal='index_gap'")
        self.horizon = int(horizon)
        self.sweeps = int(sweeps)
        self.future_control = bool(future_control)
        self.gamma_plan = float(self.gamma if gamma_plan is None else gamma_plan)
        if not self.gamma_plan > 0.0:
            raise ValueError(f"gamma_plan must be > 0, got {self.gamma_plan!r}")
        self.commit_batches = int(commit_batches)
        self.terminal = terminal
        self.terminal_scale = float(terminal_scale)

    def choose_actions(self, state: dict, rng: np.random.Generator = None) -> dict:
        ga = self._ga
        p_plus_hat, p_minus_hat, q_hat = self.posterior_means()
        pp = ga.edge_vec(p_plus_hat)
        pm = ga.edge_vec(p_minus_hat)
        qv = ga.node_vec(q_hat)
        s = ga.node_vec(state)

        if not self.group_u_avg:
            self.group_u_avg = self._group_active_fraction(state)
            self.group_round_count = {g: 1 for g in self.group_sizes}
        w = group_welfare_weights(
            self.group_sizes, self.group_u_avg, self.alpha_fair, self.u_floor,
            welfare=self.welfare,
        )
        w_arr = np.array([w[self.group_of[v]] for v in self.nodes])

        w_terminal = None
        if self.terminal == "index_gap":
            # Terminal value from the per-node index-gap recursion, evaluated at the
            # observed state (field mode "current") with the budget price of that state.
            p01_s, p10_s = _field_probs(ga, s, pp, pm, qv)
            lam_t = solve_lambda_closed_form(
                s, p01_s, p10_s, w_arr, self.budget, self.gamma, _C_COST, _M_COST,
                return_indices=True,
            )[0]
            D_gap = index_gap(w_arr, p01_s, p10_s, lam_t, self.gamma, _C_COST, _M_COST)
            w_terminal = self.terminal_scale * np.maximum(D_gap, 0.0)

        H, n = self.horizon, ga.n
        C = np.zeros((H, n))
        M = np.zeros((H, n))
        for k in range(self.sweeps):
            X, A, D = forward(ga, s, C, M, pp, pm, qv)
            _, gC, gM, _lam = objective_and_grads(
                ga, X, A, D, C, M, pp, pm, qv, w_arr, self.gamma_plan, w_terminal
            )
            Cbar = np.zeros((H, n))
            Mbar = np.zeros((H, n))
            steps = range(H) if self.future_control else (0,)
            for t in steps:
                Cbar[t], Mbar[t] = _linear_maximisation(gC[t], gM[t], X[t], self.budget)
            step = 2.0 / (k + 2)
            C = (1.0 - step) * C + step * Cbar
            M = (1.0 - step) * M + step * Mbar

        # Commit round 0 as integral actions, in commit_batches stages.
        is_active = s > 0.5
        cost0 = np.where(is_active, _M_COST, _C_COST)
        selected = np.zeros(n, dtype=bool)
        spend = 0.0
        B = self.commit_batches
        for j in range(1, B + 1):
            X, A, D = forward(ga, s, C, M, pp, pm, qv)
            _, gC, gM, _lam = objective_and_grads(
                ga, X, A, D, C, M, pp, pm, qv, w_arr, self.gamma_plan, w_terminal
            )
            ratio = np.where(is_active, gM[0] / _M_COST, gC[0] / _C_COST)
            cand = np.nonzero((~selected) & (ratio > 0.0))[0]
            order = cand[np.argsort(-ratio[cand], kind="stable")]
            stage_new = np.zeros(n, dtype=bool)
            spend = _commit_stage(order, cost0, stage_new, spend, self.budget, stop_at=_stage_stop(self.budget, j, B))
            selected |= stage_new
            C[0, stage_new & ~is_active] = 1.0
            M[0, stage_new & is_active] = 1.0

        assert spend <= self.budget + 1e-9, "CostatePolicy budget invariant violated"

        actions: dict = {}
        spend_by_group = {g: 0.0 for g in self.group_sizes}
        for i, v in enumerate(self.nodes):
            if selected[i]:
                actions[v] = Action.MAINTAIN if is_active[i] else Action.CONVERT
                spend_by_group[self.group_of[v]] += float(cost0[i])
            else:
                actions[v] = Action.NONE

        self.budget_usage_log.append(float(spend))
        self.group_spend_log.append(spend_by_group)
        self.lambda_star_log.append(0.0)
        return actions
