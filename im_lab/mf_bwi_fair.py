"""MF-BWI-Fair: Mean-Field Belief policy with a Lagrangian multi-action index and
isoelastic-welfare fairness reweighting.

Pipeline per round:
  1. Read current posterior-mean estimates of p_plus, p_minus, q from the Bayesian
     tracker (the algorithm never sees the simulator's hidden true parameters).
  2. Compute the mean-field field f (an approximate marginal P(active) for every
     node) in one of three modes (see below).
  3. Compute each group's current marginal welfare weight w_g from its tracked
     time-averaged realized reach u_g (im_lab/fairness.group_welfare_weights).
  4. Build each node's per-round 2-state (inactive=0/active=1) Lagrangian MDP using
     the field as the frozen exogenous "field" for its neighbours' states, with
     reward r_v(s) = w_g * s, and solve the shared-budget Lagrangian relaxation
     (im_lab/closed_form_index.py by default) for the budget-matching lambda.
  5. Fill any leftover budget (from the matching's discreteness) by a greedy
     tie-break on each node's index (optional, fill_leftover=True).
  6. Execute actions, observe transitions, Bayesian-update, and update each group's
     tracked u_g for next round's w_g computation.

--- Mean-field one-step map (matches the simulator) ---
Exact per-node marginals need joint active-set distributions, which are intractable.
We use the individual-based mean-field approximation: each in-neighbour u of v is
replaced by its marginal activation probability m_u, and neighbours are treated as
independent. With

  A_v(m) = prod_u (1 - p_plus_hat[u,v] m_u)     (no positive trial succeeds)
  D_v(m) = prod_u (1 - p_minus_hat[u,v] m_u)    (no backfire trial succeeds)

the one-step map is

  F(m)_v = 1 - A_v(m) + m_v (1 - q_hat_v) D_v(m) A_v(m).

An inactive node activates iff some positive trial succeeds (1 - A_v). An active
node stays active iff it is not naturally deactivated ((1-q) D) or it is RESCUED by
a successful positive trial from an active in-neighbour (the A-term). The rescue
path is what the simulator implements (im_lab/simulator.py); omitting it understates
the survival of active nodes. The stationary beliefs are the fixed point m = F(m),
computed by Jacobi iteration from the observed state (tol 1e-4, 50 iterations).

The per-node no-action kernel at a field f is
  p01_v = 1 - A_v(f),    p10_v = (1 - (1 - q_hat_v) D_v(f)) A_v(f).

Field modes (choose the field f):
  "current" (default): f = the observed 0/1 state. Since the state is fully
      observed, the kernel is then the exact one-step transition probability of
      every node (given the parameter estimates); the only approximation left is
      that the per-node MDP treats that kernel as stationary. In ablations on the
      main benchmark and the largest real graph this beat both alternatives.
  "transient": f = discount-weighted average of m^(t), t < H, where
      m^(0) = observed state and m^(t+1) = F(m^(t)), with H = ceil(log(0.01) /
      log(gamma)). This starts from the actual observed state, so an active upstream
      neighbour still raises p01 on a DAG. The stationary fixed point would wrongly
      set that probability to zero when the upstream node is expected to recover.
  "stationary": f = the fixed point of F.

--- Index and fairness (unchanged in spirit) ---
Each node's 2-state, 3-action MDP is solved in Lagrangian form (Killian, Perrault,
Tambe, AAMAS 2021) with a closed-form index (im_lab/closed_form_index.py; the
bisection solver in im_lab/lagrangian_index.py is available via solver="bisection").
Group reward weights are the per-node marginals of the isoelastic welfare of
Rahmattalabi et al. (AAAI 2021); see im_lab/fairness.py for the derivation and the
welfare="rahmattalabi" / "group_egalitarian" options.

--- Spillover correction (optional, default off) ---
The per-node reward r_v = w_v * s_v counts only node v's own state. An active node
also changes the next-round activation probability of its out-neighbours. With
spillover = c != 0, the reward weight used by the index is replaced by

  w_eff[v] = max(0, w[v] + c * gamma * sum_{j in out(v)} w[j] * Delta[v,j])

where Delta[v,j] is the change in j's probability of being active next round when v
is active rather than inactive. The other in-neighbours of j are held at their
observed states s, and the posterior means pp (p_plus_hat), pm (p_minus_hat) and qv
(q_hat) are used. Let A' = prod over u != v of (1 - pp[u,j] s_u) and
D' = prod over u != v of (1 - pm[u,j] s_u). Then

  if s_j = 0:  Delta = pp[v,j] A'
  if s_j = 1:  Delta = stay(v active) - stay(v inactive), where
               stay(v active)   = 1 - (1 - (1-q_j) D' (1-pm[v,j])) A' (1-pp[v,j])
               stay(v inactive) = 1 - (1 - (1-q_j) D') A'

Delta can be negative. When s_j = 1 the backfire term can outweigh the rescue term
(large pm relative to pp), so an active v then lowers j's next-round survival. The
correction is first-order: it ignores how j's own change feeds back to its
out-neighbours and it does not change the transition kernels p01/p10. Only the
reward weights passed to the closed-form solver are modified. Default spillover=0.0
leaves the code path untouched.

Mechanism controls (spillover_mode, used only when spillover != 0):
  "exact"    the Delta above (default);
  "positive" Delta clipped at 0 from below, i.e. the harmful backfire effect is ignored;
  "degree"   Delta replaced by the state-independent pp[v,j], a generic out-neighbour
             bonus that ignores the current state.
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np

from . import closed_form_index, lagrangian_index
from .actions import Action, ACTION_COST
from .bayes import BetaBernoulliTracker
from .fairness import group_welfare_weights
from .graphs import group_of_map, group_sizes as graph_group_sizes
from .simulator import simulate_step, true_params_from_graph

FIELD_MODES = ("transient", "stationary", "current")
WELFARE_FORMS = ("rahmattalabi", "group_egalitarian")
SPILLOVER_MODES = ("exact", "positive", "degree")


class _GraphArrays:
    """Node order, node->index map, and edge index arrays (src, dst) for a graph.
    Dict <-> array conversions use this node/edge order consistently."""

    def __init__(self, G: nx.DiGraph):
        self.nodes = list(G.nodes())
        self.index = {v: i for i, v in enumerate(self.nodes)}
        self.n = len(self.nodes)
        self.edges = list(G.edges())
        self.src = np.array([self.index[u] for u, _ in self.edges], dtype=np.intp)
        self.dst = np.array([self.index[v] for _, v in self.edges], dtype=np.intp)

    def edge_vec(self, d: dict) -> np.ndarray:
        return np.array([float(d[e]) for e in self.edges], dtype=float)

    def node_vec(self, d: dict) -> np.ndarray:
        return np.array([float(d[v]) for v in self.nodes], dtype=float)

    def node_dict(self, arr: np.ndarray) -> dict:
        return {v: float(arr[i]) for i, v in enumerate(self.nodes)}


def _products(ga: _GraphArrays, m: np.ndarray, pp: np.ndarray, pm: np.ndarray):
    """A_v(m) and D_v(m) for all nodes at once, via per-destination log-sums."""
    with np.errstate(divide="ignore"):
        log_a = np.log1p(-np.clip(pp * m[ga.src], 0.0, 1.0))
        log_d = np.log1p(-np.clip(pm * m[ga.src], 0.0, 1.0))
        A = np.exp(np.bincount(ga.dst, weights=log_a, minlength=ga.n))
        D = np.exp(np.bincount(ga.dst, weights=log_d, minlength=ga.n))
    return A, D


def _one_step(ga, m, pp, pm, qv):
    """Corrected mean-field map F(m) (see module docstring)."""
    A, D = _products(ga, m, pp, pm)
    return 1.0 - A + m * (1.0 - qv) * D * A


def _stationary(ga, m0, pp, pm, qv, tol, max_iter):
    """Jacobi fixed-point iteration of F from m0, same stopping rule as before."""
    m = m0.copy()
    for _ in range(max_iter):
        new_m = _one_step(ga, m, pp, pm, qv)
        max_diff = float(np.max(np.abs(new_m - m))) if ga.n else 0.0
        m = new_m
        if max_diff < tol:
            break
    return m


def _transient(ga, m0, pp, pm, qv, gamma, horizon):
    """Discount-weighted average of m^(0..H-1) with m^(t+1) = F(m^(t))."""
    m = m0.copy()
    num = np.zeros(ga.n)
    den = 0.0
    for t in range(horizon):
        w = gamma ** t
        num += w * m
        den += w
        m = _one_step(ga, m, pp, pm, qv)
    return num / den


def _default_horizon(gamma: float, weight_tol: float = 0.01) -> int:
    if not 0.0 < gamma < 1.0:
        raise ValueError(f"gamma must be in (0, 1) to derive a horizon, got {gamma!r}")
    return max(1, int(math.ceil(math.log(weight_tol) / math.log(gamma))))


def _field_probs(ga, f, pp, pm, qv):
    """(p01, p10) arrays at field f: p01 = 1 - A(f), p10 = (1 - (1-q)D(f)) A(f)."""
    A, D = _products(ga, f, pp, pm)
    return 1.0 - A, (1.0 - (1.0 - qv) * D) * A


def _spillover_deltas(ga, s, pp, pm, qv, mode="exact"):
    """Per-arc Delta[v,j] for the spillover correction (see module docstring), in
    ga.edges order. s is the observed 0/1 state array; A_j and D_j are the full
    products over all in-neighbours of j at s, and the source v's own factor is
    divided out to give A' and D'.

    mode selects the ablation of the correction:
      "exact"    the Delta defined in the module docstring (may be negative);
      "positive" Delta clipped at 0 from below (backfire effect ignored);
      "degree"   Delta replaced by the constant pp[v,j], independent of the state.
    """
    if mode == "degree":
        return np.array(pp, dtype=float, copy=True)
    if mode not in ("exact", "positive"):
        raise ValueError(f"mode must be one of {SPILLOVER_MODES}, got {mode!r}")
    A_full, D_full = _products(ga, s, pp, pm)
    src, dst = ga.src, ga.dst
    s_src = s[src]
    s_dst = s[dst]
    A_ex = A_full[dst] / np.maximum(1.0 - pp * s_src, 1e-12)
    D_ex = D_full[dst] / np.maximum(1.0 - pm * s_src, 1e-12)
    delta_if_inactive = pp * A_ex  # used where s_j = 0
    X = (1.0 - qv[dst]) * D_ex
    stay_active = 1.0 - (1.0 - X * (1.0 - pm)) * A_ex * (1.0 - pp)
    stay_inactive = 1.0 - (1.0 - X) * A_ex
    delta_if_active = stay_active - stay_inactive  # used where s_j = 1
    delta = np.where(s_dst > 0.5, delta_if_active, delta_if_inactive)
    if mode == "positive":
        delta = np.maximum(delta, 0.0)
    return delta


def _spillover_weights(ga, w_arr, s, pp, pm, qv, gamma, spillover, mode="exact"):
    """w_eff[v] = max(0, w[v] + spillover * gamma * sum_{j in out(v)} w[j] Delta[v,j])."""
    delta = _spillover_deltas(ga, s, pp, pm, qv, mode=mode)
    contrib = np.bincount(ga.src, weights=w_arr[ga.dst] * delta, minlength=ga.n)
    return np.maximum(0.0, w_arr + spillover * gamma * contrib)


def spillover_deltas(
    G: nx.DiGraph, state: dict, p_plus_hat: dict, p_minus_hat: dict, q_hat: dict, mode: str = "exact"
) -> dict:
    """Dict-keyed wrapper around _spillover_deltas: {(v, j): Delta[v,j]} for every arc."""
    ga = _GraphArrays(G)
    d = _spillover_deltas(
        ga, ga.node_vec(state), ga.edge_vec(p_plus_hat), ga.edge_vec(p_minus_hat), ga.node_vec(q_hat),
        mode=mode,
    )
    return {e: float(d[i]) for i, e in enumerate(ga.edges)}


def mean_field_beliefs(
    G: nx.DiGraph,
    state: dict,
    p_plus_hat: dict,
    p_minus_hat: dict,
    q_hat: dict,
    tol: float = 1e-4,
    max_iter: int = 50,
) -> dict:
    """Stationary mean-field beliefs: Jacobi fixed-point iteration of F from the
    observed state, to tolerance tol or max_iter iterations, whichever first."""
    ga = _GraphArrays(G)
    m = _stationary(
        ga, ga.node_vec(state), ga.edge_vec(p_plus_hat), ga.edge_vec(p_minus_hat),
        ga.node_vec(q_hat), tol, max_iter,
    )
    return ga.node_dict(m)


def transient_field(
    G: nx.DiGraph,
    state: dict,
    p_plus_hat: dict,
    p_minus_hat: dict,
    q_hat: dict,
    gamma: float,
    weight_tol: float = 0.01,
    horizon: int | None = None,
) -> dict:
    """Discount-weighted transient field: sum_{t<H} gamma^t m^(t) / sum_{t<H} gamma^t,
    with m^(0) = observed state and m^(t+1) = F(m^(t)). H defaults to
    ceil(log(weight_tol) / log(gamma)) (44 for gamma=0.9)."""
    ga = _GraphArrays(G)
    H = horizon if horizon is not None else _default_horizon(gamma, weight_tol)
    f = _transient(
        ga, ga.node_vec(state), ga.edge_vec(p_plus_hat), ga.edge_vec(p_minus_hat),
        ga.node_vec(q_hat), gamma, H,
    )
    return ga.node_dict(f)


def field_transition_probs(
    G: nx.DiGraph,
    m: dict,
    p_plus_hat: dict,
    p_minus_hat: dict,
    q_hat: dict,
) -> tuple[dict, dict]:
    """Per-node (p01, p10) no-action transition probabilities evaluated at the field m:

      p01(v) = 1 - prod_u (1 - p_plus_hat[u,v] * m_u)                      (activate, from s=0)
      p10(v) = (1 - (1 - q_hat[v]) * prod_u (1 - p_minus_hat[u,v] * m_u))
               * prod_u (1 - p_plus_hat[u,v] * m_u)                        (deactivate, from s=1)

    p10 is the probability that an active node is deactivated next round: it is
    naturally deactivated (recovery or backfire) AND not rescued by a successful
    positive trial. These feed both branches of each node's Lagrangian MDP.
    """
    ga = _GraphArrays(G)
    p01, p10 = _field_probs(
        ga, ga.node_vec(m), ga.edge_vec(p_plus_hat), ga.edge_vec(p_minus_hat),
        ga.node_vec(q_hat),
    )
    return ga.node_dict(p01), ga.node_dict(p10)


class MFBWIFair:
    """Stateful policy + Bayesian tracker for the MF-BWI-Fair algorithm."""

    def __init__(
        self,
        G: nx.DiGraph,
        budget: float,
        alpha_fair: float,
        alpha0: float = 1.0,
        beta0: float = 1.0,
        mf_tol: float = 1e-4,
        mf_max_iter: int = 50,
        gamma: float = 0.9,
        u_floor: float = 1e-3,
        n_bisect_iters: int = 40,
        n_vi_sweeps: int = 200,
        solver: str = "closed_form",
        welfare: str = "rahmattalabi",
        field_mode: str = "current",
        fill_leftover: bool = True,
        spillover: float = 0.0,
        spillover_mode: str = "exact",
    ):
        if solver not in ("closed_form", "bisection"):
            raise ValueError(f"solver must be 'closed_form' or 'bisection', got {solver!r}")
        if field_mode not in FIELD_MODES:
            raise ValueError(f"field_mode must be one of {FIELD_MODES}, got {field_mode!r}")
        if welfare not in WELFARE_FORMS:
            raise ValueError(f"welfare must be one of {WELFARE_FORMS}, got {welfare!r}")
        if not math.isfinite(float(spillover)):
            raise ValueError(f"spillover must be finite, got {spillover!r}")
        if spillover_mode not in SPILLOVER_MODES:
            raise ValueError(f"spillover_mode must be one of {SPILLOVER_MODES}, got {spillover_mode!r}")
        self.spillover_mode = spillover_mode
        self.solver = solver
        self.field_mode = field_mode
        self.welfare = welfare
        self.fill_leftover = fill_leftover
        self.spillover = float(spillover)
        self.G = G
        self.budget = budget
        # alpha_fair is the isoelastic (CES) welfare exponent; see
        # im_lab/fairness.py for its meaning (1 = size-only weighting, 0 =
        # proportional fairness, more negative = more leximin-like).
        self.alpha_fair = alpha_fair
        self.mf_tol = mf_tol
        self.mf_max_iter = mf_max_iter
        self.gamma = gamma
        self.u_floor = u_floor
        self.n_bisect_iters = n_bisect_iters
        self.n_vi_sweeps = n_vi_sweeps

        self.group_of = group_of_map(G)
        self.group_sizes = graph_group_sizes(G)
        self.n = G.number_of_nodes()
        self.nodes = list(G.nodes())
        self._ga = _GraphArrays(G)
        self._transient_horizon = _default_horizon(gamma) if field_mode == "transient" else None
        self.nodes_by_group: dict = {g: [] for g in self.group_sizes}
        for v in self.nodes:
            self.nodes_by_group[self.group_of[v]].append(v)

        self.tracker = BetaBernoulliTracker(alpha0=alpha0, beta0=beta0)
        # Seed the tracker so every edge/node has a posterior even before any trial
        # is observed on it (mean() would lazily default anyway, but this makes the
        # estimate dicts below simple, total dict comprehensions).
        for u, v in G.edges():
            self.tracker._ensure(("p_plus", u, v))
            self.tracker._ensure(("p_minus", u, v))
        for v in G.nodes():
            self.tracker._ensure(("q", v))

        # Per-group time-averaged realized reach fraction u_g, used to compute this
        # round's welfare weight w_g (fairness.group_welfare_weights). Bootstrapped
        # from the actual state on the first choose_actions call, then updated after
        # every round from the realized post-transition state (update_group_reach).
        self.group_u_avg: dict = {}
        self.group_round_count: dict = {g: 0 for g in self.group_sizes}

        # Budget/diagnostics bookkeeping for the runtime invariant checks/tests.
        self.budget_usage_log: list = []
        self.group_spend_log: list = []
        self.lambda_star_log: list = []

    def posterior_means(self) -> tuple[dict, dict, dict]:
        p_plus_hat = {(u, v): self.tracker.mean(("p_plus", u, v)) for u, v in self.G.edges()}
        p_minus_hat = {(u, v): self.tracker.mean(("p_minus", u, v)) for u, v in self.G.edges()}
        q_hat = {v: self.tracker.mean(("q", v)) for v in self.G.nodes()}
        return p_plus_hat, p_minus_hat, q_hat

    def _group_active_fraction(self, state: dict) -> dict:
        frac = {}
        for g, nodes in self.nodes_by_group.items():
            if not nodes:
                frac[g] = 0.0
                continue
            frac[g] = sum(1 for v in nodes if state[v]) / len(nodes)
        return frac

    def update_group_reach(self, state: dict) -> None:
        """Update each group's time-averaged realized reach fraction u_g from a
        realized (actual, not mean-field) state -- called after each round's
        transition, so next round's welfare weight reflects it."""
        frac = self._group_active_fraction(state)
        for g in self.group_sizes:
            c = self.group_round_count.get(g, 0)
            avg = self.group_u_avg.get(g, frac[g])
            self.group_u_avg[g] = (avg * c + frac[g]) / (c + 1)
            self.group_round_count[g] = c + 1

    def choose_actions(self, state: dict, rng: np.random.Generator = None) -> dict:
        ga = self._ga
        p_plus_hat, p_minus_hat, q_hat = self.posterior_means()
        pp = ga.edge_vec(p_plus_hat)
        pm = ga.edge_vec(p_minus_hat)
        qv = ga.node_vec(q_hat)
        m0 = ga.node_vec(state)
        if self.field_mode == "transient":
            field = _transient(ga, m0, pp, pm, qv, self.gamma, self._transient_horizon)
        elif self.field_mode == "stationary":
            field = _stationary(ga, m0, pp, pm, qv, self.mf_tol, self.mf_max_iter)
        else:
            field = m0
        p01_arr, p10_arr = _field_probs(ga, field, pp, pm, qv)

        # Bootstrap u_g, on the very first round, from the actual current state
        # (there is no realized-reach history yet); every later round instead uses
        # the running average maintained by update_group_reach.
        if not self.group_u_avg:
            self.group_u_avg = self._group_active_fraction(state)
            self.group_round_count = {g: 1 for g in self.group_sizes}

        w = group_welfare_weights(
            self.group_sizes, self.group_u_avg, self.alpha_fair, self.u_floor,
            welfare=self.welfare,
        )

        s_arr = np.array([1.0 if state[v] else 0.0 for v in self.nodes])
        w_arr = np.array([w[self.group_of[v]] for v in self.nodes])
        if self.spillover != 0.0:
            w_arr = _spillover_weights(
                ga, w_arr, s_arr, pp, pm, qv, self.gamma, self.spillover, mode=self.spillover_mode
            )

        cost_convert = float(ACTION_COST[Action.CONVERT])
        cost_maintain = float(ACTION_COST[Action.MAINTAIN])
        if self.solver == "closed_form":
            lam_star, action_is_paid, cost_arr, gap_arr, cost_if_paid, index_arr = (
                closed_form_index.solve_lambda_closed_form(
                    s_arr, p01_arr, p10_arr, w_arr, self.budget, self.gamma,
                    cost_convert, cost_maintain, return_indices=True,
                )
            )
            # Fill priority: the closed-form index itself (the highest price at
            # which the node would still act). Among nodes the matching skipped it
            # is the natural ranking, and it is what the O(n log n) sort already
            # produced, so no extra Bellman evaluation is needed.
            fill_key = index_arr
        else:
            lam_star, action_is_paid, cost_arr, gap_arr, cost_if_paid = lagrangian_index.solve_lambda_bisection(
                s_arr, p01_arr, p10_arr, w_arr, self.budget, self.gamma,
                cost_convert, cost_maintain,
                n_bisect_iters=self.n_bisect_iters, n_vi_sweeps=self.n_vi_sweeps,
            )
            fill_key = gap_arr
        action_is_paid = action_is_paid.copy()
        total_spend = float(cost_arr.sum())

        # Tie-break fill: any leftover budget from the matching's discreteness is
        # filled greedily by descending fill_key (closed-form index, or action-value
        # gap at lambda* for the bisection path). Keeps the hard budget invariant
        # without any per-group floor/quota mechanism.
        if self.fill_leftover:
            leftover = self.budget - total_spend
            if leftover > 1e-9:
                not_paid_idx = np.where(~action_is_paid)[0]
                order = sorted(not_paid_idx.tolist(), key=lambda i: fill_key[i], reverse=True)
                for i in order:
                    c = float(cost_if_paid[i])
                    if c <= leftover + 1e-9:
                        action_is_paid[i] = True
                        total_spend += c
                        leftover -= c

        assert total_spend <= self.budget + 1e-9, "MF-BWI-Fair budget invariant violated"

        actions: dict = {}
        spend_by_group = {g: 0.0 for g in self.group_sizes}
        for i, v in enumerate(self.nodes):
            paid = bool(action_is_paid[i])
            if s_arr[i] == 0.0:
                actions[v] = Action.CONVERT if paid else Action.NONE
            else:
                actions[v] = Action.MAINTAIN if paid else Action.NONE
            if paid:
                spend_by_group[self.group_of[v]] += float(cost_if_paid[i])

        self.budget_usage_log.append(total_spend)
        self.group_spend_log.append(spend_by_group)
        self.lambda_star_log.append(float(lam_star))
        return actions

    def observe(self, observations: list) -> None:
        """Beta-Bernoulli posterior update from one round's realized transitions."""
        for obs in observations:
            if obs["param"] == "q":
                key = ("q", obs["v"])
            else:
                key = (obs["param"], obs["u"], obs["v"])
            self.tracker.update(key, obs["success"])

    def group_reach_estimates(self) -> dict:
        """For diagnostics/tests: current per-group time-averaged realized reach
        fraction u_g (the quantity fairness.group_welfare_weights consumes)."""
        return dict(self.group_u_avg)


def run_mf_bwi_fair(
    G: nx.DiGraph,
    true_beta: float,
    T: int,
    budget: float,
    alpha_fair: float,
    init_active=(),
    seed=None,
    **policy_kwargs,
) -> dict:
    """Full end-to-end run: policy + simulator + Bayesian updates, T rounds.

    true_beta and the graph's own 'p_plus'/'q' attributes (via
    simulator.true_params_from_graph) define the hidden ground truth used by the
    simulator; the policy only ever sees posterior means derived from observations.

    Any extra keyword arguments (gamma, u_floor, solver, n_bisect_iters,
    n_vi_sweeps, mf_tol, mf_max_iter, alpha0, beta0, welfare, field_mode,
    fill_leftover, spillover) are forwarded to MFBWIFair's constructor; existing
    callers that only pass the original positional/keyword arguments are unaffected.
    spillover (default 0.0 = off) enables the first-order spillover correction
    described in the module docstring.
    """
    rng = np.random.default_rng(seed)
    p_plus_true, q_true = true_params_from_graph(G)

    policy = MFBWIFair(G, budget=budget, alpha_fair=alpha_fair, **policy_kwargs)
    state = {v: (v in set(init_active)) for v in G.nodes()}

    trajectory = [state]
    actions_history = []
    for _t in range(T):
        actions = policy.choose_actions(state, rng)
        new_state, observations = simulate_step(G, state, p_plus_true, q_true, true_beta, actions, rng)
        policy.observe(observations)
        policy.update_group_reach(new_state)

        trajectory.append(new_state)
        actions_history.append(actions)
        state = new_state

    return {
        "trajectory": trajectory,
        "actions_history": actions_history,
        "budget_usage_log": policy.budget_usage_log,
        "group_spend_log": policy.group_spend_log,
        "lambda_star_log": policy.lambda_star_log,
        "policy": policy,
    }
