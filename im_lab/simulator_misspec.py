"""Misspecified variants of the diffusion simulator (im_lab/simulator.py), used only by
the revision experiments (experiments/run_revision_misspec.py). simulator.py itself is
not modified.

Variants of the TRUE dynamics (the controllers are not told about them):

  "none"   identical to simulator.simulate_step (same rng draw order); used to check
           that the wrapper reproduces the base model exactly.

  "lapse"  duration-dependent lapse. An active node that has been active for tau
           consecutive rounds (tau >= 1 counts the current round) lapses with
           probability min(0.9, q[v] * (1 + tau / 5)) in place of q[v]. The lapse
           trial is still recorded as a 'q' observation.

  "dose"   dose-dependent backfire. The backfire trial on edge (u, v) (u active,
           v active and not MAINTAINed) succeeds with probability
           beta * p_plus[u, v] * 1.5 if v has >= 3 active in-neighbours at the start of
           the round, and beta * p_plus[u, v] * 0.5 otherwise (capped at 1).

Everything else (positive trials, rescue, CONVERT/MAINTAIN semantics, observation
format) is exactly as in simulator.simulate_step.

Durations: MisspecStepper keeps tau_v = number of consecutive rounds v has been active,
including the current one (0 for inactive nodes). Nodes active in the initial state
start at tau = 1.
"""

from __future__ import annotations

import networkx as nx

from .actions import Action

VARIANTS = ("none", "lapse", "dose")
LAPSE_CAP = 0.9
LAPSE_SLOPE = 1.0 / 5.0
DOSE_HIGH_MULT = 1.5
DOSE_LOW_MULT = 0.5
DOSE_THRESHOLD = 3


def initial_durations(init_state: dict) -> dict:
    return {v: (1 if init_state[v] else 0) for v in init_state}


def simulate_step_misspec(
    G: nx.DiGraph,
    state: dict,
    p_plus: dict,
    q: dict,
    beta: float,
    actions: dict,
    rng,
    *,
    variant: str = "none",
    durations: dict | None = None,
):
    """One round of the misspecified dynamics. Returns (new_state, observations,
    new_durations). See the module docstring for the variants."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "lapse" and durations is None:
        raise ValueError("variant 'lapse' needs the per-node durations")

    new_state: dict = {}
    observations: list = []
    for v in G.nodes():
        act = actions.get(v, Action.NONE)
        active = state[v]

        if not active:
            if act == Action.CONVERT:
                new_state[v] = True
                continue
            pos_success = False
            for u in G.predecessors(v):
                if not state[u]:
                    continue
                success = bool(rng.random() < p_plus[(u, v)])
                observations.append({"param": "p_plus", "u": u, "v": v, "success": success})
                if success:
                    pos_success = True
            new_state[v] = pos_success
        else:
            if act == Action.MAINTAIN:
                new_state[v] = True
                continue
            q_eff = float(q[v])
            if variant == "lapse":
                tau = durations[v]
                q_eff = min(LAPSE_CAP, q_eff * (1.0 + LAPSE_SLOPE * tau))
            recovered = bool(rng.random() < q_eff)
            observations.append({"param": "q", "u": None, "v": v, "success": recovered})
            deactivated_by_natural = recovered

            n_active_in = 0
            if variant == "dose":
                n_active_in = sum(1 for u in G.predecessors(v) if state[u])
                mult = DOSE_HIGH_MULT if n_active_in >= DOSE_THRESHOLD else DOSE_LOW_MULT

            pos_success = False
            for u in G.predecessors(v):
                if not state[u]:
                    continue
                p = p_plus[(u, v)]
                x = bool(rng.random() < p)
                observations.append({"param": "p_plus", "u": u, "v": v, "success": x})
                if x:
                    pos_success = True
                bf_prob = beta * p
                if variant == "dose":
                    bf_prob = min(1.0, bf_prob * mult)
                y = bool(rng.random() < bf_prob)
                observations.append({"param": "p_minus", "u": u, "v": v, "success": y})
                if y:
                    deactivated_by_natural = True
            new_state[v] = (not deactivated_by_natural) or pos_success

    new_durations = {}
    for v in G.nodes():
        if new_state[v]:
            new_durations[v] = (durations[v] + 1) if (state[v] and durations is not None) else 1
        else:
            new_durations[v] = 0
    return new_state, observations, new_durations


class MisspecStepper:
    """Stateful wrapper around simulate_step_misspec: call it like simulate_step
    (state, actions, rng) -> (new_state, observations). Keeps the durations."""

    def __init__(self, G: nx.DiGraph, p_plus: dict, q: dict, beta: float, variant: str = "none",
                 init_state: dict | None = None):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.G = G
        self.p_plus = p_plus
        self.q = q
        self.beta = float(beta)
        self.variant = variant
        init = init_state if init_state is not None else {v: False for v in G.nodes()}
        self.durations = initial_durations(init)

    def __call__(self, state: dict, actions: dict, rng):
        new_state, obs, self.durations = simulate_step_misspec(
            self.G, state, self.p_plus, self.q, self.beta, actions, rng,
            variant=self.variant, durations=self.durations,
        )
        return new_state, obs
