"""Isoelastic (CES) welfare reweighting shared by MF-BWI-Fair.

Replaces the old per-group budget-floor heuristic with the objective form of:

    Rahmattalabi, A., Vayanos, P., Fulginiti, A., Rice, E., Wilder, B., Yadav, A.,
    & Tambe, M. (2021). "Fair Influence Maximization: A Welfare Optimization
    Approach." AAAI 2021.

Let x_g = N_g * u_g be the expected number of reached nodes in group g, where
N_g is the group size and u_g in (0, 1] is its reach FRACTION. Rahmattalabi et al.
maximize the population-weighted isoelastic welfare

    W_alpha = sum_g N_g * u_g^alpha / alpha     (alpha != 0)
    W_alpha = sum_g N_g * log(u_g)              (alpha == 0)

Its per-node marginal value is the derivative with respect to the reach of ONE
more node in group g, i.e. with respect to x_g:

    dW/dx_g = u_g^(alpha - 1)                   (alpha != 0)
    dW/dx_g = 1 / u_g                           (alpha == 0)

This is the reward weight w_g used by MF-BWI-Fair: each active node in group g
earns w_g inside the Lagrangian MDP (im_lab/lagrangian_index.py), so the weight is
independent of N_g. Note that an earlier version of this code took the derivative
with respect to the reach FRACTION u_g, giving N_g * u_g^(alpha - 1). That is a
derivation error (the factor N_g appears only because x_g = N_g * u_g), not a
property of Rahmattalabi et al.'s objective; it spuriously down-weighted small
groups. The code previously run with the unweighted setting computed exactly
u_g^(alpha - 1), which is the correct per-node marginal of their objective.

welfare="group_egalitarian" uses the group-counted objective instead, with each
group counted once regardless of size:

    W_alpha = sum_g u_g^alpha / alpha           (alpha != 0; log for alpha == 0)

whose per-node marginal is dW/dx_g = u_g^(alpha - 1) / N_g (and 1 / (N_g u_g) at
alpha == 0), i.e. the Rahmattalabi weight divided by N_g.

alpha_fair is the inequality-aversion exponent: 1 gives weights that depend only
on group size (no reach-dependence, i.e. utilitarian), 0 gives proportional
fairness, and more negative values approach leximin, favouring the currently
worst-off group.

u_g is epsilon-floored at u_floor to avoid the singularities at u_g = 0. It is
the time-averaged realized reach fraction tracked by MFBWIFair.update_group_reach.
"""

from __future__ import annotations

WELFARE_FORMS = ("rahmattalabi", "group_egalitarian")


def group_welfare_weights(
    group_sizes: dict,
    u_g: dict,
    alpha_fair: float,
    u_floor: float = 1e-3,
    welfare: str = "rahmattalabi",
) -> dict:
    """Per-node marginal welfare weight w_g for each group g (see module docstring).

    group_sizes: group id -> N_g.
    u_g: group id -> time-averaged realized reach fraction (missing groups are
        treated as u_floor).
    alpha_fair: isoelastic inequality-aversion exponent.
    welfare: "rahmattalabi" (default) gives w_g = u_g^(alpha-1) (or 1/u_g);
        "group_egalitarian" gives w_g divided by N_g.
    """
    if welfare not in WELFARE_FORMS:
        raise ValueError(f"welfare must be one of {WELFARE_FORMS}, got {welfare!r}")
    weights: dict = {}
    for g, size in group_sizes.items():
        u = max(u_g.get(g, u_floor), u_floor)
        if alpha_fair == 0.0:
            w = 1.0 / u
        else:
            w = u ** (alpha_fair - 1.0)
        if welfare == "group_egalitarian":
            w = w / size
        weights[g] = w
    return weights
