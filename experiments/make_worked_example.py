#!/usr/bin/env python3
"""Worked example of one MF-BWI-Fair run on a 10-node, two-group toy graph.

Runs the policy manually for 3 rounds, records per round the closed-form
Lagrangian indices, lambda*, the chosen actions, the fill-pass additions and the
welfare weights, and writes:
  experiments/results_multigraph/diagnostics/worked_example.json
  paper/tcs/figures/worked_example.pdf (vector) and .png (200 dpi)
and prints a plain-text summary.

Run from the repo root:  python3 experiments/make_worked_example.py
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from im_lab import closed_form_index, mf_bwi_fair  # noqa: E402
from im_lab.actions import ACTION_COST, Action  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.simulator import simulate_step, true_params_from_graph  # noqa: E402

# ----------------------------------------------------------------------------
# Toy instance
# ----------------------------------------------------------------------------
N_NODES = 10
GROUP = {v: (0 if v <= 5 else 1) for v in range(N_NODES)}
# 14 undirected edges: dense-ish cluster on 0-5, sparser cluster on 6-9, and
# two bridges (2-7, 5-6). Every undirected edge becomes two arcs.
UNDIRECTED = [
    (0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (3, 5),  # group 0
    (6, 7), (7, 8), (8, 9), (6, 9),                                  # group 1
    (2, 7), (5, 6),                                                  # bridges
]
P_PLUS = 0.3
Q = 0.15
TRUE_BETA = 0.3
INIT_ACTIVE = (0, 1, 7)
BUDGET = 7
ALPHA_FAIR = 0.0
T_ROUNDS = 3
SEED_START = 3
SEED_MAX = 200

POS = {  # hand-set layout, group 0 left, group 1 right (spaced so labels do not collide)
    0: (-2.0, 1.35), 1: (-2.0, 0.0), 2: (-1.0, 0.6), 3: (-1.8, -1.2),
    4: (-0.6, -1.0), 5: (-0.1, -0.3),
    6: (0.7, 0.2), 7: (1.5, 1.3), 8: (1.9, -0.5), 9: (1.1, -1.2),
}

OUT_JSON = os.path.join(REPO, "experiments", "results_multigraph", "diagnostics", "worked_example.json")
OUT_PDF = os.path.join(REPO, "paper", "tcs", "figures", "worked_example.pdf")
OUT_PNG = os.path.join(REPO, "paper", "tcs", "figures", "worked_example.png")

COL_CONVERT = "#1b9e77"
COL_MAINTAIN = "#377eb8"
COL_DARK = "#333333"


def build_graph() -> nx.DiGraph:
    G = nx.DiGraph()
    for v in range(N_NODES):
        G.add_node(v, group=GROUP[v], q=Q)
    for u, v in UNDIRECTED:
        G.add_edge(u, v, p_plus=P_PLUS)
        G.add_edge(v, u, p_plus=P_PLUS)
    assert nx.is_connected(G.to_undirected())
    return G


# ----------------------------------------------------------------------------
# Instrumentation: capture solver output and welfare weights inside choose_actions
# ----------------------------------------------------------------------------
CAPTURE: dict = {}
_orig_solve = closed_form_index.solve_lambda_closed_form
_orig_weights = mf_bwi_fair.group_welfare_weights


def _solve_wrapper(*args, **kwargs):
    out = _orig_solve(*args, **kwargs)
    CAPTURE["solve"] = out
    return out


def _weights_wrapper(*args, **kwargs):
    out = _orig_weights(*args, **kwargs)
    CAPTURE["weights"] = dict(out)
    return out


closed_form_index.solve_lambda_closed_form = _solve_wrapper
mf_bwi_fair.group_welfare_weights = _weights_wrapper


# ----------------------------------------------------------------------------
# Episode
# ----------------------------------------------------------------------------
def run_episode(G: nx.DiGraph, seed: int) -> list:
    nodes = list(G.nodes())
    rng = np.random.default_rng(seed)
    p_plus_true, q_true = true_params_from_graph(G)
    policy = MFBWIFair(G, budget=BUDGET, alpha_fair=ALPHA_FAIR)
    state = {v: (v in INIT_ACTIVE) for v in nodes}
    rounds = []
    for t in range(1, T_ROUNDS + 1):
        CAPTURE.clear()
        actions = policy.choose_actions(state, rng)
        lam_star, solver_paid, _cost, _gap, _cost_if_paid, index_arr = CAPTURE["solve"]
        solver_paid = np.asarray(solver_paid, dtype=bool).copy()
        weights = CAPTURE["weights"]
        reach_used = {g: float(policy.group_u_avg[g]) for g in sorted(policy.group_u_avg)}

        new_state, obs = simulate_step(G, state, p_plus_true, q_true, TRUE_BETA, actions, rng)
        policy.observe(obs)
        policy.update_group_reach(new_state)

        fill_nodes = [v for i, v in enumerate(nodes)
                      if actions[v] != Action.NONE and not solver_paid[i]]
        spent = sum(ACTION_COST[a] for a in actions.values())
        rounds.append({
            "round": t,
            "state_before": {str(v): int(state[v]) for v in nodes},
            "index": {str(v): (round(float(index_arr[i]), 3) if np.isfinite(index_arr[i]) else None)
                      for i, v in enumerate(nodes)},
            "lambda_star": round(float(lam_star), 6),
            "solver_paid": [v for i, v in enumerate(nodes) if solver_paid[i]],
            "actions": {str(v): actions[v].value for v in nodes},
            "fill_pass_nodes": fill_nodes,
            "group_weights": {str(g): round(float(w), 6) for g, w in sorted(weights.items())},
            "group_reach_used": {str(g): round(r, 6) for g, r in reach_used.items()},
            "state_after": {str(v): int(new_state[v]) for v in nodes},
            "newly_active": [v for v in nodes if not state[v] and new_state[v]],
            "deactivated": [v for v in nodes if state[v] and not new_state[v]],
            "budget": BUDGET,
            "budget_spent": int(spent),
            # internal (not serialized): used for drawing
            "_state_before": dict(state),
            "_state_after": dict(new_state),
            "_actions": dict(actions),
            "_index": np.array(index_arr, dtype=float),
            "_fill": set(fill_nodes),
            "_weights": weights,
        })
        state = new_state
    return rounds


def satisfies_criteria(rounds: list) -> bool:
    converted_minority = any(
        a == Action.CONVERT and GROUP[v] == 1
        for r in rounds for v, a in r["_actions"].items()
    )
    maintained = any(a == Action.MAINTAIN for r in rounds for a in r["_actions"].values())
    deactivated = any(r["deactivated"] for r in rounds)
    return converted_minority and maintained and deactivated


def satisfies_criteria_relaxed(rounds: list) -> bool:
    """Fallback: CONVERT to minority and at least one MAINTAIN (no deactivation)."""
    converted_minority = any(
        a == Action.CONVERT and GROUP[v] == 1
        for r in rounds for v, a in r["_actions"].items()
    )
    maintained = any(a == Action.MAINTAIN for r in rounds for a in r["_actions"].values())
    return converted_minority and maintained


def choose_seed(G: nx.DiGraph):
    """First seed in [SEED_START, SEED_MAX) meeting all three criteria; if none,
    the first seed meeting the relaxed criteria (no deactivation requirement)."""
    for seed in range(SEED_START, SEED_MAX):
        rounds = run_episode(G, seed)
        if satisfies_criteria(rounds):
            return seed, rounds, "all three criteria"
    for seed in range(SEED_START, SEED_MAX):
        rounds = run_episode(G, seed)
        if satisfies_criteria_relaxed(rounds):
            return seed, rounds, "relaxed (no deactivation requirement)"
    raise RuntimeError("no seed in range satisfied the example criteria")


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def _fmt_idx(x):
    return f"{x:.2f}" if np.isfinite(x) else "-inf"


def _names(nodes):
    return "[" + ", ".join(str(v) for v in nodes) + "]" if nodes else "[]"


def print_summary(seed: int, rounds: list, G: nx.DiGraph, criteria: str) -> None:
    nodes = list(G.nodes())
    print(f"Seed used: {seed}  (criteria met: {criteria}; budget B={BUDGET}, "
          f"alpha_fair={ALPHA_FAIR}, p_plus={P_PLUS}, q={Q}, beta={TRUE_BETA}, "
          f"init active={list(INIT_ACTIVE)})")
    print()
    for r in rounds:
        before = [v for v in nodes if r["_state_before"][v]]
        after = [v for v in nodes if r["_state_after"][v]]
        acts = r["_actions"]
        converts = [v for v in nodes if acts[v] == Action.CONVERT]
        maints = [v for v in nodes if acts[v] == Action.MAINTAIN]
        print(f"=== Round {r['round']} ===")
        print(f"  state before: active {_names(before)}  "
              f"(group 0: {sum(1 for v in before if GROUP[v]==0)}/6, "
              f"group 1: {sum(1 for v in before if GROUP[v]==1)}/4)")
        idx_str = ", ".join(f"{v}:{_fmt_idx(r['_index'][i])}" for i, v in enumerate(nodes))
        print(f"  closed-form index: {idx_str}")
        print(f"  lambda* = {r['lambda_star']:.4f}")
        print(f"  welfare weights: w_group0 = {r['_weights'][0]:.4f} "
              f"(u_0 = {r['group_reach_used']['0']:.4f}), "
              f"w_group1 = {r['_weights'][1]:.4f} (u_1 = {r['group_reach_used']['1']:.4f})")
        print(f"  actions: CONVERT {_names(converts)}, MAINTAIN {_names(maints)}, "
              f"NONE on {len(nodes) - len(converts) - len(maints)} nodes")
        print(f"  solver matching paid: {_names(r['solver_paid'])}")
        fill_desc = ", ".join(f"{a.value} {v}" for v in nodes
                              for a in [acts[v]] if v in r["_fill"])
        print(f"  fill-pass actions: {fill_desc if fill_desc else 'none'}")
        print(f"  budget spent: {r['budget_spent']}/{BUDGET}")
        print(f"  outcome: newly active {_names(r['newly_active'])}, "
              f"deactivated {_names(r['deactivated'])}")
        print(f"  state after: active {_names(after)} ({len(after)}/{len(nodes)})")
        print()


def draw(G: nx.DiGraph, rounds: list, path_pdf: str, path_png: str) -> None:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 8
    fig, axes = plt.subplots(1, T_ROUNDS, figsize=(7.0, 2.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.25, wspace=0.08)
    node_s, ring_s = 120, 280

    for ax, r in zip(axes, rounds):
        ax.set_xlim(-2.6, 2.85)
        ax.set_ylim(-1.75, 1.75)
        ax.set_aspect("equal")
        ax.axis("off")
        for u, v in UNDIRECTED:
            ax.plot([POS[u][0], POS[v][0]], [POS[u][1], POS[v][1]],
                    color="#cfcfcf", lw=0.7, zorder=1, clip_on=False)
        for v in G.nodes():
            x, y = POS[v]
            shape = "o" if GROUP[v] == 0 else "s"
            act = r["_actions"][v]
            dark = bool(r["_state_before"][v])
            if act != Action.NONE:
                col = COL_CONVERT if act == Action.CONVERT else COL_MAINTAIN
                ax.scatter([x], [y], s=ring_s, marker=shape, facecolors="none",
                           edgecolors=col, linewidths=2.5,
                           linestyles="--" if v in r["_fill"] else "-",
                           zorder=2, clip_on=False)
            ax.scatter([x], [y], s=node_s, marker=shape,
                       facecolors=COL_DARK if dark else "white",
                       edgecolors=COL_DARK, linewidths=0.8, zorder=3, clip_on=False)
            ax.text(x, y, str(v), ha="center", va="center", fontsize=6.5, zorder=4,
                    color="white" if dark else "black", clip_on=False)
            idx = r["_index"][v]
            label = f"{idx:.2f}" if np.isfinite(idx) else "−∞"
            ax.annotate(label, (x, y), xytext=(9, -10), textcoords="offset points",
                        ha="left", va="center", fontsize=7.5, zorder=5, clip_on=False,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
            if r["_state_after"][v] and not r["_state_before"][v]:
                ax.annotate("+", (x, y), xytext=(-2, 11), textcoords="offset points",
                            fontsize=10, fontweight="bold", ha="center", va="center",
                            zorder=6, clip_on=False)
            elif r["_state_before"][v] and not r["_state_after"][v]:
                ax.annotate("−", (x, y), xytext=(-2, 11), textcoords="offset points",
                            fontsize=10, fontweight="bold", ha="center", va="center",
                            zorder=6, clip_on=False)
        w = r["_weights"]
        ax.set_title(f"Round {r['round']}: λ* = {r['lambda_star']:.2f}, "
                     f"spent {r['budget_spent']}/{BUDGET}\n"
                     f"w₀ = {w[0]:.2f}, w₁ = {w[1]:.2f}", fontsize=8.5, linespacing=1.3)

    handles = [
        Line2D([], [], ls="none", marker="o", mfc=COL_DARK, mec=COL_DARK, ms=6, label="active before round"),
        Line2D([], [], ls="none", marker="o", mfc="white", mec=COL_DARK, ms=6, label="inactive before round"),
        Line2D([], [], ls="none", marker="o", mfc="none", mec="black", ms=6, label="group 0 (circle)"),
        Line2D([], [], ls="none", marker="s", mfc="none", mec="black", ms=6, label="group 1 (square)"),
        Line2D([], [], ls="none", marker="o", mfc="none", mec=COL_CONVERT, mew=2, ms=8,
               label="CONVERT (cost 5)"),
        Line2D([], [], ls="none", marker="o", mfc="none", mec=COL_MAINTAIN, mew=2, ms=8,
               label="MAINTAIN (cost 1)"),
        Line2D([], [], ls="--", marker="o", mfc="none", mec="black", mew=1.5, ms=8,
               label="dashed = fill pass"),
        Line2D([], [], ls="none", marker="$+$", color="black", ms=7, label="newly active"),
        Line2D([], [], ls="none", marker="$-$", color="black", ms=7, label="deactivated"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handletextpad=0.3)
    fig.text(0.5, 0.19, "numbers: closed-form index of each node", ha="center", fontsize=7.5)

    os.makedirs(os.path.dirname(path_pdf), exist_ok=True)
    fig.savefig(path_pdf)
    fig.savefig(path_png, dpi=200)
    plt.close(fig)


def write_json(seed: int, G: nx.DiGraph, rounds: list, path: str) -> None:
    public = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rounds]
    for r in public:
        r["fill_pass_nodes"] = list(r["fill_pass_nodes"])
    payload = {
        "description": "Worked example of one MF-BWI-Fair run on a 10-node two-group toy graph.",
        "seed": seed,
        "graph": {
            "nodes": {str(v): GROUP[v] for v in G.nodes()},
            "undirected_edges": [list(e) for e in UNDIRECTED],
            "p_plus": P_PLUS, "q": Q, "true_beta": TRUE_BETA,
        },
        "init_active": list(INIT_ACTIVE),
        "budget": BUDGET,
        "alpha_fair": ALPHA_FAIR,
        "rounds": public,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    G = build_graph()
    seed, rounds, criteria = choose_seed(G)
    print_summary(seed, rounds, G, criteria)
    write_json(seed, G, rounds, OUT_JSON)
    draw(G, rounds, OUT_PDF, OUT_PNG)
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
