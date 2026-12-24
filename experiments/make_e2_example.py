"""Worked example of one round of E2 on a seven-node graph.

Computes every number with im_lab/twostep_policy.py, checks the selected set by enumeration and writes the
TikZ figure paper/ejor/figures/fig_e2_example.tex. The instance was picked by a random search over small graphs
so that both interaction signs and the difference between the two passes are visible.
"""
import itertools
import pathlib
import sys

import networkx as nx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from im_lab.closed_form_index import solve_lambda_closed_form
from im_lab.mf_bwi_fair import _field_probs, _GraphArrays
from im_lab.twostep_policy import (
    _gain_and_candidates, finite_omega, first_round_probs, twostep_objective)

N, P, BETA, Q, GAMMA, B, R = 7, 0.2, 0.8, 0.1, 0.9, 7, 10
C_C, C_M = 5.0, 1.0
EDGES = [(0, 1), (2, 3), (4, 5), (5, 6), (1, 4), (1, 5), (2, 5), (2, 6), (3, 6)]
ACTIVE = {1, 3, 5, 6}
POS = [(0, 0), (1.9, 0.1), (3.8, 0), (5.7, 0.1), (0.9, -1.25), (2.9, -1.3), (4.9, -1.25)]


def solve():
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    for u, v in EDGES:
        G.add_edge(u, v)
        G.add_edge(v, u)
    ga = _GraphArrays(G)
    pp = np.full(len(ga.src), P)
    pm, qv, w = BETA * pp, np.full(N, Q), np.ones(N)
    s = np.array([float(i in ACTIVE) for i in range(N)])
    a, b = _field_probs(ga, s, pp, pm, qv)
    lam = solve_lambda_closed_form(s, a, b, w, B, GAMMA, C_C, C_M, return_indices=True)[0]
    om = finite_omega(w, a, b, lam, GAMMA, C_C, C_M, R)
    cost = np.where(s > 0.5, C_M, C_C)

    def F(Z):
        x1 = first_round_probs(ga, s, np.asarray(Z, bool), pp, pm, qv)
        return twostep_objective(ga, s, x1, pp, pm, qv, w, om, GAMMA)[0]

    def mask(nodes):
        return np.isin(np.arange(N), nodes)

    passes = {}
    for rule in ("ratio", "gain"):
        order, gains = [], []
        while True:
            g = _gain_and_candidates(ga, s, mask(order), pp, pm, qv, w, om, GAMMA)
            gains.append(g)
            ok = ~mask(order) & (g > 0) & (cost <= B - cost[order].sum())
            if not ok.any():
                break
            order.append(int(np.argmax(np.where(ok, g / cost if rule == "ratio" else g, -np.inf))))
        passes[rule] = dict(order=order, gains=gains, F=F(mask(order)), cost=cost[order].sum())
    # one ranking by the initial gains, no recomputation
    g0, static = passes["gain"]["gains"][0], []
    for i in np.argsort(-g0):
        if cost[i] <= B - cost[static].sum():
            static.append(int(i))
    best = max(F(np.array(z, bool)) for z in itertools.product([0, 1], repeat=N) if np.dot(z, cost) <= B)
    return passes, dict(order=static, F=F(mask(static))), F(mask([])), best, om, lam


def panel(x, y, title, gains, selected, prev=None, remaining=None):
    out = [r"\begin{scope}[shift={(%.2f,%.2f)}]" % (x, y),
           r"\node[anchor=west,font=\footnotesize] at (-0.55,1.12) {%s};" % title]
    for u, v in EDGES:
        out.append(r"\draw[gray!70] (%.2f,%.2f)--(%.2f,%.2f);" % (*POS[u], *POS[v]))
    for i, (a, b) in enumerate(POS):
        style = ("act" if i in ACTIVE else "ina") + (",sel" if i in selected else "")
        out.append(r"\node[%s] at (%.2f,%.2f) {$v_%d$};" % (style, a, b, i + 1))
        if i in selected:
            lab = r"\textbf{%s}" % ("maintain" if i in ACTIVE else "convert")
        elif gains is None:
            continue
        else:
            lab = "%.2f" % gains[i]
            if prev is not None and abs(gains[i] - prev[i]) > 5e-4:
                up = gains[i] > prev[i]
                lab = r"\textcolor{%s}{%s\,$%s$}" % ("upc" if up else "dnc", lab, r"\uparrow" if up else r"\downarrow")
            if remaining is not None and (C_M if i in ACTIVE else C_C) > remaining:
                lab = "(%s)" % lab
        out.append(r"\node[font=\scriptsize,anchor=%s] at (%.2f,%.2f) {%s};"
                   % (("south", a, b + 0.25, lab) if b > -1 else ("north", a, b - 0.25, lab)))
    out.append(r"\end{scope}")
    return "\n".join(out)


def main():
    passes, static, F0, best, om, lam = solve()
    gp, rp = passes["gain"], passes["ratio"]
    assert abs(gp["F"] - best) < 1e-9 and gp["F"] > rp["F"] and set(static["order"]) != set(gp["order"])
    name = lambda o: ", ".join("v%d" % (i + 1) for i in o)
    print("lambda %.3f omega" % lam, np.round(om, 2), "F(empty) %.3f best %.3f" % (F0, best))
    for k, d in passes.items():
        print(k, name(d["order"]), "cost", d["cost"], "F %.3f" % d["F"])
        for g in d["gains"]:
            print("   ", np.round(g, 3))
    print("static", name(static["order"]), "F %.3f" % static["F"])
    g = gp["gains"]
    first = gp["order"][0]
    box = r"\node[box] (%s) at (%.2f,3.1) {%s};"
    flow = [
        ("a", 0.55, r"\textbf{Observe}\\state $s$; pooled\\$\hat p^+,\hat p^-,\hat q$"),
        ("b", 3.65, r"\textbf{Value later rounds}\\price $\lambda^B$,\\weights $\omega_v$"),
        ("c", 6.75, r"\textbf{Exact gains}\\$\Delta_v$ of all\\actions, Eq.~(\ref{eq:gain})"),
        ("d", 9.85, r"\textbf{Add one action}\\best $\Delta_v/\mathrm{cost}$\\or best $\Delta_v$"),
        ("e", 12.95, r"\textbf{Compare} $F$\\of the two sets,\\apply the better"),
    ]
    tex = [r"% Written by experiments/make_e2_example.py; do not edit.",
           r"\definecolor{upc}{RGB}{0,114,178}\definecolor{dnc}{RGB}{190,80,0}",
           r"\begin{tikzpicture}[>=Stealth,",
           r"  box/.style={draw,rounded corners=2pt,align=center,font=\scriptsize,minimum width=2.6cm,minimum height=1.2cm,inner sep=2pt},",
           r"  ina/.style={circle,draw,fill=white,font=\scriptsize,inner sep=1pt,minimum size=5mm},",
           r"  act/.style={ina,fill=gray!35},sel/.style={line width=1.4pt,double,double distance=0.8pt}]"]
    tex += [box % f for f in flow]
    tex += [r"\draw[->] (%s)--(%s);" % tuple(p) for p in ("ab", "bc", "cd", "de")]
    tex += [r"\draw[->] (d.north) -- ++(0,0.35) -| node[pos=0.25,above,font=\scriptsize] {repeat until nothing fits the budget, once per rule} (c.north);",
            r"\draw[->] (e.south) -- ++(0,-0.3) -| node[pos=0.25,below,font=\scriptsize] {the network moves by Eq.~(\ref{eq:transition}); next round} (a.south);"]
    tex.append(panel(0, -0.0, r"(a) Gains before any action", g[0], []))
    tex.append(panel(8.1, -0.0, r"(b) After converting $v_%d$, 2 units left" % (first + 1), g[1], [first], g[0], B - C_C))
    tex.append(panel(0, -3.55, r"(c) Gain pass: $F=%.2f$, cost 7, applied" % gp["F"], None, gp["order"]))
    tex.append(panel(8.1, -3.55, r"(d) Ratio pass: $F=%.2f$, cost 4" % rp["F"], None, rp["order"]))
    tex.append(r"\end{tikzpicture}")
    (ROOT / "paper/ejor/figures/fig_e2_example.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
