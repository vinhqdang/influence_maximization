#!/usr/bin/env python3
"""Recomputes the bounded-backfire certificate of E2 at every decision of part N (replicate 0), post hoc.

The stored log (N/certificate_decisions.csv) used a condition that is stronger than the proposition: the square of
the largest ratio rho = r/p+ at every node with an in-arc, whatever the terminal weight. Here the condition is the
one of the proposition: (1 - q_j) rho_(1) rho_(2) <= 1 for every j with omega_j > 0, rho_(1) >= rho_(2) the two
largest ratios over the in-arcs of j (rho_(2) = 1 if there is one in-arc). The runs of E2 are repeated with the
same seeds and must reproduce the stored spreads.
Output: experiments/results_revision/e2_neutral/N/certificate_exact.csv
Run: python3 experiments/run_e2_certificate.py
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import run_e2_neutral as R

OUT = os.path.join(R.BASE, "N")


def two_largest(dst, val, n):
    """Largest and second largest val per node (1 where missing)."""
    top = np.ones((n, 2))
    order = np.lexsort((-val, dst))
    d, v = dst[order], val[order]
    first = np.r_[True, d[1:] != d[:-1]] if len(d) else np.zeros(0, bool)
    top[d[first], 0] = v[first]
    second = np.r_[False, first[:-1]] & ~first
    top[d[second], 1] = v[second]
    return top[:, 0], top[:, 1]


def job(a):
    name, beta_s, trial = a
    cfg = R.S.TARGETS[name]["cfg"]
    beta = float(beta_s)
    G = R.S._graph(name)[0].copy()
    seed = R.MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    R.MC._assign_params(G, cfg, q_range=(cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q), trial_seed=seed)
    key = f"N|{name}|{beta!r}|{trial}"
    H, arc_idx, node_idx = R.replicate_graph(G, key, 0)
    p, q = R.true_params_from_graph(H)
    T = cfg.T + 1
    draws = R.Draws(*R.env_arrays(key, T, G.number_of_edges(), G.number_of_nodes()), arc_idx, node_idx)
    make, learn = R.EB.factory("e2", H, cfg, beta, p, q, n_decisions=T)
    pol = make()
    rows = []
    orig = pol._omega_finite

    def hook(ga, s, w, pp, pm, qv, rounds_left):
        om = orig(ga, s, w, pp, pm, qv, rounds_left)
        pos = pp > 0
        assert not np.any(pm[~pos] > 0)
        rho = (pp[pos] + pm[pos] - pp[pos] * pm[pos]) / pp[pos]
        r1, r2 = two_largest(ga.dst[pos], rho, ga.n)
        act = om > 0
        m = float(np.max((1 - qv[act]) * r1[act] * r2[act], initial=0.0))
        rows.append(dict(graph=name, beta=beta, trial=trial, decision=len(rows) + 1, n_omega_pos=int(act.sum()),
                         ok=m <= 1.0, max_value=m, ok_square_all=bool(np.max((1 - qv) * r1 * r1) <= 1.0)))
        return om

    pol._omega_finite = hook
    traj = R.run_loop(H, pol, learn, beta, p, q, draws, R.plan_rng(key, "e2", 0, 0), T)
    return rows, dict(graph=name, beta=beta, trial=trial, spread=R.MC.time_avg_spread(traj))


if __name__ == "__main__":
    jobs = [(g, b, t) for g in R.AG.GRAPH_ORDER for b in R.N_BETAS for t in R.N_TRIALS]
    with Pool(4) as pool:
        res = pool.map(job, jobs, chunksize=1)
    c = pd.DataFrame([r for x, _ in res for r in x])
    s = pd.DataFrame([y for _, y in res])
    old = pd.read_csv(os.path.join(OUT, "jobs.csv"), float_precision="round_trip")
    old = old[(old.algorithm == "e2") & (old.replicate == 0)][["graph", "beta", "trial", "time_avg_spread"]]
    m = s.merge(old, on=["graph", "beta", "trial"], validate="one_to_one")
    assert len(m) == 304 and (m.spread == m.time_avg_spread).all(), "stored spreads not reproduced"
    lg = pd.read_csv(os.path.join(OUT, "certificate_decisions.csv")).merge(c, on=["graph", "beta", "trial", "decision"])
    assert len(lg) == len(c)
    print("304 stored spreads reproduced; stored flags reproduced:", (lg.ok_x == lg.ok_square_all).mean())
    c.to_csv(os.path.join(OUT, "certificate_exact.csv"), index=False)
    print(c.groupby("beta")[["ok", "ok_square_all"]].mean())
    print(c[c.decision == 31].groupby("beta")[["ok", "n_omega_pos"]].mean())
    print(c[(c.decision > 2) & (c.decision < 31)].groupby("beta").ok.mean())
