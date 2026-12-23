#!/usr/bin/env python3
"""Neutral-tie-breaking comparisons with frozen parameters and common random numbers.

Implements experiments/results_revision/e2_neutral/PROTOCOL.md (binding). Parts:
  N     19 control graphs, betas {0, .15, .3, .5}, trials 100-103 (304 jobs). Replicates id, 0, 1, 2 of
        e2, e2_static, mfs_db (Index+S), mf_db (Index), ci_db (CI), e2_true; replicate 0 of RG16 and RG64
        (true parameters). Certificate log of e2 at replicate 0.
  T     30 controlled topologies of e2_fresh experiment C (600 jobs), replicates id, 0, 1, 2 of e2,
        e2_static, mfs_db. Regression and correlations on replicate means.
  S     regimes hetero_q, wc, hetero_both on er and ws_r0.01, betas {0, .3}, trials 100-105 (72 jobs).
        Replicates 0-2 of e2, e2_true, mfs_db, ci_db; replicate 0 of RG64.
  M     Monte Carlo two-round planner (im_lab/twostep_mc.py) with S in {16, 64, 256} against e2_true, 32 jobs,
        replicate 0. Logs the exact F of the MC set and of E2's set at every visited state.
  FINC  improvement over no intervention for the 360 instances of e2_fresh/F (post hoc, no policy runs).

Frozen instance (every job): parameters are assigned on the ORIGINAL graph with the existing mechanism
(MC._assign_params or run_costate_stress.assign), then a copy carrying node attributes (group, q) and arc
attributes (p_plus) is relabelled. Replicate r in {0,1,2} uses a uniform permutation of the node labels from
SeedSequence([20261227, crc32(job key), r]); replicate id (-1) keeps the original node and arc order.
Environment (common random numbers): arrays P, M [rounds, arcs] and L [rounds, nodes] drawn from
SeedSequence([20261228, crc32(job key)]) before any action; the simulator reads them through the
trial_draws hook of im_lab.simulator.simulate_step, indexed by the ORIGINAL arc and node positions.

Runs (at most 4 worker processes, OMP_NUM_THREADS=1, checkpointed per job):
  python3 experiments/run_e2_neutral.py --smoke N            # smoke outputs in results_revision/_smoke/
  python3 experiments/run_e2_neutral.py FINC
  python3 experiments/run_e2_neutral.py M
  python3 experiments/run_e2_neutral.py T
  python3 experiments/run_e2_neutral.py S
  python3 experiments/run_e2_neutral.py N
  python3 experiments/run_e2_neutral.py analyse               # all analyses from the checkpoints
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multigraph_common as MC  # noqa: E402
import revision_common as RC  # noqa: E402
import run_e2_battery as EB  # noqa: E402  (factory: frozen policy factories)
import run_e2_fresh_topology as FT  # noqa: E402  (graphs, cell analysis, regression: frozen code)
import run_e2_fresh_dp as DPF  # noqa: E402  (instances and exact DP: frozen code)
import run_costate_allgraphs as AG  # noqa: E402
import run_costate_stress as ST  # noqa: E402
import run_revision_baselines as RB  # noqa: E402
import run_spillover_full as S  # noqa: E402
import e2_common as E  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab.baselines.repeated_greedy_vec import _VecGraph  # noqa: E402
from im_lab.simulator import simulate_step, true_params_from_graph  # noqa: E402
from im_lab.twostep_mc import TwoStepMC  # noqa: E402

ROOT_PERM = 20261227
ROOT_ENV = 20261228
ROOT_MC = 20261229
MAX_WORKERS = 4
RG_LOOKAHEAD = 2
RG_SIMS = {"rg16": 16, "rg64": 64}
MC_SAMPLES = (16, 64, 256)
EMAIL = "email_eu_core"
CA = "ca_grqc"
FALLBACK_LIMIT_S = 90 * 60.0

BASE = os.path.join(EXP_DIR, "results_revision", "e2_neutral")
SMOKE = os.path.join(EXP_DIR, "results_revision", "_smoke", "e2_neutral")
F_SRC = os.path.join(EXP_DIR, "results_revision", "e2_fresh", "F", "jobs.csv")

N_BETAS = ("0.0", "0.15", "0.3", "0.5")
N_TRIALS = (100, 101, 102, 103)
N_ALGOS = ["e2", "e2_static", "mfs_db", "mf_db", "ci_db", "e2_true"]
N_REPS = (-1, 0, 1, 2)                      # -1 = id
T_ALGOS = ["e2", "e2_static", "mfs_db"]
S_ALGOS = ["e2", "e2_true", "mfs_db", "ci_db"]
S_REGIMES = ("hetero_q", "wc", "hetero_both")
S_GRAPHS = ("er", "ws_r0.01")
S_BETAS = (0.0, 0.3)
S_TRIALS = (100, 101, 102, 103, 104, 105)
M_GRAPHS = ("main_study_fullbudget", "small_sbm", "real_facebook_686_fullbudget", "ws_r0.01")
M_BETAS = (0.0, 0.3)
M_TRIALS = (100, 101, 102, 103)
SAMPLING = ("rg16", "rg64", "mc16", "mc64", "mc256")
RANK_ONCE = ["e2_static", "mfs_db", "mf_db"]
PRIMARY_N = [("e2", "mfs_db"), ("e2", "e2_static"), ("e2", "ci_db"), ("e2", "rg64")]
SECONDARY_N = [("e2", "mf_db"), ("e2", "rg16"), ("e2_true", "rg64"), ("e2", "e2_true")]
TOST_MARGIN = 1.0
WORKERS = MAX_WORKERS


def out_dir(part: str, smoke: bool) -> str:
    return os.path.join(SMOKE if smoke else BASE, part)


def crc(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def plan_rng(job_key: str, algo: str, rep: int, samples: int = 0) -> np.random.Generator:
    """Planning generator (sampling planners and policy rng argument)."""
    return np.random.default_rng(np.random.SeedSequence([ROOT_MC, crc(f"{job_key}|{algo}"), rep + 1, samples]))


def env_arrays(job_key: str, n_rounds: int, n_arcs: int, n_nodes: int):
    rng = np.random.default_rng(np.random.SeedSequence([ROOT_ENV, crc(job_key)]))
    P = rng.random((n_rounds, n_arcs))
    M = rng.random((n_rounds, n_arcs))
    L = rng.random((n_rounds, n_nodes))
    return P, M, L


class Draws:
    """trial_draws mapping for im_lab.simulator.simulate_step: every key is present; the value is the
    pre-drawn uniform of the current round for the ORIGINAL arc or node position."""

    def __init__(self, P, M, L, arc_idx, node_idx):
        self.P, self.M, self.L = P, M, L
        self.arc_idx, self.node_idx = arc_idx, node_idx
        self.t = 0

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        kind = key[0]
        if kind == "p_plus":
            return self.P[self.t, self.arc_idx[(key[1], key[2])]]
        if kind == "p_minus":
            return self.M[self.t, self.arc_idx[(key[1], key[2])]]
        if kind == "q":
            return self.L[self.t, self.node_idx[key[1]]]
        raise KeyError(key)


def build_relabelled(G0: nx.DiGraph, perm):
    """Copy of G0 (parameters already assigned on G0's labels). perm None: identity, keeping G0's node and
    arc insertion order. Otherwise the node at position i of list(G0.nodes()) gets label perm[i]; nodes are
    inserted in label order and arcs in sorted label order. Returns (H, arc_idx, node_idx, lab) where
    arc_idx maps H-labelled arcs to positions in list(G0.edges()) and node_idx maps H labels to positions in
    list(G0.nodes()); lab maps G0 nodes to H labels."""
    nodes = list(G0.nodes())
    n = len(nodes)
    H = nx.DiGraph()
    H.graph.update(G0.graph)
    if perm is None:
        lab = {v: v for v in nodes}
        for v in nodes:
            H.add_node(v, **dict(G0.nodes[v]))
        for u, v, d in G0.edges(data=True):
            H.add_edge(u, v, **dict(d))
    else:
        lab = {v: int(perm[i]) for i, v in enumerate(nodes)}
        attrs = [None] * n
        for v in nodes:
            attrs[lab[v]] = dict(G0.nodes[v])
        for i in range(n):
            H.add_node(i, **attrs[i])
        arcs = sorted(((lab[u], lab[v], dict(d)) for u, v, d in G0.edges(data=True)), key=lambda a: (a[0], a[1]))
        for a, b, d in arcs:
            H.add_edge(a, b, **d)
    arc_idx = {(lab[u], lab[v]): a for a, (u, v) in enumerate(G0.edges())}
    node_idx = {lab[v]: i for i, v in enumerate(nodes)}
    return H, arc_idx, node_idx, lab


def check_relabel(G0, H, lab):
    assert H.number_of_nodes() == G0.number_of_nodes() and H.number_of_edges() == G0.number_of_edges()
    assert sorted(d for _, d in G0.in_degree()) == sorted(d for _, d in H.in_degree())
    assert sorted(d for _, d in G0.out_degree()) == sorted(d for _, d in H.out_degree())
    assert graphs.group_sizes(G0) == graphs.group_sizes(H)
    assert {(lab[u], lab[v]) for u, v in G0.edges()} == set(H.edges())
    for v in G0.nodes():
        assert H.nodes[lab[v]] == G0.nodes[v], "node attributes"
    for u, v in G0.edges():
        assert H.edges[lab[u], lab[v]] == G0.edges[u, v], "arc attributes"
    assert dict(H.graph) == dict(G0.graph)


def replicate_graph(G0, job_key: str, rep: int):
    """(H, arc_idx, node_idx) for replicate rep (-1 = id)."""
    perm = None if rep < 0 else np.random.default_rng(
        np.random.SeedSequence([ROOT_PERM, crc(job_key), rep])).permutation(G0.number_of_nodes())
    H, arc_idx, node_idx, lab = build_relabelled(G0, perm)
    check_relabel(G0, H, lab)
    return H, arc_idx, node_idx


class MCTrue(TwoStepMC):
    """MC-S planner with posterior means pinned to the true parameters (as E2True)."""

    def __init__(self, G, p_true, q_true, true_beta, **kwargs):
        super().__init__(G, **kwargs)
        self._pp = dict(p_true)
        self._pm = {e: float(true_beta) * p for e, p in p_true.items()}
        self._q = dict(q_true)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


def attach_capture(pol):
    """Records the posterior means used in each decision (one entry per choose_actions call) without
    changing the policy's behaviour or random numbers."""
    rec = []
    slot = {}
    orig_pm = pol.posterior_means
    orig_ch = pol.choose_actions

    def pm(*a, **k):
        out = orig_pm(*a, **k)
        slot["v"] = (dict(out[0]), dict(out[1]), dict(out[2]))
        return out

    def ch(state, rng=None):
        slot.clear()
        acts = orig_ch(state, rng)
        rec.append(slot["v"])
        return acts

    pol.posterior_means = pm
    pol.choose_actions = ch
    return rec


def certificate(H, pp, pm, qh):
    """(ok, max_j (1 - q_j) max_u rho_uj^2) with rho = r / p_plus, r = p+ + p- - p+ p-, over arcs with p+ > 0;
    nodes without such an in-arc are ignored."""
    best = {}
    for u, v in H.edges():
        p = pp[(u, v)]
        if p > 0:
            m = pm[(u, v)]
            rho2 = ((p + m - p * m) / p) ** 2
            if rho2 > best.get(v, -1.0):
                best[v] = rho2
    qmax = max(((1.0 - qh[v]) * b for v, b in best.items()), default=0.0)
    return bool(qmax <= 1.0), float(qmax)


def run_loop(H, pol, learn, beta, p_H, q_H, draws, plan, n_rounds):
    """Round loop of revision_common.policy_loop with the CRN environment. Returns trajectory without
    its first state (as policy_loop)."""
    state = {v: False for v in H.nodes()}
    traj = [state]
    for t in range(n_rounds):
        draws.t = t
        actions = pol.choose_actions(state, plan)
        new_state, obs = simulate_step(H, state, p_H, q_H, beta, actions, plan, trial_draws=draws)
        if learn == "trials":
            pol.observe(obs)
        if hasattr(pol, "update_group_reach"):
            pol.update_group_reach(new_state)
        traj.append(new_state)
        state = new_state
    return traj[1:]


def run_rg(H, cfg, beta, p_H, q_H, draws, plan, n_rounds, sims):
    state = {v: False for v in H.nodes()}
    traj = [state]
    t0 = time.perf_counter()
    vg = _VecGraph(H, p_H, q_H)
    for t in range(n_rounds):
        draws.t = t
        actions, _spend = vg.choose_actions(state, beta, cfg.B, plan, RG_LOOKAHEAD, sims)
        new_state, _obs = simulate_step(H, state, p_H, q_H, beta, actions, plan, trial_draws=draws)
        traj.append(new_state)
        state = new_state
    rt = time.perf_counter() - t0
    return traj[1:], rt


def run_algo_crn(algo, H, cfg, beta, p_H, q_H, draws, job_key, rep, n_rounds, capture=False):
    """One run of algo on the relabelled instance H with the CRN environment. Returns (traj, runtime_s,
    policy, extra) where extra holds certificate records for capture=True."""
    if algo in RG_SIMS:
        plan = plan_rng(job_key, algo, rep, RG_SIMS[algo])
        traj, rt = run_rg(H, cfg, beta, p_H, q_H, draws, plan, n_rounds, RG_SIMS[algo])
        return traj, rt, None, None
    if algo.startswith("mc"):
        ns = int(algo[2:])
        plan = plan_rng(job_key, algo, rep, ns)
        pol = MCTrue(H, p_H, q_H, beta, budget=cfg.B, alpha_fair=cfg.DEFAULT_ALPHA_FAIR, n_samples=ns,
                     mc_rng=plan, log_exact=True, **E.e2_kwargs(n_rounds))
        learn = "none"
    else:
        plan = plan_rng(job_key, algo, rep, 0)
        make, learn = EB.factory(algo, H, cfg, beta, p_H, q_H, n_decisions=n_rounds)
        pol = make()
    rec = attach_capture(pol) if (capture and algo == "e2") else None
    t0 = time.perf_counter()
    traj = run_loop(H, pol, learn, beta, p_H, q_H, draws, plan, n_rounds)
    total = time.perf_counter() - t0
    rt = total - getattr(pol, "static_time", 0.0) - getattr(pol, "log_time", 0.0)
    return traj, rt, pol, rec


def make_row(part, graph, beta, trial, budget, regime, algo, rep, traj, rt, H, pol, job_key):
    go, gs = graphs.group_of_map(H), graphs.group_sizes(H)
    m = MC.metrics_row("beta", float(beta), algo, trial, traj, go, gs, rt)
    row = {"part": part, "graph": graph, "beta": float(beta), "trial": int(trial),
           "budget": "" if budget is None else float(budget), "regime": regime or "", "algorithm": algo,
           "replicate": int(rep), "time_avg_spread": float(m["time_avg_spread"]),
           "min_group_reach": float(m["min_group_reach"]), "runtime_s": float(rt), "n_decisions": "",
           "gain_win_frac": "", "static_deficit_mean": "", "static_time_s": "", "plan_log_time_s": "",
           "mc_loss_pct_mean": "", "mc_loss_pct_max": "", "mc_same_set_frac": "", "job_key": job_key}
    if pol is not None and hasattr(pol, "select_log") and pol.select_log:
        row["n_decisions"] = len(pol.select_log)
        row["gain_win_frac"] = float(np.mean([x == "gain" for x in pol.select_log]))
    if pol is not None and getattr(pol, "static_deficit_log", None):
        row["static_deficit_mean"] = float(np.nanmean(pol.static_deficit_log))
        row["static_time_s"] = float(pol.static_time)
    if pol is not None and getattr(pol, "mc_log", None):
        losses = [x["loss_pct"] for x in pol.mc_log if x["loss_pct"] == x["loss_pct"]]
        row["mc_loss_pct_mean"] = float(np.mean(losses)) if losses else ""
        row["mc_loss_pct_max"] = float(np.max(losses)) if losses else ""
        row["mc_same_set_frac"] = float(np.mean([x["same_set"] for x in pol.mc_log]))
        row["plan_log_time_s"] = float(pol.log_time)
    return row


# ============================================================== part N

def _rg_flags_N(name, beta_s, trial):
    if name == CA:
        return (beta_s in ("0.0", "0.3") and trial in (100, 101)), False
    return True, True


def job_N(job):
    """job = (graph key, beta string, trial, run_rg16, run_rg64)."""
    name, beta_s, trial, run16, run64 = job
    t_start = time.time()
    cfg = S.TARGETS[name]["cfg"]
    G0 = S._graph(name)[0]
    beta = float(beta_s)            # the protocol's grid; not every config lists every value
    qr = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    jkey = f"N|{name}|{float(beta)!r}|{trial}"
    G = G0.copy()
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    n_rounds = cfg.T + 1
    rows, certs = [], []
    algos = list(N_ALGOS)
    for rep in N_REPS:
        H, arc_idx, node_idx = replicate_graph(G, jkey, rep)
        p_H, q_H = true_params_from_graph(H)
        P, M, L = env_arrays(jkey, n_rounds, G.number_of_edges(), G.number_of_nodes())
        for algo in algos:
            draws = Draws(P, M, L, arc_idx, node_idx)
            traj, rt, pol, rec = run_algo_crn(algo, H, cfg, beta, p_H, q_H, draws, jkey, rep, n_rounds,
                                              capture=(rep == 0))
            row = make_row("N", name, beta, trial, cfg.B, "", algo, rep, traj, rt, H, pol, jkey)
            rows.append(row)
            if rec is not None:
                for k, (pp, pm, qh) in enumerate(rec):
                    ok, qv = certificate(H, pp, pm, qh)
                    certs.append({"kind": "cert", "graph": name, "beta": float(beta), "trial": int(trial),
                                  "decision": k + 1, "ok": ok, "maxQ": qv})
        if rep == 0:
            if run16:
                draws = Draws(P, M, L, arc_idx, node_idx)
                traj, rt, pol, _ = run_algo_crn("rg16", H, cfg, beta, p_H, q_H, draws, jkey, rep, n_rounds)
                rows.append(make_row("N", name, beta, trial, cfg.B, "", "rg16", rep, traj, rt, H, None, jkey))
            if run64:
                draws = Draws(P, M, L, arc_idx, node_idx)
                traj, rt, pol, _ = run_algo_crn("rg64", H, cfg, beta, p_H, q_H, draws, jkey, rep, n_rounds)
                rows.append(make_row("N", name, beta, trial, cfg.B, "", "rg64", rep, traj, rt, H, None, jkey))
    out = rows + certs
    for r in out:
        r["job_wall_s"] = time.time() - t_start
    return out


def n_jobs_list(graph_list):
    jobs = []
    for g in graph_list:
        for b in N_BETAS:
            for t in N_TRIALS:
                r16, r64 = _rg_flags_N(g, b, t)
                jobs.append((g, b, t, r16, r64))
    return jobs


def run_N(smoke, workers):
    out = out_dir("N", smoke)
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, "checkpoint.jsonl")
    if smoke:
        jobs = [("er", "0.3", 100, True, True), ("ws_r0.01", "0.0", 100, True, True)]
        per = RC.run_jobs(jobs, job_N, ckpt, workers=min(workers, 2))
        rows = RC.flatten(per)
        analyse_N(out, rows, smoke=True)
        return rows
    t0 = time.time()
    graph_list = AG.GRAPH_ORDER
    # stage A: the first email-Eu-core job, with RG64 at every beta, times RG64 on the real graph
    stage_a = [(EMAIL, "0.0", 100, True, True)]
    per_a = RC.run_jobs(stage_a, job_N, ckpt, workers=1)
    rows_a = RC.flatten(per_a)
    t_rg64 = [r["runtime_s"] for r in rows_a if r.get("kind") is None and r["algorithm"] == "rg64"
              and r["graph"] == EMAIL][0]
    n_email_rg64 = len(N_BETAS) * len(N_TRIALS)
    decision_path = os.path.join(out, "fallback_decision.json")
    if os.path.exists(decision_path):
        # the decision is taken once (with the workers of the original run) and only read afterwards
        with open(decision_path) as f:
            decision = json.load(f)
        fallback = bool(decision["fallback_applied"])
    else:
        proj_wall = t_rg64 * n_email_rg64 / workers
        fallback = proj_wall > FALLBACK_LIMIT_S
        decision = {"rule": "RG64 on email_eu_core runs on beta in {0, 0.3} if its projected wall time "
                        "(one measured run x 16 jobs / workers) exceeds 90 minutes",
                "rg64_email_single_run_s": t_rg64, "n_email_rg64_jobs": n_email_rg64, "workers": workers,
                "projected_wall_s": proj_wall, "projected_cpu_s": t_rg64 * n_email_rg64,
                "limit_s": FALLBACK_LIMIT_S, "fallback_applied": bool(fallback),
                "email_rg64_betas": ["0.0", "0.3"] if fallback else list(N_BETAS)}
        with open(decision_path, "w") as f:
            json.dump(decision, f, indent=2)
    print("fallback decision:", decision, flush=True)
    jobs = []
    for j in n_jobs_list(graph_list):
        if j[:3] == (EMAIL, "0.0", 100):
            continue
        g, b, t, r16, r64 = j
        if g == EMAIL and fallback and b not in ("0.0", "0.3"):
            r64 = False
        jobs.append((g, b, t, r16, r64))
    per = RC.run_jobs(jobs, job_N, ckpt, workers=workers)
    rows = RC.flatten(per_a) + RC.flatten(per)
    run_rows = [r for r in rows if r.get("kind") != "cert"]
    write_rows_csv(run_rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    analyse_N(out, rows, smoke=False)
    write_runtime(out, run_rows)
    print(f"part N: {len(jobs) + 1} jobs in {time.time() - t0:.0f}s -> {out}", flush=True)
    return rows


JOB_FIELDS = ["part", "graph", "beta", "trial", "budget", "regime", "algorithm", "replicate", "time_avg_spread",
              "min_group_reach", "runtime_s", "n_decisions", "gain_win_frac", "static_deficit_mean",
              "static_time_s", "plan_log_time_s", "mc_loss_pct_mean", "mc_loss_pct_max", "mc_same_set_frac",
              "job_key", "job_wall_s"]


def write_rows_csv(rows, path, fields=None):
    if not rows:
        return
    RC.write_csv(rows, path, fields)


def values_index(rows):
    """vals[(set, graph, beta float, trial, budget)][algorithm][replicate] = row. Budget is "" outside part T."""
    vals = {}
    for r in rows:
        if r.get("kind") is not None:
            continue
        key = (r.get("set", r.get("regime", "")) or "", r["graph"], round(float(r["beta"]), 9), int(r["trial"]),
               "" if r.get("budget", "") in ("", None) else float(r["budget"]))
        vals.setdefault(key, {}).setdefault(r["algorithm"], {})[int(r["replicate"])] = r
    return vals


def job_value(jr, algo, reps, field="time_avg_spread"):
    """Mean over the given replicates of algo in a job, or None if any is missing."""
    d = jr.get(algo)
    if d is None or any(r not in d for r in reps):
        return None
    return float(np.mean([float(d[r][field]) for r in reps]))


def paired_rows(part, vals, pairs, graph_groups, set_name, extra_group_sets=None):
    """Contrasts X vs Y (percent, per job): job gap = 100 (X - Y) / Y. Sampling planners (rg*, mc*) use
    replicate 0 of both; otherwise the mean over replicates 0-2. Returns rows for ALL and each graph."""
    out = []
    for x, y in pairs:
        samp = x in SAMPLING or y in SAMPLING
        reps = (0,) if samp else (0, 1, 2)
        per_graph, all_gap = {}, []
        per_rep = {r: {} for r in (0, 1, 2)} if not samp else {}
        for key, jr in vals.items():
            if key[0] != set_name or key[1] not in graph_groups:
                continue
            xv = job_value(jr, x, reps)
            yv = job_value(jr, y, reps)
            if xv is None or yv is None:
                continue
            gap = 100.0 * (xv - yv) / yv
            per_graph.setdefault(key[1], []).append(gap)
            all_gap.append(gap)
            if not samp:
                for r in (0, 1, 2):
                    a, b = job_value(jr, x, (r,)), job_value(jr, y, (r,))
                    if a is not None and b is not None:
                        per_rep[r].setdefault(key[1], []).append(100.0 * (a - b) / b)
        if not all_gap:
            continue
        gnames = sorted(per_graph)
        gm = [float(np.mean(per_graph[g])) for g in gnames]
        m, lo, hi = RC.t_interval(all_gap)
        gmm, glo, ghi = RC.t_interval(gm) if len(gm) > 1 else (float("nan"),) * 3
        p_t = p_lo = p_hi = float("nan")
        if len(gm) > 1 and y == "rg64":
            p_lo, p_hi, p_t = EB.tost_p(gm, TOST_MARGIN)
        rep_sd = ""
        if not samp:
            rep_means = []
            for r in (0, 1, 2):
                g_r = [float(np.mean(v)) for v in per_rep[r].values() if v]
                if g_r:
                    rep_means.append(float(np.mean(g_r)))
            rep_sd = float(np.std(rep_means, ddof=1)) if len(rep_means) > 1 else ""
        label = f"{x} vs {y}"
        out.append({"part": part, "set": set_name, "group": "ALL", "contrast": label, "n_jobs": len(all_gap),
                    "n_graphs": len(gnames), "mean_job_pct": m, "job_ci95_lo": lo, "job_ci95_hi": hi,
                    "graph_mean_of_means_pct": gmm, "graph_ci95_lo": glo, "graph_ci95_hi": ghi,
                    "replicate_sd_of_graph_mean": rep_sd, "tost_margin_pct": TOST_MARGIN if p_t == p_t else "",
                    "tost_p_lower": p_lo, "tost_p_upper": p_hi, "tost_p": p_t,
                    "replicates": "0" if samp else "0-2 mean"})
        if extra_group_sets:
            for gname, members in extra_group_sets.items():
                sel = [g for g in gnames if g in members]
                if not sel:
                    continue
                vals_g = [v for g in sel for v in per_graph[g]]
                gms = [float(np.mean(per_graph[g])) for g in sel]
                m2, lo2, hi2 = RC.t_interval(vals_g)
                gmm2, glo2, ghi2 = RC.t_interval(gms) if len(gms) > 1 else (float("nan"),) * 3
                p2 = (float("nan"),) * 3
                if len(gms) > 1 and y == "rg64":
                    p2 = EB.tost_p(gms, TOST_MARGIN)
                out.append({"part": part, "set": set_name, "group": gname, "contrast": label,
                            "n_jobs": len(vals_g), "n_graphs": len(sel), "mean_job_pct": m2,
                            "job_ci95_lo": lo2, "job_ci95_hi": hi2, "graph_mean_of_means_pct": gmm2,
                            "graph_ci95_lo": glo2, "graph_ci95_hi": ghi2, "replicate_sd_of_graph_mean": "",
                            "tost_margin_pct": TOST_MARGIN if p2[2] == p2[2] else "", "tost_p_lower": p2[0],
                            "tost_p_upper": p2[1], "tost_p": p2[2], "replicates": "0" if samp else "0-2 mean"})
        for g in gnames:
            arr = per_graph[g]
            mm, l_, h_ = RC.t_interval(arr)
            out.append({"part": part, "set": set_name, "group": g, "contrast": label, "n_jobs": len(arr),
                        "n_graphs": 1, "mean_job_pct": mm, "job_ci95_lo": l_, "job_ci95_hi": h_,
                        "graph_mean_of_means_pct": "", "graph_ci95_lo": "", "graph_ci95_hi": "",
                        "replicate_sd_of_graph_mean": "", "tost_margin_pct": "", "tost_p_lower": "",
                        "tost_p_upper": "", "tost_p": "", "replicates": "0" if samp else "0-2 mean"})
    return out


PAIRED_FIELDS = ["part", "set", "group", "contrast", "n_jobs", "n_graphs", "mean_job_pct", "job_ci95_lo",
                 "job_ci95_hi", "graph_mean_of_means_pct", "graph_ci95_lo", "graph_ci95_hi",
                 "replicate_sd_of_graph_mean", "tost_margin_pct", "tost_p_lower", "tost_p_upper", "tost_p",
                 "replicates"]


def label_effect_rows(part, vals, set_name, algos, graph_list, rank_once):
    """Label effect 100 (id - mean(0..2)) / mean(0..2) per job, by graph; and the gaps E2 minus each rank-once
    policy under id and under the replicate mean."""
    out = []
    for g in graph_list:
        for a in algos:
            eff = []
            for key, jr in vals.items():
                if key[0] != set_name or key[1] != g:
                    continue
                idv = job_value(jr, a, (-1,))
                mv = job_value(jr, a, (0, 1, 2))
                if idv is None or mv is None:
                    continue
                eff.append(100.0 * (idv - mv) / mv)
            if eff:
                m, lo, hi = RC.t_interval(eff)
                out.append({"part": part, "graph": g, "quantity": "label_effect_pct", "algorithm": a,
                            "other": "", "n_jobs": len(eff), "mean": m, "ci95_lo": lo, "ci95_hi": hi})
        for y in rank_once:
            g_id, g_m = [], []
            for key, jr in vals.items():
                if key[0] != set_name or key[1] != g:
                    continue
                e_id, y_id = job_value(jr, "e2", (-1,)), job_value(jr, y, (-1,))
                e_m, y_m = job_value(jr, "e2", (0, 1, 2)), job_value(jr, y, (0, 1, 2))
                if None in (e_id, y_id, e_m, y_m):
                    continue
                g_id.append(100.0 * (e_id - y_id) / y_id)
                g_m.append(100.0 * (e_m - y_m) / y_m)
            if g_id:
                for lab, arr in (("gap_under_id", g_id), ("gap_under_replicate_mean", g_m)):
                    m, lo, hi = RC.t_interval(arr)
                    out.append({"part": part, "graph": g, "quantity": lab, "algorithm": "e2",
                                "other": y, "n_jobs": len(arr), "mean": m, "ci95_lo": lo, "ci95_hi": hi})
    return out


def analyse_N(out, rows, smoke):
    run_rows = [r for r in rows if r.get("kind") != "cert"]
    certs = [r for r in rows if r.get("kind") == "cert"]
    write_rows_csv(run_rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    vals = values_index(run_rows)
    graph_list = AG.GRAPH_ORDER if not smoke else ["er", "ws_r0.01"]
    no_ca = [g for g in graph_list if g != CA]
    groups = {"ALL_without_ca_grqc": set(no_ca)}
    pairs = PRIMARY_N + SECONDARY_N
    pr = paired_rows("N", vals_with_set(vals, "N"), pairs, set(graph_list), "N", groups)
    write_rows_csv(pr, os.path.join(out, "paired.csv"), PAIRED_FIELDS)
    le = label_effect_rows("N", vals_with_set(vals, "N"), "N", N_ALGOS, graph_list, ["e2_static", "mfs_db", "mf_db"])
    write_rows_csv(le, os.path.join(out, "label_effect.csv"))
    cert_summary(out, certs)
    write_runtime(out, run_rows)


def vals_with_set(vals, set_name):
    """Re-key a values index so that every job belongs to set_name."""
    out = {}
    for key, jr in vals.items():
        out[(set_name,) + key[1:]] = jr
    return out


def cert_summary(out, certs):
    rows = []
    for b in sorted({c["beta"] for c in certs}):
        cb = [c for c in certs if c["beta"] == b]
        early = [c for c in cb if c["decision"] <= 5]
        late = [c for c in cb if c["decision"] >= 6]

        def stats_of(cs):
            if not cs:
                return ("", "", "", 0)
            ok = np.mean([c["ok"] for c in cs])
            q = np.array([c["maxQ"] for c in cs])
            return (float(ok), float(np.median(q)), float(np.max(q)), len(cs))

        a, e, l = stats_of(cb), stats_of(early), stats_of(late)
        rows.append({"beta": b, "n_decisions": a[3], "fraction_certified": a[0],
                     "median_maxQ": a[1], "max_maxQ": a[2],
                     "decisions_1_5_fraction": e[0], "decisions_1_5_median_maxQ": e[1],
                     "decisions_1_5_max_maxQ": e[2], "decisions_1_5_n": e[3],
                     "decisions_6_31_fraction": l[0], "decisions_6_31_median_maxQ": l[1],
                     "decisions_6_31_max_maxQ": l[2], "decisions_6_31_n": l[3]})
    write_rows_csv(rows, os.path.join(out, "certificate.csv"))
    if certs:
        write_rows_csv(certs, os.path.join(out, "certificate_decisions.csv"))


def write_runtime(out, rows):
    algos = sorted({r["algorithm"] for r in rows})
    rt = []
    for a in algos:
        v = [float(r["runtime_s"]) for r in rows if r["algorithm"] == a and r["runtime_s"] != ""]
        if v:
            rt.append({"algorithm": a, "n_runs": len(v), "median_runtime_s": float(np.median(v)),
                       "mean_runtime_s": float(np.mean(v)), "total_runtime_s": float(np.sum(v))})
    write_rows_csv(rt, os.path.join(out, "runtime.csv"))


def write_readme_N(out, rows, smoke):
    run_rows = [r for r in rows if r.get("kind") != "cert"]
    lines = ["# Part N: 19 control graphs, neutral tie-breaking, frozen parameters, CRN\n"]
    if smoke:
        lines.append("SMOKE RUN ONLY (2 jobs). Not a result.\n")
    lines.append(f"Runs: {len(run_rows)} algorithm rows; jobs: {len({(r['graph'], r['beta'], r['trial']) for r in run_rows})}.\n")
    lines.append("Protocol: experiments/results_revision/e2_neutral/PROTOCOL.md, section N. Written by experiments/run_e2_neutral.py.\n")
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ============================================================== part T

def base_cfg_T(name, budget):
    return dataclasses.replace(FT.base_cfg(name), B=float(budget))


def job_T(job):
    """job = (graph name, beta, budget, trial)."""
    name, beta, budget, trial = job
    spec = FT_SPECS[name]
    G0 = FT.get_graph(spec)
    cfg = base_cfg_T(name, budget)
    trial_seed = FT.fresh_seed("C", "trial_seed", name, trial)
    jkey = f"T|{name}|{float(beta)!r}|{float(budget)!r}|{trial}"
    G = G0.copy()
    MC._assign_params(G, cfg, q_range=(FT.Q, FT.Q), trial_seed=trial_seed)
    n_rounds = cfg.T + 1
    rows = []
    for rep in N_REPS:
        H, arc_idx, node_idx = replicate_graph(G, jkey, rep)
        p_H, q_H = true_params_from_graph(H)
        P, M, L = env_arrays(jkey, n_rounds, G.number_of_edges(), G.number_of_nodes())
        for algo in T_ALGOS:
            draws = Draws(P, M, L, arc_idx, node_idx)
            traj, rt, pol, _ = run_algo_crn(algo, H, cfg, beta, p_H, q_H, draws, jkey, rep, n_rounds)
            row = make_row("T", name, beta, trial, budget, "", algo, rep, traj, rt, H, pol, jkey)
            row["family"] = spec["family"]
            rows.append(row)
    return rows


FT_SPECS = {s["name"]: s for s in FT.graph_specs()}


def run_T(smoke, workers):
    out = out_dir("T", smoke)
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, "checkpoint.jsonl")
    specs = FT.graph_specs()
    if smoke:
        jobs = [("ws_k4_r0.01", 0.3, 50.0, 0), ("hk_m2_p0.5", 0.0, 100.0, 0)]
    else:
        jobs = [(s["name"], b, B, t) for s in specs for b in FT.BETAS for B in FT.BUDGETS for t in FT.TRIALS]
    per = RC.run_jobs(jobs, job_T, ckpt, workers=min(workers, 4 if not smoke else 2))
    rows = RC.flatten(per)
    write_rows_csv(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS + ["family"])
    # replicate means for the frozen analysis of experiment C
    agg = {}
    for r in rows:
        key = (r["graph"], round(float(r["beta"]), 9), float(r["budget"]), int(r["trial"]), r["algorithm"])
        agg.setdefault(key, []).append(r)
    mean_rows = []
    keys_all = sorted({(k[0], k[1], k[2], k[3]) for k in agg})
    for g, b, B, t in keys_all:
        for algo in T_ALGOS:
            rs = [x for x in agg.get((g, b, B, t, algo), []) if x["replicate"] in (0, 1, 2)]
            if len(rs) != 3:
                continue
            mean_rows.append({"graph": g, "family": FT_SPECS[g]["family"], "beta": b, "budget": B,
                              "trial": t, "algorithm": algo, "source": "mean_0_2",
                              "time_avg_spread": float(np.mean([x["time_avg_spread"] for x in rs])),
                              "static_deficit_mean": (float(np.mean([float(x["static_deficit_mean"]) for x in rs]))
                                                      if algo == "e2" else ""),
                              "min_group_reach": float(np.mean([x["min_group_reach"] for x in rs]))})
    by = {}
    for r in mean_rows:
        by.setdefault((r["graph"], r["beta"], r["budget"], r["trial"]), {})[r["algorithm"]] = r
    for (g, b, B, t), jr in by.items():
        if "e2" in jr and "e2_static" in jr:
            jr["e2"]["e2_minus_static_pct"] = 100.0 * (jr["e2"]["time_avg_spread"] - jr["e2_static"]["time_avg_spread"]) / jr["e2_static"]["time_avg_spread"]
            jr["e2"]["e2_minus_indexS_pct"] = 100.0 * (jr["e2"]["time_avg_spread"] - jr["mfs_db"]["time_avg_spread"]) / jr["mfs_db"]["time_avg_spread"]
    for r in mean_rows:
        r.setdefault("e2_minus_static_pct", "")
        r.setdefault("e2_minus_indexS_pct", "")
    write_rows_csv(mean_rows, os.path.join(out, "jobs_replicate_mean.csv"))
    if smoke:
        print(f"smoke T: {len(rows)} rows", flush=True)
        return rows
    structs = FT.structure_rows(specs)
    write_rows_csv(structs, os.path.join(out, "structure.csv"))
    FT.analyse(out, specs, mean_rows, structs)
    vals = values_index([dict(r, set="T") for r in rows])
    le = label_effect_rows("T", vals, "T", T_ALGOS, [s["name"] for s in specs], ["e2_static", "mfs_db"])
    write_rows_csv(le, os.path.join(out, "label_effect.csv"))
    pr = paired_rows("T", vals, [("e2", "e2_static"), ("e2", "mfs_db")], {s["name"] for s in specs}, "T")
    write_rows_csv(pr, os.path.join(out, "paired.csv"), PAIRED_FIELDS)
    write_runtime(out, rows)
    print(f"part T: {len(jobs)} jobs -> {out}", flush=True)
    return rows


# ============================================================== part S

def job_S(job):
    """job = (graph, beta, trial, regime, run_rg64)."""
    name, beta, trial, regime, run64 = job
    cfg, G0 = RB.get_graph(name)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    jkey = f"S|{name}|{float(beta)!r}|{trial}|{regime}"
    G = G0.copy()
    ST.assign(G, cfg, trial, trial_seed, regime)
    n_rounds = cfg.T + 1
    rows = []
    for rep in (0, 1, 2):
        H, arc_idx, node_idx = replicate_graph(G, jkey, rep)
        p_H, q_H = true_params_from_graph(H)
        P, M, L = env_arrays(jkey, n_rounds, G.number_of_edges(), G.number_of_nodes())
        for algo in S_ALGOS:
            draws = Draws(P, M, L, arc_idx, node_idx)
            traj, rt, pol, _ = run_algo_crn(algo, H, cfg, beta, p_H, q_H, draws, jkey, rep, n_rounds)
            rows.append(make_row("S", name, beta, trial, cfg.B, regime, algo, rep, traj, rt, H, pol, jkey))
        if rep == 0 and run64:
            draws = Draws(P, M, L, arc_idx, node_idx)
            traj, rt, pol, _ = run_algo_crn("rg64", H, cfg, beta, p_H, q_H, draws, jkey, rep, n_rounds)
            rows.append(make_row("S", name, beta, trial, cfg.B, regime, "rg64", rep, traj, rt, H, None, jkey))
    return rows


def run_S(smoke, workers):
    out = out_dir("S", smoke)
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, "checkpoint.jsonl")
    if smoke:
        jobs = [("er", 0.3, 100, "hetero_q", True)]
    else:
        jobs = [(g, b, t, r, True) for r in S_REGIMES for g in S_GRAPHS for b in S_BETAS for t in S_TRIALS]
    per = RC.run_jobs(jobs, job_S, ckpt, workers=min(workers, 4))
    rows = RC.flatten(per)
    write_rows_csv(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    vals = values_index([dict(r, set=r["regime"]) for r in rows])
    pairs = [("e2", "mfs_db"), ("e2", "ci_db"), ("e2", "e2_true"), ("e2", "rg64"), ("e2_true", "rg64")]
    pr = []
    for reg in S_REGIMES:
        pr += paired_rows("S", vals, pairs, set(S_GRAPHS), reg)
    write_rows_csv(pr, os.path.join(out, "paired.csv"), PAIRED_FIELDS)
    write_runtime(out, rows)
    print(f"part S: {len(jobs)} jobs -> {out}", flush=True)
    return rows


# ============================================================== part M

def job_M(job):
    """job = (graph key, beta string, trial). Replicate 0 only."""
    name, beta_s, trial = job
    cfg = S.TARGETS[name]["cfg"]
    G0 = S._graph(name)[0]
    beta = S.config_value(cfg, "beta", beta_s)
    qr = (cfg.BETA_SWEEP_Q, cfg.BETA_SWEEP_Q)
    trial_seed = MC.context_seed(cfg.name, "trial_seed", "beta", trial)
    jkey = f"M|{name}|{float(beta)!r}|{trial}"
    G = G0.copy()
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    n_rounds = cfg.T + 1
    H, arc_idx, node_idx = replicate_graph(G, jkey, 0)
    p_H, q_H = true_params_from_graph(H)
    P, M, L = env_arrays(jkey, n_rounds, G.number_of_edges(), G.number_of_nodes())
    rows, dec = [], []
    draws = Draws(P, M, L, arc_idx, node_idx)
    traj, rt, pol, _ = run_algo_crn("e2_true", H, cfg, beta, p_H, q_H, draws, jkey, 0, n_rounds)
    rows.append(make_row("M", name, beta, trial, cfg.B, "", "e2_true", 0, traj, rt, H, pol, jkey))
    for ns in MC_SAMPLES:
        algo = f"mc{ns}"
        draws = Draws(P, M, L, arc_idx, node_idx)
        traj, rt, pol, _ = run_algo_crn(algo, H, cfg, beta, p_H, q_H, draws, jkey, 0, n_rounds)
        rows.append(make_row("M", name, beta, trial, cfg.B, "", algo, 0, traj, rt, H, pol, jkey))
        for d in pol.mc_log:
            dec.append({"kind": "mc_decision", "graph": name, "beta": float(beta), "trial": int(trial),
                        "samples": ns, **d})
    return rows + dec


def run_M(smoke, workers):
    out = out_dir("M", smoke)
    os.makedirs(out, exist_ok=True)
    ckpt = os.path.join(out, "checkpoint.jsonl")
    if smoke:
        jobs = [("small_sbm", "0.3", 100)]
    else:
        jobs = [(g, b, t) for g in M_GRAPHS for b in ("0.0", "0.3") for t in M_TRIALS]
    per = RC.run_jobs(jobs, job_M, ckpt, workers=min(workers, 4))
    allr = RC.flatten(per)
    rows = [r for r in allr if r.get("kind") != "mc_decision"]
    dec = [r for r in allr if r.get("kind") == "mc_decision"]
    write_rows_csv(rows, os.path.join(out, "jobs.csv"), JOB_FIELDS)
    write_rows_csv(dec, os.path.join(out, "mc_decisions.csv"))
    summ = []
    by = {}
    for r in rows:
        by.setdefault((r["graph"], r["beta"], r["trial"]), {})[r["algorithm"]] = r
    for ns in MC_SAMPLES:
        gaps, graph_gaps = [], {}
        losses, run_max = [], []
        for key, jr in by.items():
            if f"mc{ns}" not in jr or "e2_true" not in jr:
                continue
            base = float(jr["e2_true"]["time_avg_spread"])
            gap = 100.0 * (float(jr[f"mc{ns}"]["time_avg_spread"]) - base) / base
            gaps.append(gap)
            graph_gaps.setdefault(key[0], []).append(gap)
            if jr[f"mc{ns}"]["mc_loss_pct_mean"] != "":
                losses.append(float(jr[f"mc{ns}"]["mc_loss_pct_mean"]))
                run_max.append(float(jr[f"mc{ns}"]["mc_loss_pct_max"]))
        if not gaps:
            continue
        m, lo, hi = RC.t_interval(gaps)
        gm = [float(np.mean(v)) for v in graph_gaps.values()]
        gmm, glo, ghi = RC.t_interval(gm) if len(gm) > 1 else (float("nan"),) * 3
        summ.append({"samples": ns, "group": "ALL", "n_jobs": len(gaps), "spread_gap_pct_mean": m,
                     "job_ci95_lo": lo, "job_ci95_hi": hi, "graph_mean_pct": gmm, "graph_ci95_lo": glo,
                     "graph_ci95_hi": ghi, "F_loss_pct_mean_over_decisions": float(np.mean(losses)) if losses else "",
                     "F_loss_pct_run_max_mean": float(np.mean(run_max)) if run_max else "",
                     "runtime_median_s": float(np.median([float(r["runtime_s"]) for r in rows if r["algorithm"] == f"mc{ns}"]))})
        for g, arr in sorted(graph_gaps.items()):
            t_ = [float(r["runtime_s"]) for r in rows if r["algorithm"] == f"mc{ns}" and r["graph"] == g]
            summ.append({"samples": ns, "group": g, "n_jobs": len(arr), "spread_gap_pct_mean": float(np.mean(arr)),
                         "job_ci95_lo": RC.t_interval(arr)[1], "job_ci95_hi": RC.t_interval(arr)[2],
                         "graph_mean_pct": "", "graph_ci95_lo": "", "graph_ci95_hi": "",
                         "F_loss_pct_mean_over_decisions": "", "F_loss_pct_run_max_mean": "",
                         "runtime_median_s": float(np.median(t_))})
    e2t = [float(r["runtime_s"]) for r in rows if r["algorithm"] == "e2_true"]
    summ.append({"samples": "e2_true", "group": "ALL", "n_jobs": len(e2t), "spread_gap_pct_mean": 0.0,
                 "job_ci95_lo": "", "job_ci95_hi": "", "graph_mean_pct": "", "graph_ci95_lo": "",
                 "graph_ci95_hi": "", "F_loss_pct_mean_over_decisions": "", "F_loss_pct_run_max_mean": "",
                 "runtime_median_s": float(np.median(e2t)) if e2t else ""})
    write_rows_csv(summ, os.path.join(out, "summary.csv"))
    if not smoke:
        write_runtime(out, rows)
    print(f"part M: {len(jobs)} jobs -> {out}", flush=True)
    return rows, dec


# ============================================================== part F_inc

def part_FINC(smoke, out):
    os.makedirs(out, exist_ok=True)
    full_src = DPF_rows()
    src = full_src[:3] if smoke else full_src
    rows = []
    for r in src:
        n, idx = int(r["n"]), int(r["idx"])
        inst = DPF.make_instance(n, idx)
        dyn = DPF.Dyn(inst)
        N = dyn.N
        empty = [np.zeros(N, dtype=np.int64) for _ in range(inst["T"])]
        V0 = dyn.policy_value(empty)
        rows.append({"n": n, "idx": idx, "family": r["family"], "T": int(r["T"]), "V0": V0,
                     "V_star_stored": float(r["V_star"])})
    checks = []
    recheck = [(6, 0), (6, 1), (6, 2), (8, 0), (8, 1)] if not smoke else [(6, 0), (6, 1)]
    for n, idx in recheck:
        inst = DPF.make_instance(n, idx)
        dyn = DPF.Dyn(inst)
        v = float(dyn.optimal_values()[inst["x0"]])
        stored = float(next(r for r in full_src if int(r["n"]) == n and int(r["idx"]) == idx)["V_star"])
        checks.append({"n": n, "idx": idx, "V_star_recomputed": v, "V_star_stored": stored,
                       "abs_diff": abs(v - stored), "equal_1e-9_rel": abs(v - stored) <= 1e-9 * max(1.0, abs(stored))})
    write_rows_csv(checks, os.path.join(out, "vstar_recheck.csv"))
    assert all(c["equal_1e-9_rel"] for c in checks), "V* recomputation disagrees with the stored values"
    full = {(int(r["n"]), int(r["idx"])): r for r in full_src}
    per = []
    POL = ["e2", "ratio", "gain", "fopt", "index", "index_s", "ci"]
    LABEL = {"e2": "e2", "ratio": "ratio", "gain": "gain", "fopt": "fopt", "index": "index",
             "index_s": "index_s", "ci": "ci"}
    for row in rows:
        key = (row["n"], row["idx"])
        s = full[key]
        den = row["V_star_stored"] - row["V0"]
        out_row = {"n": row["n"], "idx": row["idx"], "family": row["family"], "T": row["T"],
                   "V0": row["V0"], "V_star": row["V_star_stored"], "V_star_minus_V0": den,
                   "excluded_V_star_minus_V0_below_1e-6": bool(den < 1e-6)}
        for p in POL:
            vp = float(s[f"value_{p}"])
            out_row[f"value_{p}"] = vp
            out_row[f"improvement_pct_{p}"] = (100.0 * (vp - row["V0"]) / den) if den >= 1e-6 else ""
            out_row[f"sum_gain_{p}"] = vp - row["V0"]
        per.append(out_row)
    write_rows_csv(per, os.path.join(out, "per_instance.csv"))
    summ = []
    for grp in ("ALL", "n=6", "n=8", "n=10"):
        sub = [r for r in per if grp == "ALL" or f"n={r['n']}" == grp]
        kept = [r for r in sub if not r["excluded_V_star_minus_V0_below_1e-6"]]
        for p in POL:
            vals = np.array([float(r[f"improvement_pct_{p}"]) for r in kept])
            if vals.size == 0:
                continue
            m, lo, hi = RC.t_interval(vals)
            sg = sum(r[f"sum_gain_{p}"] for r in kept)
            sd = sum(r["V_star_minus_V0"] for r in kept)
            summ.append({"group": grp, "policy": p, "n_instances": len(vals),
                         "n_excluded": len(sub) - len(kept), "mean_pct": m, "ci95_lo": lo, "ci95_hi": hi,
                         "median_pct": float(np.median(vals)), "p5_pct": float(np.percentile(vals, 5)),
                         "worst_pct": float(np.min(vals)), "ratio_of_sums_pct": 100.0 * sg / sd})
    write_rows_csv(summ, os.path.join(out, "summary.csv"))
    print(f"part FINC: {len(per)} instances -> {out}", flush=True)
    return per, summ


def DPF_rows():
    rows = []
    with open(F_SRC, newline="") as f:
        import csv
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


# ============================================================== main

_ORIG_RUN_JOBS = RC.run_jobs


def _checkpoint_only(jobs, job_fn, ckpt_path, workers=1, log=print):
    """Stands in for revision_common.run_jobs in `analyse`: every job must already be in the checkpoint."""
    done = set()
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            for line in f:
                try:
                    done.add(json.dumps(json.loads(line)["job"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    missing = [j for j in jobs if json.dumps(list(j)) not in done]
    if missing:
        raise SystemExit(f"analyse: {len(missing)} jobs missing from {ckpt_path}; run the part first")
    return _ORIG_RUN_JOBS(jobs, job_fn, ckpt_path, workers=1, log=lambda *_a, **_k: None)


def analyse_all(smoke):
    """Re-derives every analysis of the parts from their checkpoints (no job is computed)."""
    original = RC.run_jobs
    RC.run_jobs = _checkpoint_only
    try:
        run_N(smoke, 1)
        run_T(smoke, 1)
        run_S(smoke, 1)
        run_M(smoke, 1)
        part_FINC(smoke, out_dir("F_inc", smoke))
    finally:
        RC.run_jobs = original


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["N", "T", "S", "M", "FINC", "analyse"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args(argv)
    if args.workers > MAX_WORKERS:
        raise SystemExit(f"at most {MAX_WORKERS} worker processes")
    t0 = time.time()
    if args.part == "analyse":
        analyse_all(args.smoke)
        print(f"analyse done in {time.time() - t0:.0f}s", flush=True)
        return
    if args.part == "N":
        run_N(args.smoke, args.workers)
    elif args.part == "T":
        run_T(args.smoke, args.workers)
    elif args.part == "S":
        run_S(args.smoke, args.workers)
    elif args.part == "M":
        run_M(args.smoke, args.workers)
    elif args.part == "FINC":
        part_FINC(args.smoke, out_dir("F_inc", args.smoke))
    print(f"done {args.part} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
