"""Shared helpers for the revision experiments (experiments/run_revision_*.py).

Nothing here changes the behaviour of existing modules. It provides:

- policy_loop / rg_loop: the same round loops as im_lab.mf_bwi_fair.run_mf_bwi_fair and
  im_lab.baselines.repeated_greedy_vec.run_repeated_greedy_vec, but with a pluggable
  environment step (base or misspecified simulator) and a pluggable parameter source
  (true or estimated) for repeated greedy.
- PinnedPolicy / TruePolicy: MFBWIFair with its posterior means fixed to given values
  (TruePolicy is the same construction as experiments/run_true_param_ablation.py).
- estimated-parameter repeated greedy: per-edge posterior means of p_plus, per-node
  posterior means of q, and beta_hat = sum(posterior mean p_minus) / sum(posterior mean
  p_plus), clipped to [0, 0.99].
- Checkpointed job runner with a fixed worker count (at most 2 in this project).
- Summary statistics: mean with a two-sided t-interval.

Time-averaging convention: every algorithm's trajectory is returned exactly as the
existing harness returns it (multigraph_common.run_mfbwi_forward /
run_repeatedgreedy_vec_forward: T+1 rounds with the first state dropped), and
multigraph_common.metrics_row then drops the first state again, as the existing
harness does.
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from scipy import stats

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multigraph_common as MC  # noqa: E402
from im_lab.baselines.repeated_greedy_vec import _VecGraph  # noqa: E402
from im_lab.bayes import BetaBernoulliTracker  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.simulator import simulate_step, true_params_from_graph  # noqa: E402

RG_LOOKAHEAD = 2
RG16_SIMS = 16
PARAM_CLIP = (0.0, 0.99)


# ------------------------------------------------------------------ policies

class PinnedPolicy(MFBWIFair):
    """MFBWIFair whose posterior means are fixed (no learning)."""

    def __init__(self, G, pp_hat: dict, pm_hat: dict, q_hat: dict, **kwargs):
        super().__init__(G, **kwargs)
        self._pp = dict(pp_hat)
        self._pm = dict(pm_hat)
        self._q = dict(q_hat)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


class TruePolicy(PinnedPolicy):
    """Posterior means pinned to the simulator's true parameters (no spillover):
    p_plus_hat = p_plus, p_minus_hat = beta * p_plus, q_hat = q."""

    def __init__(self, G, p_true: dict, q_true: dict, true_beta: float, **kwargs):
        pm = {e: float(true_beta) * p for e, p in p_true.items()}
        super().__init__(G, p_true, pm, q_true, **kwargs)


def clip(x, lo=PARAM_CLIP[0], hi=PARAM_CLIP[1]):
    return float(min(max(x, lo), hi))


# ------------------------------------------------------------- estimation

class BetaEstimator:
    """Beta-Bernoulli posteriors over p_plus[u,v], p_minus[u,v], q[v], fed with the
    simulator's trial observations (same keys as MFBWIFair.observe)."""

    def __init__(self, G, alpha0: float = 1.0, beta0: float = 1.0):
        self.G = G
        self.tracker = BetaBernoulliTracker(alpha0=alpha0, beta0=beta0)

    def observe(self, obs: list) -> None:
        for o in obs:
            key = ("q", o["v"]) if o["param"] == "q" else (o["param"], o["u"], o["v"])
            self.tracker.update(key, o["success"])

    def params(self):
        tr = self.tracker
        pp = {(u, v): tr.mean(("p_plus", u, v)) for u, v in self.G.edges()}
        pm = {(u, v): tr.mean(("p_minus", u, v)) for u, v in self.G.edges()}
        qh = {v: tr.mean(("q", v)) for v in self.G.nodes()}
        beta_hat = clip(sum(pm.values()) / sum(pp.values()))
        return pp, pm, qh, beta_hat


# ------------------------------------------------------------- environments

def base_sim(G, p_true, q_true, beta):
    """Environment step with the paper's model: (state, actions, rng) -> (new_state, obs)."""
    def sim(state, actions, rng):
        return simulate_step(G, state, p_true, q_true, beta, actions, rng)
    return sim


# ------------------------------------------------------------------- loops

def policy_loop(G, policy, sim, T, seed, learn="trials"):
    """Mirror of im_lab.mf_bwi_fair.run_mf_bwi_fair's loop for any policy with
    choose_actions / update_group_reach. learn: 'trials' (policy.observe(obs)),
    'transitions' (policy.observe_transitions), or 'none'. Returns the trajectory
    WITHOUT its first state (as multigraph_common.run_mfbwi_forward)."""
    rng = np.random.default_rng(seed)
    state = {v: False for v in G.nodes()}
    trajectory = [state]
    for _ in range(T):
        actions = policy.choose_actions(state, rng)
        new_state, obs = sim(state, actions, rng)
        if learn == "trials":
            policy.observe(obs)
        elif learn == "transitions":
            policy.observe_transitions(state, actions, new_state)
        policy.update_group_reach(new_state)
        trajectory.append(new_state)
        state = new_state
    return trajectory[1:]


def rg_loop(G, sim, T, budget, seed, params_fn, estimator=None, lookahead=RG_LOOKAHEAD, num_sims=RG16_SIMS):
    """Repeated greedy (vectorized, same decision rule as run_repeated_greedy_vec) with a
    per-round parameter source params_fn() -> (p_plus dict, q dict, beta). If an
    estimator is given, it observes the simulator's trials after every round. Returns
    the trajectory without its first state."""
    rng = np.random.default_rng(seed)
    state = {v: False for v in G.nodes()}
    trajectory = [state]
    for _ in range(T):
        pp, qh, bh = params_fn()
        vg = _VecGraph(G, pp, qh)
        actions, _spend = vg.choose_actions(state, bh, budget, rng, lookahead, num_sims)
        new_state, obs = sim(state, actions, rng)
        if estimator is not None:
            estimator.observe(obs)
        trajectory.append(new_state)
        state = new_state
    return trajectory[1:]


def controller_run(G, cfg, beta, qr, trial_seed, sweep, param, make_policy, learn="trials",
                   sim_factory=None):
    """Run one controller with the seed convention of multigraph_common.run_mfbwi_forward
    (seed = context_seed(cfg.name, 'mfbwi_forward', sweep, param, trial_seed)). Returns
    (trajectory, runtime_s)."""
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    p_true, q_true = true_params_from_graph(G)
    policy = make_policy(p_true, q_true)
    sim = sim_factory(p_true, q_true) if sim_factory is not None else base_sim(G, p_true, q_true, beta)
    seed = MC.context_seed(cfg.name, "mfbwi_forward", sweep, param, trial_seed)
    t0 = time.perf_counter()
    traj = policy_loop(G, policy, sim, cfg.T + 1, seed, learn=learn)
    return traj, time.perf_counter() - t0


def rg16_true_run(G, cfg, beta, qr, trial_seed, sweep, param):
    """repeated_greedy_s16 with the true parameters (multigraph_common's own harness)."""
    return MC.run_repeatedgreedy_vec_forward(
        G, cfg, beta, qr, trial_seed, sweep, param,
        lookahead_rounds=RG_LOOKAHEAD, num_sims=RG16_SIMS,
    )


def rg16_est_run(G, cfg, beta, qr, trial_seed, sweep, param):
    """repeated_greedy_s16 given ESTIMATED parameters, re-estimated every round from
    the simulator's own trial observations (Beta(1,1) priors)."""
    MC._assign_params(G, cfg, q_range=qr, trial_seed=trial_seed)
    p_true, q_true = true_params_from_graph(G)
    est = BetaEstimator(G)

    def params_fn():
        pp, _pm, qh, beta_hat = est.params()
        return pp, qh, beta_hat

    seed = MC.context_seed(cfg.name, "rg_est_forward", sweep, param, trial_seed)
    t0 = time.perf_counter()
    traj = rg_loop(G, base_sim(G, p_true, q_true, beta), cfg.T + 1, cfg.B, seed,
                   params_fn=params_fn, estimator=est)
    return traj, time.perf_counter() - t0


# ----------------------------------------------------------------- stats

def t_interval(values, conf: float = 0.95):
    """(mean, lo, hi) of a two-sided t-interval over the values (NaN bounds if n < 2)."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    m = float(x.mean()) if n else float("nan")
    if n < 2:
        return m, float("nan"), float("nan")
    half = stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - half, m + half


def gap_pct(x, ref):
    return 100.0 * (x - ref) / ref


# ------------------------------------------------------------- checkpoints

def _key(job) -> str:
    return json.dumps(list(job))


def _pool_job(args):
    job_fn, job = args
    return job, job_fn(job)


def run_jobs(jobs, job_fn, ckpt_path, workers: int = 2, log=print):
    """Run job_fn over jobs with a checkpoint (one JSON line per finished job, resumed
    on restart). job_fn(job) must return a list of JSON-serialisable row dicts. Uses at
    most `workers` processes. Returns the rows for each job, in the order of jobs."""
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    done = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated last line of an interrupted write
                done[_key(rec["job"])] = rec["rows"]
    todo = [j for j in jobs if _key(j) not in done]
    log(f"{len(done)} jobs from checkpoint, {len(todo)} to run (workers={workers})")
    t0 = time.time()
    if todo:
        with mp.Pool(workers) as pool, open(ckpt_path, "a") as fck:
            for i, (job, rows) in enumerate(pool.imap_unordered(_pool_job, [(job_fn, j) for j in todo],
                                                                chunksize=1)):
                done[_key(job)] = rows
                fck.write(json.dumps({"job": list(job), "rows": rows}) + "\n")
                fck.flush()
                log(f"  job {i + 1}/{len(todo)} {job} done, elapsed {time.time() - t0:.0f}s")
    return [done[_key(j)] for j in jobs]


def write_csv(rows, path, fieldnames=None):
    """Write rows as CSV. Columns: the given fieldnames first (if any), then every other
    key that appears in the rows, in order of first appearance."""
    if not rows:
        return
    names = list(fieldnames) if fieldnames is not None else []
    for r in rows:
        for k in r:
            if k not in names:
                names.append(k)
    fieldnames = names
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def flatten(rows_per_job):
    out = []
    for rows in rows_per_job:
        out.extend(rows)
    return out


def load_stored(path, sweep_col="sweep", sweep=None):
    """Stored rows keyed by (algorithm, float(param), int(trial)) from a sweep CSV."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if sweep is not None and r[sweep_col] != sweep:
                continue
            out[(r["algorithm"], round(float(r["param"]), 9), int(r["trial"]))] = r
    return out
