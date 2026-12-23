#!/usr/bin/env python3
"""Exact-optimum diagnostics for the TwoStepPolicy variants on the 80 tiny instances of
experiments/run_revision_exact_dp.py (n in {6, 8}, T = 6, B = 5, gamma = 0.9, alpha_fair = 1,
true parameters, the same settings as experiments/run_twostep_dp.py).

Policies (all stationary functions of the current state, evaluated EXACTLY by
run_revision_exact_dp.evaluate_policy):
  ts_greedy  TwoStepPolicy index_gap (true parameters); must reproduce the stored mean 96.31
  ts_ls      the same with local_search=True
  ts_opt     at every state, the feasible action set (cost <= B) that maximises the exact
             two-round objective F of im_lab/twostep_policy.py with the same w and omega as
             ts_greedy; brute force over all subsets of nodes. Ties: fewer actions, then the
             lexicographically smallest sorted node tuple.
  ts_opt_w   the same with omega = w (terminal "none")

Stored comparators (read, not re-run): MF-BWI-Fair, MF-BWI-Fair+S and RG16 from
results_revision/exact_dp/per_instance.csv.

Outputs (experiments/results_revision/twostep_dp2/):
  per_instance.csv   one row per instance: V*, values and percent of V* for each policy,
                     number of states where ts_ls differs from ts_greedy
  summary.csv        per n and ALL: mean and worst percent of V* for each policy, and paired
                     differences (percentage points) with two-sided 95% t-intervals for
                     ts_ls - ts_greedy, ts_opt - ts_greedy and ts_opt - stored MF-BWI-Fair
  worst_case.md      the instance with the lowest ts_greedy percent of V* among the listed
                     worst instance (n=6, idx 22, star, beta 0.3, q 0.2): graph, parameters,
                     budget and costs, start-state distribution, and every state (with decision
                     round) where the action set of ts_greedy differs from the optimal policy's
                     (DP with the same transition model), with both sets, Q-values and weights
  run_meta.json

Run: python3 experiments/run_twostep_dp2.py [--workers 2]
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_revision_exact_dp as DP  # noqa: E402
from im_lab.actions import Action  # noqa: E402
from im_lab.mf_bwi_fair import _GraphArrays  # noqa: E402
from im_lab.twostep_policy import first_round_probs, twostep_objective  # noqa: E402
from run_twostep_pilot import TwoStepTrue  # noqa: E402

OUT_DIR = os.path.join(HERE, "results_revision", "twostep_dp2")
STORED_EXACT = os.path.join(HERE, "results_revision", "exact_dp", "per_instance.csv")
GAMMA = 0.9
WORST_IDX = (6, 22)
TIE = 1e-12
POLICY_ORDER = ["ts_greedy", "ts_ls", "ts_opt", "ts_opt_w"]


# ----------------------------------------------------------------- policies

def _tp(inst, **kw):
    p, qd = DP.true_params(inst["G"])
    return TwoStepTrue(inst["G"], p, qd, inst["beta"], budget=DP.B, alpha_fair=1.0, gamma=GAMMA,
                       recompute_every=1, **kw)


def _state_dict(n, s):
    return {v: bool((s >> v) & 1) for v in range(n)}


def _mask_from_actions(n, s, acts):
    S = 0
    for v, a in acts.items():
        if a == Action.NONE:
            continue
        assert (a == Action.MAINTAIN) == bool((s >> v) & 1), "action type mismatch"
        S |= 1 << v
    return S


def greedy_mask_table(inst, **kw):
    """ts_greedy / ts_ls: TwoStepPolicy action set at every state (mask table)."""
    n, N = inst["n"], 1 << inst["n"]
    pol = _tp(inst, terminal="index_gap", **kw)
    rng = np.random.default_rng(0)  # unused by TwoStepPolicy.choose_actions
    return [_mask_from_actions(n, s, pol.choose_actions(_state_dict(n, s), rng)) for s in range(N)]


def _popcount(x):
    return bin(x).count("1")


def brute_mask_table(inst, omega_mode):
    """ts_opt (omega_mode='index_gap') and ts_opt_w (omega_mode='none'): at each state, the
    feasible set maximising F, by enumeration of all subsets of nodes."""
    n, N = inst["n"], 1 << inst["n"]
    pol = _tp(inst, terminal="index_gap")
    ga = _GraphArrays(pol.G)
    pm_hat_p, pm_hat_m, q_hat = pol.posterior_means()
    pp = ga.edge_vec(pm_hat_p)
    pm = ga.edge_vec(pm_hat_m)
    qv = ga.node_vec(q_hat)
    out = []
    for s in range(N):
        state = _state_dict(n, s)
        sv = ga.node_vec(state)
        w = pol._weights(state)
        omega = pol._omega(ga, sv, w, pp, pm, qv) if omega_mode == "index_gap" else w.copy()
        out.append(_best_set(n, ga, sv, pp, pm, qv, w, omega))
    return out


def _best_set(n, ga, sv, pp, pm, qv, w, omega):
    cost = np.where(sv > 0.5, float(DP.C_MAINT), float(DP.C_CONV))
    best_S, best_F, best_key = 0, -np.inf, None
    for S in range(1 << n):
        bits = np.array([(S >> v) & 1 for v in range(n)], dtype=bool)
        c = float(cost[bits].sum())
        if c > DP.B + 1e-9:
            continue
        x1 = first_round_probs(ga, sv, bits, pp, pm, qv)
        F, _x2 = twostep_objective(ga, sv, x1, pp, pm, qv, w, omega, GAMMA)
        nodes = tuple(v for v in range(n) if (S >> v) & 1)
        key = (_popcount(S), nodes)
        if F > best_F + TIE or (abs(F - best_F) <= TIE and key < best_key):
            best_S, best_F, best_key = S, F, key
    return best_S


# ----------------------------------------------------------------- value recursion (same model as DP)

def value_levels(tb):
    """V_k for k = 0..T (V_k: optimal expected spread over k more rounds), as optimal_value."""
    V = [np.zeros(tb.N)]
    for _ in range(DP.T):
        f = tb.pop + V[-1]
        V.append(np.array([np.max(tb.P[s] @ f) for s in range(tb.N)]))
    return V


def run_instance(job):
    n, idx = job
    t0 = time.time()
    inst = DP.make_instance(n, idx)
    tb = DP.Tables(inst)
    x0 = inst["x0"]
    vstar = DP.optimal_value(tb, x0)
    tables = {
        "ts_greedy": greedy_mask_table(inst),
        "ts_ls": greedy_mask_table(inst, local_search=True),
        "ts_opt": brute_mask_table(inst, "index_gap"),
        "ts_opt_w": brute_mask_table(inst, "none"),
    }
    row = {"n": n, "idx": idx, "graph": inst["kind"], "beta": inst["beta"], "q": inst["q"],
           "V_star": vstar}
    for name in POLICY_ORDER:
        mt = tables[name]
        v = DP.evaluate_policy(tb, lambda s, mt=mt: mt[s], x0)
        if v > vstar + 1e-9:
            raise AssertionError(f"{name} value exceeds V* on n={n} idx={idx}")
        row[f"value_{name}"] = v
    row["ls_states_differing"] = sum(1 for s in range(tb.N) if tables["ts_ls"][s] != tables["ts_greedy"][s])
    row["opt_states_differing"] = sum(1 for s in range(tb.N) if tables["ts_opt"][s] != tables["ts_greedy"][s])
    row["seconds"] = time.time() - t0
    return row


# ----------------------------------------------------------------- output helpers

def t_interval(values, conf=0.95):
    x = np.asarray(values, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    half = stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - half, m + half


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def stored_pct(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[(int(r["n"]), int(r["idx"]))] = r
    return out


def summarise(rows):
    out = []
    for group in ["n=6", "n=8", "ALL"]:
        sub = rows if group == "ALL" else [r for r in rows if f"n={r['n']}" == group]
        rec = {"group": group, "n_instances": len(sub)}
        for name in POLICY_ORDER + ["mf", "mf_s", "rg16"]:
            vals = np.array([r[f"pct_{name}"] for r in sub])
            rec[f"mean_pct_{name}"] = float(vals.mean())
            rec[f"worst_pct_{name}"] = float(vals.min())
        for a, b, tag in (("ts_ls", "ts_greedy", "ls_minus_greedy"),
                          ("ts_opt", "ts_greedy", "opt_minus_greedy"),
                          ("ts_opt", "mf", "opt_minus_mf")):
            diffs = [r[f"pct_{a}"] - r[f"pct_{b}"] for r in sub]
            m, lo, hi = t_interval(diffs)
            rec[f"diff_{tag}_pp"] = m
            rec[f"diff_{tag}_ci95_lo_pp"] = lo
            rec[f"diff_{tag}_ci95_hi_pp"] = hi
            rec[f"n_instances_{tag}_nonzero"] = int(sum(abs(d) > 1e-9 for d in diffs))
        rec["n_instances_ls_changes_some_state"] = int(sum(r["ls_states_differing"] > 0 for r in sub))
        rec["n_instances_opt_changes_some_state"] = int(sum(r["opt_states_differing"] > 0 for r in sub))
        out.append(rec)
    return out


# ----------------------------------------------------------------- worst case

def worst_case_report(inst, masks, V, tb, x0):
    """Facts for worst_case.md: graph, parameters, start distribution, differing states."""
    G, n = inst["G"], inst["n"]
    T = DP.T
    x0_bits = [v for v in range(n) if (x0 >> v) & 1]
    # decision-time occupation of ts_greedy from the point mass at x0
    mu = np.zeros(tb.N)
    mu[x0] = 1.0
    occ = []                          # occ[t] = distribution at decision round t+1
    for t in range(T):
        occ.append(mu.copy())
        nxt = np.zeros(tb.N)
        for s in np.nonzero(mu)[0]:
            r = tb.row_of[s][masks["ts_greedy"][s]]
            nxt += mu[s] * tb.P[s][r]
        mu = nxt
    weight = np.sum(np.array(occ), axis=0)
    lines = []
    diffs = []
    for t in range(T):
        k = T - t                       # rounds remaining including this decision
        for s in range(tb.N):
            Sg = masks["ts_greedy"][s]
            # optimal set at this remaining-horizon (same tie rule), using the DP's own Q-values
            Qs = {}
            for S, r in tb.row_of[s].items():
                Qs[S] = float(tb.P[s][r] @ (tb.pop + V[k - 1]))
            best = max(Qs.values())
            opt_k = min((S for S in Qs if abs(Qs[S] - best) <= TIE),
                        key=lambda S: (_popcount(S), tuple(v for v in range(n) if (S >> v) & 1)))
            if opt_k != Sg and Qs[opt_k] - Qs[Sg] > TIE:
                diffs.append((t + 1, k, s, Sg, opt_k, Qs[Sg], Qs[opt_k], float(occ[t][s])))
    diff_states = sorted({d[2] for d in diffs})
    return {"x0_bits": x0_bits, "weight": weight, "diffs": diffs, "diff_states": diff_states,
            "n_states_ts_opt_differs": sum(1 for s in range(tb.N) if masks["ts_opt"][s] != masks["ts_greedy"][s])}


def write_worst_case(path, inst, masks, values, V, tb, x0, vstar, stored_row):
    """Writes worst_case.md (facts from the DP) and returns the report dict."""
    n, G = inst["n"], inst["G"]
    rep = worst_case_report(inst, masks, V, tb, x0)

    def act_str(S, s):
        if S == 0:
            return "none"
        parts = [f"{v}:{'MAINTAIN' if (s >> v) & 1 else 'CONVERT'}" for v in range(n) if (S >> v) & 1]
        return "{" + ", ".join(parts) + "}"

    def state_str(s):
        return "[" + ",".join("1" if (s >> v) & 1 else "0" for v in range(n)) + "]"

    L = []
    L.append("# Worst instance for ts_greedy among the exact-DP instances\n")
    L.append(f"Instance n={n}, idx={inst['idx']}, graph `{inst['kind']}`, beta={inst['beta']}, q={inst['q']}. "
             f"Stored percent of V*: costate {float(stored_row['pct_costate']):.4f}, "
             f"MF-BWI-Fair {100.0 * float(exact_row_value(inst)['ratio_mf']):.4f} (stored), "
             f"ts_greedy {100.0 * values['ts_greedy'] / vstar:.4f}, ts_ls {100.0 * values['ts_ls'] / vstar:.4f}, "
             f"ts_opt {100.0 * values['ts_opt'] / vstar:.4f}, ts_opt_w {100.0 * values['ts_opt_w'] / vstar:.4f}.\n")
    L.append("## Graph and parameters\n")
    L.append("Edges (both directions of each undirected edge are present), with p_plus:\n")
    L.append("| edge | p_plus |")
    L.append("|---|---|")
    for u, v in sorted(G.edges()):
        L.append(f"| {u} -> {v} | {G.edges[u, v]['p_plus']:.6f} |")
    L.append("")
    L.append(f"Recovery q = {inst['q']} for every node; backfire p_minus = beta * p_plus with beta = {inst['beta']}.")
    L.append(f"Budget B = {DP.B}. Action costs: CONVERT = {DP.C_CONV:g} on an inactive node, "
             f"MAINTAIN = {DP.C_MAINT:g} on an active node. Horizon T = {DP.T} rounds, objective "
             f"E[sum_t |A_t|]. gamma = {GAMMA} and alpha_fair = 1 enter only the policies (w = 1 for every node).")
    L.append(f"Start-state distribution used by the evaluation: point mass on the initial active set "
             f"{rep['x0_bits']} (state {state_str(x0)}), probability 1. No other start is evaluated.")
    L.append(f"Optimal value V* = {vstar:.6f}. Expected spread: ts_greedy {values['ts_greedy']:.6f}, "
             f"ts_ls {values['ts_ls']:.6f}, ts_opt {values['ts_opt']:.6f}, ts_opt_w {values['ts_opt_w']:.6f}.")
    L.append("")
    L.append("## States where ts_greedy's action set differs from the optimal policy's\n")
    L.append("The optimal policy comes from backward induction, so it depends on the rounds left. At decision round t "
             "there are k = T - t + 1 rounds left and Q_k(s, S) = sum_x P(x | s, S) (|x| + V_{k-1}(x)). The optimal set "
             "is the argmax of Q_k at (s, k); ties go to fewer actions, then to the lexicographically smallest node list. "
             "The state weight is P(state at decision round t) under ts_greedy from the start state, and the total weight "
             "is its sum over t (expected number of decision rounds spent in the state).\n")
    if not rep["diffs"]:
        L.append("No (state, round) pair where the optimal set differs from ts_greedy.\n")
    else:
        L.append("| round t | k | state | ts_greedy set | optimal set | Q_k(ts_greedy set) | Q_k(optimal set) | "
                 "gap | P(state at t) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for (t, k, s, Sg, So, Qg, Qo, wt) in rep["diffs"]:
            L.append(f"| {t} | {k} | {state_str(s)} | {act_str(Sg, s)} | {act_str(So, s)} | "
                     f"{Qg:.6f} | {Qo:.6f} | {Qo - Qg:.6f} | {wt:.6f} |")
        L.append("")
        L.append("Total weight per differing state (sum over rounds):\n")
        for s in rep["diff_states"]:
            L.append(f"- state {state_str(s)}: {float(rep['weight'][s]):.6f}")
        L.append("")
    L.append(f"Stationary ts_opt differs from ts_greedy at {rep['n_states_ts_opt_differs']} of {tb.N} states.")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return rep


def exact_row_value(inst):
    with open(STORED_EXACT, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["n"]) == inst["n"] and int(r["idx"]) == inst["idx"]:
                return r
    raise KeyError(inst["idx"])


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()
    if args.workers > 2:
        raise SystemExit("at most 2 worker processes")
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()
    exact = stored_pct(STORED_EXACT)
    jobs = [(n, i) for n in DP.N_VALUES for i in range(DP.N_INST)]
    with Pool(processes=args.workers) as pool:
        raw = pool.map(run_instance, jobs, chunksize=1)
    raw.sort(key=lambda r: (r["n"], r["idx"]))

    rows = []
    for r in raw:
        s = exact[(r["n"], r["idx"])]
        out = dict(r)
        out["abs_diff_V_star_vs_stored"] = abs(r["V_star"] - float(s["V_star"]))
        for name in POLICY_ORDER:
            out[f"pct_{name}"] = 100.0 * r[f"value_{name}"] / r["V_star"]
        out["pct_mf"] = 100.0 * float(s["ratio_mf"])
        out["pct_mf_s"] = 100.0 * float(s["ratio_mf_s"])
        out["pct_rg16"] = 100.0 * float(s["ratio_rg16"])
        rows.append(out)

    fields = ["n", "idx", "graph", "beta", "q", "V_star", "abs_diff_V_star_vs_stored",
              "value_ts_greedy", "value_ts_ls", "value_ts_opt", "value_ts_opt_w",
              "pct_ts_greedy", "pct_ts_ls", "pct_ts_opt", "pct_ts_opt_w", "pct_mf", "pct_mf_s", "pct_rg16",
              "ls_states_differing", "opt_states_differing", "seconds"]
    write_csv(os.path.join(args.out_dir, "per_instance.csv"), [{k: r[k] for k in fields} for r in rows])
    write_csv(os.path.join(args.out_dir, "summary.csv"), summarise(rows))

    # worst instance (fixed by the task): n=6, idx 22
    wn, wi = WORST_IDX
    inst = DP.make_instance(wn, wi)
    tb = DP.Tables(inst)
    x0 = inst["x0"]
    masks = {
        "ts_greedy": greedy_mask_table(inst), "ts_ls": greedy_mask_table(inst, local_search=True),
        "ts_opt": brute_mask_table(inst, "index_gap"), "ts_opt_w": brute_mask_table(inst, "none"),
    }
    vstar = DP.optimal_value(tb, x0)
    values = {name: DP.evaluate_policy(tb, lambda s, mt=masks[name]: mt[s], x0) for name in POLICY_ORDER}
    V = value_levels(tb)
    wrow = [r for r in rows if (r["n"], r["idx"]) == WORST_IDX][0]
    write_worst_case(os.path.join(args.out_dir, "worst_case.md"), inst, masks, values, V, tb, x0, vstar,
                     exact_costate_row(wn, wi))

    meta = {
        "n_instances": len(rows), "T": DP.T, "B": DP.B, "gamma": GAMMA, "alpha_fair": 1.0,
        "policies": POLICY_ORDER, "tie_tolerance": TIE, "workers": args.workers,
        "total_sec": time.time() - t_start,
        "max_abs_diff_V_star_vs_stored": max(r["abs_diff_V_star_vs_stored"] for r in rows),
        "worst_instance_ts_greedy_pct": wrow["pct_ts_greedy"],
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    for rec in summarise(rows):
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}))


def exact_costate_row(n, idx):
    with open(os.path.join(HERE, "results_revision", "costate_dp", "per_instance.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if int(r["n"]) == n and int(r["idx"]) == idx:
                return r
    raise KeyError((n, idx))


if __name__ == "__main__":
    main()
