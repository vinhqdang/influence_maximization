#!/usr/bin/env python3
"""Paper sweep figures with mean +/- 95% CI (t-based) shading.

Writes paper/figures/main_beta_sweep.png, main_q_sweep.png and
large_community_sbm_beta.png from the sweep CSVs.
"""
import csv
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP)
sys.path.insert(0, os.path.dirname(EXP))
from run_multigraph_validation import ALGO_COLORS, ALGO_LABELS  # noqa: E402

RES = os.path.join(EXP, "results_multigraph")
FIG = os.path.join(os.path.dirname(EXP), "paper", "figures")
T975 = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 10: 2.262, 15: 2.145, 20: 2.093}  # two-sided 95% t, keyed by n
ALGOS = ["kkt_greedy", "fair_greedy", "imm", "robust_kempe",
         "repeated_greedy_s4", "repeated_greedy", "repeated_greedy_s64", "mf_bwi_fair"]
# Repeated-greedy at three sample counts: same color, different line style.
EXTRA_STYLE = {"repeated_greedy_s4": ("RG (S=4)", ":"), "repeated_greedy": ("RG (S=16)", "-"),
               "repeated_greedy_s64": ("RG (S=64)", "--")}


def ci_summary(path):
    acc = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            acc[r["algorithm"]][float(r["param"])].append(float(r["time_avg_spread"]))
    out = {}
    for a, by in acc.items():
        xs = sorted(by)
        mu = np.array([np.mean(by[x]) for x in xs])
        hw = np.array([T975[len(by[x])] * np.std(by[x], ddof=1) / math.sqrt(len(by[x]))
                       for x in xs])
        out[a] = (np.array(xs), mu, hw)
    return out


def plot(path, xlabel, out):
    s = ci_summary(path)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for a in ALGOS:
        if a not in s:
            continue
        x, mu, hw = s[a]
        color = ALGO_COLORS["repeated_greedy" if a in EXTRA_STYLE else a]
        label, ls = EXTRA_STYLE[a] if a in EXTRA_STYLE else (ALGO_LABELS[a], "-")
        ax.plot(x, mu, marker="o", ms=4, label=label, color=color, ls=ls)
        ax.fill_between(x, mu - hw, mu + hw, color=color, alpha=0.18, lw=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Time-averaged active nodes")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot(os.path.join(RES, "main_study_fullbudget", "beta_sweep.csv"), r"Backfire intensity $\beta$ ($q=0.05$)",
         os.path.join(FIG, "main_beta_sweep.png"))
    plot(os.path.join(RES, "main_study_fullbudget", "q_sweep.csv"), r"Recovery rate $q$ ($\beta=0.15$)",
         os.path.join(FIG, "main_q_sweep.png"))
    plot(os.path.join(RES, "large_community_sbm", "beta_sweep.csv"), r"Backfire intensity $\beta$ ($q=0.05$)",
         os.path.join(FIG, "large_community_sbm_beta.png"))
    print("figures written to", FIG)
