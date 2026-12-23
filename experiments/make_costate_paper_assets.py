#!/usr/bin/env python3
"""Build the LaTeX table bodies and PDF figures for the costate-index manuscript.

Reads only stored result CSVs under experiments/results_revision/ (no simulation)
and writes:

  paper/costate/tables/tab_allgraphs.tex     (table body, all graphs)
  paper/costate/tables/tab_validation.tex    (validation regimes)
  paper/costate/tables/tab_stress.tex        (stress regimes)
  paper/costate/tables/tab_dp.tex            (exact-DP optimality gaps)
  paper/costate/tables/tab_ablation.tex      (pilot-2 variants)
  paper/costate/figures/fig_gap_by_graph.pdf
  paper/costate/figures/fig_scaling.pdf

Every number written to a table or figure is read from a CSV at run time.
Tables contain only tabular rows (no tabular environment, no caption).
"""

from __future__ import annotations

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results_revision")
OUT_TAB = os.path.join(ROOT, "paper", "costate", "tables")
OUT_FIG = os.path.join(ROOT, "paper", "costate", "figures")

# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #


def _isnan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x)


def signed(x, nd: int = 2) -> str:
    """Signed mean in math mode with a math minus, e.g. $+1.74$ or $-0.38$."""
    if _isnan(x):
        return "--"
    val = float(f"{x:.{nd}f}")
    sign = "-" if val < 0 else "+"
    return f"${sign}{abs(val):.{nd}f}$"


def bound(x, nd: int = 2) -> str:
    """CI bound: plain number if non-negative, math-mode with a math minus otherwise."""
    if _isnan(x):
        return "--"
    val = float(f"{x:.{nd}f}")
    if val < 0:
        return f"$-{abs(val):.{nd}f}$"
    return f"{abs(val):.{nd}f}"


def tt(s: str) -> str:
    """\\texttt{...} with underscores escaped for LaTeX."""
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def ci_cell(mean, lo, hi) -> str:
    if _isnan(mean):
        return "--"
    return f"{signed(mean)} [{bound(lo)}, {bound(hi)}]"


def plain(x, nd: int = 2) -> str:
    if _isnan(x):
        return "--"
    return f"{x:.{nd}f}"


def tsep(n) -> str:
    """Integer with thousands separated as {,} for LaTeX, e.g. 4{,}158."""
    return f"{int(round(n)):,}".replace(",", "{,}")


def row(cells) -> str:
    return " & ".join(cells) + r" \\"


def write_lines(path: str, lines) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.relpath(path, ROOT)} ({len(lines)} lines)")


def pick(df: pd.DataFrame, **conds) -> pd.Series:
    """Return exactly one row matching all equality conditions."""
    m = np.ones(len(df), dtype=bool)
    for k, v in conds.items():
        m &= (df[k] == v).to_numpy()
    sub = df[m]
    if len(sub) != 1:
        raise ValueError(f"expected 1 row for {conds}, found {len(sub)}")
    return sub.iloc[0]


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #

ALLG_SUM = pd.read_csv(os.path.join(RES, "costate_allgraphs", "summary.csv"))
ALLG_PAIR = pd.read_csv(os.path.join(RES, "costate_allgraphs", "paired.csv"))
VAL_PAIR = pd.read_csv(os.path.join(RES, "costate_validation", "paired.csv"))
STRESS_PAIR = {
    k: pd.read_csv(os.path.join(RES, "costate_stress", k, "paired.csv"))
    for k in ("hetero_q", "wc", "hetero_both")
}
DP_SUM = pd.read_csv(os.path.join(RES, "costate_dp", "summary.csv"))
SCALE = pd.read_csv(os.path.join(RES, "costate_scaling", "costate_scaling.csv"))
PILOT2 = pd.read_csv(os.path.join(RES, "costate_pilot2", "summary.csv"))

# Graph order and display names (table 1 and the gap figure share this order).
ALLG_ORDER = [
    ("main_study_fullbudget", r"main benchmark", "main benchmark", False),
    ("small_sbm", r"\texttt{small\_sbm}", "small_sbm", False),
    ("barabasi_albert", r"\texttt{barabasi\_albert}", "barabasi_albert", False),
    ("large_sbm", r"\texttt{large\_sbm}", "large_sbm", False),
    ("large_community_sbm", r"\texttt{large\_community\_sbm}", "large_community_sbm", False),
    ("real_facebook_686_fullbudget", r"ego-Facebook 686", "ego-Facebook 686", False),
    ("real_facebook_348_fullbudget", r"ego-Facebook 348", "ego-Facebook 348", False),
    ("real_facebook_3437_fullbudget", r"ego-Facebook 3437", "ego-Facebook 3437", False),
    ("email_eu_core", r"email-Eu-core", "email-Eu-core", False),
    ("ca_grqc", r"ca-GrQc", "ca-GrQc", True),  # True: midrule follows this row
    ("er", r"ER", "ER", False),
    ("regular", r"6-regular", "6-regular", False),
    ("cm_g2.5", r"CM $\nu=2.5$", "CM \u03bd=2.5", False),
    ("ws_r0.01", r"WS $r=0.01$", "WS r=0.01", False),
    ("ws_r0.2", r"WS $r=0.2$", "WS r=0.2", False),
    ("ws_r1.0", r"WS $r=1$", "WS r=1", False),
    ("sbm_mu0.05", r"SBM $\mu=0.05$", "SBM \u03bc=0.05", False),
    ("sbm_mu0.2", r"SBM $\mu=0.2$", "SBM \u03bc=0.2", False),
    ("sbm_mu0.5", r"SBM $\mu=0.5$", "SBM \u03bc=0.5", False),
]
GRAPHS = [g for g, *_ in ALLG_ORDER]
assert len(GRAPHS) == 19 and len(set(GRAPHS)) == 19

# Contrast names exactly as written in the paired CSVs.
C_CI_RG16 = "ci_eb vs rg16 [paired gap %]"
C_CI_RG64 = "ci_eb vs rg64 [paired gap %]"
C_TRUE_RG16 = "ci_true vs rg16 [paired gap %]"
C_RG16_EST_EB = "ci_eb vs rg16_est_eb"
C_MF_S = "ci_eb vs mf_s"
C_MF_S_EB = "ci_eb vs mf_s_eb"
C_TRUE_RG64 = "ci_true vs rg64"
C_CI_RG64_VAL = "ci_eb vs rg64"
C_CI_RG16_VAL = "ci_eb vs rg16"
C_CI_RG16_EST_EB_VAL = "ci_eb vs rg16_est_eb"


def summary_gap(graph: str, algo: str) -> float:
    return float(pick(ALLG_SUM, graph=graph, algorithm=algo)["mean_gap_pct_vs_rg16"])


# Consistency check: per-graph paired means must equal the summary per-graph means.
for g in GRAPHS:
    for algo, contrast in (("ci_eb", C_CI_RG16), ("ci_true", C_TRUE_RG16)):
        s = float(pick(ALLG_SUM, graph=g, algorithm=algo)["mean_gap_pct_vs_rg16"])
        p = float(pick(ALLG_PAIR, graph=g, contrast=contrast)["mean_value"])
        if abs(s - p) > 1e-6:
            raise SystemExit(f"inconsistent {g} {algo}: summary {s} vs paired {p}")

# --------------------------------------------------------------------------- #
# Table 1: all graphs
# --------------------------------------------------------------------------- #


def build_tab_allgraphs() -> list[str]:
    lines: list[str] = []
    for g, tex_name, _plain, midrule_after in ALLG_ORDER:
        s = ALLG_SUM[ALLG_SUM.graph == g]
        ci = pick(s, algorithm="ci_eb")
        ctrue = pick(s, algorithm="ci_true")
        spill = pick(s, algorithm="mf_bwi_fair_spill")
        mfseb = pick(s, algorithm="mf_s_eb")
        lines.append(row([
            tex_name,
            tsep(ci["n_nodes"]),
            ci_cell(ci["mean_gap_pct_vs_rg16"], ci["gap_ci95_lo"], ci["gap_ci95_hi"]),
            signed(ci["mean_gap_pct_vs_rg64"]),
            signed(ctrue["mean_gap_pct_vs_rg16"]),
            signed(spill["mean_gap_pct_vs_rg16"]),
            signed(mfseb["mean_gap_pct_vs_rg16"]),
            plain(ci["mean_runtime_s"]),
        ]))
        if midrule_after:
            lines.append(r"\midrule")
    lines.append(r"\midrule")

    # Final row: graph-level pooled values from paired.csv (graph == ALL).
    pa = ALLG_PAIR[ALLG_PAIR.graph == "ALL"]
    c16 = pick(pa, contrast=C_CI_RG16)
    c64 = pick(pa, contrast=C_CI_RG64)
    ct = pick(pa, contrast=C_TRUE_RG16)
    # Unweighted mean over the 19 graphs of the per-graph summary gaps.
    per_graph = ALLG_SUM[ALLG_SUM.graph.isin(GRAPHS)]
    spill_mean = per_graph[per_graph.algorithm == "mf_bwi_fair_spill"]["mean_gap_pct_vs_rg16"]
    mfseb_mean = per_graph[per_graph.algorithm == "mf_s_eb"]["mean_gap_pct_vs_rg16"]
    assert len(spill_mean) == 19 and len(mfseb_mean) == 19
    lines.append(row([
        r"All graphs (graph-level)",
        "--",
        ci_cell(c16["graph_mean_of_means"], c16["graph_ci95_lo"], c16["graph_ci95_hi"]),
        ci_cell(c64["graph_mean_of_means"], c64["graph_ci95_lo"], c64["graph_ci95_hi"]),
        signed(ct["graph_mean_of_means"]),
        signed(spill_mean.mean()),
        signed(mfseb_mean.mean()),
        "--",
    ]))
    return lines


# --------------------------------------------------------------------------- #
# Table 2: validation
# --------------------------------------------------------------------------- #

VAL_ROWS = [
    ("er", "ER"),
    ("ws_r0.2", r"WS $r=0.2$"),
    ("ws_r0.01", r"WS $r=0.01$"),
    ("cm_g2.5", r"CM $\nu=2.5$"),
    ("main", r"main benchmark"),
]
VAL_COLS = [C_CI_RG64_VAL, C_CI_RG16_EST_EB_VAL, C_MF_S, C_MF_S_EB, C_TRUE_RG64]


def build_tab_validation() -> list[str]:
    lines = []
    for g, name in VAL_ROWS:
        cells = [name]
        for c in VAL_COLS:
            r = pick(VAL_PAIR, graph=g, contrast=c)
            cells.append(ci_cell(r["mean_value"], r["ci95_lo"], r["ci95_hi"]))
        lines.append(row(cells))
    lines.append(r"\midrule")
    cells = [None]
    n_jobs = set()
    for c in VAL_COLS:
        r = pick(VAL_PAIR, graph="ALL", contrast=c)
        n_jobs.add(int(r["n_jobs"]))
        cells.append(ci_cell(r["mean_value"], r["ci95_lo"], r["ci95_hi"]))
    if n_jobs != {80}:
        raise ValueError(f"validation ALL rows have n_jobs {n_jobs}, expected 80")
    cells[0] = "All (80 jobs)"
    lines.append(row(cells))
    return lines


# --------------------------------------------------------------------------- #
# Table 3: stress
# --------------------------------------------------------------------------- #

STRESS_ROWS = [
    ("hetero_q", "Heterogeneous lapse"),
    ("wc", "Weighted cascade"),
    ("hetero_both", "Heterogeneous edges and lapse"),
]
STRESS_COLS = [C_CI_RG64_VAL, C_CI_RG16_EST_EB_VAL, C_TRUE_RG64]


def build_tab_stress() -> list[str]:
    lines = []
    for key, name in STRESS_ROWS:
        df = STRESS_PAIR[key]
        cells = [name]
        n_jobs = set()
        for c in STRESS_COLS:
            r = pick(df, graph="ALL", contrast=c)
            n_jobs.add(int(r["n_jobs"]))
            cells.append(ci_cell(r["mean_value"], r["ci95_lo"], r["ci95_hi"]))
        if len(n_jobs) != 1:
            raise ValueError(f"stress {key}: n_jobs differ across contrasts: {n_jobs}")
        cells.append(str(n_jobs.pop()))
        lines.append(row(cells))
    return lines


# --------------------------------------------------------------------------- #
# Table 4: exact DP
# --------------------------------------------------------------------------- #


def build_tab_dp() -> list[str]:
    dp = DP_SUM[DP_SUM.group == "ALL"]
    if len(dp) != 1:
        raise ValueError("expected exactly one DP summary row with group == ALL")
    d = dp.iloc[0]
    rows_spec = [
        ("Costate index", "costate", None),
        (r"Index (\texttt{mf})", "mf", "mf"),
        (r"Index+S (\texttt{mf\_s})", "mf_s", "mf_s"),
        (r"RG$_{16}$ (true parameters)", "rg16", "rg16"),
    ]
    lines = []
    for name, key, diff_key in rows_spec:
        mean = plain(d[f"mean_pct_{key}"])
        worst = plain(d[f"worst_pct_{key}"])
        if diff_key is None:
            diff = "--"
        else:
            diff = ci_cell(d[f"diff_costate_minus_{diff_key}_pp"],
                           d[f"diff_ci95_lo_{diff_key}_pp"],
                           d[f"diff_ci95_hi_{diff_key}_pp"])
        lines.append(row([name, mean, worst, diff]))
    return lines


# --------------------------------------------------------------------------- #
# Table 5: pilot-2 ablation
# --------------------------------------------------------------------------- #

ABL_VARIANTS = [
    "cs_h2_b10", "ct_h1_b10", "ct_h2_b10", "ct_h3_b10",
    "ct_h2_b10_fc", "ct_h2_b25", "ct_h2_b10_s05",
]
ABL_REFERENCE = ["mf", "mf_s", "rg16_est"]
ABL_GRAPHS = ["ws_r0.01", "ws_r0.2", "er", "cm_g2.5", "main"]


def build_tab_ablation() -> list[str]:
    def cells_for(algo: str) -> list[str]:
        out = []
        pooled = pick(PILOT2, graph="ALL", algorithm=algo)
        out.append(signed(pooled["mean_gap_pct_vs_rg16"]))
        for g in ABL_GRAPHS:
            out.append(signed(pick(PILOT2, graph=g, algorithm=algo)["mean_gap_pct_vs_rg16"]))
        return out

    lines = []
    for algo in ABL_VARIANTS:
        lines.append(row([tt(algo)] + cells_for(algo)))
    lines.append(r"\midrule")
    for algo in ABL_REFERENCE:
        lines.append(row([tt(algo) + " (stored reference)"] + cells_for(algo)))
    return lines


# --------------------------------------------------------------------------- #
# Figure 1: gap by graph
# --------------------------------------------------------------------------- #

COL_CI = "#0072B2"
COL_MFSEB = "#E69F00"
COL_SPILL = "#009E73"
COL_INDEX = "#D55E00"


def build_fig_gap() -> None:
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(6.5, 5))
    n = len(ALLG_ORDER)
    ypos = np.arange(n)[::-1].astype(float)  # first graph at the top
    labels = [p for _g, _t, p, _m in ALLG_ORDER]

    ci_m, ci_lo, ci_hi = [], [], []
    mfseb_m, spill_m = [], []
    for g in GRAPHS:
        s = ALLG_SUM[ALLG_SUM.graph == g]
        c = pick(s, algorithm="ci_eb")
        ci_m.append(c["mean_gap_pct_vs_rg16"])
        ci_lo.append(c["gap_ci95_lo"])
        ci_hi.append(c["gap_ci95_hi"])
        mfseb_m.append(pick(s, algorithm="mf_s_eb")["mean_gap_pct_vs_rg16"])
        spill_m.append(pick(s, algorithm="mf_bwi_fair_spill")["mean_gap_pct_vs_rg16"])
    ci_m, ci_lo, ci_hi = map(np.asarray, (ci_m, ci_lo, ci_hi))

    ax.axvline(0.0, color="0.4", linestyle="--", linewidth=0.8, zorder=1)
    # Separator matching the midrule in table 1 (after ca-GrQc).
    sep_idx = [i for i, (_g, _t, _p, m) in enumerate(ALLG_ORDER) if m][0]
    ax.axhline((ypos[sep_idx] + ypos[sep_idx + 1]) / 2, color="0.8", linewidth=0.6, zorder=0)

    ax.errorbar(ci_m, ypos, xerr=[ci_m - ci_lo, ci_hi - ci_m], fmt="o", color=COL_CI,
                markersize=5, capsize=2, elinewidth=1.0, zorder=3,
                label="Costate index (this paper)")
    ax.plot(mfseb_m, ypos, linestyle="none", marker="s", markersize=5, markerfacecolor="none",
            markeredgecolor=COL_MFSEB, markeredgewidth=1.2, zorder=3,
            label="Index+S with pooled learning")
    ax.plot(spill_m, ypos, linestyle="none", marker="^", markersize=6, markerfacecolor="none",
            markeredgecolor=COL_SPILL, markeredgewidth=1.2, zorder=3, label="Index+S")

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_ylim(ypos[-1] - 0.7, ypos[0] + 0.7)
    ax.set_xlabel(r"Gap to RG$_{16}$ with true parameters (%)")
    ax.grid(axis="x", color="0.92", linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles, labels_leg = ax.get_legend_handles_labels()
    order = [labels_leg.index(t) for t in ("Costate index (this paper)",
                                           "Index+S with pooled learning", "Index+S")]
    ax.legend([handles[i] for i in order], [labels_leg[i] for i in order],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False,
              handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout()
    path = os.path.join(OUT_FIG, "fig_gap_by_graph.pdf")
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, ROOT)}")


# --------------------------------------------------------------------------- #
# Figure 2: scaling
# --------------------------------------------------------------------------- #


def build_fig_scaling() -> None:
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    n = SCALE["n"].to_numpy(dtype=float)
    ax.plot(n, SCALE["costate_ci_eb_mean_s"], marker="o", markersize=4, linewidth=1.2,
            color=COL_CI, label="Costate index")
    ax.plot(n, SCALE["mf_bwi_fair_stored_median_s"], marker="s", markersize=4, linewidth=1.2,
            color=COL_INDEX, label="Index")
    ax.plot(n, SCALE["mf_bwi_fair_s_stored_median_s"], marker="^", markersize=5, linewidth=1.2,
            color=COL_SPILL, label="Index+S")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Nodes $n$")
    ax.set_ylabel("Seconds per decision")
    ax.grid(which="major", color="0.9", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    path = os.path.join(OUT_FIG, "fig_scaling.pdf")
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, ROOT)}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    write_lines(os.path.join(OUT_TAB, "tab_allgraphs.tex"), build_tab_allgraphs())
    write_lines(os.path.join(OUT_TAB, "tab_validation.tex"), build_tab_validation())
    write_lines(os.path.join(OUT_TAB, "tab_stress.tex"), build_tab_stress())
    write_lines(os.path.join(OUT_TAB, "tab_dp.tex"), build_tab_dp())
    write_lines(os.path.join(OUT_TAB, "tab_ablation.tex"), build_tab_ablation())
    build_fig_gap()
    build_fig_scaling()


if __name__ == "__main__":
    sys.exit(main())
