"""Figures for the structural-dynamics section (local response, stationary
fraction vs beta, clustering vs backfire loss).

Run from anywhere:  python3 experiments/make_structural_figures.py

Inputs : experiments/results_structural/{fm,dynamics,graph_stats,clustering_backfire_loss,gap_vs_structure,threshold_check,threshold_shift,threshold_shift_estimates}.csv
         experiments/results_spillover/summary.csv
Outputs: experiments/results_structural/figures/<name>.{pdf,png}
         paper/figures_structural/<name>.{pdf,png}         (copies)
"""

import csv
import math
import os
import shutil
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "experiments", "results_structural")
FIG_DIR = os.path.join(RES, "figures")
PAPER_DIR = os.path.join(REPO, "paper", "figures_structural")

# Okabe-Ito palette (colour-blind safe), black omitted, yellow omitted for contrast.
OI_BLUE = "#0072B2"
OI_ORANGE = "#E69F00"
OI_GREEN = "#009E73"
OI_VERM = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
GREY_SPAN = "#E6E6E6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
})

Z95 = 1.959963984540054  # standard normal 97.5% quantile (no scipy needed)


def wilson(k, n):
    """Wilson score 95% interval for a binomial proportion k/n."""
    p = k / n
    z2 = Z95 ** 2
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def read_csv(name):
    with open(os.path.join(RES, name), newline="") as fh:
        return list(csv.DictReader(fh))


def fmt_beta(b):
    return f"{float(b):g}"


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(PAPER_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out = os.path.join(FIG_DIR, f"{name}.{ext}")
        if ext == "png":
            fig.savefig(out, dpi=200)
        else:
            fig.savefig(out)
        shutil.copyfile(out, os.path.join(PAPER_DIR, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(FIG_DIR, name + ".{pdf,png}"))


# ---------------------------------------------------------------------------
# Figure 1: local response f(m), setting p0.1, family er
# ---------------------------------------------------------------------------
def figure_local_response():
    P, Q = 0.1, 0.1
    FAMILY, SETTING = "er", "p0.1"
    BETAS = ["0", "0.3", "0.6", "0.9"]
    COLOURS = [OI_BLUE, OI_ORANGE, OI_GREEN, OI_VERM]
    OFFSETS = [-0.15, -0.05, 0.05, 0.15]  # horizontal dodge so error bars do not overlap
    MIN_NODE_ROUNDS = 2000

    counts = defaultdict(dict)  # (beta) -> m -> (deact, node_rounds)
    seen = set()
    for r in read_csv("fm.csv"):
        if r["family"] != FAMILY or r["setting"] != SETTING:
            continue
        if r["m"].startswith(">"):
            continue
        m = int(r["m"])
        if m > 12:
            continue
        key = (r["beta"], m)
        assert key not in seen, f"duplicate fm row {key}"
        seen.add(key)
        counts[r["beta"]][m] = (int(r["deactivations"]), int(r["active_node_rounds"]))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    m_grid = np.linspace(0, 12, 361)
    max_top = 0.0
    dropped = []

    for beta_s, col, dx in zip(BETAS, COLOURS, OFFSETS):
        beta = float(beta_s)
        r_fac = (1 - P) * (1 - beta * P)
        theory = (1 - P) ** m_grid - (1 - Q) * r_fac ** m_grid
        ax.plot(m_grid, theory, color=col, lw=1.4, zorder=2)

        xs, ys, lo, hi = [], [], [], []
        for m in range(0, 13):
            if m not in counts[beta_s]:
                continue
            k, n = counts[beta_s][m]
            if n < MIN_NODE_ROUNDS:
                dropped.append((beta_s, m, n))
                continue
            p_hat, l, h = wilson(k, n)
            xs.append(m + dx)
            ys.append(p_hat)
            lo.append(p_hat - l)
            hi.append(h - p_hat)
            max_top = max(max_top, h)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=3.5, color=col,
                    mec=col, mfc="white", mew=0.9, elinewidth=0.8, capsize=1.5,
                    zorder=3)

    ax.axhline(Q, color="0.35", ls="--", lw=0.9, zorder=1)
    ax.text(12.4, Q - 0.006, "isolated node (q)", ha="right", va="top",
            fontsize=8, color="0.25")

    ax.set_xlim(-0.5, 12.5)
    ax.set_xticks(range(0, 13, 1))
    ax.set_ylim(0, max_top * 1.45)  # headroom for the legend above the peak
    ax.set_xlabel("active in-neighbours m")
    ax.set_ylabel("P(deactivate in one round)")

    beta_handles = [Line2D([0], [0], color=c, lw=1.6, label=f"β = {fmt_beta(b)}")
                    for b, c in zip(BETAS, COLOURS)]
    style_handles = [
        Line2D([0], [0], color="0.2", lw=1.4, label="theory f(m)"),
        Line2D([0], [0], color="0.2", marker="o", ls="none", ms=3.5, mfc="white",
               label="simulation (95% Wilson CI)"),
    ]
    ax.legend(handles=beta_handles + style_handles, loc="upper left",
              frameon=False, ncol=2, handlelength=2.2, columnspacing=1.2)

    fig.tight_layout()
    save(fig, "local_response")
    if dropped:
        print("  local_response: bins with < 2000 node-rounds omitted:", dropped)
    else:
        print("  local_response: no bins omitted")


# ---------------------------------------------------------------------------
# Figure 2: stationary fraction vs beta, two panels
# ---------------------------------------------------------------------------
def figure_stationary_vs_beta():
    SETTINGS = [("p0.05", "p = 0.05"), ("p0.1", "p = 0.1")]
    FAMILIES = [
        ("er", "ER", OI_BLUE, "o"),
        ("cm_g2.5", "CM ν = 2.5", OI_ORANGE, "s"),
        ("ws_r0.01", "WS r = 0.01", OI_GREEN, "^"),
        ("ws_r1.0", "WS r = 1.0", OI_VERM, "v"),
        ("sbm_mu0.05", "SBM μ = 0.05", OI_PURPLE, "D"),
        ("hk_t0.9", "HK p△ = 0.9", OI_SKY, "P"),
    ]

    stat = defaultdict(list)   # (family, setting, beta) -> [stationary_frac per rep]
    pred = defaultdict(set)    # (family, setting, beta) -> {pred_qmf}
    for r in read_csv("dynamics.csv"):
        key = (r["family"], r["setting"], r["beta"])
        stat[key].append(float(r["stationary_frac"]))
        pred[key].add(float(r["pred_qmf"]))

    for key, vals in stat.items():
        assert len(vals) == 5, f"{key} has {len(vals)} reps"
        assert len(pred[key]) == 1, f"pred_qmf differs across reps for {key}"

    betas = sorted({k[2] for k in stat}, key=float)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
    for ax, (setting, title) in zip(axes, SETTINGS):
        for fam, _label, col, mk in FAMILIES:
            xs, ys, pr = [], [], []
            for b in betas:
                key = (fam, setting, b)
                if key not in stat:
                    continue
                xs.append(float(b))
                ys.append(np.mean(stat[key]))
                pr.append(next(iter(pred[key])))
            ax.plot(xs, pr, color=col, lw=0.8, zorder=2)
            ax.plot(xs, ys, ls="none", marker=mk, ms=4.2, mfc=col, mec=col,
                    zorder=3)
        ax.set_title(title, pad=4)
        ax.set_xlabel("β")
        ax.set_xticks([float(b) for b in betas])
        ax.set_xticklabels([fmt_beta(b) for b in betas])
        ax.set_xlim(-0.05, 0.95)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("stationary active fraction")

    fam_handles = [Line2D([0], [0], color=col, marker=mk, ls="none", ms=4.5,
                          label=label) for _f, label, col, mk in FAMILIES]
    style_handles = [
        Line2D([0], [0], color="0.2", marker="o", ls="none", ms=4, label="simulation (mean of 5 reps)"),
        Line2D([0], [0], color="0.2", lw=0.8, label="quenched mean field"),
    ]
    fig.legend(handles=fam_handles + style_handles, loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02),
               columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, "stationary_vs_beta")


# ---------------------------------------------------------------------------
# Figure 3: clustering vs random rewiring, backfire loss
# ---------------------------------------------------------------------------
def figure_clustering_loss():
    rows = read_csv("clustering_backfire_loss.csv")
    assert len(rows) == 10, f"expected 10 rows, got {len(rows)}"

    labels, lr, lc, harmful = [], [], [], []
    for r in rows:
        q = float(r["q"])
        beta = float(r["beta"])
        labels.append(f"q={q:g}\nβ={beta:g}")
        loss_r = float(r["loss_random"])
        loss_c = float(r["loss_clustered"])
        # consistency check: loss = 1 - rho(beta)/rho(0)
        chk_r = 1 - float(r["rho_random"]) / float(r["rho0_random"])
        chk_c = 1 - float(r["rho_clustered"]) / float(r["rho0_clustered"])
        if abs(chk_r - loss_r) > 2e-3 or abs(chk_c - loss_c) > 2e-3:
            print(f"  WARNING: loss columns differ from 1-rho/rho0 at q={q}, beta={beta}:"
                  f" random {loss_r:.4f} vs {chk_r:.4f}, clustered {loss_c:.4f} vs {chk_c:.4f}")
        lr.append(loss_r)
        lc.append(loss_c)
        harmful.append(r["regime"].strip() == "harmful")

    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.5, 3.6))

    # shade contiguous runs of harmful groups
    in_run = False
    for i, h in enumerate(harmful + [False]):
        if h and not in_run:
            start = i - 0.5
            in_run = True
        elif not h and in_run:
            ax.axvspan(start, i - 0.5, color=GREY_SPAN, lw=0, zorder=0)
            in_run = False

    ax.bar(x - w / 2, lr, w, color=OI_BLUE, label="random rewiring (WS r = 1.0)",
           zorder=3)
    ax.bar(x + w / 2, lc, w, color=OI_ORANGE, label="clustered (WS r = 0.01)",
           zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, max(lr + lc) * 1.22)
    ax.set_ylabel("relative backfire loss 1 − ρ(β)/ρ(0)")
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.set_axisbelow(True)

    handles, lbls = ax.get_legend_handles_labels()
    handles.append(mpatches.Patch(color=GREY_SPAN, label="harmful regime"))
    ax.legend(handles=handles, loc="upper right", frameon=False, ncol=3,
              handlelength=1.4, columnspacing=1.0)

    fig.tight_layout()
    save(fig, "clustering_loss")


def figure_loss_structure():
    """Relative backfire loss at beta=0.9 against clustering for the
    Watts-Strogatz (lattice-like) and Holme-Kim (clustered scale-free)
    families, simulation vs quenched mean field, settings p0.05 and p0.1."""
    rows = read_csv("dynamics.csv") + read_csv("clique_dynamics.csv")
    stats = {r["family"]: r for r in read_csv("graph_stats.csv")}
    for r in read_csv("clique_dynamics.csv"):
        stats[r["family"]] = {"avg_clustering": r["avg_clustering"]}
    acc = defaultdict(list)
    pred = {}
    for r in rows:
        key = (r["family"], r["setting"], float(r["beta"]))
        acc[key].append(float(r["stationary_frac"]))
        pred[key] = float(r["pred_qmf"])
    fams = {
        "WS (rewiring r = 1, 0.2, 0.05, 0.01)": (["ws_r1.0", "ws_r0.2", "ws_r0.05", "ws_r0.01"], OI_ORANGE, "o"),
        "random cliques (regular, triangles, K4 pairs)": (["regular", "tri3", "clique4"], OI_GREEN, "D"),
        "HK (p△ = 0, 0.5, 0.9)": (["hk_t0.0", "hk_t0.5", "hk_t0.9"], OI_BLUE, "s"),
        "other families": (["er", "cm_g2.5", "cm_g3.0", "sbm_mu0.05", "sbm_mu0.2", "sbm_mu0.5", "sbm_mu0.75"], "0.55", "^"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=False)
    for ax, st, title in zip(axes, ["p0.05", "p0.1"], ["p = 0.05", "p = 0.1"]):
        for lab, (fl, col, mk) in fams.items():
            xs, ys, es, ms = [], [], [], []
            for f in fl:
                a0 = np.array(acc[(f, st, 0.0)])
                a9 = np.array(acc[(f, st, 0.9)])
                loss = 1 - a9.mean() / a0.mean()
                # delta-method standard error of the ratio
                se = (a9.mean() / a0.mean()) * math.sqrt(
                    (a9.std(ddof=1) / math.sqrt(len(a9)) / a9.mean()) ** 2
                    + (a0.std(ddof=1) / math.sqrt(len(a0)) / a0.mean()) ** 2)
                xs.append(float(stats[f]["avg_clustering"]))
                ys.append(loss)
                es.append(1.96 * se)
                ms.append(1 - pred[(f, st, 0.9)] / pred[(f, st, 0.0)])
            line = "-" if lab.startswith(("WS", "HK")) else "none"
            ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, ms=5, ls=line,
                        lw=1, capsize=2, label=lab + " (simulation)")
            ax.plot(xs, ms, color=col, marker=mk, ms=5, mfc="white",
                    ls=":" if line == "-" else "none", lw=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("average clustering C")
        ax.grid(color="0.9", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("loss 1 − ρ(0.9)/ρ(0)")
    handles = [Line2D([], [], color=c, marker=m, ls="-" if k != "other families" else "none", label=k)
               for k, (_, c, m) in fams.items()]
    handles += [Line2D([], [], color="0.3", marker="o", ls="none", label="simulation"),
                Line2D([], [], color="0.3", marker="o", mfc="white", ls="none", label="quenched mean field")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.17), fontsize=7.5)
    fig.tight_layout()
    save(fig, "loss_structure")


def figure_loss_matched():
    """Relative backfire loss at beta = 0.9 against clustering at matched
    distance from the annealed threshold, p = R q / kappa with R = 3 and 6
    (matched_distance.csv). Points: mean over three graph instances of the
    per-instance loss (each from 5 replicates); bars: +-2 standard errors
    over instances. Open markers: quenched mean field."""
    rows = read_csv("matched_distance.csv")
    acc = defaultdict(list)
    pred = {}
    clus = defaultdict(list)
    for r in rows:
        key = (r["family"], int(r["instance"]), float(r["R"]), float(r["beta"]))
        acc[key].append(float(r["stationary_frac"]))
        pred[key] = float(r["pred_qmf"])
        clus[r["family"]].append(float(r["avg_clustering"]))
    fams = {
        "WS (regular, r = 0.2, 0.01)": (["regular", "ws_r0.2", "ws_r0.01"], OI_ORANGE, "o"),
        "random cliques (regular, triangles, K4 pairs)": (["regular", "tri3", "clique4"], OI_GREEN, "D"),
        "HK (p△ = 0, 0.9)": (["hk_t0.0", "hk_t0.9"], OI_BLUE, "s"),
        "ER, CM ν = 2.5": (["er", "cm_g2.5"], "0.55", "^"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, R in zip(axes, (3.0, 6.0)):
        for lab, (fl, col, mk) in fams.items():
            xs, ys, es, ms = [], [], [], []
            for f in fl:
                ls, lm = [], []
                for i in (0, 1, 2):
                    a0 = np.mean(acc[(f, i, R, 0.0)])
                    a9 = np.mean(acc[(f, i, R, 0.9)])
                    ls.append(1 - a9 / a0)
                    lm.append(1 - pred[(f, i, R, 0.9)] / pred[(f, i, R, 0.0)])
                xs.append(float(np.mean(clus[f])))
                ys.append(float(np.mean(ls)))
                es.append(2 * float(np.std(ls, ddof=1)) / math.sqrt(len(ls)))
                ms.append(float(np.mean(lm)))
            line = "none" if lab.startswith("ER") else "-"
            ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, ms=5, ls=line, lw=1, capsize=2)
            ax.plot(xs, ms, color=col, marker=mk, ms=5, mfc="white",
                    ls=":" if line == "-" else "none", lw=1)
        ax.set_title(f"p = {R:g} p$_c$", fontsize=9)
        ax.set_xlabel("average clustering C")
        ax.grid(color="0.9", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("loss 1 − ρ(0.9)/ρ(0)")
    handles = [Line2D([], [], color=c, marker=m, ls="none" if k.startswith("ER") else "-", label=k)
               for k, (_, c, m) in fams.items()]
    handles += [Line2D([], [], color="0.3", marker="o", ls="none", label="simulation"),
                Line2D([], [], color="0.3", marker="o", mfc="white", ls="none", label="quenched mean field")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.17), fontsize=7.5)
    fig.tight_layout()
    save(fig, "loss_matched")


def figure_gap_structure():
    """Spread gap to RG16 against clustering, before and after the spillover
    correction. Gaps pool the beta and q sweeps (structural graphs: beta only),
    weighted by the number of (parameter, trial) pairs in each sweep."""
    stats = {r["graph"]: r for r in read_csv("gap_vs_structure.csv")}
    summ = os.path.join(REPO, "experiments", "results_spillover", "summary.csv")
    with open(summ, newline="") as fh:
        rows = list(csv.DictReader(fh))
    alias = {"main_study_fullbudget": "main_benchmark",
             "real_facebook_686_fullbudget": "real_facebook_686",
             "real_facebook_348_fullbudget": "real_facebook_348",
             "real_facebook_3437_fullbudget": "real_facebook_3437"}
    acc = defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows:
        if r["sweep"] not in ("beta", "q"):
            continue
        g = alias.get(r["config"], r["config"])
        n = int(r["n_pairs"])
        a = acc[g]
        a[0] += n * float(r["gap_pct_mf_bwi_fair"])
        a[1] += n * float(r["gap_pct_mf_bwi_fair_spill"])
        a[2] += n
    assert set(acc) == set(stats), sorted(set(acc) ^ set(stats))

    LABELS = {"ws_r0.2": ("WS r = 0.2", 0.012, "left"),
              "email_eu_core": ("email-Eu-core", 0.012, "left"),
              "ca_grqc": ("ca-GrQc", -0.012, "right"),
              "ws_r0.01": ("WS r = 0.01", 0.012, "left")}
    fig, ax = plt.subplots(figsize=(6.5, 3.9))
    ax.axhline(0, color="0.5", lw=0.8, zorder=1)
    for g, (s0, s1, n) in sorted(acc.items()):
        c = float(stats[g]["avg_clustering"])
        y0, y1 = s0 / n, s1 / n
        col = OI_BLUE if stats[g]["set"] == "structural" else OI_VERM
        ax.annotate("", xy=(c, y1), xytext=(c, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8,
                                    shrinkA=3, shrinkB=3), zorder=2)
        ax.plot(c, y0, "o", ms=5, mfc="white", mec=col, mew=1.0, zorder=3)
        ax.plot(c, y1, "o", ms=5, color=col, zorder=3)
        if g in LABELS:
            txt, dx, ha = LABELS[g]
            ax.text(c + dx, y0, txt, fontsize=7, va="center", ha=ha)
    ax.set_xlim(-0.02, 0.68)
    ax.set_xlabel("average clustering coefficient C")
    ax.set_ylabel("spread gap to RG$_{16}$ (%)")
    ax.grid(color="0.92", lw=0.6)
    ax.set_axisbelow(True)
    handles = [
        Line2D([0], [0], marker="o", ls="none", mfc="white", mec="0.2", label="MF-BWI-Fair"),
        Line2D([0], [0], marker="o", ls="none", color="0.2", label="with spillover correction"),
        mpatches.Patch(color=OI_BLUE, label="controlled families (n = 500, <k> = 6)"),
        mpatches.Patch(color=OI_VERM, label="benchmark and real graphs"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, "gap_structure")


def figure_threshold():
    """Stationary fraction against p / p_c (annealed threshold) for three beta,
    simulation (points, mean of replicates) and annealed mean field (lines)."""
    rows = read_csv("threshold_check.csv")
    fams = [("er", "Erdős–Rényi"), ("cm_g2.5", "CM ν = 2.5")]
    cols = {"0.0": OI_BLUE, "0.5": OI_ORANGE, "0.9": OI_VERM}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for ax, (fam, title) in zip(axes, fams):
        sim = defaultdict(list)
        pred = {}
        pcq = None
        for r in rows:
            if r["family"] != fam:
                continue
            key = (r["beta"], float(r["p_over_pc"]))
            sim[key].append(float(r["stationary_frac"]))
            pred[key] = float(r["pred_hmf"])
            pcq = float(r["pc_qmf"]) / float(r["pc_hmf"])
        for b, col in cols.items():
            xs = sorted(m for (bb, m) in sim if bb == b)
            ax.plot(xs, [pred[(b, m)] for m in xs], color=col, lw=1.2)
            ax.plot(xs, [np.mean(sim[(b, m)]) for m in xs], "o", ms=3.5, color=col,
                    mfc="white", mew=1.0)
        ax.axvline(1.0, color="0.4", ls="--", lw=0.8)
        ax.axvline(pcq, color="0.4", ls=":", lw=0.8)
        ax.set_title(title, pad=4)
        ax.set_xlabel("p / p$_c$,  p$_c$ = q⟨k⟩/⟨k²⟩")
        ax.grid(color="0.92", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("stationary active fraction")
    handles = [Line2D([0], [0], color=c, lw=1.2, label=f"β = {fmt_beta(b)}") for b, c in cols.items()]
    handles += [Line2D([0], [0], color="0.2", marker="o", ls="none", mfc="white", ms=3.5,
                       label="simulation"),
                Line2D([0], [0], color="0.2", lw=1.2, label="annealed mean field"),
                Line2D([0], [0], color="0.4", ls=":", lw=0.8, label="q / λ$_{max}$")]
    axes[0].legend(handles=handles, loc="upper left", frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "threshold")


def _hmf_regular(k, p, q, beta):
    """Annealed mean field on a random k-regular graph (Theta = rho)."""
    eta = (1 - p) * (1 - beta * p)
    T = 1.0
    for _ in range(20000):
        a = 1 - (1 - p * T) ** k
        f = (1 - p * T) ** k - (1 - q) * (1 - T * (1 - eta)) ** k
        Tn = a / (a + f) if a + f > 0 else 0.0
        if abs(Tn - T) < 1e-12:
            break
        T = 0.5 * T + 0.5 * Tn
    return T


def figure_threshold_shift():
    """(a) Stationary fraction near threshold on a random 6-regular graph,
    n = 1e5, simulation vs annealed mean field; (b) estimated simulated
    threshold p*/p_c against beta with the pair heuristic."""
    from scipy.optimize import brentq
    rows = read_csv("threshold_shift.csv")
    est = read_csv("threshold_shift_estimates.csv")
    acc = defaultdict(list)
    for r in rows:
        acc[(r["family"], float(r["beta"]), float(r["p_over_pc"]))].append(float(r["stationary_frac"]))
    cols = {0.0: OI_BLUE, 0.3: OI_GREEN, 0.6: OI_ORANGE, 0.9: OI_VERM}
    q, k = 0.1, 6.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    xs_line = np.linspace(1.0, 2.0, 101)
    for b, c in cols.items():
        xs = sorted(x for (f, bb, x) in acc if f == "regular" and bb == b)
        ys = [np.mean(acc[("regular", b, x)]) for x in xs]
        ax1.plot(xs, ys, "o", ms=3.5, color=c, label=f"β = {b:g}")
        ax1.plot(xs_line, [_hmf_regular(k, x * q / k, q, b) for x in xs_line], "-", color=c, lw=1)
    ax1.set_xlabel("p / p$_c$")
    ax1.set_ylabel("stationary active fraction")
    ax1.set_title("(a) 6-regular, n = 10$^5$", fontsize=9)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax1.grid(color="0.92", lw=0.6)
    summ = [r for r in read_csv("threshold_summary.csv") if int(r["n"]) == 100000]
    series = [("regular", 0.1, "coarse", "o", OI_ORANGE, "6-regular, q = 0.1"),
              ("er", 0.1, "coarse", "s", OI_BLUE, "Erdős–Rényi, q = 0.1"),
              ("regular", 0.5, "fine", "^", OI_GREEN, "6-regular, q = 0.5")]
    for fam, qq, grid, mk, col, lab in series:
        e = sorted([r for r in summ if r["family"] == fam and float(r["q"]) == qq
                    and r["grid"] == grid], key=lambda r: float(r["beta"]))
        bs = [float(r["beta"]) for r in e]
        ps = [float(r["p_star_over_pc"]) for r in e]
        se = [float(r["boot_se"]) if r["boot_se"] != "nan" else 0.0 for r in e]
        ax2.errorbar(bs, ps, yerr=[2 * s for s in se], fmt=mk + "-", color=col, ms=5, lw=1,
                     capsize=2, label=lab)
        kap = 6.0 if fam == "regular" else float([r for r in est if r["family"] == fam][0]["kappa"])
        bl = np.linspace(0, 0.9, 31)
        pc = qq / kap
        pair = [brentq(lambda p: p * (kap - 1) - (1 - p) * (1 - (1 - qq) * (1 - b * p)), 1e-7, 0.9) / pc
                for b in bl]
        ax2.plot(bl, pair, "--", color=col, lw=1)
    ax2.plot([], [], "--", color="0.3", lw=1, label="pair heuristic")
    ax2.axhline(1, color="0.4", lw=0.8, ls=":")
    ax2.text(0.02, 1.01, "mean field", fontsize=7, color="0.3", va="bottom")
    ax2.set_xlabel("β")
    ax2.set_ylabel("threshold p* / p$_c$")
    ax2.set_title("(b) simulated threshold", fontsize=9)
    ax2.set_ylim(0.95, 1.45)
    ax2.legend(frameon=False, fontsize=7, loc="upper left")
    ax2.grid(color="0.92", lw=0.6)
    fig.tight_layout()
    save(fig, "threshold_shift")


if __name__ == "__main__":
    figure_local_response()
    figure_stationary_vs_beta()
    figure_clustering_loss()
    figure_loss_structure()
    figure_loss_matched()
    figure_gap_structure()
    figure_threshold()
    figure_threshold_shift()
