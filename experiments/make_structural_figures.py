"""Figures for the structural-dynamics section (local response, stationary
fraction vs beta, clustering vs backfire loss).

Run from anywhere:  python3 experiments/make_structural_figures.py

Inputs : experiments/results_structural/{fm,dynamics,clustering_backfire_loss}.csv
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
        ("cm_g2.5", "CM γ = 2.5", OI_ORANGE, "s"),
        ("ws_r0.01", "WS r = 0.01", OI_GREEN, "^"),
        ("ws_r1.0", "WS r = 1.0", OI_VERM, "v"),
        ("sbm_mu0.05", "SBM μ = 0.05", OI_PURPLE, "D"),
        ("hk_t0.9", "HK t = 0.9", OI_SKY, "P"),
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


if __name__ == "__main__":
    figure_local_response()
    figure_stationary_vs_beta()
    figure_clustering_loss()
