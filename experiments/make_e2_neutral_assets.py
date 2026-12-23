"""Tables and figures for the comparisons with neutral tie-breaking (experiments/results_revision/e2_neutral).
Reads stored CSVs only; writes table environments to paper/costate/tables and figures to paper/costate/figures."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from make_e2_fresh_assets import LNAMES, OUT, ROOT, iv, sgn, ti, write

SRC = os.path.join(ROOT, "experiments", "results_revision", "e2_neutral")
FIG = os.path.join(ROOT, "paper", "costate", "figures")
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8.5, "axes.linewidth": 0.7})
BLUE, GREEN, ORANGE = "#0072B2", "#009E73", "#E69F00"
LAB = {"e2": "E2", "e2_static": "E2-static", "mfs_db": "Index+S", "mf_db": "Index", "ci_db": "CI",
       "e2_true": "E2-true", "rg16": "RG$_{16}$", "rg64": "RG$_{64}$"}


def tost(x, d=1.0):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / np.sqrt(len(x))
    return max(stats.t.sf((x.mean() + d) / se, len(x) - 1), stats.t.sf((d - x.mean()) / se, len(x) - 1))


def values(d, algo, rep0, col="time_avg_spread"):
    q = d[(d.algorithm == algo) & ((d.replicate == 0) if rep0 else (d.replicate >= 0))]
    return q.groupby(["graph", "job_key"])[col].mean()


def gaps(d, a, b):
    """Percent gap per job; replicate 0 of both sides when a sampling planner is involved."""
    r0 = a.startswith(("rg", "mc")) or b.startswith(("rg", "mc"))
    return (100 * (values(d, a, r0) / values(d, b, r0) - 1)).dropna()


def draws(x):
    """Values per (graph, parameter draw): jobs that share a draw (other beta or budget) are averaged first.
    The trial is the fourth field of the job key, except in part T (N|graph|beta|trial, T|graph|beta|B|trial)."""
    k = [j.split("|") for j in x.index.get_level_values("job_key")]
    t = [f[4] if f[0] == "T" else f[3] for f in k]
    return x.groupby([x.index.get_level_values("graph"), np.array(t)]).mean()


def cell(x, d=2):
    """Mean and interval. Job-level input (indexed by job) is first averaged within parameter draws."""
    m, lo, hi = ti(draws(x) if "job_key" in x.index.names else x)
    return f"{sgn(m, d)} {iv(lo, hi, d)}"


def pm(x, d=2):
    m, lo, hi = ti(draws(x) if "job_key" in x.index.names else x)
    return f"${m:+.{d}f}\\pm{(hi - lo) / 2:.{d}f}$"


def part_N(num):
    d = pd.read_csv(os.path.join(SRC, "N", "jobs.csv"))
    main = [("e2", "mfs_db"), ("e2", "e2_static"), ("e2", "ci_db"), ("e2", "rg64")]
    extra = [("e2", "mf_db"), ("e2", "rg16"), ("e2_true", "rg64"), ("e2", "e2_true"), ("ci_db", "rg64"), ("e2_true", "ci_db")]
    G = {c: gaps(d, *c) for c in main + extra}
    GM = {c: g.groupby("graph").mean() for c, g in G.items()}
    L = [r"\begin{table}[t]",
         r"\caption{All 19 graphs, neutral design: gap of E2 to each policy in spread, percent, with half-widths of 95\% $t$-intervals over "
         r"the four draws of a graph, each averaged over $\beta\in\{0,0.15,0.3,0.5\}$ (16 jobs per graph). All policies of a job share the "
         r"parameters, three random tie-breaking orders and the environment's random numbers. RG$_{64}$ knows the true "
         r"parameters; the other policies except E2-true learn. The columns with RG$_{64}$ use the first tie-breaking order only. Lower rows: mean of the graph means with its interval over graphs, which is "
         r"the primary analysis.}",
         r"\label{tab:neutral}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r"Graph & E2 vs Index+S & E2 vs E2-static & E2 vs CI & E2 vs RG$_{64}$ & E2-true vs RG$_{64}$ \\", r"\midrule"]
    cols = main + [("e2_true", "rg64")]
    for g, lab in LNAMES:
        L.append(lab + " & " + " & ".join(pm(G[c].loc[[g]]) if g in GM[c].index else "--" for c in cols) + r" \\")
    L.append(r"\midrule")
    L.append("Mean over graphs & " + " & ".join(pm(GM[c]) for c in cols) + r" \\")
    L.append("Without ca-GrQc & " + " & ".join(pm(GM[c].drop("ca_grqc")) if "ca_grqc" in GM[c].index else "--"
                                               for c in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_neutral.tex", L)
    for c, g in GM.items():
        num[f"N_{c}"] = dict(all=ti(g), tost=tost(g), n=len(g), pos=int((g > 0).sum()),
                             within_half=int((g.abs() <= 0.5).sum()), within_one=int((g.abs() <= 1).sum()),
                             noca=ti(g.drop("ca_grqc")) if "ca_grqc" in g.index else None,
                             wilcoxon=stats.wilcoxon(g).pvalue, g=g.round(2).sort_values().to_dict())
        num[f"N_beta_{c}"] = G[c].groupby([k.split("|")[2] for k in G[c].index.get_level_values(1)]).mean().round(2).to_dict()
    for other in ("mfs_db", "rg16", "ci_db"):
        r0 = other.startswith("rg")
        x = (100 * (values(d, "e2", r0, "min_group_reach") - values(d, other, r0, "min_group_reach"))).dropna()
        num[f"N_min_reach_points_{other}"] = ti(x.groupby("graph").mean())
    # share of decisions won by the gain pass
    num["N_gain_pass_share"] = d[(d.algorithm == "e2") & (d.replicate >= 0)].gain_win_frac.mean()
    # label effect
    i, m = d[d.replicate == -1], d[d.replicate >= 0]
    k = ["graph", "job_key", "algorithm"]
    le = 100 * (i.set_index(k).time_avg_spread / m.groupby(k).time_avg_spread.mean() - 1)
    tab = le.groupby(["graph", "algorithm"]).mean().unstack()
    num["N_label_effect"] = tab.round(2).to_dict("index")
    L = [r"\begin{table}[t]",
         r"\caption{Effect of the node numbering alone, same parameters and random numbers: change of a policy's spread when "
         r"ties are broken by the original node index instead of a random order, percent (mean over 16 jobs per graph in the "
         r"upper part, 20 in the lower). Graphs of Table~\ref{tab:neutral} not listed: at most $0.5\%$ in absolute value for "
         r"every policy except Index, whose largest change there is @IDX@.}",
         r"\label{tab:labeleffect}", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Graph & E2 & CI & E2-static & Index+S & Index \\", r"\midrule"]
    show = ["ws_r0.01", "ws_r0.2", "small_sbm"]
    nm = dict(LNAMES)
    for g in show:
        L.append(nm[g] + " & " + " & ".join(sgn(tab.loc[g, a]) for a in ("e2", "ci_db", "e2_static", "mfs_db", "mf_db")) + r" \\")
    rest = tab.drop(show)
    assert rest[["e2", "ci_db", "e2_static", "mfs_db"]].abs().max().max() <= 0.5
    w = rest.mf_db.abs().idxmax()
    L[1] = L[1].replace("@IDX@", f"${rest.mf_db[w]:+.1f}\\%$ on {nm[w]}")
    t = pd.read_csv(os.path.join(SRC, "T", "label_effect.csv"))
    t = t[t.quantity == "label_effect_pct"].pivot(index="graph", columns="algorithm", values="mean")
    L.append(r"\midrule")
    for g, lab in [("ws_k4_r0", "Ring, $k=4$"), ("ws_k8_r0", "Ring, $k=8$"), ("ws_k16_r0", "Ring, $k=16$"),
                   ("ws_k4_r0.01", "WS $k=4$, $r=0.01$")]:
        L.append(lab + f" & {sgn(t.loc[g, 'e2'])} & -- & {sgn(t.loc[g, 'e2_static'])} & {sgn(t.loc[g, 'mfs_db'])} & -- \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_labeleffect.tex", L)
    hk = t[t.index.str.startswith("hk")]
    num["T_label_effect_hk_absmax"] = hk.abs().max().round(3).to_dict()
    num["T_label_effect_ws_other_absmax"] = t[t.index.str.startswith("ws")].drop(
        ["ws_k4_r0", "ws_k8_r0", "ws_k16_r0", "ws_k4_r0.01"]).abs().max().round(3).to_dict()
    # runtime
    med = d.groupby(["graph", "algorithm"]).runtime_s.median().unstack()
    ov = d.groupby("algorithm").runtime_s.median()
    ratio = (med.rg64 / med.e2).dropna()
    num["N_runtime_median"] = ov.round(3).to_dict()
    num["N_runtime_ratio_rg64_e2"] = (ratio.min(), ratio.idxmin(), ratio.median(), ratio.max(), ratio.idxmax())
    num["N_runtime_ratio_rg16_e2"] = ((med.rg16 / med.e2).min(), (med.rg16 / med.e2).median(), (med.rg16 / med.e2).max())
    num["N_runtime_ratio_e2_ci"] = ((med.e2 / med.ci_db).min(), (med.e2 / med.ci_db).median(), (med.e2 / med.ci_db).max())
    num["N_ratio_all"] = ratio.round(1).to_dict()
    L = [r"\begin{table}[t]",
         r"\caption{Seconds per run of 31 decisions in the runs of Table~\ref{tab:neutral}, all timed in one batch with four "
         r"worker processes: median over runs on three graphs and over all runs. RG$_{64}$ was not run on ca-GrQc.}",
         r"\label{tab:runtime}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Graph & Index+S & CI & E2 & E2-true & RG$_{16}$ & RG$_{64}$ \\", r"\midrule"]
    al = ["mfs_db", "ci_db", "e2", "e2_true", "rg16", "rg64"]
    for g in ("small_sbm", "er", "email_eu_core"):
        L.append(nm[g] + " & " + " & ".join(f"{med.loc[g, a]:.2f}" if med.loc[g, a] < 10 else f"{med.loc[g, a]:.0f}" for a in al) + r" \\")
    L.append("All runs & " + " & ".join(f"{ov[a]:.2f}" if ov[a] < 10 else f"{ov[a]:.0f}" for a in al) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_runtime2.tex", L)
    c = pd.read_csv(os.path.join(SRC, "N", "certificate_decisions.csv"))
    num["N_cert_by_beta"] = c.groupby("beta").ok.mean().round(4).to_dict()
    num["N_cert_by_beta_after2"] = c[c.decision > 2].groupby("beta").ok.mean().round(4).to_dict()
    num["N_cert_beta0_after10"] = c[(c.decision > 10) & (c.beta == 0)].ok.mean()
    # figure
    fig, ax = plt.subplots(figsize=(5.5, 4.9))
    y = np.arange(len(LNAMES))[::-1].astype(float)
    ax.axvline(0, color="0.35", ls="--", lw=0.8, zorder=1)
    for c_, lab, col, mk, off in [(("e2", "mfs_db"), "E2 vs Index+S", GREEN, "^", 0.24), (("e2", "ci_db"), "E2 vs CI", BLUE, "o", 0.0),
                                  (("e2", "rg64"), r"E2 vs RG$_{64}$", ORANGE, "s", -0.24)]:
        for i, (g, _) in enumerate(LNAMES):
            if g not in GM[c_].index:
                continue
            m_, lo, hi = ti(draws(G[c_].loc[[g]]))
            ax.errorbar([m_], [y[i] + off], xerr=[[m_ - lo], [hi - m_]], fmt=mk, color=col, ms=4.2, capsize=1.6,
                        elinewidth=0.9, zorder=3, label=lab if i == 0 else None)
    ax.set_yticks(y)
    ax.set_yticklabels([lab.replace(r"\texttt{", "").replace(r"\_", "_").replace("}", "", 1) if "texttt" in lab else lab
                        for _, lab in LNAMES])
    ax.set_ylim(-0.7, len(LNAMES) - 0.3)
    ax.set_xlabel("Paired difference in spread (%)")
    ax.grid(axis="x", color="0.92", lw=0.6, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.0, fontsize=7.5)
    finish(fig, ax, "fig_e2_gap_by_graph.pdf")


def finish(fig, ax, name):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def part_T(num):
    st = pd.read_csv(os.path.join(SRC, "T", "structure.csv")).set_index("graph")
    d = pd.read_csv(os.path.join(SRC, "T", "jobs.csv"))
    gs, gi = gaps(d, "e2", "e2_static"), gaps(d, "e2", "mfs_db")
    dfc = 100 * d[(d.algorithm == "e2") & (d.replicate >= 0)].groupby("graph").static_deficit_mean.mean()
    ms, mi = gs.groupby("graph").mean(), gi.groupby("graph").mean()
    L = [r"\begin{table}[t]",
         r"\caption{Controlled topology, $n=500$, neutral design: gap of E2 to E2-static and to Index+S, percent, with 95\% "
         r"$t$-intervals over the five draws of a graph, each averaged over $\beta\in\{0,0.3\}$ and $B\in\{50,100\}$ (20 jobs per graph). WS: Watts--Strogatz "
         r"with mean degree $k$ and rewiring $r$. The 15 Holme--Kim graphs ($m$ arcs per new node, triangle probability "
         r"$p_\triangle\in\{0,0.25,0.5,0.75,1\}$) are summarised by $m$: range of the structural measures and mean, with the "
         r"interval over the five graphs. Deficit: loss in $F$ of the statically ranked set, computed by the planner.}",
         r"\label{tab:topology}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{lccccc}", r"\toprule",
         r"Graph & Clustering & \shortstack{Two-hop\\Jaccard} & Deficit & E2 vs E2-static & E2 vs Index+S \\", r"\midrule"]
    prev = None
    for g, r in st[st.family == "WS"].iterrows():
        if prev is not None and r.k != prev:
            L.append(r"\midrule")
        prev = r.k
        L.append(f"WS $k={int(r.k)}$, $r={r.r:g}$ & {r.clustering:.2f} & {r.two_hop_jaccard:.2f} & {dfc[g]:.2f} & "
                 f"{cell(gs.loc[[g]], 1)} & {cell(gi.loc[[g]], 1)} \\\\")
    L.append(r"\midrule")
    for m in (2, 4, 8):
        q = st[(st.family == "HK") & (st.m == m)]
        rg = lambda c: f"{q[c].min():.2f}--{q[c].max():.2f}"
        x = dfc[q.index]
        L.append(f"HK $m={m}$ (5 graphs) & {rg('clustering')} & {rg('two_hop_jaccard')} & {x.min():.2f}--{x.max():.2f} & "
                 f"{cell(ms[q.index], 1)} & {cell(mi[q.index], 1)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_topology.tex", L)
    fam = st.family
    for nme, x in (("static", ms), ("indexS", mi)):
        num[f"T_{nme}_all"] = ti(x)
        for f in ("WS", "HK"):
            q = x[fam[fam == f].index]
            num[f"T_{nme}_{f}"] = (ti(q), q.min(), q.max())
        lat = x[st[(st.family == "WS") & (st.r <= 0.05)].index]
        num[f"T_{nme}_WS_r_le_.05"] = (lat.min(), lat.max(), lat.round(2).to_dict())
        num[f"T_{nme}_WS_r.2_r1"] = x[st[(st.family == "WS") & (st.r > 0.05)].index].round(2).to_dict()
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    ax.axhline(0, color="0.35", ls="--", lw=0.8, zorder=1)
    for f, col, mk, lab in (("WS", BLUE, "o", "Watts--Strogatz"), ("HK", ORANGE, "s", "Holme--Kim")):
        i = fam[fam == f].index
        e = np.array([ti(draws(gs.loc[[g]])) for g in i])
        ax.errorbar(dfc[i], e[:, 0], yerr=[e[:, 0] - e[:, 1], e[:, 2] - e[:, 0]], fmt=mk, color=col, ms=4.2, elinewidth=0.8,
                    capsize=1.5, label=lab.replace("--", "–"), zorder=3)
    ax.set_xlabel("Planned static deficit in $F$ (%)")
    ax.set_ylabel("Gap in spread, E2 vs E2-static (%)")
    ax.grid(color="0.92", lw=0.6, zorder=0)
    ax.legend(loc="upper left", frameon=False)
    finish(fig, ax, "fig_e2_structure.pdf")


def part_S(num):
    d = pd.read_csv(os.path.join(SRC, "S", "jobs.csv"))
    d["graph"] = d.regime + "|" + d.graph
    cols = [("e2", "mfs_db"), ("e2", "ci_db"), ("e2", "rg64"), ("e2", "e2_true"), ("e2_true", "rg64")]
    G = {c: gaps(d, *c) for c in cols}
    L = [r"\begin{table}[t]",
         r"\caption{Harder parameter regimes, neutral design: paired difference in spread, percent, mean over 12 jobs per "
         r"graph and 24 per regime, with half-widths of 95\% $t$-intervals over the draws (six per graph, each averaged over "
         r"$\beta\in\{0,0.3\}$).}",
         r"\label{tab:stress}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{llccccc}", r"\toprule",
         r"Regime & Graph & E2 vs Index+S & E2 vs CI & E2 vs RG$_{64}$ & E2 vs E2-true & E2-true vs RG$_{64}$ \\"]
    for r, lab in (("hetero_q", "Heterogeneous lapse"), ("wc", "Weighted cascade"), ("hetero_both", "Het. edges and lapse")):
        L.append(r"\midrule")
        for g, gl in (("er", "ER"), ("ws_r0.01", "WS $r=0.01$")):
            L.append(f"{lab if g == 'er' else ''} & {gl} & " + " & ".join(pm(G[c].loc[[f"{r}|{g}"]]) for c in cols) + r" \\")
        L.append(" & both & " + " & ".join(pm(G[c][G[c].index.get_level_values(0).str.startswith(r + "|")]) for c in cols) + r" \\")
        for c in cols:
            num[f"S_{r}_{c}"] = ti(draws(G[c][G[c].index.get_level_values(0).str.startswith(r + "|")]))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_stress.tex", L)


def part_M(num):
    d = pd.read_csv(os.path.join(SRC, "M", "jobs.csv"))
    dec = pd.read_csv(os.path.join(SRC, "M", "mc_decisions.csv"))
    algo = "algorithm" if "algorithm" in dec.columns else [c for c in dec.columns if "sampl" in c or c == "S"][0]
    gm = [("main_study_fullbudget", "main"), ("small_sbm", r"\texttt{small\_sbm}"), ("real_facebook_686_fullbudget", "ego-Fb.\\ 686"),
          ("ws_r0.01", "WS $r=0.01$")]
    med = d.groupby(["graph", "algorithm"]).runtime_s.median().unstack()
    L = [r"\begin{table}[t]",
         r"\caption{Same objective, same selection rule, true parameters: $F$ and its gains estimated from $S$ simulated "
         r"two-round outcomes (MC-$S$) instead of evaluated exactly (E2-true). Gap in spread of MC-$S$ to E2-true, percent, "
         r"with 95\% $t$-intervals over the four draws of a graph, each averaged over $\beta\in\{0,0.3\}$; the lower rows give the mean over the four graph means with its "
         r"interval and the signed difference in the exact $F$ between the set chosen by MC-$S$ and the set E2 "
         r"chooses in the same state, in percent (E2 is itself a heuristic for $F$). Right: median seconds per run, all planners recomputing every gain after every selection.}",
         r"\label{tab:matched}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{lcccrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{Gap in spread to E2-true} & \multicolumn{4}{c}{Seconds per run} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
         r"Graph & MC-16 & MC-64 & MC-256 & E2-true & MC-16 & MC-64 & MC-256 \\", r"\midrule"]
    G = {s: gaps(d, f"mc{s}", "e2_true") for s in (16, 64, 256)}
    f = lambda v: f"{v:.2f}" if v < 10 else f"{v:.0f}"
    for g, lab in gm:
        L.append(lab + " & " + " & ".join(cell(G[s].loc[[g]]) for s in (16, 64, 256)) + " & "
                 + " & ".join(f(med.loc[g, a]) for a in ("e2_true", "mc16", "mc64", "mc256")) + r" \\")
    L.append(r"\midrule")
    L.append("Four graphs & " + " & ".join(cell(G[s].groupby("graph").mean()) for s in (16, 64, 256)) + r" & & & & \\")
    loss = {}
    for s in (16, 64, 256):
        q = dec[dec[algo].astype(str).str.replace("mc", "") == str(s)]
        loss[s] = q.loss_pct.mean()
        num[f"M_{s}"] = dict(draws=ti(draws(G[s])), graphs=ti(G[s].groupby("graph").mean()), loss=loss[s], n=len(q),
                             same=q.same_set.mean(), ratio=(med[f"mc{s}"] / med.e2_true).round(1).to_dict())
    L.append("Difference in $F$ & " + " & ".join(sgn(-loss[s]) for s in (16, 64, 256)) + r" & & & & \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_matched.tex", L)


if __name__ == "__main__":
    num = {}
    for f in (part_N, part_T, part_S, part_M):
        f(num)
    with open(os.path.join(OUT, "e2_neutral_numbers.txt"), "w") as fh:
        for k, v in num.items():
            fh.write(f"{k} = {v}\n")
