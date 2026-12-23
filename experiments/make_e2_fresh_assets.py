"""Tables for the three confirmatory experiments (experiments/results_revision/e2_fresh).
Reads stored CSVs only and writes complete table environments to paper/costate/tables."""
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "experiments", "results_revision", "e2_fresh")
OUT = os.path.join(ROOT, "paper", "costate", "tables")


def ti(x):
    x = np.asarray(x, float)
    m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def sgn(v, d=2):
    return f"${v:+.{d}f}$"


def iv(lo, hi, d=2):
    f = lambda v: f"${v:.{d}f}$" if v < 0 else f"{v:.{d}f}"
    return f"[{f(lo)}, {f(hi)}]"


def write(name, lines):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(lines) + "\n")


def table_F(num):
    s = pd.read_csv(os.path.join(SRC, "F", "summary.csv"))
    d = pd.read_csv(os.path.join(SRC, "F", "decomposition.csv"))
    j = pd.read_csv(os.path.join(SRC, "F", "jobs.csv"))
    names = [("e2", "E2"), ("fopt", "Exact maximiser of $F$"), ("ratio", "Ratio pass only"),
             ("gain", "Gain pass only"), ("index", "Index"), ("index_s", "Index+S"), ("ci", "CI")]
    L = [r"\begin{table}[t]",
         r"\caption{Fresh exact-optimum validation: percent of the optimal value of the $T$-round problem on 360 new "
         r"instances (150 with $n=6$, 150 with $n=8$, 60 with $n=10$) with randomly drawn graph family, $\beta$, "
         r"probabilities, costs, budget and horizon, true parameters. Mean with 95\% $t$-interval over instances, and worst "
         r"instance; `improvement': gain over taking no action, as a percentage of the gain of the optimal policy (computed after "
         r"the runs); the last column is the paired difference in percent of the optimum. The design was fixed before the runs.}",
         r"\label{tab:fresh}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{lcrrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{All 360} & \multicolumn{3}{c}{Mean by $n$} & \multicolumn{2}{c}{Improvement} & Paired E2 minus \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
         r"Policy & Mean & Worst & 6 & 8 & 10 & Mean & Worst & policy \\", r"\midrule"]
    inc = pd.read_csv(os.path.join(ROOT, "experiments", "results_revision", "e2_neutral", "F_inc", "summary.csv"))
    inc = inc[inc.group == "ALL"].set_index("policy")
    for k, lab in names:
        a = s[(s.policy == k) & (s.group == "all")].iloc[0]
        by = [s[(s.policy == k) & (s.group == f"n={n}")].iloc[0].mean_pct_of_opt for n in (6, 8, 10)]
        if k == "e2":
            pr = "--"
        else:
            m, lo, hi = ti(j["pct_e2"] - j[f"pct_{k}"])
            pr = f"{sgn(m)} {iv(lo, hi)}"
            num[f"F_e2_minus_{k}"] = (m, lo, hi)
        L.append(f"{lab} & {a.mean_pct_of_opt:.2f} {iv(a.ci95_lo, a.ci95_hi)} & {a.worst_pct_of_opt:.2f} & "
                 + " & ".join(f"{v:.2f}" for v in by) + f" & {inc.mean_pct[k]:.2f} & {inc.worst_pct[k]:.2f} & {pr} \\\\")
        num[f"F_{k}"] = (a.mean_pct_of_opt, a.ci95_lo, a.ci95_hi, a.worst_pct_of_opt)
    a = d[d.group == "all"].iloc[0]
    L += [
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_fresh.tex", L)
    for k in ("index", "index_s", "ci", "ratio", "gain", "e2"):
        num[f"F_n_below95_{k}"] = int((j[f"pct_{k}"] < 95).sum())
    for g in d.group:
        r = d[d.group == g].iloc[0]
        num[f"F_decomp_{g}"] = (r.surrogate_err_mean_pct, r.selection_err_mean_pct, r.frac_instances_E2_eq_Fopt_value)


def table_R(num):
    p = pd.read_csv(os.path.join(SRC, "R", "paired.csv"))
    rt = pd.read_csv(os.path.join(SRC, "R", "runtime.csv"))
    num["R_runtime_columns"] = list(rt.columns)
    graphs = [("main_study_fullbudget", "main"), ("small_sbm", r"\texttt{small\_sbm}"),
              ("real_facebook_686_fullbudget", "ego-Fb.\\ 686"), ("ws_r0.01", "WS $r=0.01$")]
    cons = ["e2 vs rgr64", "e2_true vs rgr64", "rgr64 vs rg64", "e2 vs rg64"]
    L = [r"\begin{table}[t]",
         r"\caption{Sampling greedy with recomputed gains (RGR$_{64}$, true parameters): paired difference in "
         r"time-averaged spread, percent, with 95\% $t$-intervals over the four draws of a graph (trials 4--7), each averaged over "
         r"$\beta\in\{0,0.3\}$, and seconds per run measured in one batch. The last row gives the mean over the four graph means with "
         r"its $t$-interval. The design was fixed before the runs.}",
         r"\label{tab:rgr}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{lccccrrr}", r"\toprule",
         r" & \shortstack{E2 vs\\RGR$_{64}$} & \shortstack{E2-true vs\\RGR$_{64}$} & \shortstack{RGR$_{64}$ vs\\RG$_{64}$} & "
         r"\shortstack{E2 vs\\RG$_{64}$} & \multicolumn{3}{c}{Seconds per run} \\",
         r"\cmidrule(lr){6-8}",
         r"Graph &  &  &  &  & E2 & RG$_{64}$ & RGR$_{64}$ \\", r"\midrule"]
    jb = pd.read_csv(os.path.join(SRC, "R", "jobs.csv"))
    wide = jb.pivot_table(index=["graph", "trial", "beta"], columns="algorithm", values="time_avg_spread")
    for g, lab in graphs:
        cells = []
        for c in cons:
            a, b = c.split(" vs ")
            m, lo, hi = ti((100 * (wide[a] / wide[b] - 1)).loc[g].groupby("trial").mean())   # one value per draw
            cells.append(f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{sgn(m)}\\\\{{}}{iv(lo, hi)}\\end{{tabular}}")
        t = jb[jb.graph == g].groupby("algorithm").runtime_s.mean()
        num[f"R_time_{g}"] = t.round(2).to_dict()
        L.append(f"{lab} & " + " & ".join(cells) + f" & {t['e2']:.2f} & {t['rg64']:.1f} & {t['rgr64']:.0f} \\\\")
    L.append(r"\midrule")
    cells = []
    for c in cons:
        r = p[(p.group == "ALL") & (p.contrast == c)].iloc[0]
        cells.append(f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{sgn(r.graph_mean_of_means)}\\\\{{}}{iv(r.graph_ci95_lo, r.graph_ci95_hi)}\\end{{tabular}}")
        num[f"R_{c}"] = (r.mean_job, r.job_ci95_lo, r.job_ci95_hi, r.graph_ci95_lo, r.graph_ci95_hi, r.tost_p)
    L.append("Four graphs & " + " & ".join(cells) + r" &  &  &  \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_rgr.tex", L)
    for c in ("e2 vs rgr256", "rgr256 vs rgr64"):
        for g in ("ALL", "main_study_fullbudget", "small_sbm"):
            r = p[(p.group == g) & (p.contrast == c)].iloc[0]
            num[f"R_{c}_{g}"] = (r.mean_job, r.job_ci95_lo, r.job_ci95_hi)


def table_C(num):
    """Controlled topology: gaps on the generator's labels (C) and on permuted labels (C_shuffled)."""
    st = pd.read_csv(os.path.join(SRC, "C_shuffled", "structure.csv")).set_index("graph")
    order = list(pd.read_csv(os.path.join(SRC, "C", "structure.csv")).graph)
    cmpd = pd.read_csv(os.path.join(SRC, "C_shuffled", "compare_with_C.csv")).set_index("graph")
    e2 = pd.read_csv(os.path.join(SRC, "C_shuffled", "jobs.csv"))
    e2 = e2[e2.algorithm == "e2"]
    L = [r"\begin{table}[t]",
         r"\caption{Controlled topology, $n=500$: gap of E2 to E2-static and to Index+S with the same learning, percent, "
         r"mean over 20 jobs per graph ($\beta\in\{0,0.3\}$, $B\in\{50,100\}$, five trials). Columns `permuted': node "
         r"labels randomly permuted, with 95\% $t$-intervals over jobs; columns `gen.': labels as produced by the graph "
         r"generator, the design fixed before the runs. WS: Watts--Strogatz with mean degree $k$ and rewiring $r$; HK: "
         r"Holme--Kim with $m$ arcs per new node and triangle probability $p_\triangle$.}",
         r"\label{tab:topology}", r"\scriptsize", r"\setlength{\tabcolsep}{1.5pt}",
         r"\begin{tabular}{lrrcrcr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{E2 vs E2-static} & \multicolumn{2}{c}{E2 vs Index+S} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Graph & \shortstack{Clust-\\ering} & \shortstack{Two-hop\\Jaccard} & "
         r"permuted & gen. & permuted & gen. \\", r"\midrule"]
    prev = None
    for g in order:
        r, c = st.loc[g], cmpd.loc[g]
        fam = "WS" if r.family == "WS" else "HK"
        key = (fam, r.k if fam == "WS" else r.m)
        if prev is not None and key != prev:
            L.append(r"\midrule")
        prev = key
        setting = (f"WS $k={int(r.k)}$, $r={r.r:g}$" if fam == "WS" else f"HK $m={int(r.m)}$, $p_\\triangle={r.p_tri:g}$")
        dfc = 100 * e2[e2.graph == g].static_deficit_mean.mean()
        L.append(f"{setting} & {r.clustering:.2f} & {r.two_hop_jaccard:.2f} & "
                 f"{sgn(c.gap_e2_vs_static_C2_pct, 1)} {iv(c.gap_e2_vs_static_C2_ci95_lo, c.gap_e2_vs_static_C2_ci95_hi, 1)} & "
                 f"{sgn(c.gap_e2_vs_static_C_pct, 1)} & "
                 f"{sgn(c.gap_e2_vs_indexS_C2_pct, 1)} {iv(c.gap_e2_vs_indexS_C2_ci95_lo, c.gap_e2_vs_indexS_C2_ci95_hi, 1)} & "
                 f"{sgn(c.gap_e2_vs_indexS_C_pct, 1)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_topology.tex", L)
    for tag in ("C", "C_shuffled"):
        num[f"{tag}_regression"] = pd.read_csv(os.path.join(SRC, tag, "regression.csv")).round(4).to_dict("records")
        num[f"{tag}_correlations"] = pd.read_csv(os.path.join(SRC, tag, "correlations.csv")).round(4).to_dict("records")
    for fam in ("WS", "HK"):
        sub = cmpd[cmpd.family == fam]
        for col in ("gap_e2_vs_static_C2_pct", "gap_e2_vs_indexS_C2_pct", "gap_e2_vs_static_C_pct", "gap_e2_vs_indexS_C_pct"):
            num[f"C_{fam}_{col}"] = (ti(sub[col]), float(sub[col].min()), float(sub[col].max()))
    num["C2_max_abs_change_e2_spread_pct"] = float(cmpd.rel_change_spread_e2_pct.abs().max())
    for b in (0.0, 0.3):
        num[f"C2_beta{b}"] = (e2[e2.beta == b].e2_minus_static_pct.mean(), e2[e2.beta == b].e2_minus_indexS_pct.mean())
    for B in (50, 100):
        num[f"C2_B{B}"] = (e2[e2.budget == B].e2_minus_static_pct.mean(), e2[e2.budget == B].e2_minus_indexS_pct.mean())
    lat = cmpd[cmpd.index.str.startswith("ws") & (cmpd.index.str.endswith("_r0") | cmpd.index.str.endswith("_r0.01")
                                                  | cmpd.index.str.endswith("_r0.05"))]
    num["C2_ws_r_le_0.05"] = (float(lat.gap_e2_vs_static_C2_pct.min()), float(lat.gap_e2_vs_static_C2_pct.max()),
                              float(lat.gap_e2_vs_indexS_C2_pct.min()), float(lat.gap_e2_vs_indexS_C2_pct.max()))


LNAMES = [("main_study_fullbudget", "main"), ("small_sbm", r"\texttt{small\_sbm}"), ("barabasi_albert", "BA"),
          ("large_sbm", r"\texttt{large\_sbm}"), ("large_community_sbm", r"\texttt{large\_comm.}"),
          ("real_facebook_686_fullbudget", "ego-Facebook 686"), ("real_facebook_348_fullbudget", "ego-Facebook 348"),
          ("real_facebook_3437_fullbudget", "ego-Facebook 3437"), ("email_eu_core", "email-Eu-core"),
          ("ca_grqc", "ca-GrQc"), ("er", "ER"), ("regular", "regular"), ("cm_g2.5", "CM $\\gamma=2.5$"),
          ("ws_r0.01", "WS $r=0.01$"), ("ws_r0.2", "WS $r=0.2$"), ("ws_r1.0", "WS $r=1$"),
          ("sbm_mu0.05", "SBM $\\mu=0.05$"), ("sbm_mu0.2", "SBM $\\mu=0.2$"), ("sbm_mu0.5", "SBM $\\mu=0.5$")]


def table_L(num):
    """All-graph job set on permuted node labels: gaps of E2 to rank-once policies, and change of E2 itself."""
    g = pd.read_csv(os.path.join(SRC, "L", "gaps.csv"))
    c = pd.read_csv(os.path.join(SRC, "L", "change.csv"))
    comps = ["E2 vs E2-static", "E2 vs Index+S", "E2 vs Index", "E2 vs CI"]
    L = [r"\begin{table}[t]",
         r"\caption{Effect of node-label order on the 19 control graphs (first four stored trials, 336 jobs): gap of E2 "
         r"to policies with the same learning, percent, with node labels randomly permuted (`perm.') and with the "
         r"original labels (`orig.'), and the change of the spread of E2 itself under the permutation. Last row: mean of "
         r"the graph means with 95\% $t$-interval over graphs. Run after the confirmatory experiments, under an addendum "
         r"to the protocol written before this run.}",
         r"\label{tab:labels}", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
         r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{vs E2-static} & \multicolumn{2}{c}{vs Index+S} & \multicolumn{2}{c}{vs Index} & "
         r"\multicolumn{2}{c}{vs CI} & E2, \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Graph & perm. & orig. & perm. & orig. & perm. & orig. & perm. & orig. & change \\", r"\midrule"]
    for key, lab in LNAMES:
        cells = []
        for cmp_ in comps:
            r = g[(g.scope == "graph") & (g.graph == key) & (g.comparison == cmp_)].iloc[0]
            cells += [sgn(r.gap_relabelled_pct), sgn(r.gap_original_pct)]
        ch = c[(c.scope == "graph") & (c.graph == key) & (c.policy == "E2")].iloc[0]
        L.append(f"{lab} & " + " & ".join(cells) + f" & {sgn(ch.change_pct)} \\\\")
    L.append(r"\midrule")
    cells = []
    for cmp_ in comps:
        r = g[(g.scope == "overall") & (g.comparison == cmp_)].iloc[0]
        cells += [sgn(r.gap_relabelled_pct), sgn(r.gap_original_pct)]
        num[f"L_{cmp_}"] = (r.gap_relabelled_pct, r.relabelled_ci95_lo, r.relabelled_ci95_hi,
                            r.gap_original_pct, r.original_ci95_lo, r.original_ci95_hi)
    ch = c[(c.scope == "overall") & (c.policy == "E2")].iloc[0]
    L.append("19 graphs & " + " & ".join(cells) + f" & {sgn(ch.change_pct)} \\\\")
    cells = []
    for cmp_ in comps:
        r = g[(g.scope == "overall") & (g.comparison == cmp_)].iloc[0]
        cells += [r"\multicolumn{2}{c}{" + iv(r.relabelled_ci95_lo, r.relabelled_ci95_hi) + "}"]
    L.append("(perm., 95\\%) & " + " & ".join(cells) + f" & {iv(ch.ci95_lo, ch.ci95_hi)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_labels.tex", L)
    for pol in c.policy.unique():
        r = c[(c.scope == "overall") & (c.policy == pol)].iloc[0]
        num[f"L_change_{pol}"] = (r.change_pct, r.ci95_lo, r.ci95_hi)
    r = g[(g.scope == "graph") & (g.comparison == "E2 vs Index+S")]
    num["L_indexS_n_within_0.5"] = int((r.gap_relabelled_pct.abs() <= 0.5).sum())
    num["L_indexS_n_negative"] = int((r.gap_relabelled_pct < 0).sum())
    num["L_indexS_sorted"] = r.set_index("graph").gap_relabelled_pct.round(2).sort_values().to_dict()
    for key in ("ws_r0.01", "ca_grqc", "small_sbm"):
        for cmp_ in comps:
            q = g[(g.scope == "graph") & (g.graph == key) & (g.comparison == cmp_)].iloc[0]
            num[f"L_{key}_{cmp_}"] = (q.gap_relabelled_pct, q.relabelled_ci95_lo, q.relabelled_ci95_hi, q.gap_original_pct)


if __name__ == "__main__":
    num = {}
    table_F(num)
    table_R(num)
    table_L(num)
    with open(os.path.join(OUT, "e2_fresh_numbers.txt"), "w") as f:
        for k, v in num.items():
            f.write(f"{k} = {v}\n")
    print(open(os.path.join(OUT, "e2_fresh_numbers.txt")).read())
