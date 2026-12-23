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
         r"instance; the last column is the paired difference in points. The design was fixed before the runs.}",
         r"\label{tab:fresh}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{lcrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{All 360} & \multicolumn{3}{c}{Mean by $n$} & Paired E2 minus \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
         r"Policy & Mean & Worst & 6 & 8 & 10 & policy \\", r"\midrule"]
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
                 + " & ".join(f"{v:.2f}" for v in by) + f" & {pr} \\\\")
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
         r"time-averaged spread, percent, with 95\% $t$-intervals over eight jobs per graph ($\beta\in\{0,0.3\}$, trials "
         r"4--7), and seconds per run measured in one batch. The last row gives the mean over the four graph means with "
         r"its $t$-interval. The design was fixed before the runs.}",
         r"\label{tab:rgr}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{lccccrrr}", r"\toprule",
         r" & \shortstack{E2 vs\\RGR$_{64}$} & \shortstack{E2-true vs\\RGR$_{64}$} & \shortstack{RGR$_{64}$ vs\\RG$_{64}$} & "
         r"\shortstack{E2 vs\\RG$_{64}$} & \multicolumn{3}{c}{Seconds per run} \\",
         r"\cmidrule(lr){6-8}",
         r"Graph &  &  &  &  & E2 & RG$_{64}$ & RGR$_{64}$ \\", r"\midrule"]
    jb = pd.read_csv(os.path.join(SRC, "R", "jobs.csv"))
    for g, lab in graphs:
        cells = []
        for c in cons:
            r = p[(p.group == g) & (p.contrast == c)].iloc[0]
            cells.append(f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{sgn(r.mean_job)}\\\\{{}}{iv(r.job_ci95_lo, r.job_ci95_hi)}\\end{{tabular}}")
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
    st = pd.read_csv(os.path.join(SRC, "C", "structure.csv")).set_index("graph")
    jb = pd.read_csv(os.path.join(SRC, "C", "jobs.csv"))
    e = jb[jb.algorithm == "e2"]
    L = [r"\begin{table}[t]",
         r"\caption{Controlled topology, $n=500$: gap of E2 to E2-static and to Index+S with the same learning, percent, "
         r"mean over 20 jobs per graph ($\beta\in\{0,0.3\}$, $B\in\{50,100\}$, five trials) with 95\% $t$-intervals over "
         r"jobs. WS: Watts--Strogatz with mean degree $k$ and rewiring $r$; HK: Holme--Kim with $m$ arcs per new node and "
         r"triangle probability $p_\triangle$. The design was fixed before the runs.}",
         r"\label{tab:topology}", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular}{llrrrcc}", r"\toprule",
         r"Family & Setting & \shortstack{Clust-\\ering} & \shortstack{Two-hop\\Jaccard} & \shortstack{Planned\\deficit (\%)} & "
         r"\shortstack{E2 vs\\E2-static} & \shortstack{E2 vs\\Index+S} \\", r"\midrule"]
    prev = None
    for g, r in st.iterrows():
        sub = e[e.graph == g]
        a = ti(sub.e2_minus_static_pct)
        b = ti(sub.e2_minus_indexS_pct)
        fam = "WS" if r.family == "WS" else "HK"
        key = (fam, r.k if fam == "WS" else r.m)
        if prev is not None and key != prev:
            L.append(r"\midrule")
        prev = key
        setting = (f"$k={int(r.k)}$, $r={r.r:g}$" if fam == "WS" else f"$m={int(r.m)}$, $p_\\triangle={r.p_tri:g}$")
        L.append(f"{fam} & {setting} & {r.clustering:.2f} & {r.two_hop_jaccard:.2f} & {100 * sub.static_deficit_mean.mean():.2f} & "
                 f"{sgn(a[0], 1)} {iv(a[1], a[2], 1)} & {sgn(b[0], 1)} {iv(b[1], b[2], 1)} \\\\")
        num[f"C_{g}"] = (a[0], b[0], r.clustering, r.two_hop_jaccard)
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_e2_topology.tex", L)
    num["C_regression"] = pd.read_csv(os.path.join(SRC, "C", "regression.csv")).round(4).to_dict("records")
    num["C_correlations"] = pd.read_csv(os.path.join(SRC, "C", "correlations.csv")).round(4).to_dict("records")
    for b in (0.0, 0.3):
        num[f"C_beta{b}"] = (e[e.beta == b].e2_minus_static_pct.mean(), e[e.beta == b].e2_minus_indexS_pct.mean())
    for B in (50, 100):
        num[f"C_B{B}"] = (e[e.budget == B].e2_minus_static_pct.mean(), e[e.budget == B].e2_minus_indexS_pct.mean())
    hk = e[e.family == "HK"]
    num["C_HK_all"] = (ti(hk.groupby("graph").e2_minus_static_pct.mean()), ti(hk.groupby("graph").e2_minus_indexS_pct.mean()))


if __name__ == "__main__":
    num = {}
    table_F(num)
    table_R(num)
    table_C(num)
    with open(os.path.join(OUT, "e2_fresh_numbers.txt"), "w") as f:
        for k, v in num.items():
            f.write(f"{k} = {v}\n")
    print(open(os.path.join(OUT, "e2_fresh_numbers.txt")).read())
