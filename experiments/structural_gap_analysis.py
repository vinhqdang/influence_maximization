"""Cross-graph analysis: MF-BWI-Fair's gap to repeated greedy (16 samples)
against structural statistics, over the paper's ten graphs and the nine
controlled structural graphs (results_structural/control)."""
import csv, os, sys, collections
import numpy as np
import networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import common, run_multigraph_validation as MV, run_large_community_sbm as LC, run_large_real_graphs as LR
import run_structural_control as SC

def stats(G):
    U = nx.Graph(G.to_undirected())
    U.remove_edges_from(nx.selfloop_edges(U))
    deg = np.array([d for _, d in U.degree()], float)
    return dict(n=U.number_of_nodes(), mean_degree=deg.mean(), k2_over_k=(deg**2).mean() / deg.mean(),
                avg_clustering=nx.average_clustering(U), transitivity=nx.transitivity(U))

def gap(path, rg_name, beta_max=0.5):
    by = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["sweep"] != "beta" or float(r["param"]) > beta_max + 1e-9:
            continue
        by[(float(r["param"]), int(r["trial"]))][r["algorithm"]] = float(r["time_avg_spread"])
    g = [(d["mf_bwi_fair"] - d[rg_name]) / d[rg_name] for d in by.values() if "mf_bwi_fair" in d and rg_name in d]
    return 100 * np.mean(g), 100 * np.std(g, ddof=1) / np.sqrt(len(g)), len(g)

R = os.path.join(HERE, "results_multigraph")
paper = [("main_benchmark", common.build_graph, "main_study_fullbudget", "repeated_greedy"),
         ("small_sbm", MV.build_small_sbm, "small_sbm", "repeated_greedy"),
         ("barabasi_albert", MV.build_barabasi_albert, "barabasi_albert", "repeated_greedy"),
         ("large_sbm", MV.build_large_sbm, "large_sbm", "repeated_greedy"),
         ("large_community_sbm", LC.CONFIG.build_graph, "large_community_sbm", "repeated_greedy"),
         ("real_facebook_686", MV.build_real_facebook_686, "real_facebook_686_fullbudget", "repeated_greedy"),
         ("real_facebook_348", MV.build_real_facebook_348, "real_facebook_348_fullbudget", "repeated_greedy"),
         ("real_facebook_3437", MV.build_real_facebook_3437, "real_facebook_3437_fullbudget", "repeated_greedy"),
         ("email_eu_core", LR.build_email_eu_core, "email_eu_core", "repeated_greedy_s16"),
         ("ca_grqc", LR.build_ca_grqc, "ca_grqc", "repeated_greedy_s16")]
rows = []
for name, build, d, rg in paper:
    s = stats(build()); m, se, k = gap(os.path.join(R, d, "beta_sweep.csv"), rg)
    rows.append(dict(set="paper", graph=name, **s, gap_vs_rg16_pct=m, gap_se=se, n_pairs=k))
C = os.path.join(HERE, "results_structural", "control")
for name in sorted(os.listdir(C)):
    p = os.path.join(C, name, "beta_sweep.csv")
    if not os.path.exists(p):
        continue
    s = stats(SC.build_graph(name)) if hasattr(SC, "build_graph") else {}
    m, se, k = gap(p, "repeated_greedy_s16")
    rows.append(dict(set="structural", graph=name, **s, gap_vs_rg16_pct=m, gap_se=se, n_pairs=k))
out = os.path.join(HERE, "results_structural", "gap_vs_structure.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['set']:10s} {r['graph']:22s} n={r['n']:5d} <k>={r['mean_degree']:6.2f} C={r['avg_clustering']:.3f} T={r['transitivity']:.3f} gap={r['gap_vs_rg16_pct']:+6.2f}±{r['gap_se']:.2f}")
x = np.array([r["avg_clustering"] for r in rows]); y = np.array([r["gap_vs_rg16_pct"] for r in rows])
print("Pearson r(clustering, gap) =", np.corrcoef(x, y)[0, 1])
