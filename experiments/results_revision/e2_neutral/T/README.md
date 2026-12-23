# Part T: controlled topology under neutral tie-breaking (e2_neutral)

Protocol: experiments/results_revision/e2_neutral/PROTOCOL.md, section T. Driver: experiments/run_e2_neutral.py (`T`).
Graph construction, trial seeds, cell means, regression and correlations: reused from run_e2_fresh_topology.py
(FT.graph_specs, FT.get_graph, FT.fresh_seed, FT.analyse, FT.structure_rows). Stored comparison: e2_fresh/C.

## What ran
- 30 graphs (15 Watts-Strogatz, 15 Holme-Kim), n = 500; betas {0, 0.3}; budgets {50, 100}; trials 0-4. 600 jobs.
- Each job: replicates id, 0, 1, 2 of e2, e2_static and mfs_db (Index+S) on the frozen, relabelled instance with
  common random numbers. 7,200 runs in total (jobs.csv).
- Outcomes used by the analysis are the means over replicates 0-2 (jobs_replicate_mean.csv). The label effect
  uses id against that mean.

## Deviations and notes
- The common-random-number environment is keyed by (graph, beta, budget, trial), so the budgets do not share draws.
- The trial seeds are those of experiment C, and the graphs are the same objects; the earlier simulator seeds are not
  used (the environment is the common-random-number one).
- paired.csv pools the two budgets (the label is "T"). The regression and correlations follow FT.analyse, which keeps
  the budgets as separate cells (120 cells).
- The label effect is reported by graph and by family; the family means are unweighted means of the 15 graph means.

## Checks
- Replicate structure: the relabelled graphs are checked for node and arc attributes, degrees, group sizes and the
  arc mapping (run_e2_neutral.check_relabel) in every job; tests in tests/test_neutral_design.py.

## Results
Pooled over the 600 jobs (replicate mean; job-level 95% t-interval; graph-level interval over 30 graph means):
- E2 minus E2-static: +0.90% [0.81, 1.00] (jobs); graph means +0.90% [0.51, 1.30]; SD over replicates of the graph-level gap: 0.010.
- E2 minus Index+S: +0.74% [0.65, 0.82] (jobs); graph means +0.74% [0.38, 1.09]; SD over replicates: 0.013.

Label effect (100 (id - mean of replicates 0-2) / mean; family means over graph means):
- WS family: E2 -0.19%; E2-static -4.54%; Index+S -5.10%.
- HK family: E2 +0.00%; E2-static -0.00%; Index+S +0.01%.

Per WS graph (label effect of E2 with 95% t-interval over 20 jobs; label effect of E2-static and Index+S; the E2 gap to each
rank-once policy under the identity labels and under the replicate mean, in percent):

| graph | E2 label effect % [95% CI] | E2-static label effect % | Index+S label effect % | E2 vs E2-static: id | replicate mean | E2 vs Index+S: id | replicate mean |
|---|---|---|---|---|---|---|---|
| ws_k4_r0 | -1.26 [-1.79, -0.73] | -26.47 | -28.34 | 41.10 | 3.53 | 44.76 | 3.06 |
| ws_k4_r0.01 | -0.45 [-0.98, 0.09] | -10.88 | -12.38 | 15.68 | 3.42 | 17.82 | 3.49 |
| ws_k4_r0.05 | 0.02 [-0.47, 0.51] | -1.19 | -1.68 | 4.21 | 2.94 | 4.24 | 2.46 |
| ws_k4_r0.2 | 0.22 [-0.10, 0.54] | 0.33 | 0.50 | 1.45 | 1.56 | 0.86 | 1.15 |
| ws_k4_r1 | 0.37 [-0.06, 0.81] | -0.21 | -0.21 | 1.43 | 0.84 | 1.54 | 0.95 |
| ws_k8_r0 | -0.79 [-1.15, -0.44] | -18.22 | -21.14 | 24.01 | 1.99 | 28.35 | 1.55 |
| ws_k8_r0.01 | -0.05 [-0.28, 0.18] | -0.56 | -0.99 | 2.88 | 2.34 | 3.07 | 2.08 |
| ws_k8_r0.05 | -0.07 [-0.25, 0.12] | 0.27 | -0.30 | 2.00 | 2.34 | 1.95 | 1.71 |
| ws_k8_r0.2 | -0.18 [-0.42, 0.06] | -0.35 | -0.38 | 1.28 | 1.10 | 0.99 | 0.78 |
| ws_k8_r1 | 0.07 [-0.13, 0.26] | 0.06 | -0.02 | 0.32 | 0.31 | 0.34 | 0.25 |
| ws_k16_r0 | -0.51 [-0.81, -0.20] | -9.63 | -10.72 | 11.28 | 1.06 | 12.45 | 0.89 |
| ws_k16_r0.01 | 0.03 [-0.09, 0.16] | -0.70 | -0.60 | 1.68 | 0.93 | 1.31 | 0.66 |
| ws_k16_r0.05 | -0.01 [-0.12, 0.10] | -0.35 | -0.09 | 1.25 | 0.91 | 0.60 | 0.53 |
| ws_k16_r0.2 | -0.14 [-0.29, 0.00] | -0.19 | -0.15 | 0.49 | 0.44 | 0.31 | 0.30 |
| ws_k16_r1 | -0.17 [-0.27, -0.08] | 0.03 | 0.02 | -0.12 | 0.08 | -0.20 | -0.01 |

Regression (cells.csv, regression.csv: 120 cell means, graph-clustered sandwich SE, 29 df), outcome E2 minus E2-static:
- Full model: clustering +1.84 (clustered SE 3.36, p = 0.59); clustering x log2 mean in-degree +0.088 (SE 0.92, p = 0.92);
  R^2 = 0.38. The pre-stated pattern (positive clustering, negative interaction) is not present: the interaction has the
  opposite sign, and neither term is significant.
- Planned static deficit alone: coefficient 2.79 (SE 0.345, p = 6e-9), R^2 = 0.61.
- Outcome E2 minus Index+S: clustering +1.31 (p = 0.69), interaction +0.092 (p = 0.92); deficit alone 2.28 (SE 0.34), R^2 = 0.48.
- Stored experiment C (e2_fresh/C, identity labels): clustering +22.3 (p = 0.43), interaction -2.88 (p = 0.71); deficit alone
  5.50 (SE 1.18), R^2 = 0.73. The two runs differ in seeds and labels, and the coefficients are not decomposed here;
  the scale difference is not attributed to the label effect.

Spearman correlations (30 graph means, replicate means):
- E2 minus E2-static: planned static deficit rho = 0.906 (p = 6e-12); two-hop Jaccard 0.862 (p = 9e-10); clustering 0.568 (p = 0.001); mean in-degree -0.252 (p = 0.18).
- E2 minus Index+S: planned static deficit 0.826 (p = 2e-8); two-hop Jaccard 0.785 (p = 3e-7); clustering 0.447 (p = 0.013); mean in-degree -0.226 (p = 0.23).
- Stored C, identity labels (for comparison): planned deficit 0.861; two-hop Jaccard 0.860; clustering 0.568; mean in-degree -0.172.

Files: jobs.csv (all runs), jobs_replicate_mean.csv (inputs of the analysis), cells.csv, regression.csv, correlations.csv,
structure.csv, label_effect.csv, paired.csv, runtime.csv, checkpoint.jsonl.
