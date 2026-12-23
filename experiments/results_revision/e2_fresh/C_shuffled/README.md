# Experiment C2: controlled topology on permuted node labels (e2_fresh)

C2 is experiment C (experiments/run_e2_fresh_topology.py: same 30 graphs, betas, budgets, trials, seeds, algorithms and analysis) run on the label-permuted graphs of ADDENDUM_label_order.md. The original results of C are in e2_fresh/C/ and are unchanged. Node labels: the original node at sorted position j is node perm[j], perm from SeedSequence([20261226, crc32(graph name)]).

Protocol: experiments/results_revision/e2_fresh/PROTOCOL.md, section C. Written by experiments/run_e2_label_order.py, which calls job_C, analyse() and write_readme() of experiments/run_e2_fresh_topology.py on the relabelled graphs.

Jobs: 600 (30 graphs x beta {0, 0.3} x B {50, 100} x trials 0-4); algorithm runs: 1800. Workers: 4 processes, OMP_NUM_THREADS=1. Wall time of the jobs and analysis of this run: 343 s (4 processes on a 4-core container).

## Hypothesis (stated before the runs)

The gap to a static ranking grows with clustering when mean degree is low and is small at high degree: positive clustering coefficient, negative clustering x log2-degree interaction.

## Result per gap (OLS on 120 cell means, clustered SE by graph, 29 df)

- **E2 minus E2-static**: clustering coef = 0.641 (clustered SE 3.095, p = 0.837); clustering x log2-degree = 0.557 (SE 0.853, p = 0.519); R^2 = 0.335. The pre-stated sign pattern is NOT present (positive clustering coefficient: yes; negative interaction: no), but neither term is significant at 0.05; the hypothesis is therefore NOT supported by these data.
  Planned static deficit alone: coef = 2.584 (SE 0.320, p = 6.64e-09, R^2 = 0.547).

- **E2 minus Index+S**: clustering coef = 0.921 (clustered SE 2.935, p = 0.756); clustering x log2-degree = 0.349 (SE 0.804, p = 0.667); R^2 = 0.361. The pre-stated sign pattern is NOT present (positive clustering coefficient: yes; negative interaction: no), but neither term is significant at 0.05; the hypothesis is therefore NOT supported by these data.
  Planned static deficit alone: coef = 2.173 (SE 0.310, p = 1.06e-07, R^2 = 0.429).

## Spearman correlations over 30 graph means

| gap | measure | rho | p | n |
|---|---|---|---|---|
| gap_e2_vs_static_pct | clustering | 0.572 | 0.000948 | 30 |
| gap_e2_vs_static_pct | mean_in_degree | -0.169 | 0.371 | 30 |
| gap_e2_vs_static_pct | two_hop_jaccard | 0.842 | 5.66e-09 | 30 |
| gap_e2_vs_static_pct | planned_static_deficit_pct | 0.859 | 1.25e-09 | 30 |
| gap_e2_vs_indexS_pct | clustering | 0.547 | 0.00178 | 30 |
| gap_e2_vs_indexS_pct | mean_in_degree | -0.323 | 0.0812 | 30 |
| gap_e2_vs_indexS_pct | two_hop_jaccard | 0.887 | 7.08e-11 | 30 |
| gap_e2_vs_indexS_pct | planned_static_deficit_pct | 0.839 | 6.78e-09 | 30 |

Files: jobs.csv (per job and algorithm; gaps in percent), structure.csv (graph measures), cells.csv (120 cells with 95% t-intervals and mean planned deficit in percent), regression.csv, correlations.csv.

## Conventions and deviations

- Gap = 100 (E2 - X) / X in time-averaged spread, per job; cells average the 5 trials.
- Planned static deficit: mean over decisions of the logged deficit (percent of F(chosen)), averaged over trials in a cell; e2 is the only algorithm that logs it.
- Regression uses raw clustering and log2 mean in-degree (not centred); B/n = B/500.
- Clustered SE: sandwich with the factor G/(G-1)*(N-1)/(N-K), p-values from t with G-1 = 29 df. statsmodels is not installed; the sandwich is implemented in experiments/run_e2_fresh_topology.py.
- Graph construction: WS via networkx.watts_strogatz_graph, Holme-Kim via networkx.powerlaw_cluster_graph, both with the graph seed of run_structural_control (context_seed of the graph name), made bidirected by graphs._to_digraph_both_directions, groups by run_structural_control.assign_groups_3_to_5 (min_size 100 or the largest community size that gives 3-5 groups).
- Trial seeds and simulator seeds: SeedSequence base 20261225 (fresh_seed); the simulator seed is shared by the three algorithms of a job. Parameters per trial are the same across beta and B.
- Two-hop Jaccard uses the sampled pair estimator of run_e2_battery.structure_of (20000 pairs).

## Comparison with experiment C (compare_with_C.csv)

Gap = 100 (E2 - X) / X in time-averaged spread, mean over the 20 jobs of a graph, 95% t-interval over jobs.

| graph | E2-static gap C | E2-static gap C2 | Index+S gap C | Index+S gap C2 |
|---|---|---|---|---|
| hk_m2_p0 | +0.40 [-0.37, +1.18] | +0.97 [+0.04, +1.90] | +0.35 [-0.49, +1.19] | +0.53 [-0.16, +1.22] |
| hk_m2_p0.25 | +0.86 [+0.22, +1.50] | +0.38 [-0.27, +1.04] | +0.56 [-0.06, +1.17] | +1.02 [+0.39, +1.65] |
| hk_m2_p0.5 | +0.19 [-0.59, +0.97] | +0.16 [-0.49, +0.81] | +0.07 [-0.70, +0.84] | +0.33 [-0.50, +1.16] |
| hk_m2_p0.75 | +0.81 [-0.01, +1.63] | +0.86 [+0.08, +1.64] | +0.06 [-0.49, +0.62] | +0.44 [-0.48, +1.36] |
| hk_m2_p1 | +0.36 [-0.43, +1.15] | +0.29 [-0.34, +0.92] | -0.15 [-1.02, +0.73] | +0.36 [-0.53, +1.26] |
| hk_m4_p0 | +0.52 [+0.14, +0.90] | -0.09 [-0.53, +0.36] | +0.17 [-0.19, +0.54] | -0.02 [-0.36, +0.33] |
| hk_m4_p0.25 | +0.06 [-0.28, +0.40] | +0.21 [-0.33, +0.75] | +0.04 [-0.40, +0.48] | +0.20 [-0.28, +0.67] |
| hk_m4_p0.5 | +0.21 [-0.01, +0.43] | +0.03 [-0.39, +0.44] | -0.01 [-0.30, +0.29] | +0.16 [-0.14, +0.46] |
| hk_m4_p0.75 | +0.74 [+0.39, +1.10] | +0.48 [-0.01, +0.97] | +0.30 [-0.09, +0.69] | +0.45 [+0.04, +0.86] |
| hk_m4_p1 | +0.58 [+0.26, +0.89] | +0.06 [-0.29, +0.40] | +0.30 [-0.00, +0.61] | +0.15 [-0.32, +0.63] |
| hk_m8_p0 | -0.22 [-0.43, -0.00] | -0.25 [-0.46, -0.04] | -0.13 [-0.32, +0.06] | -0.08 [-0.25, +0.09] |
| hk_m8_p0.25 | +0.12 [-0.05, +0.29] | +0.09 [-0.18, +0.37] | +0.19 [+0.02, +0.37] | -0.05 [-0.25, +0.14] |
| hk_m8_p0.5 | +0.02 [-0.27, +0.30] | -0.00 [-0.27, +0.26] | +0.07 [-0.18, +0.32] | -0.33 [-0.52, -0.14] |
| hk_m8_p0.75 | -0.02 [-0.26, +0.23] | -0.03 [-0.32, +0.27] | -0.28 [-0.51, -0.05] | +0.08 [-0.14, +0.30] |
| hk_m8_p1 | -0.06 [-0.25, +0.12] | -0.09 [-0.28, +0.11] | -0.07 [-0.28, +0.13] | -0.01 [-0.26, +0.23] |
| ws_k16_r0 | +11.14 [+10.72, +11.57] | +1.58 [+1.24, +1.92] | +12.63 [+11.84, +13.43] | +1.17 [+0.92, +1.42] |
| ws_k16_r0.01 | +1.95 [+1.55, +2.35] | +1.28 [+1.01, +1.54] | +1.49 [+1.24, +1.74] | +0.93 [+0.64, +1.22] |
| ws_k16_r0.05 | +1.60 [+1.16, +2.04] | +1.05 [+0.65, +1.46] | +1.09 [+0.74, +1.45] | +0.66 [+0.39, +0.93] |
| ws_k16_r0.2 | +0.48 [+0.22, +0.73] | +0.49 [+0.19, +0.79] | +0.21 [-0.01, +0.43] | +0.19 [-0.08, +0.46] |
| ws_k16_r1 | -0.26 [-0.47, -0.05] | +0.18 [-0.04, +0.40] | -0.31 [-0.50, -0.11] | -0.03 [-0.23, +0.17] |
| ws_k4_r0 | +41.55 [+32.81, +50.30] | +3.70 [+2.79, +4.60] | +44.91 [+35.54, +54.28] | +3.27 [+2.56, +3.99] |
| ws_k4_r0.01 | +16.00 [+13.97, +18.02] | +2.78 [+1.98, +3.59] | +17.93 [+15.54, +20.32] | +3.27 [+2.09, +4.45] |
| ws_k4_r0.05 | +4.31 [+3.68, +4.93] | +2.61 [+1.75, +3.48] | +4.77 [+3.79, +5.74] | +2.33 [+1.76, +2.90] |
| ws_k4_r0.2 | +1.17 [+0.59, +1.76] | +0.99 [-0.12, +2.09] | +1.08 [+0.12, +2.04] | +0.59 [-0.42, +1.60] |
| ws_k4_r1 | +1.61 [+0.93, +2.29] | +0.68 [+0.11, +1.26] | +1.12 [+0.54, +1.70] | +0.94 [+0.01, +1.86] |
| ws_k8_r0 | +23.25 [+20.83, +25.67] | +1.91 [+1.33, +2.50] | +26.66 [+22.84, +30.48] | +1.87 [+1.44, +2.30] |
| ws_k8_r0.01 | +3.00 [+2.44, +3.57] | +2.13 [+1.64, +2.62] | +2.70 [+2.18, +3.22] | +2.02 [+1.51, +2.54] |
| ws_k8_r0.05 | +2.45 [+1.97, +2.93] | +2.46 [+1.88, +3.03] | +2.33 [+1.58, +3.09] | +2.03 [+1.57, +2.49] |
| ws_k8_r0.2 | +1.20 [+0.70, +1.69] | +1.49 [+0.90, +2.08] | +1.21 [+0.82, +1.61] | +0.97 [+0.29, +1.65] |
| ws_k8_r1 | +0.47 [+0.12, +0.82] | -0.08 [-0.39, +0.24] | +0.32 [-0.10, +0.73] | +0.08 [-0.25, +0.41] |

Relative change of the mean spread from C to C2 (percent): hk_m2_p0: E2 +0.53, E2-static -0.03, Index+S +0.39; hk_m2_p0.25: E2 +0.22, E2-static +0.66, Index+S -0.23; hk_m2_p0.5: E2 +0.16, E2-static +0.12, Index+S -0.16; hk_m2_p0.75: E2 +0.09, E2-static +0.03, Index+S -0.29; hk_m2_p1: E2 +0.30, E2-static +0.39, Index+S -0.10; hk_m4_p0: E2 -0.23, E2-static +0.34, Index+S -0.06; hk_m4_p0.25: E2 +0.14, E2-static -0.01, Index+S -0.01; hk_m4_p0.5: E2 -0.09, E2-static +0.09, Index+S -0.25; hk_m4_p0.75: E2 +0.05, E2-static +0.31, Index+S -0.09; hk_m4_p1: E2 -0.18, E2-static +0.31, Index+S -0.04; hk_m8_p0: E2 +0.06, E2-static +0.09, Index+S +0.01; hk_m8_p0.25: E2 -0.10, E2-static -0.07, Index+S +0.14; hk_m8_p0.5: E2 -0.22, E2-static -0.21, Index+S +0.18; hk_m8_p0.75: E2 +0.07, E2-static +0.07, Index+S -0.27; hk_m8_p1: E2 -0.06, E2-static -0.04, Index+S -0.12; ws_k16_r0: E2 +0.62, E2-static +10.09, Index+S +11.98; ws_k16_r0.01: E2 -0.02, E2-static +0.64, Index+S +0.53; ws_k16_r0.05: E2 -0.28, E2-static +0.25, Index+S +0.14; ws_k16_r0.2: E2 +0.02, E2-static +0.01, Index+S +0.04; ws_k16_r1: E2 +0.35, E2-static -0.08, Index+S +0.07; ws_k4_r0: E2 +0.98, E2-static +34.34, Index+S +37.68; ws_k4_r0.01: E2 +0.08, E2-static +12.56, Index+S +13.88; ws_k4_r0.05: E2 -0.43, E2-static +1.12, Index+S +1.91; ws_k4_r0.2: E2 -0.24, E2-static +0.06, Index+S +0.30; ws_k4_r1: E2 -0.24, E2-static +0.59, Index+S -0.07; ws_k8_r0: E2 +0.80, E2-static +21.51, Index+S +24.49; ws_k8_r0.01: E2 +0.11, E2-static +0.95, Index+S +0.83; ws_k8_r0.05: E2 +0.15, E2-static +0.12, Index+S +0.40; ws_k8_r0.2: E2 +0.03, E2-static -0.25, Index+S +0.30; ws_k8_r1: E2 -0.22, E2-static +0.31, Index+S +0.01

Two-hop Jaccard in structure.csv is a sampled estimate (20000 pairs, seed 0) over pairs sorted by label, so its sample differs between C and C2; clustering and mean in-degree are identical.
