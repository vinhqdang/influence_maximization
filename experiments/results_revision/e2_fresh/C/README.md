# Experiment C: controlled topology (e2_fresh)

Protocol: experiments/results_revision/e2_fresh/PROTOCOL.md, section C. Written by experiments/run_e2_fresh_topology.py.

Jobs: 600 (30 graphs x beta {0, 0.3} x B {50, 100} x trials 0-4); algorithm runs: 1800. Workers: 2 processes, OMP_NUM_THREADS=1. Wall time of the job computation: 809 s (first invocation, log in the scratch directory; the analysis was regenerated from the checkpoint afterwards). The machine is shared with another experiment (4 cores), so runtimes are under shared load.

## Hypothesis (stated before the runs)

The gap to a static ranking grows with clustering when mean degree is low and is small at high degree: positive clustering coefficient, negative clustering x log2-degree interaction.

## Result per gap (OLS on 120 cell means, clustered SE by graph, 29 df)

- **E2 minus E2-static**: clustering coef = 22.304 (clustered SE 28.064, p = 0.433); clustering x log2-degree = -2.879 (SE 7.780, p = 0.714); R^2 = 0.170. The pre-stated sign pattern is present (positive clustering coefficient: yes; negative interaction: yes), but neither term is significant at 0.05; the hypothesis is therefore NOT supported by these data.
  Planned static deficit alone: coef = 5.504 (SE 1.181, p = 6.51e-05, R^2 = 0.725).

- **E2 minus Index+S**: clustering coef = 24.992 (clustered SE 31.241, p = 0.43); clustering x log2-degree = -3.347 (SE 8.699, p = 0.703); R^2 = 0.163. The pre-stated sign pattern is present (positive clustering coefficient: yes; negative interaction: yes), but neither term is significant at 0.05; the hypothesis is therefore NOT supported by these data.
  Planned static deficit alone: coef = 6.152 (SE 1.214, p = 2.09e-05, R^2 = 0.734).

## Spearman correlations over 30 graph means

| gap | measure | rho | p | n |
|---|---|---|---|---|
| gap_e2_vs_static_pct | clustering | 0.568 | 0.00105 | 30 |
| gap_e2_vs_static_pct | mean_in_degree | -0.172 | 0.363 | 30 |
| gap_e2_vs_static_pct | two_hop_jaccard | 0.860 | 1.15e-09 | 30 |
| gap_e2_vs_static_pct | planned_static_deficit_pct | 0.861 | 1.01e-09 | 30 |
| gap_e2_vs_indexS_pct | clustering | 0.420 | 0.0209 | 30 |
| gap_e2_vs_indexS_pct | mean_in_degree | -0.073 | 0.7 | 30 |
| gap_e2_vs_indexS_pct | two_hop_jaccard | 0.760 | 1.1e-06 | 30 |
| gap_e2_vs_indexS_pct | planned_static_deficit_pct | 0.836 | 8.7e-09 | 30 |

Files: jobs.csv (per job and algorithm; gaps in percent), structure.csv (graph measures), cells.csv (120 cells with 95% t-intervals and mean planned deficit in percent), regression.csv, correlations.csv.

## Conventions and deviations

- Gap = 100 (E2 - X) / X in time-averaged spread, per job; cells average the 5 trials.
- Planned static deficit: mean over decisions of the logged deficit (percent of F(chosen)), averaged over trials in a cell; e2 is the only algorithm that logs it.
- Regression uses raw clustering and log2 mean in-degree (not centred); B/n = B/500.
- Clustered SE: sandwich with the factor G/(G-1)*(N-1)/(N-K), p-values from t with G-1 = 29 df. statsmodels is not installed; the sandwich is implemented in experiments/run_e2_fresh_topology.py.
- Graph construction: WS via networkx.watts_strogatz_graph, Holme-Kim via networkx.powerlaw_cluster_graph, both with the graph seed of run_structural_control (context_seed of the graph name), made bidirected by graphs._to_digraph_both_directions, groups by run_structural_control.assign_groups_3_to_5 (min_size 100 or the largest community size that gives 3-5 groups).
- Trial seeds and simulator seeds: SeedSequence base 20261225 (fresh_seed); the simulator seed is shared by the three algorithms of a job. Parameters per trial are the same across beta and B.
- Two-hop Jaccard uses the sampled pair estimator of run_e2_battery.structure_of (20000 pairs).
