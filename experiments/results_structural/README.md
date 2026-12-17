# Structural dynamics results

Produced by `experiments/run_structural_dynamics.py` (run from the repository root).
Model and notation as in `im_lab/simulator.py`; mean-field formulas as in
`docs/structural_theory.md`, Sections 2 and 3. Dynamics are uncontrolled (every node
on NONE).

## Protocol

**Graphs.** Each family is one simple undirected graph on n = 1000 nodes with mean
degree about 6, converted with `graphs._to_digraph_both_directions` (every structural
edge gives both arcs, each with its own trials). The graph seed is a SHA-256 hash of
the family name.

- `regular`: `nx.random_regular_graph(6, n)`.
- `er`: `nx.gnp_random_graph(n, 6/(n-1))`.
- `cm_g2.5`, `cm_g3.0`: configuration model, degrees drawn from p(k) proportional to
  k^-gamma on [kmin, 77]. kmin is set by mixing two adjacent kmin values (a, a+1)
  with weight w so that the exact mean is 6 (a=2, w=0.8653 for gamma 2.5; a=3,
  w=0.5695 for gamma 3.0). The sampled sequence is adjusted by +-1 steps to sum to 6n.
  Self-loops and parallel edges are removed (`nx.Graph(nx.configuration_model(...))`),
  which lowers the mean degree slightly.
- `ws_r{r}`: `nx.watts_strogatz_graph(n, 6, r)`.
- `hk_t{t}`: `nx.powerlaw_cluster_graph(n, 3, t)`.
- `sbm_mu{mu}`: 4 equal blocks of 250 nodes. p_in = 6(1-mu)/249 and
  p_out = 6 mu/750, so that the expected fraction of a node's edges leaving its block
  is mu and the expected mean degree is 6.

**Dynamics.** Settings: `p0.05` (p = 0.05, q = 0.1), `p0.1` (p = 0.1, q = 0.1),
`wc` (p_arc = 1/indeg(v), q = 0.05). beta in {0, 0.15, 0.3, 0.6, 0.9}. Every run starts
with all nodes active and runs T = 300 rounds. Round t maps state t-1 to state t.
Stationary fraction = mean of the active fraction over t = 151..300. There are 5
replicates per (family, setting, beta), all on the same graph. Each replicate has its
own seed (SHA-256 of family, setting, beta, rep). The vectorized simulator is
`simulate_uncontrolled` in the script. Runs use 4 worker processes.

**fm counts.** For each round t in 151..300 and each active node, m is the number of
active in-neighbours at the start of round t (capped at 40; bin "40" means >= 40).
`active_node_rounds` counts the (node, round) pairs in each bin, and `deactivations`
counts those in which the node is inactive after the round. Counts are summed over the
5 replicates.

**Predictions.** Computed once per (family, setting, beta); repeated on each row.
- `pred_hmf`: annealed degree-based mean field, sum_k P(k) rho_k, with P(k) the
  empirical degree distribution and homogeneous p. Theta is found by fixed-point
  iteration from Theta = 1 (tolerance 1e-12, at most 10000 iterations). Empty for
  `wc`, where p is not homogeneous.
- `pred_qmf`: quenched individual-based mean field with the actual per-arc p and
  per-node q. Damped iteration rho <- 0.5 rho + 0.5 A/(A+F) from rho = 1 until the
  maximum change is below 1e-10 (at most 5000 iterations). The prediction is mean rho
  over nodes.

All predictions converged within their iteration limits.

## Files

**graph_stats.csv** (one row per family)
- `family`: family label.
- `n`: number of nodes.
- `undirected_edges`: number of undirected edges after self-loop removal.
- `mean_degree`: 2E/n.
- `k2_over_k`: <k^2>/<k>.
- `max_degree`: maximum degree.
- `avg_clustering`: mean local clustering coefficient.
- `transitivity`: global clustering coefficient.
- `degree_assortativity`: Pearson degree correlation over edges (NaN for the regular
  graph, where the variance is zero).
- `modularity`: Newman modularity of the partition in `modularity_partition`:
  `planted_blocks` for the SBM families, or `greedy_modularity` (networkx greedy
  modularity communities) otherwise.
- `n_communities`: number of communities in that partition.

**dynamics.csv** (one row per family, setting, beta, rep)
- `family`, `setting` (p0.05 / p0.1 / wc), `beta`, `rep`.
- `stationary_frac`: mean active fraction over rounds 151..300.
- `pred_hmf`: annealed degree-based prediction (NaN for `wc`).
- `pred_qmf`: quenched individual-based prediction.

**fm.csv** (one row per family, setting, beta, m; sums over the 5 replicates)
- `family`, `setting`, `beta`, `m` (`>=40` for the capped bin).
- `active_node_rounds`: number of active (node, round) pairs in bin m, rounds 151..300.
- `deactivations`: number of those pairs in which the node is inactive after the round.
- The deactivation frequency at bin m is `deactivations / active_node_rounds`. Under
  the model it is q at m = 0.

## Additional analyses

**gap_vs_structure.csv** (`experiments/structural_gap_analysis.py`). One row per
control graph with its structural statistics and a gap to RG16 pooled over the
stored result files. Its gap column pools only the beta sweep, restricted to
beta <= 0.5, from the stored MF-BWI-Fair results, and is kept for reference only. The paper's
figure `gap_structure` and the gaps and correlations quoted in the text take only
the structural columns from this file and pool the gaps from
`experiments/results_spillover/summary.csv` over the beta and q sweeps, weighted by
`n_pairs`.

**threshold_check.csv** (`experiments/run_threshold_check.py`). Erdos-Renyi and
configuration-model (nu = 2.5) graphs, n = 1000, q = 0.1, beta in {0, 0.5, 0.9},
p/p_c in {0.25, ..., 3} with p_c = q<k>/<k^2>, 4 replicates, T = 500. Columns:
stationary fraction, annealed and quenched predictions, and both thresholds
(`pc_hmf`, `pc_qmf` = q / lambda_max).

**threshold_scaling.csv** (`experiments/run_threshold_scaling.py`). Erdos-Renyi
graphs with n in {1e3, 1e4, 1e5}, beta in {0, 0.9}, p/p_c in {1.05, 1.1, 1.25, 1.5,
2}, 3 replicates, T = 600, averages over rounds 301..600.

**threshold_shift.csv, threshold_shift_estimates.csv**
(`experiments/run_threshold_shift.py`). Random 6-regular and Erdos-Renyi graphs with
n = 1e5, beta in {0, 0.3, 0.6, 0.9}, p/p_c in {1.0, 1.1, ..., 2.0}, 2 replicates,
T = 800, averages over rounds 401..800. The simulated threshold p* is the zero of a
linear fit of the stationary fraction against p over the points with fraction in
[0.02, 0.25].

**loss_structure figure** (`experiments/make_structural_figures.py`). Relative loss
1 - rho(0.9)/rho(0) from `dynamics.csv` against `avg_clustering` from
`graph_stats.csv`, with 95% delta-method intervals over the 5 replicates.

**threshold_round2.csv** (`experiments/run_threshold_round2.py`). Part A: Erdos-Renyi
graphs with n in {1e3 (24 replicates, new graph each), 1e4 (8), 1e5 (replicates 2-3 on
the graph of run_threshold_shift.py)}, q = 0.1, beta in {0, 0.9}. Part B: 6-regular,
n = 1e5, q = 0.5, beta in {0, 0.3, 0.6, 0.9}, 2 replicates. p/p_c in {1.0, ..., 2.0},
T = 800, averages over rounds 401..800.

**threshold_round3.csv** (`experiments/run_threshold_round3.py`). Part C
(stationarity): graphs of run_threshold_shift.py, q = 0.1, beta in {0, 0.9}, p/p_c in
{1.1, 1.2, 1.3} (plus 1.4, 1.5 at beta = 0.9), one run of T = 1600 rounds;
`frac_401_800` is the mean over rounds 401..800 (the window used elsewhere) and
`frac_second_half` the mean over rounds 801..1600. Part D: 6-regular, n = 1e5,
q = 0.5, beta in {0, 0.3, 0.6, 0.9}, p/p_c in {1.00, 1.05, ..., 1.40}, 4 replicates,
T = 800 (both columns equal the mean over rounds 401..800).

**threshold_summary.csv** (`experiments/analyze_thresholds.py`). Threshold estimates
per (family, n, q, grid, beta), where grid = 'fine' marks part D of threshold_round3.csv
and 'coarse' all other data, with bootstrap standard errors (3+ replicates), the same
estimator applied to the annealed mean-field curve (calibration), the offset between
the two, and the pair heuristic p(kappa-1) = f(1).

**clique_dynamics.csv, path_lengths.csv** (`experiments/run_clique_dynamics.py`).
Random clique graphs with homogeneous degree 6 (`clique4`: every node in two random
4-cliques, C = 0.40; `tri3`: Newman clustered random graph with three triangles per
node, C = 0.20), same protocol and columns as dynamics.csv plus graph statistics;
mean shortest path lengths of the WS, HK, ER, regular and clique graphs.

**matched_distance.csv** (`experiments/run_matched_distance.py`). Backfire loss at matched
distance from the annealed threshold: p = R q / kappa per graph instance, R in {3, 6},
q = 0.1, beta in {0, 0.9}; families regular, er, tri3, clique4, ws_r0.2, ws_r0.01,
hk_t0.0, hk_t0.9, cm_g2.5, three instances each (instance 0 is the graph of the
fixed-p runs), 5 replicates, T = 300, mean over rounds 151..300. Columns also give the
crossing point m_c(p, beta), the fraction of active node-rounds with m > m_c (the
active-neighbour histogram is uncapped here, MAX_M = 1000), the mean number of active
in-neighbours over active node-rounds, the instance's maximum degree, the mean active
fraction over rounds 151..225 and 226..300 (stationarity check), and the quenched
mean-field prediction. Figure: `figures/loss_matched.{pdf,png}`
(`make_structural_figures.py`, `figure_loss_matched`); losses are means of per-instance
losses with standard errors over instances.
