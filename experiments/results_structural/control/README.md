# Structural controller comparison

Script: `experiments/run_structural_control.py`
Shared harness: `experiments/multigraph_common.py`

## Question

How do the controllers compare when the network structure varies while the
size, mean degree, diffusion model and parameter ranges are held fixed?

## Graphs

All graphs have n = 500 and mean degree about 6. Each is an undirected simple
graph converted to a bidirected DiGraph with
`im_lab.graphs._to_digraph_both_directions`. Random seeds are derived from a
stable SHA-256 hash of the graph name (`multigraph_common.context_seed`).

| name | construction |
|---|---|
| `er` | Erdos-Renyi G(n, 6/(n-1)) |
| `regular` | random 6-regular |
| `cm_g2.5` | configuration model, degree pmf proportional to k^-2.5 on [kmin, 55], kmin = 3; self-loops and multi-edges removed |
| `ws_r0.01`, `ws_r0.2`, `ws_r1.0` | Watts-Strogatz, k = 6, rewiring probability 0.01, 0.2, 1.0 |
| `sbm_mu0.05`, `sbm_mu0.2`, `sbm_mu0.5` | 4 equal blocks of 125 nodes; mu = expected fraction of edges leaving a block; p_in = (1-mu)·375/7750, p_out = mu·1500/93750 (mean degree 6) |

`graph_stats.csv` reports the realised statistics. Realised mean degree is
not exactly 6 for `er`, `cm_g2.5` and the SBMs (sampling variation; for
`cm_g2.5` the removal of self-loops and multi-edges lowers the mean, see the
file).

## Fairness groups

- SBM graphs: the 4 planted blocks (`group` node attribute).
- All other graphs: greedy-modularity communities
  (`im_lab.graphs.assign_communities_as_groups`, method `greedy_modularity`).
  The preferred `min_size=100` gives a single group on `er`, `regular`,
  `cm_g2.5`, `ws_r0.2` and `ws_r1.0`, because every detected community is
  smaller than 100 nodes. For those graphs the threshold was lowered to the
  largest detected community size that yields 3-5 groups (communities below
  the threshold and isolated nodes form one residual group). `graph_stats.csv`
  column `group_source` gives the threshold used for each graph, or
  `planted_block` for the SBMs. `ws_r0.01` keeps the preferred 100 (4 groups).

The residual group on the modularity-based graphs is a catch-all for smaller
communities, not a meaningful demographic or structural category.

## Diffusion model and parameters

- Edge probabilities: p_plus ~ U(0.05, 0.15) per directed edge, redrawn per
  trial (`GraphConfig(p_plus_mode="range")`).
- Recovery rate q: U(0.05, 0.05), i.e. fixed at 0.05. No q sweep.
- Beta sweep: beta in {0.0, 0.15, 0.3, 0.5}. The true deactivation probability
  is beta · p_plus.
- Horizon T = 30 rounds; per-round budget B = 100; K = 20 one-shot seeds for
  the IMM baseline (cost 5 per CONVERT, so the budget-matched controllers
  convert at most 20 nodes per round when they only convert).
- Trials: 4 per (graph, beta).

## Algorithms

Every algorithm sees the same trial's graph, p_plus and q draw (same
`trial_seed`), and the simulator is run with its own RNG stream.

| algorithm | description |
|---|---|
| `imm` | one-shot IMM seed set (`imm_select`, epsilon 0.5, K = 20) applied at round 0, no further actions |
| `imm_reseed_maintain` | budget-matched IMM adaptation, variant `reseed_maintain` of `im_lab.baselines.imm_reseed`: each round first MAINTAINs active nodes (cost 1) by weighted out-degree, then spends the rest on CONVERTs (cost 5) of inactive nodes in IMM rank order |
| `mf_bwi_fair` | MF-BWI-Fair (`im_lab.mf_bwi_fair.run_mf_bwi_fair`), alpha_fair = 0 |
| `repeated_greedy_s4` | repeated greedy, vectorised (`repeated_greedy_vec`), 2-round lookahead, 4 common-random-number samples |
| `repeated_greedy_s16` | same, 16 samples |

The `imm_reseed_maintain` variant is the one that both re-seeds (CONVERT of
the next IMM-ranked inactive nodes) and maintains (MAINTAIN of active nodes),
i.e. the variant named "reseed_maintain" in the code.

Trajectory alignment: for `mf_bwi_fair`, `imm_reseed_maintain` and
`repeated_greedy_*`, the first simulated round is dropped so that the
trajectory starts after the first decision round, matching one-shot seeds
that are already active at round 0 (as in `multigraph_common.run_mfbwi_forward`).

## Metrics

- `time_avg_spread`: mean number of active nodes over the T rounds
  (trajectory index 1..T).
- `min_group_reach`: time-averaged fraction of each group that is active,
  minimum over groups.
- `runtime_s`: wall-clock time of the policy's forward run only (simulation
  and, for the adaptive controllers, their action selection). For `imm` this
  excludes IMM seed selection, which is recorded separately in
  `seed_select_runtime_s`. Runtimes are measured with 4 worker processes and
  another experiment may have been using the machine at the same time, so
  absolute values are approximate; relative values within a job are comparable.

## Files

- `summary.csv`: one row per (graph, beta, algorithm).
  - `graph`, `beta`, `algorithm`
  - `mean_time_avg_spread`, `std_time_avg_spread` (population std over trials)
  - `mean_min_group_reach`, `std_min_group_reach`
  - `mean_runtime_s`
  - `n_trials`
- `<graph>/beta_sweep.csv`: one row per (beta, trial, algorithm), all columns
  of `multigraph_common.metrics_row`:
  - `sweep` (always `beta`), `param` (beta value), `algorithm`, `trial`
  - `time_avg_spread`, `min_group_reach`, `runtime_s`
  - `n_seeds` (set for `imm` only), `round0_cost` (5 · n_seeds, `imm` only)
  - `group<g>_reach`: time-averaged reach fraction of group g (columns depend on the graph's group count)
  - `seed_select_runtime_s`: IMM seed selection time (`imm` rows only)
- `<graph>/checkpoint.jsonl`: one JSON record per completed (graph, beta, trial) job, with its rows. Re-running the script skips jobs already present.
- `graph_stats.csv`: one row per graph.
  - `n`, `arcs` (directed edges, = 2 × undirected), `undirected_edges`
  - `mean_degree`, `k2_over_k` (<k^2>/<k>), `avg_clustering` (networkx average clustering on the undirected graph)
  - `n_groups`, `group_source` (threshold used, or `planted_block`), `group_sizes` (semicolon-separated)
  - `modularity_groups`: Newman modularity of the group partition on the undirected graph

## Reproduction

    python3 experiments/run_structural_control.py            # all nine graphs, beta sweep, 4 trials
    python3 experiments/run_structural_control.py er         # one graph
    python3 experiments/run_structural_control.py --smoke    # er, beta=0.3, 1 trial (output in control_smoke/)

Options: `--betas 0.3,0.5`, `--trials N`, `--s16-graphs LIST` (run
`repeated_greedy_s16` only on the listed graphs), `--out-dir PATH`.

## Run notes

- Full run: 9 graphs × 4 beta values × 4 trials = 144 jobs, 4 worker
  processes, 549 s total wall-clock (about 9 min). Each graph took 50–60 s.
- Smoke test (`--smoke`: er, beta = 0.3, 1 trial; output in `control_smoke/`):
  16 s for one job, with per-algorithm forward times of imm 0.2 s,
  imm_reseed_maintain 0.4 s, mf_bwi_fair 0.5 s, repeated_greedy_s4 3.2 s,
  repeated_greedy_s16 11.8 s.
- The projected full-run time was far below the 3-hour limit, so
  `repeated_greedy_s16` ran on all nine graphs (no restriction).
- The group rule was adapted for five graphs (see Fairness groups above).
- `cm_g2.5` realised mean degree is 5.44, not 6. The sampled degree sequence
  has theoretical mean 6.07 with kmin = 3 and kmax = 55 (the closest integer
  kmin to 6); the shortfall comes from sampling variation and from removing
  self-loops and multi-edges (not separated further). kmin was not changed and
  no other graph was adjusted to compensate.
