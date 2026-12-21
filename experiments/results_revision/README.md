# Revision experiments (E1–E4)

Four new experiment drivers for the revision of the MF-BWI-Fair manuscript. All outputs of this
directory are new; no existing results file is read-modified or overwritten. Existing library and
harness code is unchanged. Shared helper code lives in `experiments/revision_common.py`.

Run order used for the reported numbers: E2 (`run_revision_stress.py`), E1 (`run_revision_baselines.py`),
E3 (`run_revision_misspec.py`), E4 (`run_revision_realizations.py`). Every script was smoke-tested on a
single job first (outputs of the smoke runs are in `_smoke/`, which is not part of the results).
Each script takes `--smoke` (one job) and `--workers` (default 2, refuses more than 2). Each job is
checkpointed to `<exp>/checkpoint.jsonl`, one JSON line per finished job; a restarted run skips
finished jobs.

## Shared conventions

- Budget B = 100 per round, horizon T = 30 (the harness runs T+1 rounds and drops the first state, and
  `multigraph_common.metrics_row` drops the first state again). This is the same convention as the
  existing harnesses; `time_avg_spread` is the mean active count over the resulting states.
- `min_group_reach` = minimum over groups of the time-averaged group reach fraction
  (`multigraph_common.group_reach_fractions`).
- Seeds follow `multigraph_common.context_seed`. Trial parameters are drawn with
  `multigraph_common._assign_params` (per-edge `p_plus ~ U(lo, hi)`, per-node `q`), the same as the
  structural and main studies. `mf` and `rg16` use the exact seeds of the stored structural control and
  main-study runs, which makes them reproducible (see `baselines/reproduction_check.csv`).
- `gap_pct_vs_rg16` = `100 * (X - RG16) / RG16`, with RG16 = `repeated_greedy_s16` (lookahead 2, 16 CRN
  samples, true parameters) from the same job.
- Confidence intervals: two-sided Student-t, 95%. In a summary row the interval is over the jobs in
  that row (for example the trials of one graph and beta). ALL rows pool the jobs of every graph and beta.

## Scripts

### `experiments/run_revision_baselines.py` (E1, component baselines)

- Graphs: `er`, `ws_r0.2`, `ws_r0.01`, `cm_g2.5` (n=500, same builders and instances as
  `run_structural_control.py`), and `main` (the 120-node benchmark, `run_main_study_fullbudget.CONFIG`).
- beta in {0, 0.3}, q = 0.05, trials 0..3, so 40 jobs.
- Algorithms (each job):
  - `mf`: MF-BWI-Fair default.
  - `mf_s`: MF-BWI-Fair with `spillover=1.0`, mode `exact`.
  - `indep_arm`: network-blind independent-arm index policy (`im_lab/indep_arm.py`). Each node has
    Beta(1,1) posteriors over its own `a_v = P(0->1)` and `b_v = P(1->0)`, updated only from its
    transitions in rounds where it received NONE. Indices come from `closed_form_index.node_indices`
    with the same welfare weights, gamma and costs as MF-BWI-Fair, and the same budget allocation
    (descending index, then leftover fill).
  - `myopic`: MF-BWI-Fair with gamma = 0.01.
  - `utilitarian`: MF-BWI-Fair with alpha_fair = 1.0.
  - `true_params`: MF-BWI-Fair with posterior means pinned to the truth (p_plus, beta*p_plus, q), no
    spillover.
  - `rg16_est`: repeated greedy (vectorized, lookahead 2, 16 CRN samples) given parameters estimated
    every round from the simulator's trial observations. p_plus and p_minus are per-edge posterior
    means, q is per-node, and `beta_hat = sum(p_minus means) / sum(p_plus means)` clipped to [0, 0.99].
  - `rg16`: repeated greedy with the true parameters (reference).
- Reproduction check: `mf` and `rg16` are compared with the stored rows of
  `results_structural/control/<g>/beta_sweep.csv` and `results_multigraph/main_study_fullbudget/beta_sweep.csv`.
  Result: 72/72 match exactly (`reproduction_check.csv`).
- Outputs:
  - `jobs.csv`: `graph, beta, q, trial, algorithm, sweep, param, time_avg_spread, min_group_reach,
    runtime_s, gap_pct_vs_rg16, group0_reach..group3_reach, n_seeds, round0_cost`. One row per job and
    algorithm.
  - `summary.csv`: `graph, beta, algorithm, n_jobs, mean_time_avg_spread, mean_min_group_reach,
    mean_gap_pct_vs_rg16, gap_ci95_lo, gap_ci95_hi, mean_runtime_s`. Rows with graph or beta = ALL pool jobs.
  - `reproduction_check.csv`: `graph, beta, trial, algorithm, stored_algorithm, time_avg_spread,
    stored_time_avg_spread, max_abs_diff, match_1e9`.

### `experiments/run_revision_stress.py` (E2, spillover where state matters)

- Graphs: `regular` (random 6-regular), `ws_r0.01`, `er` (n=500).
- Per-edge `p_plus ~ U(0.15, 0.30)`, drawn once per (graph, trial) and shared by every beta and q cell
  (paired design). beta in {0.5, 0.9}, q in {0.1, 0.2}, trials 0..3, so 48 jobs.
- Algorithms: `mf` (spillover 0), `mf_s` (spillover 1.0, `exact`), `mf_s_pos` (spillover 1.0, `positive`:
  the backfire part of Delta is clipped at 0), `mf_s_deg` (spillover 1.0, `degree`: Delta replaced by
  pp[v,j]), and `rg16`.
- Outputs:
  - `jobs.csv`: `graph, beta, q, trial, algorithm, sweep, param, time_avg_spread, min_group_reach,
    runtime_s, gap_pct_vs_rg16, group*_reach, n_seeds, round0_cost`.
  - `summary_algorithms.csv`: `graph, beta, q, algorithm, n_jobs, mean_gap_pct_vs_rg16, gap_ci95_lo,
    gap_ci95_hi, mean_time_avg_spread, mean_min_group_reach`. Rows with ALL pool the other factor.
  - `summary_paired.csv`: `graph, beta, q, contrast, n_jobs, mean_diff_pp, diff_ci95_lo, diff_ci95_hi`.
    The contrasts are `exact_minus_degree` (the headline contrast), `exact_minus_positive` and
    `exact_minus_mf`. Each value is the mean over jobs of the difference of the two gaps to RG16, in
    percentage points. Gaps are `(X - RG16)/RG16`, so a larger gap is better: a positive difference
    means `exact` is closer to (or above) RG16 than the comparison.

### `experiments/run_revision_misspec.py` (E3, misspecification)

- Graphs: `main` (120-node benchmark), `er` and `ws_r0.2`. beta = 0.3, q = 0.05, trials 0..3, so 48 jobs.
- Variants of the true dynamics or learning (the controllers are unchanged; they still assume the
  paper's model):
  - `lapse` (a): environment from `im_lab/simulator_misspec.py`. An active node that has been active for
    tau consecutive rounds (tau counts the current round; nodes active at the start have tau = 1) lapses
    with probability `min(0.9, q*(1 + tau/5))`. Controllers learn from the observed trials. RG uses the
    true base parameters.
  - `dose` (b): backfire trial probability `beta*p*1.5` when the target has >= 3 active in-neighbours
    (counted at the start of the round), `beta*p*0.5` otherwise, capped at 1. Controllers learn. RG uses
    the true base parameters.
  - `pess` (c): base environment. Controllers receive no trial observations and use fixed
    `p_plus, p_minus` scaled by 0.5 and `q` by 2.0. RG is given the same fixed values, with
    `beta_hat = sum(p_minus)/sum(p_plus)`.
  - `opt` (c): as `pess` with `p` scaled by 2.0 and `q` by 0.5.
  - All fixed values are clipped to [0, 0.99].
- Algorithms: `mf`, `mf_s` (spillover 1.0 exact), `rg16`, and `imm` (one-shot IMM seeds, selected on the
  true base p_plus as in `run_structural_control.py`, then forward with no further actions). On the base
  environment the IMM forward loop reproduces the stored structural IMM row for (er, beta 0.3, trial 0)
  exactly; this was checked once, not for every job.
- Outputs:
  - `jobs.csv`: `graph, variant, beta, q, trial, algorithm, sweep, param, time_avg_spread, min_group_reach,
    runtime_s, n_seeds, gap_pct_vs_rg16, round0_cost, group*_reach`.
  - `summary.csv`: `graph, variant, algorithm, n_jobs, mean_gap_pct_vs_rg16, gap_ci95_lo, gap_ci95_hi,
    mean_time_avg_spread, mean_min_group_reach`. ALL graph rows pool the 3 graphs x 4 trials.

### `experiments/run_revision_realizations.py` (E4, graph realizations)

- For each of the 9 families of `run_structural_control.py`, 8 independent instances with seeds
  `context_seed(family, 'realization_instance', k)`, k = 0..7. Seeds differ from the original instance.
  The builder is the structural one, with an explicit seed. Smoke run check: with the original seed the
  builder reproduces `run_structural_control.build_graph` exactly for all 9 families (arcs and groups).
- Per instance: beta in {0, 0.3}, q = 0.05, trials 0..1, so 288 jobs.
- Algorithms: `mf`, `mf_s` (spillover 1.0 exact), `rg16`.
- Outputs:
  - `jobs.csv`: `family, instance, beta, q, trial, algorithm, sweep, param, time_avg_spread,
    min_group_reach, runtime_s, avg_clustering, gap_pct_vs_rg16, group*_reach`.
  - `instances.csv`: `family, instance, n_jobs, avg_clustering, gap_mf_pct, gap_mf_s_pct,
    mean_rg16_time_avg_spread`. Each instance gap is the mean over its 4 jobs. `avg_clustering` is
    `networkx.average_clustering` of the undirected version of the instance.
  - `summary.csv`: `family, n_instances, mean_gap_mf_pct, ci95_lo_mf, ci95_hi_mf,
    between_instance_sd_gap_mf, mean_gap_mf_s_pct, ci95_lo_mf_s, ci95_hi_mf_s,
    between_instance_sd_gap_mf_s, mean_diff_mf_s_minus_mf_pp, ci95_lo_diff, ci95_hi_diff,
    mean_avg_clustering, sd_avg_clustering`. The interval is random-effects style, over the 8 instance
    means (t with 7 df).

## Library additions (no change to existing behaviour)

- `im_lab/indep_arm.py`: `IndepArmPolicy`, `run_indep_arm`.
- `im_lab/simulator_misspec.py`: `simulate_step_misspec` (variants `none`, `lapse`, `dose`) and
  `MisspecStepper`. The `none` variant reproduces `simulator.simulate_step` exactly (tested).
- `tests/test_revision_components.py`: tests for both modules.

## Deviations and interpretation

- `experiments/revision_common.py` is a helper module, not a `run_revision_*.py` driver. It holds the
  shared loops, the checkpointed pool, and the t-interval helper.
- The summary CIs are over the jobs in each row, as described under Shared conventions. The spec's
  "t-interval over trials" is read this way.
- E3 (c): the true p_minus of the simulator is `beta * p_plus`, so the scaled fixed value is
  `scale * beta * p_plus`, and the scale applies to p_minus as well as p_plus.
- Worker processes never exceed 2 (`--workers` refuses more). The other job sharing the machine is
  not controlled by these scripts.

### `experiments/run_revision_exact_dp.py` (exact optimum on small graphs)

- 80 instances: n in {6, 8}, 40 each; graph kinds er, ws, star, two joined cliques; p_plus ~ U(0.05, 0.3);
  beta in {0, 0.3, 0.6}; q in {0.05, 0.2}; two initially active nodes; B = 5 (CONVERT 5, MAINTAIN 1); T = 6.
- V* by backward induction over all 2^n states and all feasible action sets. Deterministic policies
  (`mf`, `mf_s`, `myopic` with gamma = 0.01, `degree`, `none`) are evaluated exactly by the same recursion;
  the index policies get the true parameters. `rg16` is estimated with 2,000 Monte Carlo episodes.
- `transition_check.csv`: the analytic transition law against `simulator.simulate_step` (max deviation 0.006).
- Outputs: `exact_dp/per_instance.csv`, `exact_dp/summary.csv` (mean, min, 10th percentile of value/V*, share
  within 1%), `exact_dp/run_meta.json`.

## E5 and E6 (sensitivity and runtime scaling)

### `experiments/run_revision_sensitivity.py` (E5, fairness floor and Beta prior)

- Same graphs, beta grid, q, trials, seeds, budget and horizon as E1 (`er`, `ws_r0.2`, `ws_r0.01`,
  `cm_g2.5`, `main`; beta in {0, 0.3}; trials 0..3). Runs go through `revision_common.controller_run`.
- RG16 is not re-run: the reference is the stored E1 `rg16` row of the same (graph, beta, trial).
  `gap_pct_vs_rg16 = 100 * (X - RG16) / RG16`.
- Settings:
  - (a) fairness floor: `alpha_fair` in {0.0 (the E1 default; `DEFAULT_ALPHA_FAIR` of the structural and
    main configs), -8.0} x `u_floor` in {1e-2, 1e-3, 1e-4}, Beta(1,1) prior.
  - (b) prior: (alpha0, beta0) in {(1,1), (0.5,0.5), (1,9)}, `alpha_fair` 0.0, `u_floor` 1e-3.
  - Policies in every setting: `mf` (spillover 0) and `mf_s` (spillover 1.0, exact).
- Summary CI: t-interval (95%, 19 df) over the 20 graph-trial units; each unit is the mean of its two
  betas. Mean min-group reach is over all 40 jobs of the setting and policy.
- Reproduction check (`reproduction_check.csv`, 200 rows): the default-setting `mf` and `mf_s` runs
  (both `alpha0_floor0.001` and `prior_a1_b1`, which are the E1 configuration) against the stored E1
  rows, and `mf` against the stored structural / main beta-sweep rows. 200/200 match exactly
  (max |diff| = 0).
- Outputs (`sensitivity/`): `checkpoint.jsonl`, `jobs.csv` (one row per setting, policy, graph, beta,
  trial), `summary.csv` (one row per experiment, setting, policy; per-graph mean gaps in `gap_<graph>`
  columns), `reproduction_check.csv`.
- Findings: the floor has no effect on the means (identical to two decimals in the summary; it changes
  the outcome of 8 of the 80 graph, beta, trial, policy jobs, so it binds only occasionally). Setting
  alpha_fair = -8 changes every job relative to alpha 0 but moves the mean gap by under 0.5 points.
  The prior barely matters: (1,9) shifts `mf_s` by +0.7 points and `mf` by +0.4 points, and all
  CIs overlap.

### `experiments/run_scaling_spillover.py` (E6, runtime with the spillover correction)

- Same graphs, sizes, budgets, state construction, repeats (5) and timing method as
  `run_scaling_benchmark.py` (BA m=3, 3 groups, seed 42, budget max(20, n//20), one `choose_actions`
  call, median). Two variants are timed in the same run and interleaved repeat by repeat: `current`
  (no spillover) and `current_S` (spillover 1.0, exact).
- The three stored curves are not re-run. The figure reads them from
  `results_multigraph/diagnostics/runtime_scaling.csv`.
- Outputs:
  - `scaling_spillover/runtime_scaling_spillover.csv`: `n, m, budget, repeats, current_s, current_S_s,
    ratio_S_over_current`.
  - `paper/eswa/figures/runtime_scaling.png` (overwritten): the three stored curves plus the `current_S`
    curve, with power-law fits over n >= 1000 and the O(n) reference line anchored at the stored
    `current` point at n = 1000, as before.
- Result: the spillover correction costs no measurable time (ratio 0.88 to 1.06 across n; 1.02 at
  n = 100000). The log-log slope of `current_S` over n >= 1000 is 1.15 (stored `current` 1.17). A check
  on n = 1000 confirmed the spillover path is active: 20 of the 1000 nodes get a different action from the
  no-spillover run.
