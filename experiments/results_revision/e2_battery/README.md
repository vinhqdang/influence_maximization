# Final experiment battery for the frozen policy e2

Run date: 2026-12-23 (UTC). Machine: 4-core Linux container, Python 3.13, numpy 2.5.3, scipy 1.18.1.
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`. At most 3 worker processes
(`revision_common.run_jobs`, checkpointed per job). Part T ran alone, with one process.

Code (new files only; no existing tracked file was edited):
- `experiments/e2_common.py`: all policy classes of the battery (E2Base, E2DB, E2EB, E2Beta11, E2True,
  CostateDB, MFSDB, MFDB, DegBetaEstimator, pinned planners for timing).
- `experiments/run_e2_battery.py`: job functions and the paired statistics for parts V, A, S, D, T, I.

Outputs: `experiments/results_revision/e2_battery/{V,A,S,D,T,I}/` (`jobs.csv`, `paired.csv`, plus
`checkpoint.jsonl` for the checkpointed parts). Part-specific extras: `V/repro_ci_eb.csv`,
`A/heldout_coverage.csv`, `D/summary.csv`, `D/run_meta.json`, `T/fits.csv`, `I/structure.csv`,
`I/correlations.csv`.

## Frozen configuration (no tuning was done)

e2 = `TwoStepPolicy(terminal="finite", total_rounds=N, select="best2", recompute_every=1)` with
`EBDegreeSharedBetaMixin` learning, where N is the number of decisions of the run
(cfg.T + 1 = 31 in the controller harness; T = 6 in the exact DP). The finite terminal convention is
the one in `im_lab/twostep_policy.py` (call index k, R = N - 1 - k later rounds, capped at 60).

| name | definition |
|---|---|
| e2 | the frozen policy (logs the planned static deficit and the gain-win fraction) |
| e2_true | same planner, true parameters (`learn="none"`) |
| e2_static | e2 with `recompute_every=None`, `select="ratio"` (same EB learning) |
| e2_eb | e2 with `EBPoolingMixin` (global pooling, separate p_minus) |
| e2_beta11 | e2 planner with the plain Beta(1,1) per-item posterior means |
| ci_db | `CostatePolicy` with `CS_KW` (run_costate_validation) + `EBDegreeSharedBetaMixin` |
| mfs_db | `MFBWIFair(spillover=1.0)` + `EBDegreeSharedBetaMixin` |
| mf_db | `MFBWIFair(spillover=0.0)` (constructed as the stored mf_bwi_fair runs) + `EBDegreeSharedBetaMixin` |
| rg16_est_db | repeated greedy, 16 CRN, lookahead 2, estimates from `DegBetaEstimator` (mirror of `EBBetaEstimator`; beta_hat is the shared beta of the EB rule) |

Stored columns used unchanged: rg16, rg64, rg16_est, rg16_est_eb, ci_eb, ci_true, ci_b11, mf_s,
mf_s_eb (validation and stress), and rg16, rg64, mf_bwi_fair, mf_bwi_fair_spill (all-graph sweeps).

Per run (e2 only): the planned static deficit, mean over decisions of
(F(chosen) - F(static-ranking)) / F(chosen), with the static-ranking set computed in the same state with
the same estimates; its time is subtracted from the run's runtime. Positive values mean the chosen set
is planned to be better than the static set. The fraction of decisions won by the gain-ordered
candidate and the fraction where the chosen set equals the static set are also logged. A check on one
state confirmed that the logged "same set" flag equals the actual e2_static action set (3/3 states).

## Parts

**V (held-out validation).** The 80 jobs of `costate_validation` (er, ws_r0.2, ws_r0.01, cm_g2.5, main;
beta 0 and 0.3; trials 4-11; q = 0.05). All nine new algorithms run (the eight plus rg16_est_db);
stored references for the same jobs. Reproduction check before the full run: re-running ci_eb on the
first three jobs reproduces the stored time-averaged spread and min-group reach exactly (|diff| = 0
for all three; `V/repro_ci_eb.csv`).

**A (all graphs).** The 19 graphs of `run_costate_allgraphs.py`, same betas and parameters.
- *dev* = the trials of the stored run: 0-3 (0-1 on ca_grqc). 336 jobs. The new algorithms run on dev:
  the eight; ci_eb, mf_s_eb, ci_true, rg16, rg64, mf_bwi_fair, mf_bwi_fair_spill are stored.
- *heldout* = trials 4-7 where stored rg16 and mf_bwi_fair rows exist. 132 jobs. Coverage
  (`A/heldout_coverage.csv`): main 24 jobs (trials 4-7, 6 betas), real_facebook_686, _348, _3437 24 each,
  small_sbm 8, barabasi_albert 8, large_community_sbm 8 (trials 4-5 only), email_eu_core 12 (trials 4-5
  only). No heldout trials are stored for large_sbm, ca_grqc (stored trials 0-2) or the nine n = 500
  control graphs (stored trials 0-3). On heldout the stored references are used, and ci_eb, mf_s_eb and
  ci_true are run too (they are stored only for dev).
- rg16_est_eb and rg16_est_db are not run in A (not among the eight, and rg16_est_eb is not stored for
  these jobs). Contrasts against them therefore appear only in V and S.

**S (stress).** Three regimes of `run_costate_stress.py` (hetero_q, wc, hetero_both), er and ws_r0.01,
betas 0 and 0.3, trials 4-9: 24 jobs per regime. New: e2, e2_true, mfs_db. Stored: the eight stored
algorithms of the stress run. The regime overwrite is applied through the stored `assign`.

**D (exact optimum).** The 80 tiny instances of `run_revision_exact_dp.py` (n = 6, 8; T = 6; B = 5).
The DP objective is the undiscounted sum over the T decision rounds of the number of active nodes
after each round. The planner's gamma = 0.9 (as in the stored MF rows). The e2 planner with true
parameters is evaluated twice, once with terminal "index_gap" (stationary table) and once with
terminal "finite" and total_rounds = T = 6, call index t at round t. The finite table is round-dependent,
so it is evaluated by backward recursion over the rounds (`evaluate_timed`). Reproduction: the
index-gap values equal the stored twostep_dp3 `value_best2` exactly on all 80 instances (max |diff| = 0.0).

**T (scaling).** Barabasi-Albert, m = 3, three groups, seed 42, budget max(20, n // 20), alpha_fair = 0,
state with n // 20 active nodes, as the stored `run_scaling_spillover` protocol. Five calls per size
(no warm-up), median reported, each call on the same policy and state, with total_rounds = 5 for e2.
Three timings per planner: end to end (`choose_actions`, includes the pooled estimate), planner alone
(posterior means pinned to the values the estimator gives at the prior state), estimator alone
(`posterior_means()`). Same for mfs_db. Exponents are log-log least squares over n >= 1000.
The estimator is timed at the prior state (no observations), as in the stored protocol. Its cost does
not depend on the values, only on the number of tracked keys and the pooling loops.

**I (structure).** For the 19 graphs: average clustering of the undirected projection, mean in-degree,
and mean Jaccard overlap of in-neighbourhoods over node pairs at undirected distance 1 or 2 (all pairs
enumerated; a uniform sample of 20000 with seed 0 where there are more). Joined with the per-graph mean of
(e2 - e2_static)/e2_static (dev and heldout pooled) and the per-graph mean planned static deficit (e2
runs, dev and heldout pooled).

## Statistics

Paired differences are (X - Y)/Y in percent (minimum-group-reach differences are in percentage points).
Each row has the job-level mean and 95% t-interval (n_jobs) and, where more than one graph is present,
the graph-level mean of per-graph means and its 95% t-interval (n_graphs). For contrasts against rg64,
two one-sided t-tests on the graph means give the TOST p-values for equivalence within +-1%
(`tost_p_lower`, `tost_p_upper`, `tost_p` = max). With 2 graphs (S) the test has 1 degree of freedom
and is very weak; there is no graph-level test in D (instances only).

## Timing caveats

- V, D, S and A ran with 3 workers on 4 cores, so each run shared the machine with two others. Runtimes
  within a part are comparable with each other but noisy.
- The stored runtimes (rg16, rg64, ci_eb, mf_s_eb, ...) come from earlier runs under other loads.
  Ratios against them are rough.
- The runtime of e2 is the policy loop minus the static-ranking time (logged), so it is the e2 cost
  alone.
- Part T is the only timing with one process on an otherwise idle machine. The exponents are a fit
  over five sizes.

## Headline rows

**V (80 jobs, 5 graphs, trials 4-11).** Job-level 95% interval; graph-level from 5 graph means.

| contrast | mean % | job CI | graph CI | TOST (graph, +-1%) |
|---|---|---|---|---|
| e2 vs rg64 | +0.44 | [0.18, 0.71] | [0.15, 0.73] | p = 0.003 |
| e2 vs rg16 | +1.56 | [1.29, 1.84] | [1.38, 1.75] | |
| e2 vs ci_eb | +0.18 | [-0.02, 0.38] | [0.03, 0.33] | |
| e2 vs ci_db | +0.13 | [-0.05, 0.31] | [-0.17, 0.44] | |
| e2 vs mfs_db | +1.91 | [1.20, 2.63] | [-2.41, 6.24] | |
| e2 vs mf_db | +7.26 | [5.58, 8.93] | [-2.98, 17.49] | |
| e2 vs e2_static | +1.72 | [1.13, 2.30] | [-1.60, 5.03] | |
| e2 vs e2_eb | -0.03 | [-0.20, 0.15] | [-0.28, 0.23] | |
| e2 vs e2_beta11 | +3.81 | [3.41, 4.21] | [1.76, 5.85] | |
| e2 vs rg16_est_db | +1.97 | [1.71, 2.23] | [1.77, 2.17] | |
| e2 vs rg16_est_eb | +1.93 | [1.65, 2.21] | [1.74, 2.11] | |
| e2_true vs rg64 | +1.00 | [0.69, 1.32] | [0.62, 1.39] | p = 0.51 |
| e2_true vs ci_true | -0.01 | [-0.21, 0.19] | [-0.16, 0.14] | |
| mfs_db vs mf_s_eb | -0.12 | [-0.29, 0.05] | [-0.36, 0.12] | |

Minimum-group reach (pp): e2 vs rg16 +1.59 [1.33, 1.85] (graph level, 5 graphs: [1.40, 1.79]);
e2 vs mfs_db +1.61 [1.06, 2.16]; e2 vs ci_db +0.16 [-0.04, 0.35].

**A (all graphs).** Job-level intervals; graph-level intervals over the 19 graphs (9 with rg64, 8 with
heldout rg64).

| set | e2 vs | jobs | mean % | job CI | graph mean % | graph CI | TOST |
|---|---|---|---|---|---|---|---|
| dev | rg16 | 336 | +1.19 | [1.05, 1.33] | +1.27 | [0.85, 1.70] | |
| dev | rg64 | 184 (9 graphs) | -0.18 | [-0.33, -0.04] | -0.16 | [-0.55, 0.24] | p = 0.0006 |
| dev | ci_eb | 336 | +0.49 | [0.38, 0.61] | +0.40 | [0.14, 0.67] | |
| dev | ci_db | 336 | +0.09 | [0.00, 0.18] | +0.09 | [-0.08, 0.26] | |
| dev | mfs_db | 336 | +0.63 | [0.39, 0.87] | +0.81 | [-0.28, 1.91] | |
| dev | e2_static | 336 | +0.64 | [0.42, 0.86] | +0.84 | [-0.15, 1.84] | |
| heldout | rg16 | 132 | +0.73 | [0.52, 0.94] | +0.79 | [-0.04, 1.63] | |
| heldout | rg64 | 132 (8 graphs) | -0.28 | [-0.45, -0.11] | -0.38 | [-0.94, 0.18] | p = 0.018 |
| heldout | ci_eb | 132 | +0.71 | [0.52, 0.90] | +0.55 | [-0.03, 1.13] | |
| heldout | ci_db | 132 | +0.04 | [-0.08, 0.16] | +0.04 | [-0.14, 0.22] | |
| heldout | mfs_db | 132 | +0.07 | [-0.10, 0.24] | -0.03 | [-0.61, 0.55] | |
| heldout | e2_static | 132 | +0.03 | [-0.15, 0.22] | -0.12 | [-0.88, 0.64] | |
| both | rg16 | 468 | +1.06 | [0.94, 1.18] | +1.28 | [0.86, 1.70] | |
| both | rg64 | 316 (9 graphs) | -0.22 | [-0.33, -0.12] | -0.19 | [-0.62, 0.25] | p = 0.0013 |
| both | ci_eb | 468 | +0.56 | [0.46, 0.65] | +0.39 | [0.13, 0.65] | |
| both | ci_db | 468 | +0.08 | [0.01, 0.15] | +0.09 | [-0.07, 0.25] | |
| both | mfs_db | 468 | +0.47 | [0.29, 0.65] | +0.85 | [-0.24, 1.93] | |
| both | mf_db | 468 | +2.86 | [2.43, 3.28] | +4.07 | [1.13, 7.01] | |
| both | e2_static | 468 | +0.47 | [0.30, 0.63] | +0.87 | [-0.12, 1.86] | |
| both | e2_eb | 468 | +0.50 | [0.39, 0.60] | +0.30 | [0.03, 0.57] | |
| both | e2_beta11 | 468 | +2.79 | [2.60, 2.97] | +3.12 | [2.19, 4.06] | |

Minimum-group reach (pp, both sets): e2 vs rg16 +1.31 [1.18, 1.45]; e2 vs mfs_db +0.35 [0.19, 0.51];
e2 vs ci_db +0.06 [-0.02, 0.14].

Per graph (`A/paired.csv`, group rows). "H" = heldout, "D" = dev (used where heldout does not exist). The
heldout rows list the number of jobs (n) and the job-level 95% interval.

| graph | set | e2 vs rg16 | e2 vs rg64 | e2 vs mfs_db | e2 vs ci_db | e2 vs e2_static |
|---|---|---|---|---|---|---|
| main_study_fullbudget | H (24) | +1.95 [1.50, 2.41] | +0.53 [0.11, 0.96] | -0.02 [-0.33, 0.28] | +0.13 [-0.19, 0.46] | +0.12 [-0.21, 0.45] |
| small_sbm | H (8) | -0.14 [-0.86, 0.58] | -1.77 [-2.94, -0.61] | -1.34 [-2.01, -0.67] | +0.27 [-0.72, 1.26] | -1.99 [-2.89, -1.10] |
| barabasi_albert | H (8) | +1.65 [1.14, 2.16] | -0.01 [-0.42, 0.39] | -0.16 [-0.54, 0.21] | -0.19 [-0.58, 0.21] | -0.34 [-0.62, -0.05] |
| large_sbm | D (16) | +1.94 [1.75, 2.13] | -- | +0.05 [-0.13, 0.22] | +0.26 [-0.03, 0.55] | +0.18 [-0.04, 0.39] |
| large_community_sbm | H (8) | +2.16 [1.13, 3.20] | -0.03 [-0.67, 0.60] | +0.67 [-0.07, 1.41] | +0.18 [-0.20, 0.56] | +0.66 [0.12, 1.20] |
| real_facebook_686 | H (24) | +0.80 [0.41, 1.19] | -0.49 [-0.78, -0.20] | -0.29 [-0.68, 0.10] | -0.14 [-0.42, 0.15] | -0.48 [-0.83, -0.13] |
| real_facebook_348 | H (24) | +0.14 [-0.29, 0.56] | -0.47 [-0.81, -0.14] | -0.02 [-0.34, 0.30] | -0.08 [-0.36, 0.20] | +0.07 [-0.30, 0.44] |
| real_facebook_3437 | H (24) | +0.02 [-0.26, 0.30] | -0.19 [-0.50, 0.11] | +1.03 [0.62, 1.44] | +0.33 [0.10, 0.56] | +1.05 [0.66, 1.43] |
| email_eu_core | H (12) | -0.24 [-0.71, 0.23] | -0.62 [-1.13, -0.12] | -0.09 [-0.37, 0.18] | -0.21 [-0.46, 0.04] | -0.04 [-0.43, 0.35] |
| ca_grqc | D (8) | +0.39 [-0.16, 0.93] | -- | +4.46 [3.64, 5.29] | -0.65 [-1.01, -0.30] | +5.30 [4.46, 6.14] |
| er | D (16) | +1.61 [0.98, 2.23] | -- | +0.13 [-0.37, 0.62] | -0.34 [-0.72, 0.05] | +0.50 [0.04, 0.97] |
| regular | D (16) | +0.90 [0.45, 1.35] | -- | +0.71 [0.40, 1.01] | +0.31 [0.06, 0.57] | +0.84 [0.38, 1.30] |
| cm_g2.5 | D (16) | +2.40 [1.76, 3.05] | -- | +0.25 [-0.30, 0.81] | +0.33 [-0.20, 0.86] | +0.48 [-0.12, 1.09] |
| ws_r0.01 | D (16) | +1.57 [0.71, 2.42] | -- | +8.81 [7.83, 9.79] | +0.72 [0.16, 1.27] | +7.23 [6.20, 8.25] |
| ws_r0.2 | D (16) | +2.34 [1.80, 2.88] | -- | +1.04 [0.59, 1.49] | +0.44 [0.03, 0.86] | +1.45 [1.05, 1.84] |
| ws_r1.0 | D (16) | +2.01 [1.42, 2.60] | -- | +0.64 [0.12, 1.17] | +0.21 [-0.31, 0.73] | +0.90 [0.32, 1.48] |
| sbm_mu0.05 | D (16) | +1.62 [0.93, 2.30] | -- | -0.02 [-0.48, 0.45] | -0.27 [-0.95, 0.41] | +0.07 [-0.30, 0.44] |
| sbm_mu0.2 | D (16) | +1.61 [1.00, 2.22] | -- | +0.84 [0.38, 1.31] | +0.35 [-0.17, 0.87] | +0.65 [0.23, 1.07] |
| sbm_mu0.5 | D (16) | +1.55 [1.06, 2.04] | -- | +0.18 [-0.22, 0.58] | -0.05 [-0.50, 0.40] | +0.26 [-0.21, 0.72] |

The heldout rows are the ones labelled H. ca_grqc, the nine n = 500 graphs, and large_sbm have no heldout
jobs (see coverage above), so they show dev. The rg64 column is blank where rg64 is not stored.

**S (stress; 2 graphs, 24 jobs per regime).** Job-level intervals.

| regime | e2 vs rg16 | e2 vs rg64 (TOST p) | e2 vs ci_eb | e2 vs mfs_db | e2_true vs rg64 (TOST p) |
|---|---|---|---|---|---|
| hetero_q | +1.58 [1.07, 2.09] | +0.38 [-0.12, 0.88] (0.028) | +0.31 [-0.02, 0.64] | +4.43 [2.58, 6.28] | +1.32 [0.81, 1.83] (0.86) |
| wc | +0.38 [0.17, 0.59] | +0.14 [-0.10, 0.39] (0.077) | +0.34 [0.12, 0.56] | +2.61 [1.50, 3.72] | +0.39 [0.16, 0.63] (0.084) |
| hetero_both | -0.31 [-0.71, 0.10] | -1.62 [-2.06, -1.18] (0.998) | +0.28 [-0.10, 0.65] | +4.18 [2.14, 6.22] | +1.03 [0.53, 1.52] (0.53) |

Minimum-group-reach differences (pp) for the three regimes (hetero_q, wc, hetero_both): e2 vs rg16 +1.54,
+0.50, +0.07; e2 vs mfs_db +3.21, +2.37, +3.16.

**D (exact optimum, 80 instances; percent of V*).**

| policy | mean (n=6 / n=8 / all) | worst (all) |
|---|---|---|
| e2 (finite terminal) | 99.94 / 99.92 / **99.93** | 99.08 |
| e2 (index-gap terminal) | 99.92 / 99.90 / 99.91 | 99.09 |
| ts_opt (stored, brute-force two-round optimum) | 99.92 / 99.90 / 99.91 | 99.09 |
| costate (stored) | 96.06 / 96.91 / 96.49 | 72.14 |
| MF-BWI-Fair (stored) | 97.46 / 96.66 / 97.06 | 86.71 |
| MF-BWI-Fair+S (stored) | 96.01 / 96.01 / 96.01 | 76.21 |
| RG16 (stored) | 90.65 / 92.08 / 91.37 | 80.97 |

Paired differences (pp, instance-level 95% intervals, all 80): e2 finite minus costate +3.44 [2.28, 4.61];
minus MF-BWI-Fair +2.87 [2.01, 3.73]; minus MF-BWI-Fair+S +3.92 [2.80, 5.05]; minus RG16 +8.57
[7.76, 9.37]; minus ts_opt +0.025 [0.008, 0.041]; finite minus index-gap +0.025 [0.008, 0.041].

**T (scaling; seconds per decision, median of 5 calls).**

| n | edges | budget | e2 end to end | e2 planner | e2 estimator | mfs_db end to end | mfs_db planner | mfs_db estimator |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 5,982 | 50 | 0.019 | 0.012 | 0.007 | 0.011 | 0.004 | 0.007 |
| 3,000 | 17,982 | 150 | 0.100 | 0.097 | 0.022 | 0.038 | 0.014 | 0.023 |
| 10,000 | 59,982 | 500 | 0.849 | 0.748 | 0.092 | 0.134 | 0.054 | 0.086 |
| 30,000 | 179,982 | 1,500 | 7.721 | 7.790 | 0.365 | 0.662 | 0.193 | 0.459 |
| 100,000 | 599,982 | 5,000 | 124.8 | 121.1 | 1.43 | 2.32 | 0.77 | 1.86 |

Fitted exponents over n >= 1000 (log-log): e2 end to end 1.91, e2 planner 1.98, e2 estimator 1.17;
mfs_db end to end 1.18, planner 1.15, estimator 1.24. The stored MF-BWI-Fair and MF-BWI-Fair+S medians
(`scaling_spillover`) had exponents 1.13 and 1.15, and 2.0 s at n = 100000, against 2.3 s here for
mfs_db. The e2 planner is not linear in n with this protocol: budget grows with n and every addition
re-evaluates a full gradient, so the cost is about n squared. At n = 100,000 one e2 decision takes about
two minutes. Five calls per size were used at every size.

**I (structure, 19 graphs).** Realised gap = mean over A jobs (dev and heldout) of (e2 - e2_static)/e2_static
in percent; planned deficit = mean of the per-run mean planned static deficit in percent.

| measure vs realised gap | n | Spearman rho (p) | Pearson r (p) |
|---|---|---|---|
| average clustering (undirected) | 19 | 0.05 (0.84) | 0.51 (0.026) |
| mean in-degree | 19 | 0.17 (0.48) | -0.14 (0.57) |
| mean two-hop in-neighbourhood Jaccard | 19 | -0.06 (0.80) | 0.60 (0.006) |
| planned static deficit | 19 | 0.33 (0.17) | 0.88 (5e-7) |

The Pearson coefficients are driven by two graphs: ws_r0.01 (clustering 0.585, realised gap +7.2%, planned
deficit +2.4%) and ca_grqc (clustering 0.557, gap +5.3%, deficit +2.6%). The rank correlations are
weak. The planned static deficit ranks the graphs poorly; it only tracks the realised gap in size.
The single-graph and graph-level intervals above say the same.

## Reproduction and failures

- ci_eb re-run on 3 validation jobs: exact match (V/repro_ci_eb.csv).
- D index-gap values: exact match to the stored twostep_dp3 value_best2 on 80 instances.
- The e2 static-set flag: exact match to the actual e2_static action set on 3 test states.
- Earlier, during the D smoke test, a bug was found: the index-gap table was evaluated for one round
  instead of T. Fixed before the full run. No other failure or re-run.
- No job failed in the full runs.
- Not checked: the stored all-graph ci_eb reproduction (checked earlier, 38/38), and the stored
  runtimes against the current load.

## Notes

- Part A's dev rows for ci_eb, mf_s_eb, ci_true and the reference algorithms are the stored values.
  The heldout rows of those three algorithms and of e2 family were run here.
- Equivalence margins are at the graph level, as specified. With 2 graphs (S) or 5 graphs (V) the
  intervals are wide.
- ts_opt (stored) is a brute-force search over sets with the index-gap terminal. The e2 index-gap
  policy matches it on 77 of 80 instances to within 1e-6 percentage points; the largest difference is
  0.002 pp. So the best-2 greedy is essentially optimal for the two-round objective on these instances,
  and the 0.025 pp gap between e2 (finite) and e2 (index-gap) is a terminal-convention effect.


## T2: incremental greedy, scaling

Code: `im_lab/twostep_policy.py` (`TwoStepPolicy(incremental=True)`; default `False`, no behaviour
change), `tests/test_twostep_incremental.py`, `experiments/run_e2_incremental_v12.py`,
`experiments/run_e2_scaling.py`. Outputs: `T2/times.csv`, `T2/fits.csv`, `T2/profile_n100000.txt`,
`V12_incremental/comparison.csv`, `V12_incremental/summary.txt`. Machine as above, one process,
`OMP_NUM_THREADS=1`. Protocol as part T (Barabasi-Albert m = 3, budget max(20, n // 20), median of 5
calls, same seeds). The existing (non-incremental) e2 is timed for n <= 30000 only.

Equality checks:
- Action sets: 324 random instances (20-200 nodes with hubs; beta in {0, 0.3, 0.7}; random states;
  budgets 5-60; terminal none / index_gap / finite; select ratio / gain / best2; pp = 1 on about 5% of
  edges to exercise the from-scratch fallback). The incremental and existing paths return identical
  action sets on all 324. Exact-tie cases: 0. The from-scratch fallback ran 468 times in the
  gradient tests.
- Maintained gradient: at the end of 120 incremental passes (60 graphs, ratio and gain), the
  maintained g equals `twostep_grad` at the final x1 for every unselected node, with maximum absolute
  difference 4.4e-16. Final x1 equals `first_round_probs` exactly.
- Part V, first 12 jobs (er, beta 0 trials 4-11 and beta 0.3 trials 4-7), e2 only: with
  `incremental=True`, time_avg_spread and min_group_reach equal the stored e2 rows of `V/jobs.csv` in
  12/12 jobs (exact equality). The control with `incremental=False` also matches 12/12.
- First decision at every n <= 30000 of T2: the incremental and existing paths return identical actions.

Timing (seconds per decision, median of 5):

| n | m | budget | e2 incr. end to end | e2 incr. planner | e2 incr. estimator | e2 existing end to end | e2 existing planner | mfs_db end to end | mfs_db planner | mfs_db estimator | same first action set |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|
| 100 | 582 | 20 | 0.0028 | 0.0018 | 0.0006 | 0.0023 | 0.0014 | 0.0016 | 0.0006 | 0.0009 | yes |
| 300 | 1,782 | 20 | 0.0051 | 0.0030 | 0.0019 | 0.0048 | 0.0030 | 0.0036 | 0.0016 | 0.0021 | yes |
| 1,000 | 5,982 | 50 | 0.0159 | 0.0091 | 0.0070 | 0.0196 | 0.0125 | 0.0112 | 0.0042 | 0.0070 | yes |
| 3,000 | 17,982 | 150 | 0.0566 | 0.0322 | 0.0234 | 0.1053 | 0.0819 | 0.0371 | 0.0138 | 0.0234 | yes |
| 10,000 | 59,982 | 500 | 0.2434 | 0.1468 | 0.1056 | 0.9585 | 0.8605 | 0.1528 | 0.0554 | 0.1007 | yes |
| 30,000 | 179,982 | 1500 | 0.9398 | 0.5583 | 0.3962 | 9.3942 | 8.6569 | 0.5593 | 0.1820 | 0.3809 | yes |
| 100,000 | 599,982 | 5000 | 4.1298 | 2.4973 | 1.7277 |  |  | 2.4907 | 0.7137 | 1.8019 | not run |

Fixed budget B = 100 at n = 100,000 (median of 5): e2 incremental end to end 2.606 s (min 2.512, max 2.641); mfs_db end to end 2.492 s.

Log-log exponents over n >= 1000 (`T2/fits.csv`; the existing path has 4 points, n <= 30000):

| series | log-log exponent | points | n range |
|---|---:|---:|---|
| e2_inc_end_to_end_median_s | 1.210 | 5 | 1000-100000 |
| e2_inc_planner_median_s | 1.224 | 5 | 1000-100000 |
| e2_inc_estimator_median_s | 1.203 | 5 | 1000-100000 |
| e2_full_end_to_end_median_s | 1.816 | 4 | 1000-30000 |
| e2_full_planner_median_s | 1.927 | 4 | 1000-30000 |
| mfs_db_end_to_end_median_s | 1.174 | 5 | 1000-100000 |
| mfs_db_planner_median_s | 1.117 | 5 | 1000-100000 |
| mfs_db_estimator_median_s | 1.207 | 5 | 1000-100000 |
| stored T e2_end_to_end_median_s (non-incremental, part T) | 1.907 | 5 | 1000-100000 |

At n = 100,000, the decision takes about 4.1 s end to end, against about 125 s for the existing path in
part T (stored). At n = 30,000 the speed-up is about 10x (0.94 s against 9.4 s). The exponents of the
incremental e2 (1.21 to 1.22) are close to those of mfs_db (1.17 to 1.21). The exponents are fitted on
five points, so they are rough; they are well below 2, so the O(n) argmax per selection does not
show up as a quadratic term in this range.

Where the time goes at n = 100,000 (cProfile, one e2 incremental decision, budget 5000, first call of the
timing protocol; the profiler adds overhead, so the total is 6.1 s against 4.1 s unprofiled):
- `eb_pooling._estimates` (posterior means, EB pooling by degree bin): 3.49 s cumulative, of which
  `_tracker_counts` 1.31 s. This is the largest share and is outside `im_lab/twostep_policy.py`.
- `_incremental_greedy` (two passes, ratio and gain): 1.89 s cumulative, of which `_grad_nodes` 1.15 s
  over 2180 calls (about 1090 selections per pass).
- `mf_bwi_fair.edge_vec` (dict to array conversion, 2 calls): 0.31 s.
- The full profile is in `T2/profile_n100000.txt`.

Surprises: (1) at n = 100,000 the estimator alone (1.7 s) is now the largest single component of the
decision and is as expensive as the whole mfs_db estimator (1.8 s). The planner alone is still 2.5 s,
of which the two greedy passes are about 1.9 s in the profile; the rest is array conversion and set-up.
A faster estimator (outside `twostep_policy.py`) is the next target. (2) The fixed-budget row (B = 100)
takes 2.6 s, of which 1.7 s is the estimator (measured alone at the same n); the greedy has at most 100
selections there, so the remaining 0.9 s is the O(n) set-up of the planner.
