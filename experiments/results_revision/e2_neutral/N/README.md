# Part N: 19 control graphs, neutral tie-breaking, frozen parameters, common random numbers (e2_neutral)

Protocol: experiments/results_revision/e2_neutral/PROTOCOL.md, section N. Driver: experiments/run_e2_neutral.py (`N`).
Graphs: the 19 control graphs of run_costate_allgraphs.GRAPH_ORDER (the battery-A graphs), with their configured q and B.

## What ran
- 304 jobs = 19 graphs x betas {0, 0.15, 0.3, 0.5} x trials 100-103. Each job: replicates id, 0, 1, 2 of e2, e2_static,
  mfs_db (Index+S), mf_db (Index), ci_db (CI) and e2_true; replicate 0 of RG16 and RG64 (true parameters, lookahead 2,
  16 and 64 samples). ca_grqc: RG16 only at betas {0, 0.3} and trials 100-101 (4 runs), no RG64.
- 7,876 runs in total (jobs.csv): 1,216 per E2-family algorithm, 292 RG16, 288 RG64.
- Certificate log: e2, replicate 0, one entry per decision (certificate_decisions.csv: 2,356 decisions per beta value,
  19 graphs x 4 trials x 31 decisions).

## Deviations and notes (all reported)
- beta = 0.15 is not on the earlier beta sweep of six graphs: main_study_fullbudget, real_facebook_686/348/3437,
  email_eu_core and ca_grqc use (0, 0.1, 0.2, 0.3, 0.5, 0.7). The protocol's grid {0, 0.15, 0.3, 0.5} was run as written on
  all 19 graphs, so these six graphs have 0.15 as an additional beta.
- RG64 fallback (email_eu_core): not applied. One RG64 run on email_eu_core took 702 s; the projection for 16 runs on four
  workers is 2,808 s of wall time, below the 90-minute limit (fallback_decision.json). The first email job (beta 0,
  trial 100) was run first, as the timing stage.
- Restart: the first attempt of the run stopped with an error in stage B, because the beta lookup used the sweep's
  configuration values, which lack 0.15 for six graphs (see above). The lookup was changed to the protocol's float value,
  and the run was restarted from the checkpoint. The only completed job at that time (email_eu_core, beta 0, trial 100) was
  kept. Its beta value is identical under either lookup, so its values are unchanged.
- runtime_s = loop time minus the static-ranking time of e2 and e2_static (the battery convention). The certificate
  capture (copying the posterior means at each decision) is inside the timed loop; its cost was not measured separately.
- Certificate (replicate 0 of e2): ok = all nodes j with an in-arc satisfy (1 - q_j) max_u rho_uj^2 <= 1, rho = r / p+,
  over arcs with p+ > 0; the logged quantity is the maximum over j.
- Contrasts with RG16, RG64 use replicate 0 of both sides. The replicate SD is reported for groups ALL (not for
  ALL_without_ca_grqc). Graph-level intervals are over graph means of 16 jobs each.

- Seeds of the planning samples (all parts): the protocol states [20261229, crc32(job key), r, S]; the code uses
  [20261229, crc32(job key + "|" + algorithm), r + 1, S], so that sampling planners of one job do not share draws and
  replicate "id" has a valid seed. Found in review after the runs; it does not affect the comparison of policies.
- All E2 runs recompute every gain after every selection (incremental=False); the local updates give the same sets.

## Primary contrasts (paired.csv; percent; job-level 95% t-interval over the jobs, graph-level over graph means)
| contrast | group | jobs | mean job gap | job CI | graph-mean gap | graph CI | replicate SD of graph gap |
|---|---|---|---|---|---|---|---|
| E2 vs Index+S | ALL | 304 | +0.55 | [0.41, 0.69] | +0.55 | [-0.00, 1.10] | 0.023 |
| E2 vs Index+S | ALL_without_ca_grqc | 288 | +0.32 | [0.24, 0.41] | +0.32 | [0.03, 0.62] | |
| E2 vs E2-static | ALL | 304 | +0.68 | [0.53, 0.83] | +0.68 | [0.07, 1.29] | 0.019 |
| E2 vs E2-static | ALL_without_ca_grqc | 288 | +0.44 | [0.34, 0.53] | +0.44 | [0.09, 0.78] | |
| E2 vs CI | ALL | 304 | +0.07 | [0.02, 0.12] | +0.07 | [-0.08, 0.23] | 0.013 |
| E2 vs CI | ALL_without_ca_grqc | 288 | +0.08 | [0.03, 0.13] | +0.08 | [-0.08, 0.24] | |
| E2 vs RG64 | ALL (= without ca) | 288 | +0.28 | [0.19, 0.38] | +0.28 | [0.02, 0.54] | |

TOST at +-1% on graph means (18 graphs with RG64): E2 vs RG64 p = 1.1e-5 (both one-sided tests below 1.1e-5), so the
graph-mean difference is equivalent to zero within 1 percentage point. E2-true vs RG64 p = 0.22 (not equivalent).
No direction was predicted for E2 vs CI.

Secondary contrasts (ALL, 304 jobs unless noted):
- E2 vs Index (mf_db): +2.90 [2.43, 3.36]; without ca_grqc +2.03 [1.81, 2.26].
- E2 vs RG16 (292 jobs): +1.36 [1.22, 1.49]; without ca_grqc +1.37 [1.23, 1.50].
- E2-true vs RG64 (288 jobs): +0.93 [0.84, 1.02]; graph means +0.93 [0.74, 1.12]; TOST p = 0.22.
- E2 vs E2-true: -0.55 [-0.63, -0.48]; without ca_grqc -0.63 [-0.70, -0.56].

Per graph (mean gap in percent, job-level 95% CI; 16 jobs each; RG64 not on ca_grqc):

| graph | E2 vs Index+S | E2 vs E2-static | E2 vs CI | E2 vs RG64 |
|---|---|---|---|---|
| barabasi_albert | -0.07 [-0.17, 0.03] | -0.06 [-0.15, 0.02] | -0.00 [-0.05, 0.04] | +0.28 [0.02, 0.55] |
| ca_grqc | +4.64 [4.28, 5.00] | +5.07 [4.74, 5.40] | -0.05 [-0.17, 0.08] | - |
| cm_g2.5 | +0.27 [0.04, 0.51] | +0.35 [0.10, 0.60] | +0.04 [-0.14, 0.23] | +0.97 [0.55, 1.39] |
| email_eu_core | +0.26 [0.02, 0.51] | +0.21 [0.01, 0.40] | -0.09 [-0.17, -0.01] | -0.60 [-0.76, -0.43] |
| er | +0.04 [-0.25, 0.33] | +0.14 [-0.12, 0.40] | -0.06 [-0.25, 0.13] | +0.27 [-0.03, 0.56] |
| large_community_sbm | +0.27 [0.01, 0.54] | +0.44 [0.20, 0.68] | +0.01 [-0.08, 0.10] | +0.20 [-0.15, 0.56] |
| large_sbm | +0.09 [-0.09, 0.27] | +0.18 [0.03, 0.33] | +0.07 [-0.04, 0.18] | +0.39 [0.10, 0.68] |
| main_study_fullbudget | -0.09 [-0.27, 0.10] | +0.08 [-0.12, 0.27] | +0.19 [0.06, 0.32] | +0.50 [0.21, 0.80] |
| real_facebook_3437_fullbudget | +0.78 [0.49, 1.06] | +0.85 [0.59, 1.11] | -0.02 [-0.11, 0.07] | -0.54 [-0.75, -0.34] |
| real_facebook_348_fullbudget | -0.02 [-0.28, 0.24] | -0.00 [-0.27, 0.27] | -0.04 [-0.16, 0.09] | -0.15 [-0.40, 0.11] |
| real_facebook_686_fullbudget | -0.44 [-0.69, -0.19] | -0.44 [-0.68, -0.20] | -0.14 [-0.28, 0.01] | -0.41 [-0.71, -0.10] |
| regular | +0.86 [0.70, 1.03] | +0.77 [0.57, 0.96] | -0.08 [-0.32, 0.16] | +0.11 [-0.36, 0.58] |
| sbm_mu0.05 | +0.47 [0.23, 0.71] | +0.64 [0.41, 0.86] | +0.17 [0.02, 0.31] | +0.81 [0.43, 1.19] |
| sbm_mu0.2 | +0.39 [0.06, 0.72] | +0.28 [-0.05, 0.61] | -0.14 [-0.36, 0.08] | +0.68 [0.43, 0.93] |
| sbm_mu0.5 | +0.29 [0.04, 0.54] | +0.53 [0.32, 0.74] | +0.05 [-0.04, 0.13] | +0.79 [0.34, 1.24] |
| small_sbm | -0.62 [-0.99, -0.24] | -0.31 [-0.73, 0.11] | +1.32 [0.83, 1.81] | -0.45 [-1.10, 0.20] |
| ws_r0.01 | +2.09 [1.83, 2.36] | +2.76 [2.44, 3.08] | +0.03 [-0.18, 0.24] | +0.99 [0.67, 1.30] |
| ws_r0.2 | +0.82 [0.48, 1.16] | +1.01 [0.65, 1.38] | -0.01 [-0.16, 0.14] | +0.53 [0.07, 0.99] |
| ws_r1.0 | +0.37 [0.18, 0.56] | +0.42 [0.13, 0.70] | +0.15 [-0.01, 0.31] | +0.73 [0.45, 1.00] |

## Label effects (label_effect.csv; 100 (id - mean of replicates 0-2) / mean; per job, mean with 95% t-interval over 16 jobs)
| graph | e2 | e2_static | mfs_db (Index+S) | mf_db (Index) | ci_db (CI) | e2_true |
|---|---|---|---|---|---|---|
| ws_r0.01 | -0.27 [-0.59, 0.04] | -3.67 [-3.94, -3.39] | -5.98 [-6.51, -5.44] | -16.22 [-16.71, -15.74] | -0.63 [-0.92, -0.33] | 0.00 |
| ws_r0.2 | +0.06 [-0.08, 0.21] | -0.32 [-0.64, 0.00] | -0.20 [-0.44, 0.05] | -6.22 [-6.84, -5.61] | -0.34 [-0.57, -0.11] | 0.00 |
| small_sbm | -1.15 [-1.59, -0.71] | +0.15 [-0.25, 0.54] | +0.17 [-0.06, 0.40] | -0.29 [-0.59, 0.01] | -0.03 [-0.15, 0.09] | 0.00 |
| all 19 graphs (mean of graph means) | -0.07 (min -1.15, max +0.21) | -0.24 (min -3.67, max +0.21) | -0.33 (min -5.98, max +0.17) | -1.04 (min -16.22, max +3.45) | -0.06 (min -0.63, max +0.26) | 0.00 |

Gaps of E2 to the rank-once policies, under the identity labels and under the replicate mean (percent, per-graph mean):
- ws_r0.01: vs E2-static 6.38 (id) / 2.76 (mean); vs Index+S 8.30 / 2.10; vs Index 21.51 / 2.06.
- ws_r0.2: vs E2-static 1.40 / 1.01; vs Index+S 1.08 / 0.82; vs Index 8.66 / 1.81.
- small_sbm: vs E2-static -1.60 / -0.31; vs Index+S -1.92 / -0.62; vs Index -1.03 / -0.18.

## Certificate (certificate.csv; replicate 0 of e2; fraction of decisions with the condition satisfied)
| beta | decisions | fraction certified | median of max_j quantity | max | decisions 1-5: fraction | decisions 6-31: fraction | decisions 6-31 median |
|---|---|---|---|---|---|---|---|
| 0.00 | 2356 | 0.932 | 0.953 | 2.020 | 0.613 | 0.993 | 0.953 |
| 0.15 | 2356 | 0.069 | 1.239 | 2.685 | 0.424 | 0.0005 | 1.242 |
| 0.30 | 2356 | 0.066 | 1.556 | 3.308 | 0.411 | 0.000 | 1.561 |
| 0.50 | 2356 | 0.065 | 2.046 | 3.626 | 0.403 | 0.000 | 2.059 |

Note on the condition: rho = r/p+ = 1 + p-(1 - p+)/p+ >= 1 for every arc with p+ > 0 (p- >= 0), so the condition at node j,
(1 - q_j) max_u rho_uj^2 <= 1, holds only if q_j >= 1 - 1/max_u rho_uj^2. At beta = 0 the rho values equal 1 and the
condition is met for most decisions; the fractions for beta > 0 are the lower values in the table.

## Files
jobs.csv (every run), certificate.csv, certificate_decisions.csv, paired.csv, label_effect.csv, runtime.csv,
fallback_decision.json, checkpoint.jsonl.
