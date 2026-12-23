# Label-order correction L: battery part A on permuted labels (e2_fresh)

Addendum: experiments/results_revision/e2_fresh/ADDENDUM_label_order.md. Driver: experiments/run_e2_label_order.py L. This part is the addendum's L; PROTOCOL.md is not changed by it.

## What ran

- Graphs: the 19 control graphs of battery part A, relabelled. Permutation: the original node at sorted position j becomes node perm[j], perm = default_rng(SeedSequence([20261226, crc32(graph name)])).permutation(n). Arcs relabelled and inserted in sorted order; node attributes (group) and G.graph copied. Asserted for every graph: in- and out-degree multisets, arc count and arc mapping, group sizes, average clustering (undirected projection, |diff| < 1e-12), node attributes and graph attributes.
- Jobs: the dev set of part A (`EB.a_jobs`, set dev): all stored betas of each graph, trials 0-3 (0-1 on ca_grqc). Same betas, trial seeds (`context_seed(name, 'trial_seed', 'beta', trial)`) and simulator seeds (as `run_e2_battery.run_algo`) as the stored run. p and q are assigned on the relabelled graph after relabelling by the trial seed.
- Algorithms (battery keys, same learning as in the battery, EB degree-shared beta): e2 (E2, frozen), e2_static (E2-static), mfs_db (Index+S: MF-BWI-Fair spillover 1.0), mf_db (Index: MF-BWI-Fair spillover 0), ci_db (CI: CostatePolicy with CS_KW). The other CI key of part A, ci_eb, was not run. All five keys are in the part A dev run, so no key had to be taken from another part.
- Jobs run: 336 (graph x beta x trial) x 5 algorithms = 1680 runs on the relabelled graphs. Original-label reruns needed: 0. Stored original-label values: e2_battery/A/jobs.csv, set dev, source new.
- Sampling planners RG and RGR are not re-run; their stored runs are not used in L.
- Fallback used: NO.
- Workers: 4 processes, OMP_NUM_THREADS=1, checkpointed per job (checkpoint.jsonl).

## Reproduction check on the original labels (before the relabelled runs)

| graph | beta | trial | stored E2 spread | rerun E2 spread | abs diff | abs diff min-group-reach | exact |
|---|---|---|---|---|---|---|---|
| main_study_fullbudget | 0.0 | 0 | 114.5 | 114.5 | 0.0 | 0.0 | True |
| small_sbm | 0.0 | 0 | 57.233333333333334 | 57.233333333333334 | 0.0 | 0.0 | True |
| er | 0.0 | 0 | 435.96666666666664 | 435.96666666666664 | 0.0 | 0.0 | True |

## Timing and fallback decision (fallback_decision.json)

- 8 timing jobs (evenly spaced in the dev list), 4 workers: mean job wall 5.70 s, batch wall 29.6 s.
- Projection from measured job walls: 8.0 min. From stored battery-A runtimes of the same runs (1680 rows, 1418 s CPU, 4 workers): 5.9 min. Projected (maximum): 0.133 h against the 3 h limit. Fallback applied: False.

## Outcome (a): change of each policy against its stored original-label value

Relative change (percent) of the time-averaged spread: 100 (relabelled - stored) / stored, per graph: mean over its jobs, 95% t-interval over jobs; overall: mean of the graph means, 95% t-interval over graph means.

| policy | overall (graphs) | WS group (3 graphs) |
|---|---|---|
| E2 | +0.13 [-0.10, +0.36] (n_graphs 19, n_jobs 336) | -0.02 [-1.38, +1.35] |
| E2-static | +0.19 [-0.36, +0.74] (n_graphs 19, n_jobs 336) | +1.66 [-5.09, +8.42] |
| Index+S | +0.31 [-0.49, +1.10] (n_graphs 19, n_jobs 336) | +2.42 [-7.56, +12.40] |
| Index | +1.15 [-1.22, +3.52] (n_graphs 19, n_jobs 336) | +8.87 [-16.29, +34.04] |
| CI | +0.06 [-0.14, +0.27] (n_graphs 19, n_jobs 336) | +0.39 [-0.99, +1.77] |

Per graph (job-level 95% t-interval):

| graph | E2 | E2-static | Index+S | Index | CI |
|---|---|---|---|---|---|
| main_study_fullbudget | +0.23 [-0.19, +0.65] | -0.21 [-0.56, +0.15] | +0.05 [-0.22, +0.32] | +0.78 [+0.54, +1.01] | +0.04 [-0.28, +0.36] |
| small_sbm | +1.78 [+0.90, +2.66] | -0.50 [-1.02, +0.02] | -0.43 [-0.92, +0.06] | +0.86 [+0.56, +1.15] | +0.80 [+0.14, +1.45] |
| barabasi_albert | +0.17 [-0.11, +0.45] | -0.09 [-0.36, +0.17] | -0.03 [-0.29, +0.23] | -0.74 [-1.00, -0.47] | -0.11 [-0.41, +0.20] |
| large_sbm | -0.18 [-0.44, +0.08] | +0.10 [-0.11, +0.30] | +0.03 [-0.21, +0.26] | +0.77 [+0.62, +0.92] | +0.18 [-0.11, +0.46] |
| large_community_sbm | +0.33 [-0.09, +0.76] | -0.20 [-0.54, +0.14] | +0.08 [-0.17, +0.33] | -0.94 [-1.47, -0.40] | +0.03 [-0.31, +0.37] |
| real_facebook_686_fullbudget | -0.13 [-0.46, +0.20] | +0.09 [-0.11, +0.30] | -0.06 [-0.39, +0.26] | +0.00 [-0.33, +0.33] | +0.16 [-0.14, +0.46] |
| real_facebook_348_fullbudget | +0.30 [-0.01, +0.61] | -0.19 [-0.43, +0.04] | -0.42 [-0.75, -0.09] | -0.96 [-1.32, -0.61] | +0.16 [-0.23, +0.56] |
| real_facebook_3437_fullbudget | -0.22 [-0.58, +0.15] | -0.32 [-0.60, -0.05] | +0.10 [-0.32, +0.51] | -1.01 [-1.41, -0.60] | +0.00 [-0.27, +0.27] |
| email_eu_core | -0.03 [-0.31, +0.25] | -0.18 [-0.44, +0.08] | -0.04 [-0.34, +0.25] | -3.30 [-3.72, -2.89] | -0.11 [-0.34, +0.13] |
| ca_grqc | +0.15 [-0.36, +0.67] | -0.02 [-0.71, +0.67] | -0.24 [-1.08, +0.59] | -1.13 [-2.53, +0.28] | -0.75 [-1.25, -0.26] |
| er | +0.02 [-0.57, +0.62] | +0.22 [-0.24, +0.67] | -0.03 [-0.43, +0.36] | -0.05 [-0.51, +0.42] | -0.43 [-0.90, +0.04] |
| regular | +0.30 [-0.05, +0.65] | -0.14 [-0.60, +0.32] | -0.24 [-0.80, +0.31] | +0.03 [-0.83, +0.88] | +0.37 [-0.14, +0.87] |
| cm_g2.5 | -0.24 [-0.51, +0.04] | +0.28 [-0.26, +0.82] | -0.23 [-0.81, +0.35] | +0.25 [-0.25, +0.76] | -0.24 [-0.97, +0.49] |
| ws_r0.01 | +0.57 [-0.27, +1.40] | +4.79 [+4.19, +5.39] | +7.06 [+6.34, +7.78] | +19.91 [+18.85, +20.97] | +1.03 [+0.64, +1.42] |
| ws_r0.2 | -0.09 [-0.59, +0.41] | -0.08 [-0.55, +0.38] | +0.03 [-0.38, +0.43] | +6.72 [+6.08, +7.36] | +0.11 [-0.47, +0.68] |
| ws_r1.0 | -0.53 [-0.99, -0.06] | +0.27 [-0.39, +0.93] | +0.17 [-0.30, +0.65] | -0.00 [-0.56, +0.55] | +0.04 [-0.59, +0.66] |
| sbm_mu0.05 | +0.09 [-0.37, +0.56] | -0.43 [-0.90, +0.03] | -0.42 [-1.00, +0.17] | +0.50 [-0.05, +1.04] | -0.57 [-1.13, -0.01] |
| sbm_mu0.2 | -0.24 [-0.49, +0.01] | +0.30 [-0.14, +0.73] | +0.41 [-0.20, +1.03] | +0.50 [-0.07, +1.08] | -0.04 [-0.43, +0.34] |
| sbm_mu0.5 | +0.24 [-0.25, +0.73] | -0.00 [-0.70, +0.69] | +0.12 [-0.23, +0.46] | -0.35 [-0.85, +0.14] | +0.54 [-0.14, +1.21] |

## Outcome (b): paired gaps, relabelled graphs and stored original labels

Gap = 100 (X - Y) / Y in time-averaged spread. Overall and WS rows: mean of graph means, 95% t-interval over graph means. Per graph: 95% t-interval over jobs. Cells: relabelled [CI] / original [CI].

| scope | E2 vs E2-static | E2 vs Index+S | E2 vs Index | E2 vs CI |
|---|---|---|---|---|
| overall | +0.78 [+0.12, +1.43] / +0.84 [-0.15, +1.84] (graphs 19) | +0.63 [+0.06, +1.20] / +0.81 [-0.28, +1.91] (graphs 19) | +3.07 [+0.83, +5.32] / +4.08 [+1.14, +7.02] (graphs 19) | +0.16 [-0.05, +0.37] / +0.09 [-0.08, +0.26] (graphs 19) |
| WS group | +1.47 [-1.99, +4.94] / +3.19 [-5.51, +11.90] (graphs 3) | +1.02 [-1.79, +3.83] / +3.50 [-7.94, +14.93] (graphs 3) | +1.91 [+1.53, +2.29] / +10.93 [-12.78, +34.65] (graphs 3) | +0.05 [-0.81, +0.90] / +0.46 [-0.17, +1.08] (graphs 3) |

| graph | E2 vs E2-static | E2 vs Index+S | E2 vs Index | E2 vs CI |
|---|---|---|---|---|
| main_study_fullbudget | +0.25 [-0.16, +0.66] / -0.19 [-0.56, +0.19] | -0.07 [-0.41, +0.27] / -0.25 [-0.59, +0.09] | -0.04 [-0.36, +0.28] / +0.51 [+0.23, +0.78] | -0.00 [-0.31, +0.31] / -0.19 [-0.47, +0.09] |
| small_sbm | +0.21 [-0.39, +0.82] / -2.02 [-2.67, -1.38] | +0.25 [-0.52, +1.01] / -1.92 [-2.50, -1.34] | +0.15 [-0.45, +0.75] / -0.74 [-1.57, +0.08] | +1.68 [+0.78, +2.58] / +0.69 [+0.21, +1.17] |
| barabasi_albert | +0.03 [-0.16, +0.23] / -0.23 [-0.56, +0.10] | +0.02 [-0.24, +0.29] / -0.18 [-0.45, +0.10] | +0.58 [+0.32, +0.85] / -0.33 [-0.61, -0.05] | +0.10 [-0.22, +0.43] / -0.18 [-0.43, +0.07] |
| large_sbm | -0.10 [-0.34, +0.13] / +0.18 [-0.04, +0.39] | -0.16 [-0.46, +0.14] / +0.05 [-0.13, +0.22] | +0.13 [-0.16, +0.43] / +1.09 [+0.88, +1.30] | -0.10 [-0.41, +0.22] / +0.26 [-0.03, +0.55] |
| large_community_sbm | +0.84 [+0.42, +1.27] / +0.31 [-0.18, +0.79] | +0.58 [+0.09, +1.07] / +0.32 [+0.02, +0.62] | +3.14 [+2.61, +3.68] / +1.84 [+1.43, +2.24] | +0.18 [-0.27, +0.63] / -0.12 [-0.49, +0.24] |
| real_facebook_686_fullbudget | -0.50 [-0.70, -0.30] / -0.27 [-0.62, +0.07] | -0.39 [-0.64, -0.14] / -0.32 [-0.61, -0.03] | +0.52 [+0.21, +0.83] / +0.66 [+0.26, +1.05] | -0.33 [-0.57, -0.08] / -0.03 [-0.36, +0.30] |
| real_facebook_348_fullbudget | +0.07 [-0.29, +0.43] / -0.42 [-0.77, -0.07] | +0.19 [-0.15, +0.54] / -0.52 [-0.87, -0.18] | +2.10 [+1.83, +2.38] / +0.82 [+0.52, +1.11] | +0.15 [-0.16, +0.47] / +0.02 [-0.26, +0.29] |
| real_facebook_3437_fullbudget | +0.82 [+0.49, +1.15] / +0.71 [+0.40, +1.02] | +0.54 [+0.11, +0.97] / +0.85 [+0.51, +1.20] | +3.56 [+3.12, +3.99] / +2.73 [+2.38, +3.09] | -0.01 [-0.31, +0.30] / +0.21 [-0.16, +0.59] |
| email_eu_core | +0.43 [+0.24, +0.63] / +0.28 [-0.04, +0.61] | +0.37 [+0.10, +0.65] / +0.36 [+0.08, +0.63] | +8.50 [+7.89, +9.10] / +4.94 [+4.38, +5.50] | +0.04 [-0.17, +0.25] / -0.04 [-0.30, +0.22] |
| ca_grqc | +5.48 [+5.04, +5.93] / +5.30 [+4.46, +6.14] | +4.88 [+4.04, +5.73] / +4.46 [+3.64, +5.29] | +20.62 [+19.08, +22.16] / +19.06 [+17.60, +20.53] | +0.26 [-0.13, +0.64] / -0.65 [-1.01, -0.30] |
| er | +0.31 [-0.49, +1.11] / +0.50 [+0.04, +0.97] | +0.18 [-0.53, +0.90] / +0.13 [-0.37, +0.62] | +2.21 [+1.49, +2.94] / +2.14 [+1.68, +2.60] | +0.12 [-0.71, +0.95] / -0.34 [-0.72, +0.05] |
| regular | +1.29 [+0.77, +1.80] / +0.84 [+0.38, +1.30] | +1.26 [+0.79, +1.73] / +0.71 [+0.40, +1.01] | +0.83 [+0.24, +1.42] / +0.54 [-0.11, +1.20] | +0.25 [-0.18, +0.69] / +0.31 [+0.06, +0.57] |
| cm_g2.5 | -0.04 [-0.48, +0.40] / +0.48 [-0.12, +1.09] | +0.25 [-0.40, +0.91] / +0.25 [-0.30, +0.81] | +3.97 [+3.52, +4.41] / +4.48 [+4.02, +4.93] | +0.34 [-0.14, +0.83] / +0.33 [-0.20, +0.86] |
| ws_r0.01 | +2.88 [+2.30, +3.47] / +7.23 [+6.20, +8.25] | +2.19 [+1.71, +2.67] / +8.81 [+7.83, +9.79] | +1.75 [+1.13, +2.38] / +21.34 [+20.02, +22.67] | +0.24 [-0.34, +0.82] / +0.72 [+0.16, +1.27] |
| ws_r0.2 | +1.44 [+0.88, +2.00] / +1.45 [+1.05, +1.84] | +0.92 [+0.49, +1.35] / +1.04 [+0.59, +1.49] | +1.91 [+1.42, +2.40] / +8.87 [+7.98, +9.75] | +0.25 [-0.30, +0.79] / +0.44 [+0.03, +0.86] |
| ws_r1.0 | +0.10 [-0.29, +0.48] / +0.90 [+0.32, +1.48] | -0.06 [-0.64, +0.52] / +0.64 [+0.12, +1.17] | +2.06 [+1.32, +2.81] / +2.59 [+2.10, +3.08] | -0.35 [-0.77, +0.06] / +0.21 [-0.31, +0.73] |
| sbm_mu0.05 | +0.60 [+0.15, +1.05] / +0.07 [-0.30, +0.44] | +0.50 [-0.08, +1.08] / -0.02 [-0.48, +0.45] | +2.23 [+2.01, +2.45] / +2.64 [+2.20, +3.08] | +0.39 [-0.09, +0.88] / -0.27 [-0.95, +0.41] |
| sbm_mu0.2 | +0.12 [-0.36, +0.60] / +0.65 [+0.23, +1.07] | +0.20 [-0.46, +0.85] / +0.84 [+0.38, +1.31] | +1.76 [+1.19, +2.32] / +2.51 [+2.04, +2.97] | +0.16 [-0.47, +0.79] / +0.35 [-0.17, +0.87] |
| sbm_mu0.5 | +0.51 [+0.03, +0.99] / +0.26 [-0.21, +0.72] | +0.30 [-0.25, +0.86] / +0.18 [-0.22, +0.58] | +2.43 [+1.97, +2.90] / +1.83 [+1.46, +2.19] | -0.34 [-0.98, +0.30] / -0.05 [-0.50, +0.40] |

## Files

- jobs.csv: one row per (graph, beta, trial, algorithm): relabelled spread, stored original-label spread, runtimes, original_reference (stored or rerun).
- change.csv: outcome (a) per policy, per graph and overall, and the WS group.
- gaps.csv: outcome (b) per comparison, per graph and overall, and the WS group, relabelled and original.
- reproduction_check.csv, fallback_decision.json, checkpoint.jsonl.

Wall time: full run 373 s (all jobs, 4 processes); whole driver 410 s.
