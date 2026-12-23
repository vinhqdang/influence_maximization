# Label-order correction L: battery part A on permuted labels (e2_fresh)

Addendum: experiments/results_revision/e2_fresh/ADDENDUM_label_order.md. Driver: experiments/run_e2_label_order.py L. Protocol: experiments/results_revision/e2_fresh/PROTOCOL.md (sections above; this part is the addendum's L).

SMOKE RUN ONLY (reproduction check and 2 jobs). Not a result.

## What ran

- Graphs: the 19 control graphs of battery part A, relabelled. Permutation: the original node at sorted position j becomes node perm[j], perm = default_rng(SeedSequence([20261226, crc32(graph name)])).permutation(n). Arcs relabelled and inserted in sorted order; node attributes (group) and G.graph copied. Asserted for every graph: in- and out-degree multisets, arc count and arc mapping, group sizes, average clustering (undirected projection, |diff| < 1e-12), node attributes and graph attributes.
- Jobs: the dev set of part A (`EB.a_jobs`, set dev): all stored betas of each graph, trials 0-3 (0-1 on ca_grqc). Same betas, trial seeds (`context_seed(name, 'trial_seed', 'beta', trial)`) and simulator seeds (as `run_e2_battery.run_algo`) as the stored run. p and q are assigned on the relabelled graph after relabelling by the trial seed.
- Algorithms (battery keys, same learning as in the battery, EB degree-shared beta): e2 (E2, frozen), e2_static (E2-static), mfs_db (Index+S: MF-BWI-Fair spillover 1.0), mf_db (Index: MF-BWI-Fair spillover 0), ci_db (CI: CostatePolicy with CS_KW). The other CI key of part A, ci_eb, was not run. All five keys are in the part A dev run, so no key had to be taken from another part.
- Jobs run: 2 (graph x beta x trial) x 5 algorithms = 10 runs on the relabelled graphs. Original-label reruns needed: 0. Stored original-label values: e2_battery/A/jobs.csv, set dev, source new.
- Sampling planners RG and RGR are not re-run; their stored runs are not used in L.
- Fallback used: NO.
- Workers: 2 processes, OMP_NUM_THREADS=1, checkpointed per job (checkpoint.jsonl).

## Reproduction check on the original labels (before the relabelled runs)

| graph | beta | trial | stored E2 spread | rerun E2 spread | abs diff | abs diff min-group-reach | exact |
|---|---|---|---|---|---|---|---|
| main_study_fullbudget | 0.0 | 0 | 114.5 | 114.5 | 0.0 | 0.0 | True |
| small_sbm | 0.0 | 0 | 57.233333333333334 | 57.233333333333334 | 0.0 | 0.0 | True |
| er | 0.0 | 0 | 435.96666666666664 | 435.96666666666664 | 0.0 | 0.0 | True |

## Outcome (a): change of each policy against its stored original-label value

Relative change (percent) of the time-averaged spread: 100 (relabelled - stored) / stored, per graph: mean over its jobs, 95% t-interval over jobs; overall: mean of the graph means, 95% t-interval over graph means.

| policy | overall (graphs) | WS group (3 graphs) |
|---|---|---|
| E2 | -0.13 (CI n/a) (n_graphs 1, n_jobs 2) | +nan (CI n/a) |
| E2-static | +0.42 (CI n/a) (n_graphs 1, n_jobs 2) | +nan (CI n/a) |
| Index+S | +0.56 (CI n/a) (n_graphs 1, n_jobs 2) | +nan (CI n/a) |
| Index | +0.59 (CI n/a) (n_graphs 1, n_jobs 2) | +nan (CI n/a) |
| CI | +0.04 (CI n/a) (n_graphs 1, n_jobs 2) | +nan (CI n/a) |

Per graph (job-level 95% t-interval):

| graph | E2 | E2-static | Index+S | Index | CI |
|---|---|---|---|---|---|
| main_study_fullbudget | -0.13 [-6.60, +6.34] | +0.42 [-0.13, +0.97] | +0.56 [-1.68, +2.79] | +0.59 [-7.28, +8.46] | +0.04 [-5.32, +5.41] |

## Outcome (b): paired gaps, relabelled graphs and stored original labels

Gap = 100 (X - Y) / Y in time-averaged spread. Overall and WS rows: mean of graph means, 95% t-interval over graph means. Per graph: 95% t-interval over jobs. Cells: relabelled [CI] / original [CI].

| scope | E2 vs E2-static | E2 vs Index+S | E2 vs Index | E2 vs CI |
|---|---|---|---|---|
| overall | +0.00 (CI n/a) / +0.56 (CI n/a) (graphs 1) | -0.29 (CI n/a) / +0.39 (CI n/a) (graphs 1) | +0.28 (CI n/a) / +1.00 (CI n/a) (graphs 1) | -0.17 (CI n/a) / +0.00 (CI n/a) (graphs 1) |
| WS group | +nan (CI n/a) / +nan (CI n/a) (graphs 0) | +nan (CI n/a) / +nan (CI n/a) (graphs 0) | +nan (CI n/a) / +nan (CI n/a) (graphs 0) | +nan (CI n/a) / +nan (CI n/a) (graphs 0) |

| graph | E2 vs E2-static | E2 vs Index+S | E2 vs Index | E2 vs CI |
|---|---|---|---|---|
| main_study_fullbudget | +0.00 [-9.26, +9.26] / +0.56 [-1.69, +2.80] | -0.29 [-6.94, +6.36] / +0.39 [-2.03, +2.82] | +0.28 [-10.68, +11.25] / +1.00 [-2.40, +4.40] | -0.17 [-9.78, +9.43] / +0.00 [-2.22, +2.22] |

## Files

- jobs.csv: one row per (graph, beta, trial, algorithm): relabelled spread, stored original-label spread, runtimes, original_reference (stored or rerun).
- change.csv: outcome (a) per policy, per graph and overall, and the WS group.
- gaps.csv: outcome (b) per comparison, per graph and overall, and the WS group, relabelled and original.
- reproduction_check.csv, fallback_decision.json, checkpoint.jsonl.

Wall time: full run 1 s (all jobs, 2 processes); whole driver 8 s.
