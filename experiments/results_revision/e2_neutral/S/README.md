# Part S: harder regimes under neutral tie-breaking (e2_neutral)

Protocol: experiments/results_revision/e2_neutral/PROTOCOL.md, section S. Driver: experiments/run_e2_neutral.py (`S`).
Regimes: run_costate_stress.assign (hetero_q, wc, hetero_both), applied to the original graph before relabelling.

## What ran
- Graphs er and ws_r0.01 (RB.get_graph); regimes hetero_q, wc, hetero_both; betas {0, 0.3}; trials 100-105. 72 jobs.
- Replicates 0, 1, 2 of e2, e2_true, mfs_db (Index+S) and ci_db (CI); replicate 0 of RG64 (true parameters, 64 samples,
  lookahead 2). 216 runs per algorithm for the first four, 72 for RG64 (runtime.csv).
- Job values are means over replicates 0-2; contrasts with RG64 use replicate 0 of both sides (paired.csv).

## Deviations and notes
- Contrasts with RG64 use replicate 0 of both sides, as the protocol specifies; the other contrasts use the replicate
  mean over 0-2.
- Each regime is a separate set in paired.csv; the graph-level intervals have only two graphs and are not informative.

## Results (paired.csv, group ALL; job-level 95% t-interval over the 24 jobs of each regime; percent, X vs Y)
| regime | contrast | mean (%) | 95% CI |
|---|---|---|---|
| hetero_q | E2 vs Index+S | +0.99 | [0.56, 1.42] |
| hetero_q | E2 vs CI | -0.03 | [-0.16, 0.10] |
| hetero_q | E2 vs E2-true | -0.82 | [-1.14, -0.50] |
| hetero_q | E2 vs RG64 | -0.02 | [-0.28, 0.24] |
| hetero_q | E2-true vs RG64 | +0.83 | [0.43, 1.22] |
| wc | E2 vs Index+S | +0.69 | [0.36, 1.01] |
| wc | E2 vs CI | +0.02 | [-0.05, 0.10] |
| wc | E2 vs E2-true | -0.25 | [-0.38, -0.11] |
| wc | E2 vs RG64 | +0.28 | [0.00, 0.57] |
| wc | E2-true vs RG64 | +0.56 | [0.36, 0.76] |
| hetero_both | E2 vs Index+S | +1.01 | [0.50, 1.52] |
| hetero_both | E2 vs CI | +0.10 | [-0.10, 0.29] |
| hetero_both | E2 vs E2-true | -2.11 | [-2.44, -1.78] |
| hetero_both | E2 vs RG64 | -1.41 | [-1.71, -1.11] |
| hetero_both | E2-true vs RG64 | +0.75 | [0.43, 1.07] |

Graph-level intervals (two graphs) are in paired.csv; they are wide (for example E2 vs Index+S in hetero_both: graph mean
+1.01, interval [-12.4, 14.4]).

Files: jobs.csv (216 algorithm runs per algorithm family plus 72 RG64 runs), paired.csv, runtime.csv, checkpoint.jsonl.
