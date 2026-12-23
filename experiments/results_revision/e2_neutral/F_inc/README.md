# Part F_inc: improvement over no intervention (e2_neutral)

Protocol: experiments/results_revision/e2_neutral/PROTOCOL.md, section F-inc. Driver: experiments/run_e2_neutral.py (`FINC`).
No policy is re-run: the stored policy values of experiments/results_revision/e2_fresh/F/jobs.csv are used.

## What ran
- The 360 instances of e2_fresh/F (n = 6: 150, n = 8: 150, n = 10: 60) regenerated with run_e2_fresh_dp.make_instance.
- V0: the same backward recursion as the stored optimum (Dyn.policy_value) with the empty action set in every
  round. The costs and feasibility are those of each instance.
- V* recomputed (Dyn.optimal_values) on five instances: (6,0), (6,1), (6,2), (8,0), (8,1). All five equal the stored
  V* exactly (vstar_recheck.csv, absolute difference 0.0).
- Normalised improvement = 100 (V_policy - V0) / (V* - V0). Instances with V* - V0 < 1e-6 would be excluded; none is.

## Deviations
- None in the design. The n = 10 instances are the 60 of the stored run (the stored fallback decision kept n = 10).

## Main numbers (summary.csv, all 360 instances; mean with 95% t-interval; median; 5th percentile; worst; ratio of sums)
| policy | mean (%) | 95% CI | median (%) | p5 (%) | worst (%) | ratio of sums (%) |
|---|---|---|---|---|---|---|
| e2 | 99.68 | [99.60, 99.76] | 99.96 | 98.26 | 94.87 | 99.69 |
| fopt | 99.77 | [99.72, 99.83] | 99.98 | 98.90 | 96.55 | 99.78 |
| index_s | 98.27 | [97.80, 98.75] | 99.82 | 92.51 | 55.92 | 98.28 |
| index | 98.22 | [97.69, 98.75] | 99.83 | 92.93 | 33.96 | 98.09 |
| ci | 97.84 | [97.28, 98.40] | 99.72 | 91.67 | 55.28 | 97.80 |
| ratio | 97.81 | [97.24, 98.37] | 99.75 | 90.36 | 56.68 | 97.80 |
| gain | 97.85 | [97.32, 98.38] | 99.78 | 88.89 | 55.63 | 98.04 |

Per group (n = 6, 8, 10) are in summary.csv.

Files: per_instance.csv (V0, V*, improvements and sums for each policy), summary.csv, vstar_recheck.csv.
