# Part M: Monte Carlo two-round planner against the exact one (e2_neutral)

Protocol: experiments/results_revision/e2_neutral/PROTOCOL.md, section M. Driver: experiments/run_e2_neutral.py (`M`).
Planner: im_lab/twostep_mc.py (TwoStepMC). Tests: tests/test_neutral_design.py.

## What ran
- Graphs: main_study_fullbudget, small_sbm, real_facebook_686_fullbudget, ws_r0.01 (structural WS, n = 500).
- Betas {0, 0.3}; trials 100-103; replicate 0 of the frozen instance (relabelled, CRN environment). 32 jobs.
- Per job: e2_true (exact planner, true parameters) and the MC planner with S = 16, 64, 256 samples.
- Each MC run keeps the frozen e2 configuration (terminal "finite", select "best2", recompute after every
  selection) and replaces only the gain evaluation and F by sample estimates. Samples are drawn afresh at
  every decision from a generator seeded by [20261229, crc32(job key|algorithm), replicate, S].
- At every decision the exact F of the MC set and of the set E2 chooses at the same state are logged
  (mc_decisions.csv, 2976 decisions in total). This logging time is excluded from runtime_s.

## Deviations and notes
- The gains are recomputed for all candidates after every selection (the protocol's "correctness first"
  option); no incremental update was implemented.
- F loss = 100 (F_E2 - F_MC) / F_E2, with both sets evaluated exactly at the state the MC run visits. A
  negative value would mean the MC set has the larger exact F; such values are kept in the averages.
- runtime_s = loop time minus the logging time. Summary runtimes are medians over the 8 runs of each graph.

## Checks
- test_neutral_design: MC gains agree with the exact gains (TwoStepPolicy) within 4 standard errors for empty and
  non-empty Z, with beta > 0 (S = 20000); full-evaluation differences equal the vectorised gains; the MC
  objective equals the exact F when the dynamics are deterministic; the budget is respected.

## Main numbers (summary.csv; spread gap = 100 (MC - e2_true) / e2_true, mean over 32 jobs, job-level 95% t-interval)
| S | spread gap (%) | 95% CI | graph-mean gap (%) | F loss, mean over decisions and runs (%) | runs with loss, 95% CI | same set as E2 (fraction of decisions) | median runtime per run (s) |
|---|---|---|---|---|---|---|---|
| 16 | -1.09 | [-1.35, -0.84] | -1.09 [-1.53, -0.66] | 0.757 | [0.651, 0.862] | 0.001 | 1.98 |
| 64 | -0.44 | [-0.66, -0.23] | -0.44 [-0.77, -0.11] | 0.237 | [0.197, 0.276] | 0.013 | 7.68 |
| 256 | -0.24 | [-0.44, -0.03] | -0.24 [-0.66, 0.19] | 0.115 | [0.100, 0.131] | 0.022 | 55.98 |
| e2_true | 0 | | | | | | 0.37 |

Per graph (mean spread gap, %; median runtime per run, s):
- main_study_fullbudget: S=16 -1.05 (0.83 s); S=64 -0.46 (3.25 s); S=256 -0.33 (15.43 s); e2_true 0.36 s.
- small_sbm: S=16 -1.49 (0.25 s); S=64 -0.72 (0.68 s); S=256 -0.55 (2.77 s); e2_true 0.16 s.
- real_facebook_686_fullbudget: S=16 -0.84 (4.30 s); S=64 -0.22 (31.26 s); S=256 +0.08 (272.52 s); e2_true 0.87 s.
- ws_r0.01: S=16 -1.01 (3.37 s); S=64 -0.38 (13.75 s); S=256 -0.15 (126.98 s); e2_true 0.47 s.

Files: jobs.csv (one row per run), mc_decisions.csv (decision-level exact comparison), summary.csv, runtime.csv,
checkpoint.jsonl.
