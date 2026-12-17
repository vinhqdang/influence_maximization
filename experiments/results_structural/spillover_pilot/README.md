# Spillover pilot for MF-BWI-Fair

Script: `experiments/run_spillover_pilot.py`. Implementation: `spillover` option in
`im_lab/mf_bwi_fair.py` (module docstring, section "Spillover correction").

## What is run

- Graphs: `ws_r0.01`, `ws_r0.2`, `er`, `sbm_mu0.2`, `cm_g2.5` (structural, n=500),
  `email_eu_core`, `ca_grqc` (real). Graph builders and configs come from
  `run_structural_control.py` and `run_large_real_graphs.py`.
- Betas: 0.0, 0.15, 0.3, 0.5 for the structural graphs (4 trials each); 0.0, 0.3, 0.5
  for `email_eu_core` (6 trials) and `ca_grqc` (3 trials).
- Spillover values: 0.0, 0.5, 1.0, 2.0. Beta sweep only.
- Each run reproduces `multigraph_common.run_mfbwi_forward` (same parameter draw,
  same seed, T+1 rounds with the first state dropped) and adds `spillover=`.
- 428 runs = 107 (graph, beta, trial) jobs x 4 spillover values, run with `mp.Pool(4)`.

## Reproduction check

With `spillover=0.0`, all 107 jobs reproduce the stored `mf_bwi_fair` rows in
`experiments/results_structural/control/<graph>/beta_sweep.csv` and
`experiments/results_multigraph/<graph>/beta_sweep.csv` exactly (max absolute
difference 0 on `time_avg_spread` and `min_group_reach`). The check is also run
on two (beta, trial) pairs per graph before the full pilot (`--verify`, file
`verify_checkpoint.jsonl`).

## Files

- `checkpoint.jsonl`: one record per (graph, beta, trial, spillover) job.
- `verify_checkpoint.jsonl`: records of the reproduction check (spillover=0).
- `pilot.csv`: graph, beta, trial, spillover, time_avg_spread, min_group_reach, runtime_s.
- `summary.csv`: per (graph, spillover), over the (beta, trial) jobs of that graph:
  - `mean_gap_pct_vs_RG16`: mean of (MF - RG16) / RG16 in percent, where RG16 is the
    stored `repeated_greedy_s16` `time_avg_spread` for the same (beta, trial);
  - `gap_pct_vs_RG16_spill0_same_jobs`: the same gap at spillover=0 on the same jobs;
  - `paired_diff_vs_spill0_pp`: mean of the per-job difference from spillover=0, in percentage points;
  - `mean_min_group_reach`.

## Notes

- The RG16 values are the stored results and were not re-run.
- Each graph has 9 to 18 jobs. No significance test or confidence interval is reported.
- The spillover=0 arm equals the unmodified policy.
- Runtime for the whole pilot was about 140 s on 4 workers.

## Mechanism controls

`experiments/run_spillover_controls.py` runs spillover=1.0 with `spillover_mode="positive"`
(Delta clipped at 0) and `"degree"` (Delta replaced by pp[v,j]) on the same 107 jobs. Output:
`controls_pilot.csv`, `controls_checkpoint.jsonl`, and `controls_summary.csv` (per graph: gap %
to RG16 for spillover 0, exact, positive and degree). Before the controls run, the default
"exact" mode is re-run on 14 pilot jobs and matches `pilot.csv` exactly (max difference 0).
