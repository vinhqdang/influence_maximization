# Spillover variant of MF-BWI-Fair on the full experiment grid

Driver: `experiments/run_spillover_full.py`. Implementation: `spillover` and `spillover_mode`
options of `im_lab/mf_bwi_fair.py` (module docstring, "Spillover correction").
Mechanism controls on the pilot graphs: `experiments/run_spillover_controls.py`
(output in `experiments/results_structural/spillover_pilot/controls_summary.csv`).

## Protocol

- Variant: `mf_bwi_fair_spill` = MF-BWI-Fair with `spillover=1.0`, `spillover_mode="exact"`.
  Everything else (parameter draws, seeds, T+1 rounds with the first state dropped,
  budget, alpha_fair, gamma, fill_leftover) is identical to the stored `mf_bwi_fair` row.
- Targets: every stored sweep CSV that contains `mf_bwi_fair` rows, all parameter values and
  all trials:
  - `results_multigraph/<dir>/{beta,q,alpha}_sweep.csv` for `main_study_fullbudget`,
    `small_sbm`, `barabasi_albert`, `large_sbm`, `large_community_sbm`,
    `real_facebook_686_fullbudget`, `real_facebook_348_fullbudget`,
    `real_facebook_3437_fullbudget`, `email_eu_core` (beta, q), `ca_grqc` (beta, q).
  - `results_structural/control/<graph>/beta_sweep.csv` for the 9 structural graphs
    (`er`, `regular`, `cm_g2.5`, `ws_r0.01`, `ws_r0.2`, `ws_r1.0`, `sbm_mu0.05`, `sbm_mu0.2`,
    `sbm_mu0.5`). These directories have no q or alpha sweep.
  - Not run (not in the requested list): the `*_prefix_stale` directories and
    `real_facebook_348` (without `_fullbudget`).
- Harness: each stored row is re-run with the same call as `multigraph_common.run_mfbwi_forward`
  (same `_assign_params` call, same `context_seed` for the trial and the MF seed, same per-sweep
  arguments as `rerun_mfbwi_rows.py`). The config objects come from the driver modules
  (`rerun_mfbwi_rows.TARGETS`, `run_large_real_graphs.CONFIGS`, `run_structural_control.CONFIGS`).
- Reproduction check (run before the variant): every stored `mf_bwi_fair` row was re-run with
  `spillover=0`; `time_avg_spread`, `min_group_reach` and all `group*_reach` columns were compared
  with the stored values. A directory with any difference above 1e-9 would have been skipped.
- Execution: `multiprocessing.Pool(4)`, one checkpoint record per job
  (`verify_checkpoint.jsonl`, `spill_checkpoint.jsonl`); a restart skips finished jobs.
- Existing result CSVs under `results_multigraph/` and `results_structural/` were not modified.

## Reproduction check

All 19 directories reproduced. 1,427 of 1,427 stored `mf_bwi_fair` rows matched with a maximum
absolute difference of 0 (all fields), so no directory was skipped. Per directory counts are in
`dir_status.csv`; each row is in `reproduction_check.csv`.

## Files

- `<dir_or_graph>/<sweep>_sweep.csv`: one row per stored `mf_bwi_fair` row, with
  `algorithm = mf_bwi_fair_spill`. Columns: `sweep, param, algorithm, trial, time_avg_spread,
  min_group_reach, group<g>_reach..., runtime_s`. The `n_seeds` and `round0_cost` columns are
  left out (they are empty for MF rows).
- `reproduction_check.csv`: the spillover=0 re-run of each stored row (`dir, sweep, param, trial,
  max_abs_diff, worst_field, reproduced, runtime_spill0_s`).
- `dir_status.csv`: reproduction status per directory.
- `summary.csv`: one row per (directory, sweep); columns below.

## Summary columns (`summary.csv`)

All means are over the (param, trial) pairs of that sweep (`n_pairs`).

- `rg_algorithm`: the 16-sample repeated greedy used as reference. It is named `repeated_greedy`
  in the multigraph CSVs (the headline setting, per `rerun_repeated_greedy_rows.py`) and
  `repeated_greedy_s16` in the email, grqc and structural CSVs.
- `mean_spread_*`: mean time-averaged spread of each algorithm over its rows (`imm` = all `imm` rows).
- `gap_pct_mf_bwi_fair` / `gap_pct_mf_bwi_fair_spill`: mean over pairs of
  100 * (X - RG16) / RG16, where X is the MF variant's time-averaged spread.
- `min_reach_diff_*`: mean over pairs of (X - RG16) in min-group-reach fraction points.
  (Fractions in 0..1, so 0.01 = 1 point.)
- `mean_runtime_mf_bwi_fair_stored_s`: mean `runtime_s` of the stored MF rows, from the original runs.
- `mean_runtime_mf_bwi_fair_spill_s`: mean `runtime_s` of the spillover runs (this session).
- `runtime_ratio_spill_over_stored`: spill / stored. Not a clean overhead measure: the stored runs
  were produced under different machine load.
- `mean_runtime_mf_bwi_fair_rerun_s`: mean `runtime_s` of the spillover=0 re-run of the same rows
  (same session, same 4-worker pool).
- `runtime_ratio_spill_over_rerun`: spill / rerun, same session. This is the overhead measure to use.

## Headline results (beta sweeps, gap % to RG16; full table in summary.csv)

| config | MF stored | MF spillover |
|---|---|---|
| main_study_fullbudget | -0.67 | -0.03 |
| small_sbm | -1.64 | -0.66 |
| barabasi_albert | +1.59 | +1.61 |
| large_sbm | +0.15 | +1.06 |
| large_community_sbm | -4.17 | -2.49 |
| real_facebook_686_fullbudget | -1.03 | -0.37 |
| real_facebook_348_fullbudget | -2.28 | -1.17 |
| real_facebook_3437_fullbudget | -3.99 | -2.42 |
| email_eu_core | -5.94 | -2.20 |
| ca_grqc | -16.57 | -6.20 |
| er | -3.02 | -1.37 |
| regular | -1.97 | -1.54 |
| cm_g2.5 | -5.71 | -2.03 |
| ws_r0.01 | -17.17 | -8.04 |
| ws_r0.2 | -7.81 | -0.92 |
| ws_r1.0 | -3.23 | -1.02 |
| sbm_mu0.05 | -3.82 | -1.51 |
| sbm_mu0.2 | -4.24 | -1.75 |
| sbm_mu0.5 | -3.10 | -1.22 |

Across all 36 (directory, sweep) cells, the spillover gap is higher than the stored MF gap in 34.
The exceptions are `barabasi_albert` q (+2.70 to +2.54) and alpha (+1.66 to +1.64), where MF already
exceeds RG16. The min-group-reach difference to RG16 is higher in 35 of 36 cells (exception:
`barabasi_albert` q). The gap to RG16 is still negative in most cells, so the spillover variant
does not reach the 16-sample greedy in most configurations.

Runtime overhead (same session, pooled over all 1,427 rows): spillover runs took 1,091.0 s in total
and the spillover=0 re-runs of the same rows took 1,098.5 s, a ratio of 0.993. The per-cell
`runtime_ratio_spill_over_rerun` values range from 0.74 to 1.52 because individual runs are short
(0.02 to 3.6 s) and the pool is shared.

## Notes

- The mechanism controls (`positive` and `degree` modes) are on the 7 pilot graphs only. See
  `experiments/results_structural/spillover_pilot/controls_summary.csv`.
- Some sweeps are missing by design: no alpha sweep for `large_community_sbm`, `email_eu_core`,
  `ca_grqc`, and no q or alpha sweep for the structural graphs.
- No significance tests or confidence intervals are reported.
