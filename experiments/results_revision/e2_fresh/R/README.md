# Experiment R: repeated greedy with recomputed gains (e2_fresh)

Protocol: experiments/results_revision/e2_fresh/PROTOCOL.md, section R. Driver: experiments/run_e2_fresh_rgr.py. Sampler: im_lab/baselines/repeated_greedy_recompute.py.

Jobs: 32; rows: 144. Fallback decision: {"ws_rgr64_runtime_s": 980.9112987579999, "limit_s": 5400, "fallback_used": false, "ws_trials": [4, 5, 6, 7]}.

Runtimes were measured in this batch with 2 worker processes on a 4-core machine that is shared with another experiment, so they are under shared load.

## Headline (percent of time-averaged spread, mean over graph means; 95% t-interval over graphs)

| contrast | group | n jobs | mean over jobs [95% CI] | graph-level mean [95% CI] | TOST +-1%, p |
|---|---|---|---|---|---|
| e2 vs rgr64 | ALL (4 graphs) | 32 | -0.586 [-1.090, -0.081] | -0.586 [-2.627, 1.456] | 0.282 |
| e2_true vs rgr64 | ALL (4 graphs) | 32 | 0.652 [0.361, 0.943] | 0.652 [0.245, 1.058] | nan |
| rgr64 vs rg64 | ALL (4 graphs) | 32 | 0.271 [0.043, 0.499] | 0.271 [-0.062, 0.605] | nan |
| e2 vs rg64 | ALL (4 graphs) | 32 | -0.316 [-0.875, 0.244] | -0.316 [-2.265, 1.634] | nan |
| e2 vs rgr256 | ALL (2 graphs) | 16 | -1.209 [-2.126, -0.292] | -1.209 [-12.596, 10.177] | nan |
| rgr256 vs rgr64 | ALL (2 graphs) | 16 | -0.010 [-0.418, 0.397] | -0.010 [-4.780, 4.759] | nan |

Per-graph means (percent, over jobs of the graph) are in paired.csv.

## rg64 reproduction (in-batch versus stored repeated_greedy_s64)

20/20 stored rg64 jobs reproduce exactly (time-averaged spread and min-group reach identical). Max absolute spread difference: 0.

## Timing and fallback

The first WS job (ws_r0.01, beta 0, trial 4) was run alone before the rest: its RGR64 run took 981 s, below the 90-minute limit (5400 s), so the fallback (trials 4-5 only) was NOT used and ws_r0.01 runs trials 4-7.

## Reading

- E2 (learning) against RGR64: mean over jobs -0.59% (95% CI -1.09 to -0.08); over the four graph means -0.59% (CI -2.63 to 1.46). The mean is driven by small_sbm (-2.49% over its 8 jobs). Two one-sided tests at +-1% give p = 0.28, so equivalence is NOT established at the stated margin.
- E2-true against RGR64: +0.65% (CI 0.36 to 0.94 over jobs; graph-level CI 0.25 to 1.06).
- RGR64 against RG64 (value of recomputation for the sampler): +0.27% (CI 0.04 to 0.50 over jobs), but the graph-level CI is -0.06 to 0.61 (includes 0). Per graph: main +0.34, small_sbm +0.42, facebook686 -0.04, ws_r0.01 +0.36.
- On main and small_sbm, RGR256 against RGR64: -0.01% (CI -0.42 to 0.40 over jobs); E2 against RGR256: -1.21% (CI -2.13 to -0.29 over jobs; 2 graphs only).
- The e2 and e2_true rows reproduce the battery's stored part-A heldout rows exactly where those exist (40 rows on main, small_sbm and facebook686; max absolute difference 0).

## Runtime

See runtime.csv (per graph and algorithm, this batch). Runtimes are under shared load (another experiment on the same 4-core machine); RGR64 on ws_r0.01 averaged about 1221 s per run in the batch.

Wall time of the invocation that wrote these tables: 0 s (the jobs were computed in earlier invocations, which are resumed from the checkpoint).

## Deviations and conventions

- The protocol names the class RepeatedGreedyVec; the repository has no class of that name. Its candidate_gains lives in _VecGraph (im_lab/baselines/repeated_greedy_vec.py), and RecomputeVecGraph subclasses _VecGraph.
- RGR_S draws its S samples once per round, in the order candidate_gains draws them; every recomputation within the round reuses them (CRN across selections).
- The rg64 row is computed by run_repeated_greedy_vec with the seed and arguments of multigraph_common.run_repeatedgreedy_vec_forward (num_sims 64, lookahead 2).
- n_selections counts non-NONE actions over the run (e2 via a counting wrapper around the planner; rg64 and rgr from the returned actions).
- Runtime of e2 is run_e2_battery.run_algo's convention: static-ranking logging time removed.
