# Experiment F: fresh exact-optimum validation

Protocol: `experiments/results_revision/e2_fresh/PROTOCOL.md`, section F (binding).
Code: `experiments/run_e2_fresh_dp.py` (the only new file outside this folder).
Run: `OMP_NUM_THREADS=1 python3 experiments/run_e2_fresh_dp.py --workers 2` (about 22 min on 2 workers),
then `python3 experiments/run_e2_fresh_dp.py --workers 2 --inspect 8:124,8:129,10:57` for the decision-level
breakdown of the three worst instances, and `--checks` for the transition and cross-checks.

## What was run

360 fresh instances: 150 with n = 6, 150 with n = 8, 60 with n = 10. Instance i of size n uses
`numpy.random.default_rng([20261224, n, i])`. Factors per instance, drawn in this order:

1. graph family, uniform over five: directed ER with arc probability 0.3 (`er03`) or 0.6 (`er06`),
   bidirected star (centre 0), bidirected ring with two random non-ring chords (bidirected, chosen without
   replacement from the non-ring pairs), shared target (hubs 0 and 1; every other node has arcs to both
   hubs; each hub has arcs to two distinct random nodes other than itself);
2. p option, uniform over {0.1, 0.3, 0.5, heterogeneous}; heterogeneous means each arc uniform on [0.05, 0.6]
   (drawn in sorted edge order);
3. q option, uniform over {0.05, 0.2, 0.4, heterogeneous}; heterogeneous means each node uniform on [0.02, 0.5];
4. beta uniform over {0, 0.3, 0.6, 0.9};
5. (c_C, c_M) uniform over {(5,1), (3,1), (2,1), (1,1)} and B uniform over {3, 5, 7, 10}, the pair redrawn
   until c_C <= B;
6. T uniform over {6, 10};
7. initial active set: two nodes, uniform (as in `e2_battery/D`).

Reading choice: the protocol's "uniform over the four options" is applied to both the p and the q option
lists (each has four entries, including the heterogeneous one).

### Exact value

- Dynamics: the layered transition law of `im_lab/simulator.py`. A node in the action set is active next round
  with probability 1. Otherwise it is active with probability `b_v(s)`: for inactive v,
  `1 - prod_{u active}(1 - p_uv)`; for active v, `1 - prod_{u active}(1 - p_uv) + (1 - q_v) prod_{u active}(1 - p_uv)(1 - beta p_uv)`.
  The next-state law is a product over nodes.
- Objective: undiscounted expected number of active nodes summed over the T rounds from the initial set.
- V* by backward induction over all 2^n states and all feasible action sets (cost <= B under the instance's
  costs). The Bellman backup for every action set at once is an axis-by-axis contraction over the 2^n
  continuation values (`Dyn.all_H`), so only the 2^n x n matrix of `b_v(s)` is stored, not transition rows.
- Every policy is evaluated exactly from the initial state by backward recursion over its round-dependent table.

### Policies (true parameters, gamma = 0.9, alpha_fair = 1)

- `e2`: `E2True` (`experiments/e2_common.py`), `terminal="finite"`, `total_rounds=T`, `select="best2"`,
  `recompute_every=1`. Round-dependent: the call index is the round, and the index is reset before every state
  call.
- `ratio`, `gain`: the same with `select="ratio"` and `select="gain"`.
- `fopt` (F-opt): at round t and state s, enumerate all feasible sets and take the maximiser of
  `twostep_objective` with the planner's finite terminal weights `omega = Tmap^R(0)` (R = T - 1 - t) and
  `w = 1`, using the same price as E2 in that state and round. Tie-break: maximum F (tolerance 1e-12),
  then fewer nodes, then lexicographically smallest node tuple. Enumeration is vectorised over all subsets
  (`batch_F`); the vectorised F is checked against the planner's `_objective` (see checks).
- `index`: `MFBWIFair` with `spillover=0` and posterior means pinned to the true parameters (`TruePolicy`,
  as in `run_revision_exact_dp.py`). Stationary.
- `index_s`: the same with `spillover=1.0`. Stationary.
- `ci`: `CostateTrue` (`run_costate_validation.py`) with `CS_KW`, true parameters. Stationary.

### Costs

The planners read the action costs from module-level names (`costate_policy._C_COST/_M_COST` and the copies in
`twostep_policy` and `e2_common`), and `MFBWIFair` reads the dict `mf_bwi_fair.ACTION_COST`. The context manager
`patched_costs` replaces exactly these names for the duration of one instance and restores them. With default
costs (5, 1) the patch is an identity (checked). Feasibility of every policy set is asserted under the instance's
own cost function, so a planner that did not see the patched costs would fail the run.

## Fallback decision (n = 10 vs n = 9)

Rule (written before the run): n = 10 is replaced by n = 9 if either of the first two n = 10 instances takes
more than 20 minutes on one core.

Measured (`fallback_decision.json`, `timing_n10.csv`): n10 idx0 took 38.6 s, n10 idx1 took 25.5 s
(run with two workers). The rule was not triggered, so the 60 largest instances are n = 10. The slowest
instance of the whole run took 43.2 s, the median took 3.9 s.

## Checks performed (numbers from `checks.json` and the run)

| check | result |
|---|---|
| Transition law vs real simulator (`simulate_step`), 3 instances of n = 6, 20000 samples per pair, 6 (state, action set) pairs per instance | max abs error over all outcomes 0.0081 (limit 0.02) |
| Contraction (`all_H`) vs explicit sum over outcomes | max abs error 3.3e-16 |
| Old instance `run_revision_exact_dp.make_instance(6,0)`, default costs: transition rows vs `DP.Tables` | max abs diff 0.0; feasible sets identical |
| Same instance: V* vs `DP.optimal_value` | diff 3.6e-15 (V* = 31.870343) |
| Same instance: E2 vs stored `e2_battery/D` `value_e2_finite` | diff 1.1e-14 (31.870133) |
| Same instance: Index vs stored `exact_dp` `value_mf` | diff 7.1e-15 (31.870013) |
| Vectorised F vs planner `_objective`, every feasible set at 18 sampled states | max rel err 3.7e-16 over 1861 sets |
| Vectorised F vs planner, E2 and F-opt sets at every (round, state) of all 360 instances | max rel err 4.2e-16 |
| Patch identity with default costs | identical constants |
| In every instance: value of each policy <= V* + 1e-9 | passed (assert, all 360) |
| In every instance and every (round, state): F(F-opt set) >= F(E2 set) | passed (assert, all 360) |
| Every policy set feasible under the instance's own costs | passed (assert, all tables) |
| Performance-difference identity V* - V(E2) = sum_t sum_s mass_t(s) regret_t(s), for the three worst instances | exact (assert, tolerance 1e-8 of V*) |

## Results

Percent of V*, mean with 95% t-interval, and worst instance (`summary.csv`):

| policy | ALL (n=360) | n = 6 (150) | n = 8 (150) | n = 10 (60) |
|---|---|---|---|---|
| E2 (frozen) | **99.84** [99.80, 99.88], worst **96.98** | 99.94 [99.91, 99.97], worst 98.63 | 99.78 [99.71, 99.86], worst 96.98 | 99.74 [99.60, 99.88], worst 97.41 |
| ratio pass alone | 98.74 [98.35, 99.13], worst 68.94 | 98.60 [97.85, 99.35], worst 68.94 | 98.72 [98.18, 99.26], worst 71.55 | 99.15 [98.66, 99.64], worst 88.73 |
| gain pass alone | 98.96 [98.67, 99.24], worst 74.18 | 99.30 [98.94, 99.66], worst 79.90 | 98.56 [98.03, 99.09], worst 74.18 | 99.09 [98.57, 99.61], worst 88.97 |
| F-opt | **99.89** [99.86, 99.91], worst 98.33 | 99.94 [99.91, 99.97], worst 98.63 | 99.85 [99.80, 99.90], worst 98.40 | 99.84 [99.76, 99.92], worst 98.33 |
| Index | 98.94 [98.51, 99.37], worst 39.05 | 98.65 [97.68, 99.61], worst 39.05 | 99.07 [98.72, 99.42], worst 83.28 | 99.32 [98.92, 99.72], worst 92.08 |
| Index+S | 99.04 [98.72, 99.36], worst 68.40 | 98.96 [98.36, 99.55], worst 68.40 | 99.00 [98.53, 99.47], worst 74.48 | 99.37 [98.96, 99.78], worst 88.77 |
| CI | 98.77 [98.38, 99.16], worst 67.42 | 98.64 [97.90, 99.38], worst 68.40 | 98.73 [98.16, 99.29], worst 67.42 | 99.20 [98.73, 99.66], worst 88.89 |

The primary quantity is E2: mean 99.84% of optimum over all 360 instances, worst 96.98%.

By beta, E2 mean (worst): 0: 99.90 (98.48); 0.3: 99.91 (98.58); 0.6: 99.76 (97.25); 0.9: 99.82 (96.98).
By cost ratio c_C/c_M, E2 mean (worst): 1: 99.94 (99.02); 2: 99.83 (97.65); 3: 99.80 (96.98); 5: 99.79 (97.25).
By floor(B/c_C), E2 mean (worst): 1: 99.82 (98.33); 2: 99.70 (96.98); 3: 99.89 (97.65); 5: 99.96 (99.57);
7: 99.97 (99.70); 10: 100.00 (100.00, 17 instances).
By family, E2 mean (worst): er03 99.80 (98.33); er06 99.94 (98.93); ring_chords 99.86 (97.41); shared_target 99.90 (98.86); star 99.72 (96.98).
By T, E2 mean (worst): T=6 99.80 (96.98); T=10 99.88 (97.25).
The full table for every group and policy is in `summary.csv`.

Decomposition (`decomposition.csv`), percent of V*, mean with 95% t-interval:

| group | surrogate error V*-V(F-opt) | selection error V(F-opt)-V(E2) | E2 gap | E2 = F-opt value (fraction of instances) | fraction of (round,state) pairs where E2 attains F-opt, mean (min) |
|---|---|---|---|---|---|
| ALL | 0.113 [0.086, 0.140] | 0.046 [0.017, 0.074] | 0.159 | 0.714 (257/360) | 0.975 (0.608) |
| n = 6 | 0.058 [0.028, 0.087] | 0.002 [-0.002, 0.006] | 0.060 | 0.907 | 0.985 (0.869) |
| n = 8 | 0.149 [0.102, 0.197] | 0.068 [0.015, 0.122] | 0.217 | 0.600 | 0.970 (0.667) |
| n = 10 | 0.161 [0.081, 0.242] | 0.097 [-0.012, 0.206] | 0.258 | 0.517 | 0.963 (0.608) |

The selection error is negative on some instances (E2 better than F-opt in V; the minimum is -0.29 points), and
the surrogate error on one instance reaches 1.67 points. The decomposition by beta, cost ratio, B/c_C, family
and T is in `decomposition.csv`. The largest mean selection errors are for cost ratio 2 and 3, floor(B/c_C) = 2,
and the star family.

### Worst instances (E2)

| instance | E2 % | F-opt % | surrogate part | selection part | what happens |
|---|---|---|---|---|---|
| n=8 idx 124 (star, beta 0.9, c=(3,1), B=7, T=6, p=0.3, q=0.4) | 96.98 | 100.00 | 0.00 | 1.22 (all) | Packing. E2's ratio set keeps all five active nodes (MAINTAIN, cost 5) and leaves 2 units, which cannot buy a CONVERT (cost 3). F-opt drops one MAINTAIN and converts node 4 (cost 3 + 4 = 7 = B). |
| n=8 idx 129 (star, beta 0.6, c=(5,1), B=10, T=10, p=0.3, q=0.4) | 97.25 | 98.93 | 0.76 (occupancy-weighted; all at round 0, state {2,3}, where E2 = F-opt set, so the regret is surrogate) | 1.19 (occupancy-weighted) | Both: at rounds 2-4 E2 keeps all six active nodes (cost 6, leftover 4 < c_C = 5) where F-opt drops one MAINTAIN to convert node 6. |
| n=10 idx 57 (ring with chords, beta 0.9, c=(3,1), B=7, T=6, p=0.1, q=0.4) | 97.41 | 99.70 | 0.12 (occupancy-weighted) | 0.90 (occupancy-weighted) | Mainly packing: at round 2 (state {0,2,4,6,8}, mass 0.22) E2 keeps five MAINTAINs with 2 units left (< c_C = 3); F-opt drops node 2 and converts node 1. Some high-mass decisions are pure surrogate (e.g. round 1, state {0,4,6,8}, mass 0.39, regret 0.16, E2 = F-opt). |

The inspection files are `inspect_n8_idx124.json`, `inspect_n8_idx129.json`, `inspect_n10_idx57.json`
(top decisions by occupancy-weighted loss, with E2, ratio-only, gain-only and F-opt sets, the E2 leftover
budget and the surrogate/selection split at each decision). For these three instances the occupancy-weighted
surrogate and selection parts add up to the exact gap (the identity was asserted).

Mechanism: the ratio and gain passes fill the budget greedily, and a single leftover unit below c_C can make a
CONVERT unaffordable. F-opt, which maximises the planner's two-round objective over all subsets, can instead
drop a cheap MAINTAIN to afford a CONVERT. This explains the selection error in the worst cases. The surrogate
error (the two-round F maximiser is not the exact optimum) is the larger contribution on average.

## Deviations, bugs and limitations

- Bug found in my own script and fixed before the reported run: the call index was set once per round, but
  `choose_actions` increments it on every call, so the finite terminal weights drifted across states. The
  old-instance cross-check (E2 vs the stored `e2_battery/D` value) caught it (gap 4.5 before the fix, 1e-14 after).
  The planners were not changed.
- Fractions of matched states are over all 2^n states at every round, not only states reachable from x0.
  The reachable-state fraction is not computed.
- "E2 == F-opt value" is V-level: |V(F-opt) - V(E2)| <= 1e-9 V*. The state-level match uses F with tolerance 1e-9 relative.
- The instance-level decomposition uses V values at the initial state. The per-decision split (regret =
  surrogate + selection at each (round, state)) is only computed for the three inspected instances.
- The generator choices not fixed by the protocol (star centre, ring chords sampled without replacement,
  hub targets, the order of draws) are listed above and are fixed in the code.
- Index, Index+S and CI are stationary, as in the earlier DP runs. Their worst case (Index 39.05% on n=6 idx 90,
  er03, beta 0.9, c=(5,1), B=5, T=10) was not inspected.
- The DP is exact in the model. No simulation enters the reported values; simulation is used only for the
  transition check.

## Files

- `jobs.csv`: one row per instance (factors, V*, all policy values and percents, surrogate/selection error, state-match fraction, timings, check values).
- `summary.csv`: policy x group, n, mean percent, 95% t-interval, worst.
- `decomposition.csv`: surrogate and selection error, E2 gap, equality fraction, state-match fraction, by group.
- `run_meta.json`, `fallback_decision.json`, `timing_n10.csv`, `checks.json`, `transition_mc_checks.csv`.
- `inspect_n8_idx124.json`, `inspect_n8_idx129.json`, `inspect_n10_idx57.json`.
- `checkpoint.jsonl` (resume log), `run_stdout.log`.
