# Costate policy: pilots and validation

New policy `im_lab/costate_policy.py` (`CostatePolicy`): adjoint (costate) planning on the
mean-field map over a short lookahead, terminal value from the closed-form per-node index
problem, staged round-0 commit. Learning: empirical-Bayes pooled Beta estimates
(`im_lab/eb_pooling.py`). Drivers: `experiments/run_costate_pilot.py`, `run_costate_pilot2.py`
(configuration search, trials 0-3) and `run_costate_validation.py` (frozen configuration,
fresh trials 4-11).

Frozen configuration (`ci_eb`): horizon 2, 6 sweeps, no future control, 10 commit stages,
terminal value `index_gap`, EB pooling. It was chosen from about 12 variants on trials 0-3 of
the same five graphs; the validation uses trials no earlier run had used.

## V1 (`costate_validation/`, 80 jobs: er, ws_r0.2, ws_r0.01, cm_g2.5, main; beta 0 and 0.3; trials 4-11)

Paired difference in time-averaged spread, percent, 95% t-interval over jobs:

| ci_eb versus | all 80 jobs | note |
|---|---|---|
| rg16 (true parameters) | +1.39 [1.10, 1.67] | see caveat on rg16 below |
| rg64 (true parameters) | +0.26 [0.00, 0.53] | a tie; graph-level interval 0.26 +/- 0.35 |
| rg16_est_eb (same learning) | +1.74 [1.49, 2.00] | runtime ratio about 13 |
| mf_s (MF-BWI-Fair+S) | +4.12 [3.43, 4.80] | |
| mf_s_eb (MF-BWI-Fair+S, EB learning) | +1.62 [0.86, 2.38] | all of it on ws_r0.01 (+8.1); ties on the other four graphs |

`ci_true` (same planner, true parameters) versus rg64: +1.02 [0.74, 1.29].
Mean runtime per run: ci_eb 0.49 s, rg16 6.0 s, rg64 23.4 s.

## V2 (`costate_validation_hetero/`, 16 jobs: er, ws_r0.01; two-point mixture on edge probabilities)

ci_eb versus rg16: -0.52 [-0.90, -0.13]. ci_eb versus rg16_est_eb: +1.67 [0.98, 2.36].
ci_true versus rg16: +2.13 [1.60, 2.67]. No rg64 in this run.

## Independent review of the comparison (no leakage found; statistics reproduced)

- rg16 is a weak reference: 16 samples are noisy (rg64 is 1.12% above it), it spends about 95 of
  100 budget units because it stops at the first non-positive estimated ratio, and it scores only
  the active count after two rounds. Do not headline the gap to rg16.
- A 64-sample greedy given this policy's own terminal value ties ci_eb on 20 jobs
  (+0.03 +/- 0.48); ci_true is 0.93% above it.
- The V1 generator favours pooling: q is identical for all nodes and p_plus is i.i.d. in a narrow
  range. Heterogeneous q and structured probabilities are untested.
- Supported claim: on these synthetic instances the policy, learning online, is level with a
  64-sample oracle greedy at about 1/48 of its runtime, and is about 1.7% above the same planner
  family given the same learned parameters (also under heterogeneous edges).

## Full battery (frozen configuration, no further tuning)

### All 19 control graphs (`costate_allgraphs/`, 336 jobs, stored seeds; reproduction check 38/38 exact)

Pooled paired difference, percent, graph-level 95% interval over per-graph means:
ci_eb vs rg16 +0.88 [0.27, 1.49] (19 graphs); vs rg64 -0.75 [-1.56, 0.06] (9 graphs with stored rg64);
vs stored MF-BWI-Fair+S +2.67 [1.40, 3.94]; ci_true vs rg16 +1.96 [1.49, 2.43].
Min-group reach: +0.99 pp [0.26, 1.72] vs rg16, +2.38 pp [1.45, 3.30] vs MF-BWI-Fair+S.

- Ahead of rg16 on 15 of 19 graphs, including ws_r0.01 (+1.18; stored MF-BWI-Fair+S -8.04) and
  ca-GrQc (+0.88; stored -6.33).
- Behind rg16 on small_sbm (-0.38), real_facebook_686 (-0.47), real_facebook_348 (-0.96),
  real_facebook_3437 (-1.55) and email-Eu-core (-1.70); behind rg64 by 1.4-2.0% on those five.
  With true parameters the planner is ahead of rg16 on all of them, so the loss is in learning.
- On ca-GrQc ci_true (-0.63) is below ci_eb (+0.88); unexplained.
- Stored rg runtimes were measured under different load; runtime ratios against them are rough.

### Exact optimum (`costate_dp/`, 80 instances, known parameters, alpha_fair = 1)

Percent of the optimum: costate 96.49 (worst 72.14); MF-BWI-Fair 97.06 (worst 86.71);
MF-BWI-Fair+S 96.01 (worst 76.21); RG16 91.37 (worst 80.97). Paired difference costate minus
MF-BWI-Fair -0.57 pp [-1.55, 0.41]; minus MF-BWI-Fair+S +0.48 [-0.21, 1.16]; minus RG16 +5.12 [4.32, 5.92].

### Harder parameter regimes (`costate_stress/`, er and ws_r0.01, 24 jobs each)

| regime | ci_eb vs rg16 | ci_eb vs rg64 | ci_eb vs rg16_est_eb | ci_true vs rg64 |
|---|---|---|---|---|
| hetero_q | +1.27 [0.84, 1.71] | +0.07 [-0.35, 0.49] | +1.85 [1.45, 2.26] | +0.88 [0.48, 1.28] |
| wc | +0.04 [-0.23, 0.31] | -0.20 [-0.49, 0.10] | +0.26 [0.01, 0.51] | +0.22 [0.04, 0.41] |
| hetero_both | -0.57 [-1.06, -0.08] | -1.88 [-2.35, -1.42] | +1.77 [1.30, 2.23] | +0.82 [0.33, 1.31] |

### Scaling (`costate_scaling/`, Barabasi-Albert, single process)

ci_eb 4.12 s per decision at n = 100,000 (fit n^1.17), against stored medians of 1.99 s
(MF-BWI-Fair) and 2.02 s (MF-BWI-Fair+S) from an earlier run.
