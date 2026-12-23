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
- Not yet run: the other 14 graphs of the paper (including the real ones), fairness metrics,
  the exact-optimum comparison, scaling.
