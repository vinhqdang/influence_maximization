# Protocol: comparisons with neutral tie-breaking, frozen parameters and common random numbers

Written and committed before any run below. Purpose: remove the dependence of the policy comparisons
on node order, and isolate the effect of the labelling itself. Policies are the frozen classes of
`experiments/e2_common.py`; no change in `im_lab` policy code.

## Common design (all parts)

1. **Frozen instance.** Graph, groups, edge probabilities p+, lapse rates q and the initial state (all
   inactive) are generated on the original labels by the existing trial-seed mechanism and are then
   fixed for the job. A job is (graph, beta, trial), plus budget in part T and regime in part S.
2. **Tie-breaking priority.** All policies resolve ties by lowest internal index. For replicate
   r = 0, 1, 2 of a job a uniformly random permutation of the internal indices is drawn from
   `default_rng(SeedSequence([20261227, crc32("<part>|<graph>|<beta>|<trial>|<extra>"), r]))` and the policy is
   run on the relabelled copy of the frozen instance (groups, p+, q carried with their nodes and arcs).
   The same priority is used by every policy of the job. Replicate "id" is the identity permutation.
3. **Common random numbers.** The environment uses one uniform per (round, arc, positive), (round, arc,
   backfire) and (round, node, lapse), indexed by the ORIGINAL identity of the arc or node, drawn from
   `default_rng(SeedSequence([20261228, crc32(job key)]))`. The same numbers serve all policies and all
   replicates. Sampling planners draw their planning samples from a separate generator, seeded by
   `[20261229, crc32(job key), r, S]`.
4. **Horizon.** 31 decisions from the all-inactive state, budget B in each, terminal value aligned with 31
   decisions. The spread is the mean number of active nodes over the 30 states that follow decisions
   2 to 31 (the first decision is the warm-up), as in the earlier battery.
5. **Statistics.** The value of a policy in a job is its mean over replicates 0-2. Gap = 100 (X - Y)/Y per job;
   95% t-interval over jobs within a graph, and over graph means when pooling (the primary interval).
   Contrasts with a sampling planner use replicate 0 of both. Label effect = 100 (id - mean of 0-2) / mean of 0-2.
   Also reported: standard deviation over replicates of the graph-level gap.

## N. All 19 control graphs, fresh trials (primary comparison)

Trials 100-103 (parameters never used before), beta in {0, 0.15, 0.3, 0.5}, q and B of each graph as in the
earlier battery: 304 jobs. Replicates id, 0, 1, 2: `e2`, `e2_static`, `mfs_db` (Index+S), `mf_db` (Index), `ci_db` (CI),
`e2_true`. Replicate 0 only: RG16 and RG64 with true parameters (RG64 not on ca-GrQc; on ca-GrQc RG16 on
beta in {0, 0.3}, trials 100-101).
Fallback: if RG64 on email-Eu-core is projected above 90 minutes of wall time, it is run on beta in {0, 0.3}.

Primary contrasts: E2 vs Index+S; E2 vs E2-static; E2 vs CI; E2 vs RG64 with TOST at +-1% on graph means.
Secondary: E2 vs Index, E2 vs RG16, E2-true vs RG64, E2 vs E2-true; the same without ca-GrQc.
No direction is predicted for E2 vs CI. These results replace the earlier all-graph and validation tables in the
main text whatever they show.

Certificate: at each decision of `e2` in replicate 0, log whether the estimates satisfy, for all nodes j with an
in-neighbour, (1 - q_j) max_u rho_uj^2 <= 1 with rho = r/p+, r = p+ + p- - p+ p-. Under this condition the
two-round objective is monotone submodular. Report the fraction of decisions by beta.

## T. Controlled topology

The 30 graphs, beta in {0, 0.3}, B in {50, 100}, 5 trials and trial seeds of `e2_fresh` experiment C (600 jobs),
under the common design. Replicates id, 0, 1, 2: `e2`, `e2_static`, `mfs_db`. Same cell means, regression and rank
correlations as pre-stated there, on replicates 0-2. The label effect here changes the labels only.

## S. Harder regimes

The three regimes and two graphs (ER, WS r=0.01) of the earlier battery, beta in {0, 0.3}, fresh trials 100-105:
72 jobs. Replicates 0, 1, 2: `e2`, `e2_true`, `mfs_db`, `ci_db`; replicate 0: RG64.

## M. Same objective, analytical against Monte Carlo evaluation

New planner MC-S: identical to E2 with true parameters (same F, weights, terminal weights, ratio and gain passes,
recomputation after every selection, choice of the better set), except that F and all gains are estimated from
S simulated two-round outcomes with common random numbers across candidates and selections, drawn afresh every
round. S in {16, 64, 256}. Graphs: main benchmark, small_sbm, ego-Facebook 686, WS r=0.01; beta in {0, 0.3}; trials
100-103: 32 jobs, replicate 0. Compared with `e2_true`. Outcomes: spread gap; relative loss in the exact F of the set
chosen by MC-S against the set chosen by E2 at every state visited by the MC-S run; planning time per run.
The MC gains are computed for all candidates in one vectorised pass over arcs and samples, so that the
time comparison is not against a naive sampler.

## F-inc. Improvement over no intervention (post hoc, no new policy runs)

For the 360 instances of `e2_fresh/F`: V0 = value with no action, by the same dynamic programme, and
(V_policy - V0)/(V* - V0) for every stored policy value. Added after the F results were known.

## Reporting

All parts are reported whatever they show. Deviations are listed in the README of each part.
