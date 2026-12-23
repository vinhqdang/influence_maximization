# Protocol for three confirmatory experiments on the frozen policy E2

Written and committed on 2026-12-23 (UTC) before any of the runs below was started.
The policy is frozen as in `experiments/e2_common.py` (`e2_kwargs`): `TwoStepPolicy(terminal="finite",
select="best2", recompute_every=1)`; with learning it uses `EBDegreeSharedBetaMixin`. No part of the
policy, of the baselines or of this protocol is changed after results are seen. Deviations forced by
compute limits follow the fallback rules written here and are reported.

## F. Fresh exact-optimum validation

Purpose: an out-of-sample test of the planning step. The 80 instances of `e2_battery/D` were used to
choose the selection rule and are not independent evidence.

Instances: generated from seed base 20261224 (no instance of earlier runs is reused), each with all
factors drawn independently and uniformly from:
- n in {6, 8, 10}. Fallback: if n = 10 cannot be solved exactly within 20 minutes per instance on one
  core, n = 10 is replaced by n = 9; this is decided on timing of the first two instances only.
- graph: directed Erdos-Renyi with arc probability 0.3; directed Erdos-Renyi with arc probability 0.6;
  bidirected star; bidirected ring with two random chords; "shared target" graph (two hub targets,
  every other node has arcs to both hubs, hubs have arcs to two random nodes). No self-loops.
- backfire factor beta in {0, 0.3, 0.6, 0.9}.
- positive probabilities: homogeneous p in {0.1, 0.3, 0.5}, or heterogeneous per arc, uniform on
  [0.05, 0.6] (each of the four options with probability 1/4).
- lapse: homogeneous q in {0.05, 0.2, 0.4}, or heterogeneous per node, uniform on [0.02, 0.5].
- costs (c_C, c_M) in {(5,1), (3,1), (2,1), (1,1)} and budget B in {3, 5, 7, 10}, redrawn until
  c_C <= B.
- horizon T in {6, 10}, undiscounted objective (number of active nodes after each round), initial
  state drawn as in `e2_battery/D`.
Number of instances: 150 with n = 6, 150 with n = 8, 60 with the largest n (360 in total).

Policies, all with the true parameters and evaluated exactly: E2 (frozen); the ratio pass alone; the
gain pass alone; exact maximiser of the two-round objective F with the same terminal value, by
enumeration (F-opt); Index; Index+S; CI.

Reported for each policy: mean and worst percent of the optimal value, with a 95% t-interval for the
mean, overall and by n, by beta, by cost ratio, by B/c_C and by graph family. Decomposition of the
E2 gap: (V* - V(F-opt)) is the surrogate error, (V(F-opt) - V(E2)) the selection error. Fraction of
instances and of states in which E2 returns a maximiser of F. Primary quantity: mean percent of
optimum of E2 over all instances, and its worst case. No threshold is tuned; no instance is dropped.

## R. Sampling greedy with recomputed gains

Purpose: a stronger sampled reference than RG, which ranks candidates once per round.

Baseline RGR_S ("repeated greedy with recomputation"): each round, with the true parameters, S
common-random-number samples and a two-round lookahead, repeat: estimate the gain in active nodes of
every remaining candidate action added to the actions already selected, select the affordable
candidate with the largest positive gain per unit cost, stop when none is positive or affordable.
The estimator, sample handling and objective are those of `RepeatedGreedyVec`; only the recomputation
after each selection is new.

Jobs: graphs main benchmark, small_sbm, ego-Facebook 686 and WS r=0.01 with the parameters and
budgets of `e2_battery/A`; beta in {0, 0.3}; trials 4-7 (four trials; the seeds of the stored runs).
Algorithms run in this batch on every job: E2 (learning), E2-true, RG64 (static), RGR64; RGR256 on
main benchmark and small_sbm only. Fallback: if RGR64 on WS r=0.01 exceeds 90 minutes per run, that
graph is run with trials 4-5 only.

Reported: paired gap in time-averaged spread, percent, of E2 and of E2-true against RGR64 (and
RGR256), per graph with 95% t-intervals over jobs and over the four graph means; RGR64 against RG64
(the value of recomputation for the sampler); runtime per run of all algorithms measured in this one
batch. Equivalence is assessed with two one-sided tests on graph means with the margin of +-1% used
in the manuscript.

## C. Controlled topology

Purpose: to vary clustering and degree separately; the manuscript's observation rests on two graphs.

Graphs, n = 500, three groups as in the n = 500 families, parameters (p, q, group structure) as for
the WS graphs of `e2_battery/A`:
- Watts-Strogatz, mean degree k in {4, 8, 16}, rewiring r in {0, 0.01, 0.05, 0.2, 1}.
- Holme-Kim (power-law cluster), m in {2, 4, 8}, triangle probability in {0, 0.25, 0.5, 0.75, 1}.
Factors: beta in {0, 0.3}; budget B in {50, 100}; five trials (seeds 0-4 of a new seed base
20261225). 30 graphs x 2 x 2 x 5 = 600 jobs.
Algorithms: E2, E2-static, Index+S, all with the same structured pooled learning.

Outcomes per job: gap E2 minus E2-static and gap E2 minus Index+S in time-averaged spread, percent;
the planner's static deficit. Graph measures: average clustering, mean in-degree, two-hop Jaccard
overlap (as in `e2_battery/I`).

Analysis fixed in advance:
- cell means (graph x beta x B) with 95% t-intervals;
- ordinary least squares on the 120 cell means of each gap on clustering, log2 mean degree, their
  product, beta and B/n, with standard errors clustered by graph; the same with the planned static
  deficit as the only regressor; Spearman correlation over the 30 graphs of the graph-mean gap with
  each graph measure and with the planned deficit.
- Hypothesis stated before the runs: the gap to a static ranking grows with clustering when the mean
  degree is low and is small at high degree (a positive clustering coefficient and a negative
  clustering x log-degree interaction). The result is reported whether or not it holds.
