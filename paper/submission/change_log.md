# Change log relative to the earlier version

This manuscript is a substantially revised version of a paper that was
reviewed by IEEE TKDE (decision: reject; two of three referees recommended
major revision). Every concern raised in that review is listed below,
paraphrased, with the change made in response. Section numbers refer to the
present manuscript (IEEE numbering).

## Theory and model

| # | Concern (paraphrased) | Change |
|---|---|---|
| T1 | The mean-field update omitted the same-round rescue of an active node by a successful positive trial, which the diffusion model allows; the omission was not a mere correlation-neglect approximation. | The one-step kernel was rederived from the layered semantics (Sec. V): an active node now stays active unless recovery or backfire fires and no positive trial succeeds. Code fixed, all MF-BWI-Fair results re-run. Mean-field accuracy against Monte Carlo is reported (Sec. VII-C). |
| T2 | The stationary (equilibrium) belief field is identically zero on DAGs with positive recovery, so local transitions lose transient propagation information. | The default belief field is now the observed state (`current`); `transient` and `stationary` fields are kept as options. All three are reported in a field-mode ablation on the eight main graphs (Sec. VII-C, Table III); the observed-state field is best in 83 of 84 cells. The default was chosen on the main benchmark and one real graph only; the other graphs are treated as out-of-sample. |
| T3 | The per-node fairness reward omitted the 1/N_g factor of the group reach fraction, so it did not linearize the stated welfare, and the claimed pathology of the earlier objective came from that derivation. | Per-node weights are now w_g = u_g^(alpha-1), the exact derivative with respect to one more reached node (Sec. V-A). The "population-weighting pathology" claim was removed. |
| T4 | The claim that the optimal value gap is non-increasing in the price admits counterexamples. | The claim was withdrawn; Proposition 4 now states the index for this case and explains why the down-set (indexability) property is verified numerically rather than proven (Sec. IV-C). |
| T5 | Filling leftover budget can fund lower-index nodes while rejecting higher-index ones, which is not a common-price threshold policy. | The allocation is now described as an index-ordered greedy knapsack, not a threshold policy (Secs. IV-C and V). We also report what a strict threshold does: it funds nothing in round 0 (all indices tie), so spread is 0 at every sweep point (Sec. VII-C). |
| T6 | The practical meaning of the rho(1-1/e) guarantee was not shown; no value of rho or of the per-instance certificate was reported for the main experiments, and the bound can be loose. | The per-instance certificate is computed and reported on the main benchmark (Sec. VII-B; 0.43–0.63), and its relation to the a-priori bound is discussed, including that the certificate is estimated by Monte Carlo. |
| T7 | Limited theoretical novelty: the sandwich and Lagrangian frameworks are adopted from prior work; at beta = 0 the lemmas parallel earlier results. | The contribution list was rewritten to state precisely what is new (the backfire-specific surrogates and their couplings; the closed-form index for the 2-state/3-action per-node model) and what is adopted. A comparison table against the closest work was added (Table I). |
| T8 | Indexability is only verified numerically; the stronger hardness bound is a conjecture. | Both are now stated as such in the contributions and in the limitations (Sec. VIII). |

## Experiments

| # | Concern (paraphrased) | Change |
|---|---|---|
| E1 | Real graphs all came from one source and had a few hundred nodes; scalability runs reported only running time. | Two further real networks from a different source were added: email-Eu-core (986 nodes, real department labels as groups) and ca-GrQc (4,158 nodes), with spread and fairness reported (Sec. VII-D, Table VII). These are the least favorable graphs for the controller: it is 6.3% (email-Eu-core) and 17.1% (ca-GrQc) behind repeated-greedy with 16 samples and 1–4% behind one-shot IMM. The abstract, introduction, discussion and conclusion say so. ca-GrQc uses 3 trials and no 64-sample planner for runtime reasons, as stated in the paper. |
| E2 | One-shot baselines received one round of budget while the proposed controller spent a budget every round. | Budget-matched variants of IMM were added: all T*B budget spent up front, re-seeding every round, and re-seeding plus maintenance (Sec. VII-D, Table V). Up-front IMM is the best method on the densest real graph, and re-seeding plus maintenance is 2.3–3.4% ahead of the controller on dense real graphs; both are reported. |
| E3 | Table II changed horizon, budget, sampling, rollout depth and initialization at once, so it did not isolate the cause of the performance change. | Table II was replaced by a one-factor-at-a-time study on the same graph (Sec. VII-D, Table VI). Only the planner's weak 1×1 lookahead reverses the comparison; the earlier advantage was an artifact of it. |
| E4 | (Found while answering E3.) | The repeated-greedy baseline is now run with a 2-round lookahead at 4, 16 and 64 Monte Carlo samples per round on every graph, with common random numbers. The earlier runs had used a 1×1 lookahead on 7 of 8 graphs; all were re-run. The results are reported as a cost-quality curve (Tables II and IV): with 16 samples the planner is between 2.2% behind and 4.3% ahead of MF-BWI-Fair on the eight main configurations at 5–61 times its compute, and moves ahead with 64 samples. The claims in the paper were revised accordingly. |
| E5 | Positioning relative to Section 5 of Kempe et al. on non-progressive processes. | Stated in the contributions (Sec. I) and at Lemma 1 (Sec. IV-A), which is presented as an adaptation of that layered reduction. |

## Presentation

- Abstract shortened to at most 200 words; keywords reduced to five.
- Statistics: trial-level confidence intervals for pooled gaps; Wilcoxon signed-rank tests with the normal approximation stated.
- Reproducibility: all experiment drivers, raw CSVs and figure scripts are in the public repository; networkx is pinned to 3.6.
