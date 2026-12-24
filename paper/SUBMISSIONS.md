# Submission history

## 7. New manuscript around the exact two-round objective: submitted to European Journal of Operational Research, December 2026

- **Status:** submitted to the European Journal of Operational Research (Elsevier) on 2026-12-24, as reported by the author. Manuscript number: not yet recorded.
- **Subject area selected in the form:** (R) Networks.
- **Files prepared for submission:** `paper/submission/ejor/exact_two_round_ejor_latex.zip`, `paper/ejor/exact_two_round_ejor.pdf` (32 pages), `paper/ejor/supplement_ejor.pdf`, `paper/submission/ejor/cover_letter_ejor.pdf`, `paper/submission/ejor/highlights.docx`; form text in `paper/submission/ejor/submission_text.txt`. Repository state: commit d5ccf3d.
- **While under review:** do not submit this manuscript elsewhere.
- **If rejected, next candidates:** Computers & Operations Research (Elsevier), then Social Network Analysis and Mining or Journal of Combinatorial Optimization (Springer).
- **EJOR version (2026-12-23), the submitted one:** `paper/ejor/exact_two_round_ejor.pdf` (32 pages including references, six sections, class `elsarticle`, 11pt, 1.5 spacing), `paper/ejor/supplement_ejor.pdf` (11 pages), `paper/submission/ejor/cover_letter_ejor.pdf`, `paper/submission/ejor/highlights.docx` (5 bullets, at most 85 characters). Edit `src_main.tex` and `src_supplement.tex`, then run `python3 paper/ejor/build.py` (Figure 2 comes from `python3 experiments/make_e2_example.py`); the outputs are standalone LaTeX files. `python3 paper/submission/ejor/make_zip.py` packs the source ZIP (one .tex with the bibliography inlined, three PNG figures); `submission_text.txt` has the title, abstract and keywords for the form. Secondary proofs, settings and additional tables are in the supplement. `paper/costate` stays as the full 49-page version.
- **EJOR requirements, from web search summaries only (the guide for authors could not be opened):** at most 35 pages, 11pt, 1.5 spacing, single column; abstract at most 250 words; first keyword from the EJOR list plus at most 4 others; highlights in a separate file; supplement cited in the text; AI-use declaration before the references. **Confirm in the guide before submitting:** that "Networks" is on the keyword list, whether review is double anonymized (the manuscript shows the author), and the reference style. No fee on the subscription route according to the EURO page.
- **To check before submitting:** the publishing model and fees of the target journal. The Springer journal pages could not be read automatically, so whether publication without open access is free of charge is not confirmed.
- **History:** a first version of this manuscript (commit ea4cf33, "costate index policy") proposed a mean-field relaxation with costate gradients, Frank-Wolfe refinement and staged rounding. An internal review found that (a) the two-round expectation is exact once the positive and the backfire trial of a neighbour are treated jointly, so no closure is needed, and (b) a greedy rule on the exact gains is simpler and as good. The manuscript was rewritten around that result; the costate policy is now the baseline "CI".
- **Title:** Exact two-round marginal planning for budgeted sequential influence control with lapse and backfire
- **Manuscript:** `paper/costate/exact_two_round_control.pdf` (49 pages, abstract 249 words, 7 keywords), source `paper/costate/exact_two_round_control.tex`, class `sn-jnl.cls` with `sn-mathphys-num.bst`, `paper/costate/references.bib`, figures in `paper/costate/figures/`.
- **How it is built:** `python3 paper/costate/assemble.py` writes the `.tex` from `paper/costate/sections/*.tex` (new text) and blocks reused from `paper/eswa/backfire_influence_control.tex` (model, local response, non-submodularity, indexability theorem and its proof). Tables and figures come from `python3 experiments/make_e2_paper_assets.py`, which reads the stored result files only. Edit the sections, not the assembled file.
- **Tables of the confirmatory and label-order experiments:** `python3 experiments/make_e2_fresh_assets.py` (reads `experiments/results_revision/e2_fresh/` only).
- **Cover letter:** `paper/submission/costate/cover_letter.pdf` (addressed to Social Network Analysis and Mining).
- **Content:**
  - Theory: exact two-round objective (theorem), gradients are exact marginal gains (corollary), closed-form interaction of two actions (proposition), greedy guarantee without backfire and the 1-1/e barrier (corollary), monotone stationary response (proposition), finite-horizon terminal value as iterates of a contraction (proposition), indexability with closed-form index (kept).
  - Policy "E2" (`im_lab/twostep_policy.py`, class `TwoStepPolicy`): better of a ratio-ordered and a gain-ordered greedy pass on exact gains recomputed by local updates, finite-horizon terminal value, empirical-Bayes pooling within in-degree bins with a shared backfire factor (`im_lab/eb_pooling.py`).
  - Results: `experiments/results_revision/e2_battery/` (README there).
- **Claims the data support (neutral design, protocol 93168fe; graph-level 95% intervals):** 99.84% [99.80, 99.88] of the optimum on 360 fresh small instances with known parameters (worst 96.98%); as improvement over no action 99.68%, worst 94.87%; equivalent within 1% to RG64 on 18 graphs (+0.28% [0.02, 0.54], p = 1.1e-5) at a median of 1/36 of its runtime (range 1/2 to 1/91); E2-true +0.93% [0.74, 1.12] over RG64; +0.68% [0.07, 1.29] over a static ranking; MC evaluation of the same objective loses 1.09/0.44/0.24% of spread with 16/64/256 samples.
- **Claims the data do not support (stated in the paper):** E2 does not spread further than CI (+0.07% [-0.08, 0.23]) and CI is faster; the gain over Index+S is +0.55% with an interval that reaches zero ([-0.003, 1.10]), carried by ca-GrQc (4.6%) and WS r=0.01 (2.1%); E2 is 0.15-0.60% behind RG64 on dense real graphs and 1.4% behind under heterogeneous edges and lapse; equivalence to RGR64 with learned parameters is not shown, and RGR was not repeated under the neutral design; the bounded-backfire condition does not cover the main settings with backfire (q = 0.05, beta >= 0.15).
- **Third external-style review (2026-12-23) and what was done:** all key comparisons rerun with random tie-breaking shared by all policies, parameters fixed before relabelling and common random numbers (`experiments/results_revision/e2_neutral`); original-numbering results moved to an appendix; new proposition on monotone submodularity under bounded backfire; guarantee stated for F(Z) - F(0); horizon unified (31 decisions, 30 states in the metric); exact evaluation separated from optimisation of the campaign; same-objective Monte Carlo planner added; independent check of numbers, proof and code, 16 points corrected.
- **Fourth external-style review (2026-12-23) and what was done:** per-graph intervals now use the parameter draw as the unit (jobs that share a draw across beta or budget are averaged first; the earlier intervals treated them as independent), graph-level results unchanged; the bounded-backfire condition uses the two largest ratios at a node instead of the squared maximum, and the certificate is recomputed for exactly that condition (`experiments/run_e2_certificate.py`); equivalence is worded as statistical equivalence of the mean difference over 18 graphs within a 1% margin; the two rank correlations name their comparators; no guarantee is claimed for the closed loop; repetition cut from the introduction and conclusion. No simulation was added.
- **Entries below describe earlier versions of the manuscript.**
- **Internal review (2026-12-23):** an independent check confirmed the theorem, the gain and interaction formulas and the stationary-response proof numerically (errors below 1e-13) and the text-to-code match. It corrected: the runtime ratio to RG64 (median 5 over the nine graphs, range 2.4 to 119; not "one thirtieth"); the abstract's scope for the RG64 comparison (nine graphs, not 19); several per-graph numbers; the caption of the exact-optimum table; the status of the validation trials (outside the E2 pilots but used earlier for CI); the equivalence margin (not preregistered); the scope of the greedy guarantee; the hardness sketch; RG described as a static ranking per round; and seven bibliography entries with wrong authors or venue. A second check then corrected the count of graphs with trials outside the pilots (12 of 19; seven are development-only).
- **Known weaknesses stated in the paper:** simulation only, every trial observed; no guarantee with backfire; the recomputing sampler was run on four graphs only and equivalence to it is not established; no DMP or networked restless-bandit baseline; structure reading rests on label-permuted correction runs added after the confirmatory run; development and evaluation data overlap.
- **Second external-style review (2026-12-23) and what was done:** wording "maximises" removed (the policy selects by two greedy passes; it is not an exact optimiser) and title changed; lemma with proof for the local updates and worst-case cost; guarantee without backfire raised to max{0.405, 1-exp(-(1-c_max/B))} (modified-greedy result of Tang et al., 2021); related work extended with two 2026 preprints on all-marginal-gains by differentiation (Požar) and the journal version of Hui et al.; three confirmatory experiments run under `experiments/results_revision/e2_fresh/PROTOCOL.md`, committed before the runs (commit e02b197):
  - F, 360 fresh small instances (n = 6, 8, 10; varied costs, budgets, beta up to 0.9, heterogeneous parameters, five graph families): E2 99.84% [99.80, 99.88] of the optimum, worst 96.98%; Index 98.94% (worst 39.05%), Index+S 99.04% (68.40%), CI 98.77% (67.42%); surrogate error 0.113%, selection error 0.046%; E2 attains the value of the exact maximiser of F in 257/360 instances.
  - R, sampling greedy with recomputed gains on four graphs: E2-true +0.65% [0.25, 1.06] over RGR64; E2 with learning -0.59% [-2.63, 1.46] over graphs, equivalence not established (TOST p = 0.28; -2.49% on small_sbm); recomputation adds 0.27% to the sampler; RGR64 takes 63 to 1,800 times the runtime of E2.
  - C, controlled topology (30 graphs, 600 jobs): as designed it gave gaps to a static ranking of 11-42% on ring lattices. **These were an artefact**: the rank-once policies (E2-static, Index, Index+S) break ties by lowest node index and the Watts-Strogatz generator labels nodes along the ring. Found by the independent check after the run; addendum `ADDENDUM_label_order.md` committed (ee7d82e) before the correction runs.
  - C2, the same 600 jobs with permuted node labels: gap to a static ranking 1.1-3.7% on WS with r <= 0.05, at most 1.0% (mean 0.20%) on Holme-Kim; pre-stated hypothesis not supported (p = 0.84, 0.52); loss decreases with degree; rank correlation with two-hop overlap 0.84 and with the planner's static deficit 0.86.
  - L, the 19 battery graphs with permuted labels (336 jobs): E2 changes by +0.13% [-0.10, 0.36] (but +1.8% on small_sbm); E2 vs Index+S 0.63% [0.06, 1.20] (was 0.81-0.85 with a CI containing 0); WS r=0.01 falls from 8.8% to 2.2%, ca-GrQc stays at 4.9%; E2 vs Index 3.1% [0.8, 5.3]; E2 vs CI 0.16% [-0.05, 0.37].
  - Consequence for claims: no claim of large gains on lattices or clustered graphs. The validation trials (V), held-out all-graph trials and stress regimes were not re-run with permuted labels; the manuscript flags their WS r=0.01 gaps to Index+S as overstated. RG/RGR stored runs were not re-run.
- **Other corrections from the independent check:** abstract said 19 networks for the RG64 comparison (nine); E2 vs RGR256 (-1.21%) and E2-true vs RGR256 (+0.52%, CI contains 0) were missing and are now reported; E2 and the sampling planners do not share simulator seeds (text corrected); 64% of fresh instances have at least one state where the greedy set is not a maximiser of F.
- **Not done from that review:** an exchange step for the selection rule (would have been a change after seeing confirmatory results); an experiment separating two-hop overlap from clustering.

## 6. Expert Systems with Applications (Elsevier): desk-rejected December 2026

- **Status:** submitted 2026-12-21; desk-rejected at the preliminary editorial screen, without peer review (decision letter logged 2026-12-23).
- **Manuscript ID:** ESWA-D-26-54477
- **Decision letter:** the only manuscript-specific comment is that the paper "falls within the aim and scope of this journal" but is "declined due to lack of sufficient novelty". The rest is a standard letter (criteria: fit, significance/originality/impact, likelihood of acceptance within two review rounds).
- **Resubmission:** ESWA does not reconsider rejected papers unless over 70% of the content is rewritten and the cover letter justifies it.
- **Lessons:** third desk rejection citing novelty (JCN, Physica A, ESWA; TCS was out of scope). Reframing around the decision problem did not change the outcome, and the internal review scores (up to 8.6/10) did not predict it. The remaining gap is the contribution itself, not the presentation.
- **Title:** Budgeted sequential influence control when persuasion can backfire: a Bayesian index policy with spillover correction
- **Manuscript:** `paper/eswa/backfire_influence_control.pdf`, source `paper/eswa/backfire_influence_control.tex` (elsarticle, `\journal{Expert Systems with Applications}`), `paper/eswa/references.bib`, `paper/eswa/backfire_influence_control.bbl`, `paper/eswa/figures/`. Abstract 247 words, 7 keywords. (Files renamed from `main.*` in the revision below.)
- **Submission files:** `paper/submission/eswa/highlights.txt`, `paper/submission/eswa/cover_letter_eswa.pdf`.
- **Changes relative to the Physica A version:**
  - Reframed around the decision problem: one paper, with the controller (MF-BWI-Fair, MF-BWI-Fair+S) as the main contribution. New title, abstract, Introduction (application mapping, contributions led by the policy, novelty relative to Killian et al.), practical-implications subsection and a separate Conclusion section.
  - Headline numbers now name both policies: MF-BWI-Fair+S is within 2.7% of the 16-rollout oracle planner on all but two graphs on which it was run (6% and 8% behind); the uncorrected policy trails by 17% there.
  - Wording (superseded in the revision, which adds a counterexample): with backfire the spread is "not guaranteed to be submodular"; the default belief field is the observed-state one-step kernel, not a forecast.
  - New related-work paragraph on sequential and adaptive intervention (Golovin and Krause 2011; Tong et al. 2017; Yadav et al. 2016; Wilder et al. 2018; Mate et al. 2022).
  - Physics material condensed: one summary subsection in the Results; the full uncontrolled-dynamics experiments and the threshold estimation moved to Appendix C.
  - Limitations add "simulation only, model-matched, no field data, assumed 5:1 cost ratio" and "no deployable comparator; planners are oracle references".
  - Generative-AI declaration moved to its own Elsevier section.
  - Two internal review rounds before the commit.
- **Revision after an internal referee report (Major Revision, 6.5/10), 2026-12-21:**
  - Theory: analytical proof of indexability (Theorem in Appendix A, checked against the code on 20,000 instances); explicit counterexample to submodularity (Proposition, a->v<-b, T=1); discrete condition f(1)<f(0); explicit Bayesian observation model and priors; zero-reach fairness floor; original vs surrogate objective; closure note; email-Eu-core preprocessing; quasi-stationary terminology; "Appendix Appendix" fixed; IMM provenance made consistent; GRETA and NRMAB discussed in related work.
  - New experiments (`experiments/run_revision_*.py`, outputs in `experiments/results_revision/`): component baselines (network-blind index, myopic, alpha=1, true parameters, repeated greedy on estimated parameters); exact DP optimum on 80 graphs with n=6, 8 (MF-BWI-Fair 97% of V*); spillover stress test (exact beats degree by 0.74 pp, mainly on clustered graphs); misspecification (duration-dependent lapse, dose-dependent backfire, fixed wrong parameters); eight fresh realizations per synthetic family. New subsection `sec:results-robust` with two tables.
  - Honest finding: repeated greedy on the estimated parameters matches MF-BWI-Fair+S in spread (-2.1% vs -2.6%) at about 30x the runtime; the claim is now speed at comparable quality (RG-est is 5.6 points better on the most clustered graph). Second review fixed: trial-level CIs, "state-dependent" instead of "signed" credit, known-parameter qualifier on the DP result, Beta prior limitation.
  - Claims toned down: one-shot comparison framed as what deciding once loses; "Classical" instead of "Most" IM methods.
  - Highlights and cover letter updated.
- **Second internal review (Major Revision leaning Accept, 7.9/10), 2026-12-21:**
  - Theorem (indexability, closed-form index) moved to Section 3.5 and positioned against Akbarzadeh and Mahajan (2022); proof of the finite-horizon sandwich bound added; chi defined over U(S)>0; Eq. (6) expansion corrected (difference of order p); "certified" replaced by Monte Carlo estimates.
  - DP benchmark clarified: one group, alpha_fair = 1, so the policies are Markov in the state; abstract reports 97.1% (base) and 96.0% (+S).
  - Paired test MF-BWI-Fair+S vs RG16 with estimated parameters: -0.5% [-1.9, 0.8]; TOST equivalent within ±2% (p = 0.016), not ±1%.
  - Misspecification: self-degradation computed; neither policy is sensitive to a factor-two parameter error; "degrades less" claim removed.
  - New runs (`experiments/run_revision_sensitivity.py`, `run_scaling_spillover.py`): prior and fairness-floor sensitivity (little effect); MF-BWI-Fair+S added to the runtime figure (2.02 s at n = 100,000).
  - Realizations table; unified observation model; "near-myopic"; abstract wording on independent-arm bandits.
- **Third internal review (Minor Revision, 8.4/10), 2026-12-21:** abstract states the comparison is over five benchmark graphs with runtime on the four 500-node ones; Section 3.5 gives the full state (A_t, C_t, B_t) for the welfare and learning problem; conclusion says dropout risk "can be" non-monotone; tie caveats for the first-round index and the common-price prefix; fairness floor can bind for any group below u_min; rollout-planner recommendation limited to the graphs tested; equivalence analysis labelled exploratory. Reviewer's remaining suggestion: shorten the main text by 10-15%.
- **Condensed to 50 pages, 2026-12-21:** the study of how network structure shapes the uncontrolled dynamics (degree-based mean field and threshold proposition, results subsection, discussion subsection, Appendix C) was removed from the ESWA version so the paper focuses on sequential control; it remains in the Physica A version (`paper/physa/`). Section 3.3 is now a short one-step-kernel subsection; related work, Discussion, Limitations and Conclusion rewritten concisely with all recommendations and limitations kept; main-benchmark sweep plots side by side. A coherence check found no dangling references; its content-loss findings were restored.
- **Fourth internal review (Minor Revision leaning Accept, 8.5/10), 2026-12-21:** "densest real graph" corrected (ego-Facebook graphs / real_facebook_3437); controller defaults stated (gamma=0.9, Beta(1,1), u_min=1e-3, omega=1); hardware and timing protocol added (4 vCPU Xeon 2.3 GHz, 15 GB, no GPU, same-batch runtime ratios); exact-DP worst cases separated (MF 2.9%/13%, +S 4.0%/24%); dropout claim limited to the harmful-exposure regime; sandwich ratio renamed "estimated lower-bound coefficient"; conclusion's one-shot claim limited to a single round's budget; unused budget of up-front IMM (k=min(n,TB/5)) explained. Still 50 pages.
- **Fifth internal review (Minor Revision / accept after editorial fixes, 8.6/10), 2026-12-21:** one-shot seeds stated as k=floor(B/c_C) (20 on the main benchmark); up-front IMM excluded from "spend B every round"; sandwich value described as the Monte Carlo estimate of the theoretical lower-bound coefficient, not a finite-sample guarantee; clustered-graph result phrased with the paired-difference denominator (MF-BWI-Fair+S trails RG16-est by 5.8%); "an reimplementation" corrected. Reviewer recommends submitting.
- **Submission metadata (entered in the ESWA system, 2026-12-21):**
  - Article type: Research article. Classifications: 6.2 Decision support system (primary); 1.1 AI / ML model and method.
  - Files: cover letter (`paper/submission/eswa/cover_letter_eswa.pdf`); title page (`title_page.docx`); manuscript without author details (`paper/eswa/backfire_influence_control_anonymized.pdf`); highlights (`highlights.docx`); declaration of interest; ORCID information (`orcid_information.docx`).
  - Abstract wording fixed before submission: clustered-graph clause now reads "MF-BWI-Fair+S trails it by 5.8%" (the previous "5.8% behind it" read in the wrong direction); 249 words.
  - Title: Budgeted sequential influence control when persuasion can backfire: a Bayesian index policy with spillover correction
  - Keywords: Influence maximization; Sequential resource allocation; Index policy; Restless bandits; Backfire; Non-progressive spreading; Group fairness
  - Abstract: Organisations that run sustained campaigns must decide each round whom in a social network to contact on a limited budget. Classical influence-maximization methods assume that adoption is permanent and that every additional active contact helps, and restless-bandit formulations treat arms as independent or allow only positive externalities. We study budgeted sequential control of a non-progressive spreading process in which active contacts either persuade or backfire and adopters lapse. An adopter's one-round dropout probability can become non-monotone in its number of active contacts, and the spread is not submodular in general, which voids the greedy guarantee. Our policy, MF-BWI-Fair, learns transmission, backfire and lapse rates with a Bayesian posterior, ranks nodes by a closed-form Lagrangian index under a per-round budget, and weights rewards for group fairness; MF-BWI-Fair+S also credits each node with its one-round effect on its neighbours. A decision takes about 2 s on 100,000 nodes. In simulations on 19 networks, MF-BWI-Fair+S is within 2.7% of an oracle repeated-greedy planner with true parameters on all but two graphs (6% and 8% behind); without the correction the gap reaches 17% on sparse, highly clustered graphs. On 80 graphs small enough for exact dynamic programming, the base and corrected policies with known parameters and no fairness weighting attain 97.1% and 96.0% of the optimum. On five benchmark graphs a rollout planner on the same estimated parameters is, on average, within 2% of MF-BWI-Fair+S (MF-BWI-Fair+S trails it by 5.8% on the most clustered) but about 30 times slower on the 500-node ones.
- **Known weaknesses:** 50 pages including appendices; Section 3.2 (mean-field theory) is still in the main text; all evidence is simulated, mostly under the controller's own model; spelling mixes British and American forms.

## 5. Physica A (Elsevier): desk-rejected 2026-12-21

- **Status:** submitted 2026-12-18; desk-rejected 2026-12-21 without review (Main Editor Linyuan Lu).
- **Manuscript ID:** PHYSA-265524
- **Decision letter:** standard scope letter (the field is "not significantly represented" in the journal and expert reviewers are hard to find). The comment to authors says the manuscript is within aims and scope but is declined for "lack of sufficient novelty", given the volume of submissions. Its one-line summary: "a non-progressive spreading model with backfire and spontaneous lapse, analyzes non-monotone switching and threshold shifts, and compares budgeted control policies".
- **Lessons:** the novelty comment matches the earlier JCN desk rejection. Read quickly, the paper looks like one more variant of an SIS-type model. The physics part (mean-field threshold independent of beta, simulated threshold shift, clustering effect) is measured rather than derived, and the control part makes the paper look two-in-one to a physics editor.
- **Subject area chosen:** "Statistical mechanics of Recommender systems, Information and Complex networks" (backup considered: "Concepts or methods of statistical mechanics in Complex Systems").
- **Submitted version:** commit `4900a6f` on `main` (manuscript 52 pages, 10 figures, 9 tables).
- **Title:** Backfire in non-progressive spreading on networks: local response, network structure and sequential control
- **Manuscript:** `paper/physa/main.pdf`, source `paper/physa/main.tex` (elsarticle, `\journal{Physica A}`), `paper/physa/references.bib`, `paper/physa/main.bbl`, `paper/physa/figures/`.
- **Submission files:** `paper/submission/physa/highlights.txt`, `paper/submission/physa/cover_letter_physa.pdf`.
- **AI-use disclosure:** in the Acknowledgements and the cover letter, as for JCN.
- **What is new relative to the JCN version:**
  - Introduction and abstract organised around the problem, the common assumptions (permanent adoption, influence that only helps, structure through degree and independent node scoring), how they fail, and the results; the KKT greedy algorithm is named as the classical baseline.
  - Local-response theory (non-monotone deactivation probability, weighted-cascade corollary).
  - Annealed and quenched mean field; backfire-independent mean-field threshold and the near-threshold amplitude.
  - Simulated threshold shift with backfire (n up to 1e5), with finite-size, calibration, stationarity and q = 0.5 checks, and a pair heuristic.
  - Structural sweeps on 15 graph families plus two random clique graphs, and a matched-distance comparison (p = 3 and 6 p_c, three instances each): clustering raises the backfire loss on homogeneous and Holme-Kim graphs beyond the mean field; degree heterogeneity does not protect.
  - Spillover-corrected controller (MF-BWI-Fair+S) and the structure-versus-control analysis.
  - Corrected hardness statement (the earlier beta-dependent argument was wrong; see `docs/theory.md`, Section 5).
  - Six internal referee rounds before submission (commits `14085bd` to `df4295d`).
- **Known weaknesses:** long (52 pages) and two-part (physics plus control); the threshold shift and the clustering effect are measured, not predicted; the clustering mechanism is a conjecture; structure-versus-control conclusions rest on 19 graphs and are correlational; RG and IMM use true parameters.

## 4. Journal of Complex Networks (OUP): desk-rejected

- **Status:** submitted 2026-12-17; desk-rejected without external review by Editor-in-Chief Yamir Moreno.
- **Manuscript ID:** CONNET-2026-1090
- **Reasons given by the editor (summary):**
  - Novelty: the theory instantiates known frameworks (Kempe et al.'s time-layered reduction, Lu et al.'s sandwich approximation, Lagrangian index policies for restless bandits, standard hardness reductions), and the a-priori guarantee is close to zero in practice.
  - Results: by the paper's own numbers the controller does not beat repeated greedy or budget-matched IMM in spread or in group fairness.
  - Network science: the role of network structure is not analysed, so there is no new insight into spreading on networks.
- **Lesson:** two editors (TCS, JCN) and TKDE reviewer R3 now point at the same gap: the contribution is a combination of known tools plus a controller that is fast but not better. Before another submission, either (a) add a result that is new on its own (e.g. a structural analysis of when backfire breaks greedy, or a controller that wins), or (b) target a venue that values a fast, honest cost-quality trade-off.
- **Submitted version:** commit `a1cedf2` on `main` (manuscript 30 pages).
- **Recommended editor:** James Gleeson (University of Limerick). Reason given: "Expert in binary-state dynamics and mean-field methods for spreading processes on networks". Possible backup named in discussion: Istvan Kiss.
- **Recommended reviewers:** Wei Chen (Microsoft Research Asia), Laks V.S. Lakshmanan (University of British Columbia), Xiaokui Xiao (National University of Singapore).
- **Manuscript information entered:** 7 figures, 4 colour figures (Figs 4–7), 8 tables.
- **Submission site:** ScholarOne, mc.manuscriptcentral.com/comnet. Upload the PDF first; LaTeX sources are requested only after acceptance.
- **Review model:** single-anonymized, usually two reviewers.
- **Charges:** none on the standard licence; open access optional with APC. Colour figures are free online.
- **Manuscript:** `paper/jcn/main.pdf` (29 pages, official `comnet.cls`), source `paper/jcn/main.tex`, `paper/jcn/references.bib`, `paper/jcn/figures/`
- **Cover letter:** `paper/submission/jcn/cover_letter_jcn.pdf`
- **Journal-specific items done:** abstract under 300 words; 6 keywords; no footnotes; alt text under every figure caption; Funding section; SNAP datasets cited with a [dataset] tag (SNAP gives no DOI, so the URL is the identifier).
- **AI-use disclosure (journal requirement):** stated in the cover letter and in the Acknowledgements section, as the author decided: AI tools supported coding and writing; all ideas are the author's; the author reviewed the output and takes full responsibility.
- **Form fields:** country (Vietnam), ORCID (required), funding (none), conflicts (none), optional suggested reviewers.

## 3. Theoretical Computer Science (Elsevier): desk-rejected 2026-12-17

- **Status:** desk-rejected as out of scope (Editor-in-Chief Seth Pettie,
  2026-12-17). The editor stated the decision "is not motivated by a negative
  judgment of your work". No reviews were obtained.
- **Lesson:** TCS wants mathematical/theoretical computer science; a paper
  with a large empirical part and a controller evaluated on networks reads as
  out of scope. Prefer a data-mining, AI or network venue next.
- **Manuscript ID:** not recorded
- **Section:** A, Algorithms, automata, complexity and games
- **Review model:** single-anonymized, so the author name is on the manuscript
- **Charges:** none on the subscription route (hybrid journal; open access optional with APC)
- **Submitted version:** commit `15daaed` on `main`
  - Manuscript: `paper/tcs/main.pdf`, 42 pages, elsarticle preprint 12pt
  - Source: `paper/tcs/main.tex`, `paper/tcs/references.bib`, `paper/tcs/main.bbl`, `paper/tcs/figures/`
  - Highlights: `paper/submission/tcs/highlights.txt`
  - Cover letter: `paper/submission/tcs/cover_letter_tcs.pdf`
- **Structure:** 6 sections (Introduction; Related Work; Model and Theoretical Results; The MF-BWI-Fair Algorithm, with a worked example; Experiments; Discussion and Conclusion) plus Appendix A
- **Declarations as submitted:** CRediT (single author); no competing interests; no specific funding; data availability via the public GitHub repository
- **Still to provide if requested:** author biography (≤100 words) and passport-type photo

### Known weaknesses a reviewer may raise

- Indexability of the per-node problem is verified numerically on 20,000 instances, not proven.
- The backfire-dependent hardness worsening (Prop. 5.3 in `docs/theory.md`) is conditional.
- On the two largest real networks MF-BWI-Fair is 6.3% (email-Eu-core) and 17.1% (ca-GrQc) behind repeated greedy with 16 samples, and 1–4% behind one-shot IMM.
- ca-GrQc was run with 3 trials and without the 64-sample planner, for runtime reasons.

## 2. IEEE Transactions on Network Science and Engineering: prepared, not submitted

- A full version was prepared: `paper/fair_backfire_influence_control.tex`, 15 pages, IEEEtran.
- Its cover letter and change log are in `paper/submission/`.
- It was dropped because of mandatory overlength charges (US$220 per page beyond 10, about US$1,100 in total).

## 1. IEEE Transactions on Knowledge and Data Engineering: rejected

- **Manuscript ID:** TKDE-2026-09-3435
- **Decision:** reject, 13 December 2026. R1 and R2 recommended major revision; R3 recommended reject.
- The concerns were addressed in the revision. `paper/submission/change_log.md` maps each concern (T1–T8, E1–E5) to the change made.
