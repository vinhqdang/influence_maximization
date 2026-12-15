# MF-BWI-Fair: Fair, Non-Progressive Influence Control Under Backfire and Parameter Uncertainty

Research code for a classical (non-ML) influence-maximization control policy —
**MF-BWI-Fair** — designed for the setting where the standard Kempe–Kleinberg–Tardos
assumptions break down: diffusion is non-progressive and can be actively reversed
("backfire" / negative word-of-mouth), edge influence parameters are not known
exactly, and the intervention must not neglect a disadvantaged subgroup.

This repository accompanies a manuscript in preparation (see `paper/`).

## What's here

- **`im_lab/`** — core library
  - `mf_bwi_fair.py` — the proposed control policy (mean-field belief propagation +
    Bayesian parameter tracking + closed-form Lagrangian index + fairness reweighting)
  - `closed_form_index.py` — closed-form Lagrangian index for the 2-state/3-action
    per-node control problem (replaces a bisection + value-iteration inner loop)
  - `lagrangian_index.py`, `bayes.py`, `actions.py`, `fairness.py`, `simulator.py`,
    `graphs.py` — supporting theory/simulation machinery
  - `baselines/` — independently reimplemented published baselines: IMM
    (Tang–Shi–Xiao 2015), He–Kempe robust Saturate Greedy (KDD 2016),
    KKT-style one-shot greedy, fairness-aware greedy, repeated greedy
    (`repeated_greedy_vec.py`: vectorized, common random numbers, multi-round
    lookahead), budget-matched IMM variants (`imm_reseed.py`)
- **`experiments/`** — experiment drivers and result CSVs/checkpoints
  - `run_comparison.py` — synthetic stochastic block model comparison
  - `run_multigraph_validation.py` — multi-graph robustness validation
  - `run_real_facebook_fullbudget.py` / `run_real_facebook_multi_fullbudget.py` —
    full-budget (no compute-cut) real-graph experiments on SNAP ego-Facebook
    subgraphs, checkpointed per (graph, sweep, trial, swept-value) cell so runs
    can resume after interruption
  - `run_large_real_graphs.py` — email-Eu-core and ca-GrQc (checkpointed per job)
  - `run_budget_matched.py` — budget-matched IMM (up front, re-seed, re-seed + maintain)
  - `run_onefactor_fb348.py` — one-factor-at-a-time study of the reduced configuration
  - `rerun_repeated_greedy_rows.py` — re-runs repeated greedy (2-round lookahead,
    4/16/64 samples) into existing result CSVs
  - `run_field_mode_ablation.py`, `run_meanfield_accuracy.py`,
    `run_sandwich_certificate.py`, `run_true_param_ablation.py`,
    `run_scaling_benchmark.py` — diagnostics
  - `paper_stats.py`, `make_paper_figures.py` — statistics and figures in the paper
- **`docs/`** — `theory.md` (proofs: sandwich approximation, hardness,
  closed-form index derivation) and `related_work.md`
- **`tests/`** — unit tests for every module above (`pytest`)
- **`paper/`** — the LaTeX manuscript (`fair_backfire_influence_control.tex`) and compiled PDF

## Key results (see the paper for full detail)

- A sandwich approximation from two monotone-submodular surrogates gives a
  $\rho(1-1/e)$ guarantee for every backfire intensity $\beta \in [0,1)$,
  degenerating gracefully to the tight $1-1/e$ bound at $\beta = 0$.
- A closed-form Lagrangian index replaces the bisection-plus-value-iteration
  inner loop with an $O(Km + n\log n)$-per-round procedure, ~2 orders of
  magnitude faster in practice.
- $(1-1/e)$-hardness is shown to survive backfire exactly.
- Fairness enters through per-node marginal weights $u_g^{\alpha-1}$ of
  Rahmattalabi et al.'s isoelastic group-welfare objective.
- Under backfire and recovery, acting every round matters most: on the
  synthetic graphs one-shot seeding with one round's budget loses most of its
  spread, while sequential control sustains it.
- MF-BWI-Fair is a cheap point on a cost–quality curve, not its top. On eight
  synthetic and ego-Facebook graphs it ends between 4.3% behind and 2.2% ahead
  of a repeated-greedy planner that knows the true parameters and uses 5–61x
  its compute; the planner pulls ahead with more samples, and budget-matched
  IMM with maintenance is 2.3–3.4% ahead on the dense real graphs.
- On two larger real networks (email-Eu-core, 986 nodes; ca-GrQc, 4,158 nodes)
  MF-BWI-Fair is 6–17% behind repeated greedy and 1–4% behind one-shot IMM.
- Its advantages are near-linear per-round cost, no need for the true
  parameters, and an interpretable per-node priority.

## Setup

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `networkx`, `pytest`, `matplotlib`.

## Running tests

```bash
pytest tests/
```

## Running experiments

```bash
# Synthetic SBM comparison
python3 experiments/run_comparison.py

# Multi-graph robustness validation
python3 experiments/run_multigraph_validation.py

# Full-budget real Facebook-subgraph experiments (checkpointed, resumable)
PYTHONPATH=. python3 experiments/run_real_facebook_multi_fullbudget.py
```

```bash
# Larger real networks (checkpointed per job, resumable)
python3 experiments/run_large_real_graphs.py email_eu_core ca_grqc
```

Real-graph experiment scripts write incremental checkpoints under
`experiments/results_multigraph/<graph_name>/` (`checkpoint.json` or
`checkpoint.jsonl`) and can be re-run to resume from the last completed cell.
`networkx` is pinned to 3.6 because SBM generation changed in 3.7.

## Data

Real-world validation uses SNAP datasets:

- ego-Facebook subgraphs (`data/ego-facebook/`), McAuley & Leskovec (2012);
- email-Eu-core with department labels (`data/email-eu-core/`),
  Leskovec, Kleinberg & Faloutsos (2007); Yin, Benson, Leskovec & Gleich (2017);
- ca-GrQc co-authorship network (`data/ca-grqc/`), Leskovec, Kleinberg &
  Faloutsos (2007).

## Citation

If you use this code, please cite the accompanying manuscript (see
`paper/fair_backfire_influence_control.tex` / `paper/references.bib`).
