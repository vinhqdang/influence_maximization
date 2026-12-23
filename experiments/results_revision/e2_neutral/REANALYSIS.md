# Reanalysis after the runs (no new simulation of any comparison)

Both changes were made after the results were known. The graph-level (primary) intervals and all means are unchanged.

1. **Per-graph intervals.** The protocols (this directory and `e2_fresh`) specified t-intervals over jobs within a graph.
   Jobs of one graph that differ only in beta or in the budget share the draw of p+ and q (the seed depends on the
   graph and the trial), so they are not independent. The tables and figures of the paper now average the gap over the
   jobs that share a draw and use a t-interval over the draws: 4 per graph in N, M and `e2_fresh/R`, 5 in T, 6 in S,
   8 in the validation runs. The README files of the parts and `paired.csv` keep the job-level intervals of the protocol.
   On the real graphs p+ is fixed by the weighted cascade; the draws there differ in the random numbers only.
2. **Certificate.** `N/certificate_decisions.csv` tests (1 - q_j) max_u rho_uj^2 <= 1 at every node with an in-arc. The
   proposition in the paper needs (1 - q_j) rho_(1) rho_(2) <= 1, the two largest ratios, and only where omega_j > 0;
   at the last decision omega = 0 and the condition is void. `experiments/run_e2_certificate.py` repeats replicate 0 of
   E2 with the stored seeds, checks that all 304 spreads are reproduced exactly, and writes `N/certificate_exact.csv`
   (`ok`: the condition of the proposition; `ok_square_all`: the earlier one).
