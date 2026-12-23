# Addendum to PROTOCOL.md: node-label order (written after experiments F, R, C; before the runs below)

## What was found

A check of experiment C after it was run showed that the policies that rank once per round
(E2-static, Index, Index+S) break ties by lowest node index. Watts-Strogatz generators label nodes
along the ring, so on lattices with homogeneous parameters these policies select contiguous blocks
of neighbours. In a small check (beta = 0, B = 50, two trials) with randomly permuted node labels
the gap of E2 to E2-static on the ring lattice with k = 4 fell from about 58% to about 5%, while
the spread of E2 itself changed by less than 1%. The large gaps of experiment C on lattices, and
the gaps on WS r = 0.01 in the earlier battery, are therefore partly an artefact of label order
and not a property of the graphs.

The original results of C stay in `C/` unchanged and are reported as such.

## Runs fixed here, before they are executed

Label permutation: for each graph one permutation of the node labels drawn from
`numpy.random.default_rng(SeedSequence([20261226, crc32(graph name)]))`; nodes keep their
attributes (group, parameters are assigned after relabelling by the same trial seed mechanism),
arcs are relabelled and inserted in sorted order. Policies are unchanged (frozen classes, no code
change in `im_lab`).

**C2 (controlled topology, permuted labels).** The same 30 graphs, betas, budgets, trials, seeds,
algorithms and analysis as C, on the relabelled graphs. Output `C_shuffled/`. The primary analysis
of the structure question is C2; C is reported next to it. Same pre-stated regression, same
correlations. No new hypothesis is added: the question is how much of each gap in C survives.

**L (earlier battery, permuted labels).** For every one of the 19 control graphs of the battery
part A (`e2_battery/A`), the first-four-trials job set of that part, with the same betas, trial
seeds and simulator seeds, on the relabelled graph: E2, E2-static, Index+S, Index and CI (all with
the same learning as in the battery). Output `L/`. Outcomes: (a) relative change of each policy's
time-averaged spread against its stored value on the original labels (per graph and overall,
t-intervals over graph means); (b) the paired gaps E2 vs E2-static, E2 vs Index+S, E2 vs Index,
E2 vs CI on the relabelled graphs, per graph and over graph means, next to the stored gaps.
Sampling planners (RG, RGR) are not re-run: their stored runs are kept, and (a) for E2 says
whether comparisons of E2 with them are affected.

Fallback fixed now: if L is projected to exceed three hours of wall time, ca-GrQc is run with its
two stored trials at beta in {0, 0.3} only and this is recorded; no other reduction.

Reporting rule: every gap between E2 and a rank-once policy quoted in the manuscript is taken from
the relabelled runs where they exist, with the original value stated alongside.
