# Network structure and backfire: local response and degree-based mean field

Notation as in `im_lab/simulator.py`. One round, node v, m active in-neighbours,
homogeneous edge probability p, backfire factor beta, recovery q, and
r = (1-p)(1-beta p).

## 1. Local response functions

Inactive v activates with probability

    a(m) = 1 - (1-p)^m                      (increasing in m).

Active v deactivates iff (recovers or is backfired) and no positive trial
rescues it:

    f(m) = (1-p)^m [1 - (1-q)(1-beta p)^m] = (1-p)^m - (1-q) r^m,   f(0) = q.

Let L1 = -ln(1-p) and Lb = -ln(1-beta p).

**Proposition S1 (non-monotone deactivation).** Treat m as continuous.

1. f'(0) > 0 iff (1-q) Lb > q L1, i.e. q < Lb/(L1+Lb). For small p this is
   q < beta/(1+beta). Under this condition a few active in-neighbours raise the
   deactivation risk above the isolated value q.
2. f has a unique stationary point, a maximum, at

       m_peak = ln[(1-q)(L1+Lb)/L1] / Lb,

   which is positive exactly under the condition in item 1.
3. f(m) -> 0 as m -> infinity, so there is a unique m_c > m_peak with
   f(m_c) = q. Active neighbourhoods are net harmful for m < m_c and net
   protective for m > m_c.

Proof sketch. f'(m) = 0 iff (1-p)^m L1 = (1-q)(L1+Lb) r^m, i.e.
(1-beta p)^(-m) = (1-q)(L1+Lb)/L1. The left side is increasing in m, so there
is at most one root. Since f(0) = q, f(m) -> 0 and f is increasing at 0 under
item 1, the root is a maximum and f crosses q once more on the way down.

Numbers: p=0.1, beta=0.3, q=0.05 gives a peak f = 0.111 at m = 6.65, and
m_c = 22.16.

**Corollary S2 (weighted cascade).** With p = 1/d for an in-degree-d node, the
deactivation probability when all d in-neighbours are active is

    f(d) = (1-1/d)^d - (1-q)[(1-1/d)(1-beta/d)]^d  ->  e^{-1}[1-(1-q)e^{-beta}]

as d grows. If e^{-1}[1-(1-q)e^{-beta}] > q (for example q=0.05, beta=0.3
gives 0.109 > 0.05), then even a fully active neighbourhood is net harmful:
under weighted-cascade weights large fully active neighbourhoods do not protect.
The limit exceeds q for q < 0.131 (beta = 0.3) and q < 0.257 (beta = 0.9).

## 2. Degree-based (annealed) mean field

Uncorrelated network with degree distribution P(k); Theta is the probability
that the source of a random edge is active; m ~ Binomial(k, Theta). Using
E[x^m] = (1 - Theta + Theta x)^k,

    A_k(Theta) = 1 - (1 - p Theta)^k,
    F_k(Theta) = (1 - p Theta)^k - (1-q)(1 - Theta(1-r))^k.

The per-class stationary active fraction is rho_k = A_k/(A_k+F_k) and

    Theta = sum_k k P(k) rho_k(Theta) / <k>.

**Proposition S3 (beta-independent threshold).** Theta = 0 is always a fixed
point. Since A_k = k p Theta + O(Theta^2) and F_k = q + O(Theta), the
linearisation is Theta -> [p <k^2>/(q <k>)] Theta. The non-trivial state
appears when

    p <k^2> / <k> > q,

which does not involve beta: backfire acts only through pairs of active nodes,
so it is second order at invasion. It lowers the endemic level but does not
move the threshold.

Numerical observations (not proved): no bistability was found in a scan of
p in {0.05,...,0.5}, q in {0.05,...,0.5}, beta in {0,...,0.9}, k in
{3,...,24}. At fixed R = p<k>/q on random regular graphs, the relative loss
1 - rho(beta)/rho(0) is nearly independent of k (for R=4, beta=0.6: 0.307 at
k=3, 0.322 at k=48) and decreases with R. In this approximation density and
degree heterogeneity therefore matter mainly through R; effects of clustering
and communities, which create correlated high-m neighbourhoods, are outside
the annealed approximation and are tested by simulation.

## 3. Individual-based (quenched) mean field

Node-level independence with per-edge p_uv and per-node q_v:

    A_v = 1 - prod_u (1 - p_uv rho_u),
    F_v = prod_u (1 - p_uv rho_u) - (1-q_v) prod_u (1 - rho_u (1 - r_uv)),
    rho_v = A_v / (A_v + F_v),   r_uv = (1-p_uv)(1-beta p_uv).

Solved by damped fixed-point iteration from rho = 1.


## 4. Near-threshold amplitude and the simulated threshold shift

**Amplitude (annealed, random k-regular).** Expanding the self-consistency
equation to second order in Theta gives, as kp decreases to q,

    Theta ~ (kp - q) / [ kp(1-q)(1 + beta(1-p)) + k(k-1)p^2/2 ].

The transition is continuous; for small kp backfire divides the initial slope
by about 1+beta. Checked against the numerical fixed point to within 0.5% at
p = 1.01 p_c and 1.03 p_c (scratch check, (k,q,beta) = (6,0.1,0), (6,0.1,0.9),
(12,0.05,0.5)). A scan over k in {3,...,48}, p in {0.01,...,0.5},
q in {0.05,...,0.5}, beta in {0,0.3,0.6,0.9} found no bistability.

**Simulated threshold.** `experiments/run_threshold_shift.py` (n = 1e5, q = 0.1)
gives p*/p_c = 1.16, 1.20, 1.23, 1.28 (6-regular) and 1.10, 1.13, 1.15, 1.20
(Erdos-Renyi) at beta = 0, 0.3, 0.6, 0.9. The shift does not shrink between
n = 1e3 and 1e5 (`run_threshold_scaling.py`).

**Pair heuristic.** A newly activated node has its activator as an active
neighbour, so it deactivates with probability f(1) = (1-p)[1-(1-q)(1-beta p)]
rather than q, and only kappa-1 of its edges (kappa = <k^2>/<k>) lead to inactive
nodes. Balancing, p(kappa-1) = f(1). This gives p*/p_c = 1.18 -> 1.39
(6-regular) and 1.15 -> 1.32 (ER) for beta = 0 -> 0.9: right at beta = 0 and
right in sign, but it overestimates the beta-dependence by about 1.8x.

## 5. Clustering on homogeneous and heterogeneous graphs

Loss 1 - rho(0.9)/rho(0) at p = 0.05 (`dynamics.csv`, `clique_dynamics.csv`):
regular 0.467, WS r=1 0.467, random triangles (C=0.20) 0.475, WS r=0.2 (C=0.31)
0.488, random 4-cliques (C=0.40) 0.498, WS r=0.05 (C=0.52) 0.524, WS r=0.01
(C=0.58) 0.567; Holme-Kim 0.409 / 0.414 / 0.418 at C = 0.03 / 0.29 / 0.51. The
quenched mean field predicts 0.42-0.43 for all homogeneous graphs. On degree-
homogeneous graphs clustering raises the loss, and lattice (WS) and random-clique
constructions fall on one curve, so lattice geometry is not needed (it adds to
the effect only at r=0.01, mean path 17). An earlier draft attributed the effect
to lattice-like structure; the clique graphs (run_clique_dynamics.py) refuted that.
Hubs of heterogeneous graphs reach the protective range m > m_c (4-7% of active
node-rounds at beta=0.3 on CM nu=2.5 and HK), homogeneous graphs essentially never.

## 6. Threshold follow-ups (analyze_thresholds.py)

- Finite size (ER, q=0.1): p*/p_c = 1.126 / 1.104 / 1.105 (beta=0) and
  1.19 / 1.205 / 1.198 (beta=0.9) at n = 1e3 / 1e4 / 1e5.
- Estimator calibration: applied to the annealed curve the estimator gives
  0.97 (beta=0) and 0.89 (beta=0.9) on the regular graph; calibrated shift 0.20.
- q = 0.5 (6-regular, fine grid p/p_c = 1.00..1.40, 4 replicates): p*/p_c = 1.067,
  1.077, 1.097, 1.113 for beta = 0, 0.3, 0.6, 0.9 (bootstrap SE < 0.001); the pair
  heuristic predicts 1.09 -> 1.18. The beta-dependence weakens at high q, as the
  heuristic predicts, but the heuristic overestimates its size by about 2x, as at
  q = 0.1. (The coarse 0.1 grid gave the non-monotone 1.07, 1.07, 1.09, 1.10.)
- Stationarity (threshold_round3.csv part C): T = 1600 changes the fitted points
  little; see the manuscript, Section "The invasion threshold in simulation".

## 7. Clustering at matched distance from threshold (matched_distance.csv)

At fixed p the heterogeneous families sit further above the annealed threshold
(p = 0.05: homogeneous graphs at p/p_c = 3-3.5, CM and HK at 4.4-7.6), and the
clustering effect shrinks with distance, so the fixed-p comparison confounds
heterogeneity with distance. At matched p = R q / kappa (3 instances each):

- R = 3, beta = 0.9: regular 0.469, tri3 0.478, ws_r0.2 0.490, clique4 0.492,
  ws_r0.01 0.589; HK 0.498 (C = 0.03) -> 0.538 (C = 0.52); ER 0.468, CM 2.5 0.468.
  QMF 0.425-0.430 for all.
- R = 6: homogeneous 0.384 -> 0.394; HK 0.428 -> 0.440.
- No active node-round reaches m_c at R = 3 (m_c 42-51 homogeneous, beyond their
  maximum degree; 82-156 on the heterogeneous instances), and at R = 6 only
  hk_t0.9 has any (at most 0.23%), so the hub-protection explanation of section 5
  is not supported at matched distance; clustering raises the loss on
  heterogeneous graphs too, and at R = 6 heterogeneous graphs lose more
  (0.426-0.428 vs 0.384-0.394), partly predicted by QMF.
