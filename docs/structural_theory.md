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

Numbers: p=0.1, beta=0.3, q=0.05 gives a peak f = 0.111 at m about 7, and
m_c about 23.

**Corollary S2 (weighted cascade).** With p = 1/d for an in-degree-d node, the
deactivation probability when all d in-neighbours are active is

    f(d) = (1-1/d)^d - (1-q)[(1-1/d)(1-beta/d)]^d  ->  e^{-1}[1-(1-q)e^{-beta}]

as d grows. If e^{-1}[1-(1-q)e^{-beta}] > q (for example q=0.05, beta=0.3
gives 0.109 > 0.05), then even a fully active neighbourhood is net harmful:
under weighted-cascade weights neighbours never protect.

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
