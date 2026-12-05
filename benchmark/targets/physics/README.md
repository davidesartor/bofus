# Physics targets

Classical variational problems as black-box functionals J(u) to minimize. A candidate
u: [-1, 1]^d -> R (k = 1, not periodic) is first mapped by a fixed transform onto an admissible
design, so every u, of any amplitude, gives a finite, deterministic value. Values are scaled so
that the regret value - optimum of a random prior draw is O(1)-O(10).

| name (`TARGETS`) | class | d | optimum | notes |
|---|---|---|---|---|
| `brachistochrone` | `Brachistochrone` | 1 | 10 (cycloid) | straight line 12.533 |
| `newton_radial` | `NewtonRadial` | 1 | 3.74816 (Newton's body, M = 1) | flat disk 10 |
| `newton_2d` | `Newton2D` | 2 | None; `reference` = 3.62150 | radial body 3.74816 (3.82 on the grid) |

Evaluation costs about 1 ms (`brachistochrone`, `newton_radial`) and 0.2 s (`newton_2d`) on one
CPU thread after compilation.

## Brachistochrone (`brachistochrone.py`)

A bead slides without friction from rest at (0, 0) to (width, depth) = (2, 1) under gravity g = 1,
with y the depth below the start. Along a graph y(x), x = width s, the travel time is

    T[y] = int_0^1 sqrt(width^2 + y_s^2) / sqrt(2 g y) ds.

**Transform.** s = (t + 1) / 2 for t in [-1, 1] and

    y(s) = depth * s * exp((1 - s) u(2 s - 1)).

Both endpoints hold by construction and y > 0 on (0, 1], so the bead never climbs back to the
start height and T is finite for every u (the exponent is clipped at +-50 for safety). Conversely
every curve that stays below the start is reached by exactly one u = log(y / (depth s)) / (1 - s),
so nothing feasible is excluded; u = 0 is the straight line. The optimal cycloid corresponds to a
u with a log s singularity at s = 0 (y ~ s^(2/3)), approached by smooth candidates.

**Quadrature.** The integrand behaves like s^(-1/2) at the start for curves with a finite slope and
like s^(-2/3) for the cycloid. On [0, 1/4] the substitution s = tau^6 / 4 makes both smooth
(tau^2 and tau times a smooth function), followed by 128 Gauss-Legendre nodes in tau; [1/4, 1]
uses 256 plain Gauss-Legendre nodes. y_s needs u', taken by `jax.jvp` through the candidate. The
cycloid is recovered to 1e-7 relative and the straight line to machine precision.

**Optimum.** The cycloid x = r (theta - sin theta), y = r (1 - cos theta) through the end point:
theta_end solves (theta - sin theta) / (1 - cos theta) = width / depth (monotone on (0, 2 pi),
brentq), r = depth / (1 - cos theta_end) and T* = theta_end sqrt(r / g). For (2, 1):
theta_end = 3.508369 (past pi: the cycloid dips below the end point and climbs back),
T* = 2.523100. The straight line takes T = L sqrt(2 / (g depth)) = sqrt(10) = 3.162278.
The value is 10 T / T*, so the optimum is 10 and the straight line has regret 2.533; prior draws
have median regret about 4. `Brachistochrone.cycloid_depth(x)` evaluates the optimal curve
(bisection, then two Newton steps that carry the derivative).

## Newton's minimal resistance problem (`newton.py`)

A body over the unit disk Omega with height profile h: Omega -> [0, M] moves along -z through a
rarefied medium. With elastic single collisions its resistance is

    R[h] = int_Omega 1 / (1 + |grad h|^2) dx,

and the flat disk has R = pi. Both targets use M = 1 and report 10 R / pi.

### Radial (`NewtonRadial`)

**Class and transform.** Radial nonincreasing profiles with h(0) = M, h(1) = 0. The candidate is
read on r = (t + 1) / 2 as a slope density:

    -h'(r) = M sigma(r) / int_0^1 sigma,    sigma = softplus(u(2 r - 1)),

so R = int_0^1 2 pi r / (1 + h'^2) dr (512 Gauss-Legendre nodes, no derivative of u needed).
Concavity is not imposed: the infimum over the monotone class is Newton's value, because
minimizing int 2 r g(p) dr with g(p) = 1 / (1 + p^2) under int p dr = M is solved pointwise,
the convex envelope of g is linear from p = 0 to p = 1 (tangent at p = 1) and convex after, so the
minimizer takes p = 0 or p >= 1 with 4 r p / (1 + p^2)^2 = lambda, a slope increasing in r: Newton's
(concave) body. A smaller total drop never helps, so fixing h(1) = 0 loses nothing.

**Optimum.** Newton's body (Newton 1687; see Buttazzo, Ferone & Kawohl 1995): a flat front disk
r <= r0, then the slope p = -h' >= 1 runs through

    r(p) = r0 (1 + p^2)^2 / (4 p),
    h(p) = M - r0 / 4 (3/4 (p^4 - 1) + p^2 - 1 - log p),

with r(P) = 1 and h(P) = 0 at the rim. Then r0 = 4 P / (1 + P^2)^2 and
M = P / (1 + P^2)^2 (3/4 (P^4 - 1) + P^2 - 1 - log P), solved for P by brentq, and
R / pi = r0^2 + int_1^P 2 r(p) r'(p) / (1 + p^2) dp (scipy quad). For M = 1: P = 1.916801,
r0 = 0.350943, R = 1.177519 (R / pi = 0.374816), so the optimum is 3.748160
(M = 1.5: R = 0.752592; M = 2: R = 0.503992). The target reaches it to 2e-6 relative.

### Non-radial (`Newton2D`)

Without radial symmetry the problem is posed over concave h: Omega -> [0, M] (Buttazzo & Kawohl
1993; Buttazzo, Ferone & Kawohl 1995). Concavity is what makes the single-impact assumption behind
R valid; the minimizer is not radial (Brock, Ferone & Kawohl 1996), and Lachand-Robert & Peletier
(2001) showed minimizers are nowhere strictly concave, which leaves numerical values only.

**Transform.** The disk is the one inscribed in [-1, 1]^2 (no map needed). u is clipped to
v = M clip((u + 2) / 4, 0, 1), and h is the concave envelope of v over the quadrature nodes,
computed exactly as a discrete Legendre-Fenchel biconjugate over a fixed slope set P:

    v*(p) = max_{nodes y} v(y) - p . y,      h(x) = min_{p in P} v*(p) + p . x.

h is a minimum of planes, hence concave; P contains p = 0 so h <= M, and h >= v >= 0 on the nodes.
Every u therefore gives an admissible body, a polyhedral one whose slopes lie in P; at a node,
grad h is the minimizing p (ties to rounding go to the flattest plane, the conservative choice).
This is the convex-hull idea of Lachand-Robert & Oudet (2005), restricted to a fixed slope set so
it is a few dense max/min reductions in JAX. P is a polar grid of radius 4 (24 radii x 48 angles,
plus 0); Newton's body at M = 1 needs slopes up to 1.92.

**Quadrature.** A midpoint rule on the 96 x 96 cell centers whose cell meets the disk, weighted by
the cell area inside the disk (16 x 16 supersampling, rescaled to sum to pi).

**Reference values.** The optimum is unknown (`optimum = None`). `reference` is the best published
value for M = 1, R = 1.137729313 (arXiv:2511.09177, 2025, Table 2, which improves on the earlier numerical
values: Lachand-Robert & Oudet 2005, Wachsmuth 2014), i.e. 10 R / pi = 3.621505.
`radial_reference` = 3.748160 is Newton's radial body. On this grid and slope set Newton's body
scores 3.821 (about 2% discretization error, against a 3.4% radial / non-radial gap), so values are
comparable with `reference` only up to that resolution. Prior draws lie 3.5-6.2 above `reference`.

## References

- J. Bernoulli (1696); any calculus of variations text for the cycloid solution.
- I. Newton, Philosophiae Naturalis Principia Mathematica (1687), Book II, Prop. 34.
- G. Buttazzo, B. Kawohl, On Newton's problem of minimal resistance, Math. Intelligencer 15 (1993).
- G. Buttazzo, V. Ferone, B. Kawohl, Minimum problems over sets of concave functions and related
  questions, Math. Nachr. 173 (1995).
- F. Brock, V. Ferone, B. Kawohl, A symmetry problem in the calculus of variations, Calc. Var. PDE 4
  (1996).
- T. Lachand-Robert, M. A. Peletier, An example of non-convex minimization and an application to
  Newton's problem of the body of least resistance, Ann. IHP Anal. Non Linéaire 18 (2001).
- T. Lachand-Robert, E. Oudet, Minimizing within convex bodies using a convex hull method, SIAM J.
  Optim. 16 (2005) 368-379.
- G. Wachsmuth, The numerical solution of Newton's problem of least resistance, Math. Program. 147
  (2014) 331-350.
- arXiv:2511.09177 (2025), Tables 1-2 (M = 0.7, 0.9, 1, 1.5).
