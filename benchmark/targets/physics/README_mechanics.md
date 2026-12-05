# Mechanics targets: strongest column, Goddard rocket, orbit transfer

All targets have d = 1 and take a candidate u(x), x in [-1, 1], rescaled internally to the
physical interval. They are minimized. Each maps the unconstrained candidate outputs to a
feasible design by a fixed, deterministic transform that stays finite for any input. Each
evaluation is one jitted call, 1-40 ms on one CPU thread after compilation. The modules
also provide a `solve(target)` function, the gradient-based direct optimization used to check
the reference values (see `tests/test_targets_mechanics.py`).

| name | class | k | optimum | reference | random-draw regret (10-90 %) |
|---|---|---|---|---|---|
| `column_pinned` | `Column("pinned")` | 1 | -4/3 (exact) | -4/3 | 0.36-1.1 |
| `column_clamped` | `Column("clamped")` | 1 | None | -1.32624 | 0.39-0.93 |
| `goddard` | `Goddard()` | 1 | None | -12.837 | 0.8-5.6 |
| `orbit_transfer` | `OrbitTransfer()` | 2 | None | -1.5253 | 1.2-3.4 |

## Strongest column (`column.py`)

A column of unit length, t = (x+1)/2 in [0, 1]. E = 1, and similar cross sections give
I = A². The buckling load P is the smallest eigenvalue of

    (A(t)² w'')'' + P w'' = 0,

with pinned-pinned (w = w'' = 0) or clamped-clamped (w = w' = 0) ends.

**Discretization.** n = 200 Hermite-cubic beam elements, with A constant per element. This
gives the generalized eigenproblem K(A) w = P G w, where K = Σ_e A_e² K_e and G is the
geometric stiffness matrix. G = L Lᵀ is factorized once, and K_e = R Rᵀ (rank 2). Then
P_min = λ_min(Z Zᵀ) with Z = [A_e L⁻¹ B_e R]_e, computed with `jnp.linalg.eigh` on a fixed
398 × 398 (clamped) or 400 × 400 (pinned) matrix. One evaluation takes 20-40 ms. The
uniform column gives π² (pinned) and 4π² (clamped) to 1e-8.

**Transform.** u is evaluated at the element midpoints. Then
A = s / mean(s) with s = softplus(clip(u, -30, 30)), so A > 0 and the volume is exactly 1.

**Objective.** J = -P(A) / P(uniform).

**Pinned-pinned.** The optimum is exactly 4/3 (Keller 1960). The optimal shape is
t = (θ - sin θ)/(2π), A = (2/3)(1 - cos θ), and it vanishes at the ends. Verification:
- Keller's shape on the grid gives -1.33262.
- Direct optimization gives -1.33265 at n = 200. An independent SLSQP run in A-space
  (A ≥ 0 allowed) gives 1.32751, 1.33131, 1.33265 and 1.33311 for n = 50, 100, 200, 400,
  which converges to 4/3 from below.

The discrete infimum therefore lies above -4/3, so regret is never negative. The
discretization floor is a regret of 7e-4.

**Clamped-clamped.** The optimum is bimodal, with a double lowest eigenvalue (Olhoff &
Rasmussen 1977). Tadjbakhsh & Keller's (1962) claimed 16π²/3 = 52.638 is not attained. The
value 52.3563 is from Cox & Overton (1992) as returned by a web search over their scanned
paper; I could not read the paper itself. So I computed the value independently: SLSQP on
max t s.t. λ₁, λ₂ ≥ t, mean A = 1, A ≥ 0, with analytic eigenvalue gradients. It gives
P/(4π²) = 1.31949, 1.32430, 1.32572 and 1.32608 for n = 50, 100, 200, 400, which is
52.091, 52.281, 52.337 and 52.352. Richardson extrapolation (error ratio about 4) gives
52.356. This agrees with 52.3563, which is therefore stored as `reference` =
-52.3563/(4π²) = -1.32624. The computed optimum keeps min A ≈ 0.23 > 0 and has its
thinnest sections near t = 1/4 and 3/4. `solve` (soft-min continuation in u-space)
reaches -1.32571 with λ₂ - λ₁ < 2e-4 on the n = 200 target, a regret floor of 5e-4.

## Goddard rocket (`goddard.py`)

This is the COPS 3.0 Goddard rocket problem (Dolan, Moré & Munson 2004), in nondimensional
data. Initial state h = 1, v = 0, m = 1; g = 1/h²; Tmax = 3.5; c = 0.5; mf = 0.6;
D = 310 v² exp(-500 (h - 1)). The dynamics are

    h' = v,   v' = (T - D)/m - 1/h²,   m' = -T/c.

**Final time.** COPS leaves the final time free; there is no extra scalar input here. So
the control acts on a fixed window t in [0, 0.2], t = 0.1 (x + 1), which is slightly longer
than the COPS optimal final time 0.1987. After the window the thrust is zero. The dynamics
are integrated with fixed-step RK4 over [0, 0.4] in 2000 steps (dt = 2e-4). That is long
enough to reach apogee for any thrust history, and the score is the maximum altitude on the
grid. Unburned fuel only lowers the apogee, so this matches the COPS free-time problem with
m(tf) = mf.

**Transform.** T = 3.5 sigmoid(u), with u at the step midpoints and T held constant on each
step. On each step T is capped at (m - mf) c / dt, so the mass never drops below mf: once
the fuel runs out, thrust is lost. While thrust is below the weight the rocket rests on the
pad (h ≥ 1, v ≥ 0 when h would fall below 1), which keeps every input finite.

**Objective.** J = -1000 (h_apogee - 1), the altitude gain in units of 1e-3. Without
scaling, random candidates would have regret of order 1e-3.

**Reference.** COPS gives 1.01284, and the GAMS/CONOPT log gives 1.012836. Direct shooting
with L-BFGS on the 1000 control logits, with jax gradients, gives h = 1.0128369 with apogee
at t = 0.1987. That is full burn, a singular arc, then coasting, as in the literature. The
stored reference is h* = 1.012837, i.e. J* = -12.837. Full thrust from t = 0 gives -12.505.

## Orbit transfer (`orbit.py`)

This is Bryson & Ho (1975, §2.5), in canonical units. State (r, v_r, v_t) starts on the
circular orbit (1, 0, 1). T = 0.1405, m = 1 - 0.0749 t, and the final time is fixed at
tf = 3.32. The dynamics are

    r' = v_r,   v_r' = v_t²/r - 1/r² + T d_r/m,   v_t' = -v_r v_t/r + T d_t/m.

**Transform (k = 2).** The candidate outputs (a, b) at t = 1.66 (x + 1) give the thrust
direction (d_r, d_t) = (a, b)/|(a, b)|, or tangential (0, 1) if a = b = 0. The thrust
magnitude is constant and the angle never wraps. RK4 uses 250 steps, with u at the nodes and
midpoints (501 points).

**Objective.** J = -r(tf) + 5 |(v_r(tf), v_t(tf) - r(tf)^(-1/2))|. This is an exact,
non-squared penalty on the circular terminal orbit. The terminal multipliers have norm about
1.9 (estimated from quadratic-penalty runs), so with weight 5 the penalized minimizer is the
constrained one. The penalty is non-smooth at the optimum.

**Reference.** Bryson & Ho give r* = 1.5253 (`reference` = -1.5253). Two independent
direct optimizations agree:
- L-BFGS on the thrust angle on the grid, smoothing the penalty as sqrt(miss² + ε²) with
  ε → 1e-6: r* = 1.525278, constraint residual about 3e-7, J* = -1.525276, identical with
  250 and 1000 steps.
- A quadratic-penalty continuation (w → 1e5): 1.52530.

Pseudospectral papers quoting 1.52465 use slightly different data.

## References
- J. B. Keller, The shape of the strongest column, ARMA 5 (1960) 275-285.
- I. Tadjbakhsh, J. B. Keller, Strongest columns and isoperimetric inequalities for
  eigenvalues, J. Appl. Mech. 29 (1962) 159-164.
- N. Olhoff, S. H. Rasmussen, On single and bimodal optimum buckling loads of clamped
  columns, Int. J. Solids Struct. 13 (1977) 605-614.
- S. J. Cox, M. L. Overton, On the optimal design of columns against buckling, SIAM J. Math.
  Anal. 23 (1992) 287-325.
- E. D. Dolan, J. J. Moré, T. S. Munson, Benchmarking optimization software with COPS 3.0,
  ANL/MCS-TM-273 (2004); GAMS model library `rocket`.
- A. E. Bryson, Y.-C. Ho, Applied Optimal Control (1975), §2.5.
