# Field targets: phase gratings, Poisson control, topology optimization

These are entries P3, P4 and P5 of `latex/jcgs2027/TARGETS.md`. Each target takes a candidate
u: [-1, 1]^d -> R (k = 1), samples it on a fixed grid, maps it to a design with a fixed
transform that stays finite for any input, and returns a deterministic value to **minimize**.

| name | module | d | periodic | optimum | reference | random-draw regret (q10 / q50 / q90) | time / eval |
|---|---|---|---|---|---|---|---|
| `grating_triplicator` | `grating.py` | 1 | (True,) | 0.077353 = -log(0.925562) | - | 0.67 / 1.46 / 2.28 | ~13 ms |
| `grating_spots3x3` | `grating.py` | 2 | (True, True) | None | 0.121489 = -log(0.8856) | 1.64 / 5.06 / 6.71 | ~25 ms |
| `poisson_control` | `poisson.py` | 2 | no | 0.0272192 (exact) | - | 2.3 / 17 / 60 | ~12 ms |
| `topology_mbb` | `topology.py` | 2 | no | None | 0.0 = log(1), top88 | 1.8 / 3.7 / 14 | ~30 ms |

The regrets are for 32 prior draws (`tests/test_targets.py::random_functions`, seed 7) on one
CPU thread.

## P3. Phase-only beam splitters (`PhaseGrating`)

**Physics.** A thin phase grating with period 1 per axis has transmittance t(x) = exp(i phi(x)).
Its order n gets the power eta_n = |c_n|^2, where c_n is the Fourier coefficient of t.

**Transform.** phi = u, in radians, with no squashing. The target is periodic in x: [-1, 1) is
one period, so the target sets `periodic = (True,)*d` and candidates wrap. It is also periodic in
the value of u, since u and u + 2 pi give the same grating. A global phase offset changes nothing.
u is sampled at the centres of n_grid^d pixels (256 in 1-D, 64^2 in 2-D) and held constant on
each pixel. The efficiencies are then those of a real piecewise-constant grating: the DFT
coefficient times sinc(n / n_grid) per axis. So no candidate can beat the continuous optimum
(`test_pixel_efficiencies_match_the_binary_grating` checks the 0/pi grating, 4/pi^2 per first
order). Non-finite values of u are replaced by 0.

**Objective.** J = -log(M^d min_n eta_n + eps) over the M^d central orders (M = 3), with
eps = 1e-6. This is the max-min formulation. At equal intensities it equals -log(total
efficiency), and any non-uniformity costs exactly. Unlike a soft penalty, it has the same
optimum as Gori's "maximize efficiency subject to equal orders". The flat phase u = 0 sends
everything into order 0 and scores -log(eps) = 13.8.

**1-D optimum (exact).** Gori et al. (1999) give t = (1 + i a cos 2 pi x)/|.|, that is
phi = arctan(a cos 2 pi x). Here a = 2.6571792875 is fixed by eta_{-1} = eta_0 = eta_1, and the
efficiency is 0.9255624741 (92.56%). We checked this by evaluating the analytic phase
(`test_gori_phase_is_the_equal_order_triplicator`, 4096-point FFT, equal orders to 1e-10). We
also checked it against max-min SLSQP over 12-harmonic phases with 60 random starts: the best
was 0.9255611, which does not beat Gori. The target's optimum is -log(0.9255624741 + 1e-6). The
256-pixel Gori phase lands within 5e-5 of it, which is the sinc loss.

Gori's triplicator phase is smooth, with a range of ±1.21 rad. It is the exception: optimal
phases for more orders or for 2-D arrays have jumps of size pi (Romero & Dickey 2007). At a jump
the pixel takes u at its centre. A smooth RBF candidate can only approach a jump with a steep
ramp, so it pays for the jump in efficiency.

**2-D 3x3 spot array (reference).** The separable phase phi1(x) + phi1(y) gives the product
0.9256^2 = 0.8567, minus the 64-pixel sinc loss. Our reference comes from SLSQP on the max-min
epigraph over phases with harmonics |k_x|, |k_y| <= 4, using 30 starts; the best reached
0.87481. That phase was then refined at pixel level (4096 phases) by L-BFGS on a soft-min with
temperature annealed 1e2 -> 3e4. It reached 0.88557, with spot spread 1.7e-5. A second basin,
from |k| <= 3 SLSQP at 0.86672, also refined to 0.88560. We store an efficiency of 0.8856, so the
reference is -log(0.8856 + 1e-6) = 0.121489, with `optimum = None`. This is a non-separable
optimum, 3.4% better than the separable one. The refined pixel phase has steep transitions.

Refs: F. Gori et al., "Analytical derivation of the optimum triplicator", Opt. Commun. 157 (1998); L. A. Romero & F. M. Dickey, JOSA A 24 (2007)
2280; R. W. Gerchberg & W. O. Saxton, Optik 35 (1972) 237.

## P4. Distributed Poisson control (`PoissonControl`)

**Problem (Kundu & Wycoff, AISTATS 2026, Sec. 2.3.1).** Minimize
J(m) = 1/2 ∫ (v - v_d)^2 + alpha/2 ∫ m^2 subject to -Δv = m on (0,1)^2 and v = 0 on the
boundary, with v_d = sin(4 pi x) sin(pi y). The paper gives v_d but not alpha or the mesh
(Appendix L.2 of the PMLR version covers only the jet and kirigami problems). The paper has no
nonlinearity and no source term, so we add none.

**Choices.** alpha = 1e-6, the value of the dolfin-adjoint "Poisson mother problem" tutorial.
The grid has n = 64 cells per side and 63^2 interior nodes.

**Discretization.** A 5-point finite-difference Laplacian on the interior nodes. It is diagonal
in the type-I sine basis, so a state solve is two dense 63x63 sine transforms, done as matrix
products, about 1 ms. Integrals are h^2-weighted node sums. J is divided by J(0) = 1/2 ||v_d||^2,
so doing nothing scores 1.

**Transform.** m = 60 u((x, y) * 2 - 1), sampled at the interior nodes. Non-finite u becomes 0,
then u is clipped to ±1e6. The scale 60 makes the optimal u = m*/60 peak at 2.71, inside the
amplitude range. A smaller scale would put the optimum out of reach. A larger one inflates the
regret of random draws, which grows quadratically.

**Exact optimum.** Per sine mode, m_hat = lam v_hat_d / (1 + alpha lam^2), where lam are the
discrete eigenvalues, and J*/J(0) = sum alpha lam^2/(1 + alpha lam^2) v_hat_d^2 / sum v_hat_d^2.
v_d is exactly the discrete mode (4, 1). So the optimum is m* = lam_41/(1 + alpha lam_41^2) v_d,
an oscillatory multiple of v_d, with J*/J(0) = alpha lam_41^2/(1 + alpha lam_41^2) =
**0.0272192**. This is the exact infimum of the discrete functional over all grid controls, so
no candidate can beat it. The tests check it against a dense solve of
(A^-T A^-1 + alpha I) m = A^-T v_d on a 12-cell grid. Raising alpha moves J* toward 1, and the
optimal control shrinks.

Refs: P. Kundu & N. Wycoff, "Active subspaces in infinite dimension", AISTATS 2026
(arXiv:2510.11871); F. Tröltzsch, Optimal Control of PDEs (2010).

## P5. Minimum-compliance MBB beam (`Topology`)

**Problem (top88; Andreassen et al. 2011).** The half MBB beam has 60 x 20 bilinear elements,
E0 = 1, E_min = 1e-9 and nu = 0.3, with the SIMP penalty p = 3. There is a unit downward load
at the top-left node, rollers in x along the left edge, and a y support at the bottom-right
node. A density filter with rmin = 1.5 gives xPhys = H x / Hs. The volume fraction is 0.5. The
element stiffness, dof numbering, loads and supports follow top88 exactly, with 0-based
indices.

**Transform.** u is read at the element centres. The 60 x 20 rectangle is mapped
anisotropically onto [-1, 1]^2, with x1 to the right and x2 up. Then x_e = sigmoid(4 u_e + s),
and xPhys = filter(x). The shift s comes from 100 bisection steps, so that mean(xPhys) = 0.5
exactly (to 1e-10). This is the bisection in top88's OC volume update. Non-finite u becomes 0,
then u is clipped to ±1e3. With beta = 4, the prior's amplitudes reach nearly binary densities.
Top88's own design is reproduced by u = logit(x)/4.

**Objective.** J = log(compliance / C_ref), where compliance = F^T U and K(xPhys) U = F is
solved with a banded Cholesky (`scipy.linalg.solveh_banded`, bandwidth 2 nely + 5) after a
precomputed bincount assembly, in about 3 ms. The densities are computed by a JAX/equinox jitted
function, and the solve runs in scipy. The log matters because disconnected designs, held up
only by E_min, have compliances about 1e6 times larger. Without it they would dominate any
regret statistic. With it they stay around 14.

**Reference.** C_ref = **218.11443716** comes from our port of top88 with ft = 2 (`top88()`),
run with the OC loop and a move of 0.2 until max |Δx| < 1e-3. That takes 580 iterations. The
canonical stop, max |Δx| < 0.01, is reached after 127 iterations at 218.815. The uniform design
gives 1007.0. The sensitivity-filter variant (ft = 1) converges to 203.19. We store
`reference = 0.0`, which is top88's design, and `optimum = None`. top88 is a local
gradient method, so a candidate may beat it. The test reruns top88 and evaluates its design as
a candidate.

Refs: M. P. Bendsøe & N. Kikuchi, CMAME 71 (1988); O. Sigmund, SMO 21 (2001) 120; E. Andreassen
et al., SMO 43 (2011) 1, doi:10.1007/s00158-010-0594-7.
