# Classical optics and shape-optimisation targets

Seven targets with optimisers known from classical physics, all on `d = 1`, `k = 1`, registered in
`evaluation.problem.TARGETS`. The candidate `u: [-1, 1] -> R` is unconstrained (prior amplitudes about
[-3, 3]); each target maps it to a feasible design by a fixed transform, is deterministic and finite
for every input, and is to be minimised. Tests: `tests/test_targets_optics_shape.py`.

| name | module | optimum | optimiser | periodic |
|---|---|---|---|---|
| `lens_luneburg` | `lens.GRINLens("plane")` | 0 | Luneburg lens n = sqrt(2 - r^2) | no |
| `lens_fisheye` | `lens.GRINLens("rim")` | 0 | Maxwell fish-eye n = 2 / (1 + r^2) | no |
| `drum_lambda1` | `drum.Drum(1)` | j01^2 = 5.783186 | disk (Faber-Krahn) | `(True,)` |
| `drum_lambda2` | `drum.Drum(2)` | None (reference 2 j01^2 = 11.5664) | unknown among star-shaped domains | `(True,)` |
| `chain_catenary` | `catenary.HangingChain(3.0)` | -1.816136 | catenary | no |
| `soapfilm_catenoid` | `catenary.SoapFilm(0.4)` | 1.554560 | stable catenoid | no |
| `soapfilm_goldschmidt` | `catenary.SoapFilm(0.6)` | 2 (infimum) | Goldschmidt two disks; catenoid 2.228056 is a local min | no |

Evaluation cost on one CPU thread after compilation: lens 0.06-0.07 s, drum 0.13-0.15 s, catenary
problems 0.01-0.03 s.

## Gradient-index lenses (`lens.py`)

**Design.** Radial index on the unit disk, the candidate read at x = 2 r^2 - 1 (a function of r^2 is
smooth at the centre):

    n(r) = 1 + 2 sigmoid(u(2 r^2 - 1)) (1 - r^2),    1 <= n < 3,  n(1) = 1.

The rim value n = 1 is **enforced**: the lens is index-matched to the air, rays enter and leave without
refraction, and both reference lenses are interior points of the transform
(sigmoid(u) = 1 / (2 (1 + sqrt(2 - r^2))) in [0.21, 0.25] for Luneburg, 1 / (2 (1 + r^2)) in [0.25, 0.5]
for the fish-eye; `lens.u_from_index` inverts the transform).

**Rays.** The ray equation d/ds (n dr/ds) = grad n becomes, in the optical parameter dt = ds / n,
dr/dt = p, dp/dt = grad(n^2) / 2 = h'(|r|^2) r with h = n^2, |p| = n. Fixed-step RK4 (600 steps,
t in [0, 6]), h' by autodiff through u, vmapped over 64 rays. A ray has left when |r| >= 1 while moving
outwards; its exit point is the chord/circle intersection on the last step. Rays that never leave (none
observed) are scored at their final position.

**Objective.** `10 * mean_rays |exit point - (1, 0)|^2` (squared chord to the focus on the rim, scale
10 so prior draws give regret about 1-10).

- `lens_luneburg`: parallel rays along +x1 at heights b = midpoints of 64 cells of (-1, 1). With
  n(1) = 1 the perfect focusing lens is the Luneburg lens (Luneburg 1944; Born & Wolf, *Principles of
  Optics*, sec. 4.2): h = 2 - |r|^2 makes the rays harmonic, r(t) = r0 cos t + p0 sin t, all at (1, 0)
  at t = pi/2. Measured value 6e-11. Uniform index n = 1: 10 mean(2 - 2 sqrt(1 - b^2)) = 4.28.
- `lens_fisheye`: a point source at (-1, 0) on the rim, 64 angles in (-pi/2, pi/2); Maxwell's fish-eye
  n = 2 / (1 + r^2) images it on the antipode (1, 0) (Maxwell 1854; Born & Wolf sec. 4.2.2). Measured
  value 1.7e-5 (RK4 meets the kink of h at the rim on near-grazing rays). Uniform index: 10 mean(4 sin^2 a) = 20.

Not implemented: the 2D field n(x1, x2) and the generalised Luneburg lens (focus at f > 1, solution
given by an integral, Morgan 1958); both fit the same tracer.

## Faber-Krahn drum (`drum.py`)

**Design.** The periodic input is the polar angle theta = pi (x + 1); the domain is star-shaped about
the origin with boundary radius

    rho(theta) = exp(gamma u),  gamma = 0.5,  rescaled to area pi,

so the objective is lambda(Omega) |Omega| / pi (scale invariance). gamma = 0.5 gives prior regret about
0.3-6.5 for lambda_1 (gamma = 1 gives up to ~25 and spikier domains).

**Eigenvalues.** Map the reference disk by (s, theta) -> s rho(theta) e^{i theta}. The Jacobian is
s rho^2 and, with w = (log rho)', the Dirichlet form and mass become

    a(u, v) = int int s (1 + w^2) u_s v_s - w (u_s v_theta + u_theta v_s) + u_theta v_theta / s  ds dtheta
    m(u, v) = int int s rho^2 u v  ds dtheta.

Rayleigh-Ritz on the Zernike-like basis s^k (1 - s^2) P_j^{(2,k)}(2 s^2 - 1) {cos, sin}(k theta),
k <= 20, j < 10 (410 functions). The basis is conforming in H^1_0(Omega), so the Ritz values are upper
bounds on the exact eigenvalues (min-max) up to quadrature error: discretisation error cannot push the
objective below the Faber-Krahn bound, only above (about 1-5 % on rough prior draws). The radial
integrals are exact (Gauss-Legendre on polynomials) and precomputed in numpy per pair of orders; the
angular ones use rho, w (autodiff) on 512 trapezoid nodes; the matrices are Kronecker-assembled and
solved by Cholesky + `eigvalsh`.

**Checks.** Disk: lambda_1 = j01^2 to 1e-15, lambda_2 = lambda_3 = j11^2 = 14.682. Ellipse with axes
1.5 : 1: 6.236991 against 6.236980 from the first zero of the radial Mathieu function Mc^(1)_0(xi_0, q)
(lambda = 4 q / c^2, scipy `mathieu_modcem1`), relative 1.7e-6 and above it as Ritz values must be.

**lambda_2 variant.** Over all domains of given area, lambda_2 is minimised by two equal disjoint disks,
lambda_2 = 2 j01^2 = 11.566 at area pi (Krahn 1926, Szego; Henrot, *Extremum problems for eigenvalues
of elliptic operators*, 2006, ch. 4). Two disjoint disks, and even thin dumbbells, are not
star-shaped about one point, so the infimum over this design space is unknown, above 2 j01^2, and the
target reports `optimum = None`; the disk gives j11^2 = 14.682 (double eigenvalue, a kink of the
objective). Prior draws stay above 2 j01^2 (tested).

## Hanging chain (`catenary.py`, `HangingChain`)

Chain of length L = 3 hung from (-1, 0) and (1, 0), potential energy E = int y ds (unit weight per
length). **Transform:** y = c v(x) with v = u - (u(-1) (1 - x) + u(1) (1 + x)) / 2 (so y(+-1) = 0) and
c >= 0 the unique scale with int sqrt(1 + c^2 v'^2) dx = L (the length is increasing in c, bisection on
log c in [-20, 20], 80 steps). Every graph through the endpoints with length L is reachable (u = y gives
c = 1); the chain is restricted to graphs, which contains the catenary. Note that u and a u (a > 0) give
the same chain; v = 0 (no admissible scale) ends at c = e^20 with length 2 and energy 0 > optimum.
Quadrature: 1024 Gauss-Legendre nodes, u' by autodiff.

**Optimum.** y = a cosh(x / a) - a cosh(1 / a), 2 a sinh(1 / a) = L, a = 0.616473,
E* = a (1 + (a/2) sinh(2/a)) - a cosh(1/a) L = -1.816136 (any calculus of variations text, e.g.
Gelfand & Fomin, *Calculus of Variations*). A parabola of the same length gives -1.81297.
Prior regret 0.6-2.5.

## Soap film between two rings (`catenary.py`, `SoapFilm`)

Rings of radius R = 1 at x = +-h; value = area / (pi R^2). **Transform:**
r(x) = R max(0, 1 + v(x / h) / 2) with v as above, so r(+-h) = R by construction (the factor 1/2 keeps
prior regret at 0.5-19 and makes pinching less common). Area 2 pi int r sqrt(1 + r'^2) dx, 1024
Gauss-Legendre nodes. Where r = 0 the neck has **pinched**: the film splits into two parts, each
spanning one ring and closing on the axis (a cap, area >= pi R^2 by projection on the ring's plane),
plus nothing on the axis. The functional is continuous in u and its infimum is

    min( catenoid, Goldschmidt = 2 pi R^2 ),

the Goldschmidt solution (two disks) being approached, not attained, by caps flattening onto the disks
(walls dropping to the axis within delta h of the rings: area 2 (1 + (delta h)^2 / 2) pi R^2, tested to
converge). Quadrature at the kink where r reaches 0 is accurate to ~1e-4 relative.

**Catenoids** r = a cosh(x / a) with a cosh(h / a) = R exist iff h / R <= t*/cosh t* = 0.662743
(t* tanh t* = 1, t* = 1.19968); the wider one is the stable one, area pi a (2 h + a sinh(2 h / a)). It
equals 2 pi R^2 at h / R = 0.527697 (computed, and tested, to 1e-4). So:

- `soapfilm_catenoid`, h / R = 0.4: the catenoid (a = 0.9107) is the global minimiser, optimum
  1.554560 (the cylinder r = R gives 1.6).
- `soapfilm_goldschmidt`, h / R = 0.6, in (0.5277, 0.6627): the catenoid (a = 0.7451, 2.228056) is a strict local
  minimum, the global infimum is Goldschmidt, 2. A deceptive target: the catenoid basin contains the
  flat start (cylinder 2.4), the global one needs the neck to close.

References: Goldschmidt 1831; Bliss, *Calculus of Variations* (1925), ch. IV; Isenberg, *The Science of
Soap Films and Soap Bubbles* (1978). The two ratios are recomputed in the tests.

## Open decisions

- Lens rim index fixed to 1 (otherwise the Luneburg solution is not unique and refraction at the rim
  is needed); n capped below 3.
- Drum gamma = 0.5 and the basis size (K = 20, J = 10) trade accuracy on rough shapes for speed; errors
  only bias upwards.
- Soap-film pinched parts are scored by their cap area; the Goldschmidt optimum is an infimum, only
  reachable to O((delta h)^2) with walls of width delta h.
