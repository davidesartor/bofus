# Candidate benchmark targets for function-space BO (JCGS 2027)

Scope: additions to the planned set (brachistochrone, Newton radial and non-radial,
Rayleigh–Ritz ground states, two-pulse qubit transfer; spares Luneburg, Faber–Krahn,
catenoid/Goldschmidt). Decision variable u: [-1,1]^d -> R^k, about 256 evaluations, CPU.
Costs are estimates for a pure JAX/numpy implementation at the stated resolution.
"Ref" means how the score is judged: closed form, a published number, or "solver",
meaning we can compute it once with a gradient-based optimizer because the problem is
white-box to us.

## Summary table (recommended, ranked)

| # | Target | Cat. | d | k | Domain | Optimum / reference | Cost/eval | Deps | Main feature for FBO |
|---|---|---|---|---|---|---|---|---|---|
| P1 | Strongest column (Clausen/Keller; Cox–Overton clamped) | phys | 1 | 1 | bounded | closed form: 4/3 of uniform (pinned); double-eigenvalue optimum (clamped) | ~1 ms | numpy/scipy eigh | non-smooth optimum (A -> 0 at points, eigenvalue crossing) |
| P2 | Goddard rocket (COPS #10) | phys | 1 | 1 | bounded (+ box on u) | 1.01284 (COPS; GAMS logs) | ~5 ms | JAX ODE (RK4) | bang–singular–bang control: jumps + smooth arc |
| P3 | Phase grating / spot-array generator (Gori; Romero–Dickey) | phys | 1 or 2 | 1 | **periodic** | closed form: 92.56% efficiency for 3 orders; Romero–Dickey bound for N orders | <1 ms (FFT) | numpy FFT | periodic input; optimum has phase jumps |
| P4 | Distributed Poisson control (Kundu & Wycoff 2026) | phys | 2 | 1 | bounded | exact via one linear solve (LQ problem) | ~5 ms | scipy sparse / JAX | direct overlap with an FBO baseline paper; d=2 |
| P5 | Compliance topology optimization, MBB beam (top88) | phys | 2 | 1 | bounded | reference from top88 OC/MMA run; volume constraint | 20–200 ms | scipy sparse FE | 0/1 density with thin members: very localized features |
| P6 | Max-radius low-thrust orbit transfer (Bryson–Ho) | phys | 1 | 2 | bounded | r_f ≈ 1.525 (canonical units; many solver papers) | ~5 ms | JAX ODE | k = 2 thrust components, terminal constraints |
| C1 | Diffusion sampling schedule with exact score (AYS) | CS | 1 | 1 (2) | bounded | closed form for isotropic Gaussian: arctan(t_i/c) linear in i; exact KL for any Gaussian | <1 ms | numpy | steep schedule near t=0: varying lengthscale |
| C2 | Wiener deconvolution filter in frequency domain | CS | 2 | 1 (2) | **periodic** (torus) | closed form: Wiener filter | ~1 ms | numpy FFT | periodic d=2, known optimum, sharp transition band |
| C3 | Learning-rate schedule: noisy quadratic model (+ small MLP variant) | CS | 1 | 1 | bounded | NQM: numerically exact by dynamic programming; MLP: none | NQM <10 ms; MLP 2–10 s | JAX | prior FBO use (Shilton 2020); warm-up spike + decay |
| C4 | Activation function for a PINN / high-frequency regression net | CS | 1 | 1 | bounded | none (baselines: tanh, sin/SIREN, Swish) | 2–10 s | JAX | prior FBO use (Vien 2018); noisy, real ML |
| C5 | Adaptive mesh / node-placement map (equidistribution) | CS/num | 1 or 2 | 1 or 2 | bounded | asymptotic closed form (density ∝ abs(f'')^{1/3} in 1-D); Monge–Ampère mesh in 2-D | ~1–10 ms | numpy/scipy | k=2 map on d=2; localized boundary-layer feature |

Diversity check. d: 1 (P1, P2, P6, C1, C3, C4), 2 (P4, P5, C2, C5), 1-or-2 (P3, C5); with
the planned Rayleigh–Ritz on d=3 the range is 1–3. k: 1, plus 2 (P6, C5, optional
C1 and C2), plus the planned qubit problem (k=2). Periodic: P3 and C2 (plus the planned
ring and torus). Known optimum: P1, P3, P4, C1, C2, C5 closed form; P2, P6 published
numbers; P5, C3-MLP, C4 none or solver reference.

Not recommended for the main set (reasons in Section 3): stellarator coils, airfoils and
panel methods, Stokes drag (Pironneau), acoustic horn, EIT, swimming, congestion control,
cache eviction, sketches, sorting relaxations, reward shaping, augmentation and curriculum
schedules.

---

## 1. Physics / engineering (category A)

### P1. Strongest column (Lagrange–Clausen–Keller; Tadjbakhsh–Keller; Cox–Overton)
Choose the cross-sectional area A(x) >= 0 of a column of fixed length and volume to
maximize the Euler buckling load, the smallest eigenvalue of (E I(x) w'')'' = -λ w'' with
I = A^2 (similar cross sections). Map u -> A = softplus(u), renormalized to unit mean, so
the volume constraint holds exactly. Evaluate with a finite-difference generalized
eigenproblem, n ≈ 200: J(u) = -λ_min(A).
- d=1, k=1, bounded. Variants: pinned–pinned (easy), clamped–clamped (hard).
- Optimum. Pinned–pinned: closed form, λ* = (4/3) λ_uniform (Keller 1960). Clamped–clamped:
  the optimum has a double smallest eigenvalue and A vanishes at interior points, so
  nonsmooth analysis is needed. Tadjbakhsh & Keller (1962) claimed 16π²/3 (normalized);
  Cox & Overton (1992) showed the claimed value rested on a miscalculation and
  characterized the true optimum. Take the reference value from their paper (appendix);
  I could not extract the exact number online, so check it before use.
- Cost ~1 ms (scipy.linalg.eigh_tridiagonal / dense 200x200).
- Why FBO: zero-area points create localized cusps. The clamped case is a min of
  eigenvalues, so the functional is non-smooth exactly at the optimum. It is a classic
  that statisticians will recognize, with a known 33% headroom over the uniform column.
- Refs: J. B. Keller, "The shape of the strongest column", ARMA 5 (1960);
  Tadjbakhsh & Keller, J. Appl. Mech. 29 (1962); S. J. Cox & M. L. Overton, "On the optimal
  design of columns against buckling", SIAM J. Math. Anal. 23 (1992) 287–325
  <https://cs.nyu.edu/~overton/papers/pdffiles/strongestcolumn.pdf>; S. J. Cox, "The shape
  of the ideal column", Math. Intelligencer 14 (1992)
  <https://cs.nyu.edu/~overton/papers/pdffiles/cox_math_intell.pdf>.

### P2. Goddard rocket (maximum altitude)
Vertical ascent with drag D = D_c v² exp(-h_c (h-h0)/h0) and thrust T(t) ∈ [0, 3.5]. Fuel is
exhausted at m_f = 0.6. Maximize final altitude h(t_f). COPS uses free final time; for the
black-box version fix the time grid t ∈ [0, t_f], set T = 3.5·sigmoid(u(t)), integrate
with RK4 until the mass hits m_f (thrust off afterwards), then coast to apogee.
- d=1, k=1, bounded.
- Optimum: h_f* ≈ 1.01284 (COPS 3.0 nondimensional data; GAMS/CONOPT logs give 1.012836).
  The optimal thrust is full burn, then a singular arc, then zero thrust.
- Cost ~2–5 ms (JAX scan, ~1000 steps).
- Why FBO: the jump discontinuities plus the smooth singular arc call for short
  lengthscales at the switches and long ones elsewhere, which is exactly the per-atom
  lengthscale story. The published value is standard in optimal control.
- Refs: R. H. Goddard (1919); Tsiotras & Kelley, Automatica 27 (1991); Dolan, Moré & Munson,
  "Benchmarking optimization software with COPS 3.0", ANL/MCS-TM-273 (2004); GAMS model with
  logs <https://gams.com/47/noalib_ml/libhtml/noalib_rocket.html>. COPS also offers more
  1-D controls with published optima if needed (catalyst mixing, a bang–singular control;
  particle steering).

### P3. Optimal phase grating / beam splitter (spot-array generator)
A thin phase grating with period 1 has transmittance exp(i φ(x)). Its diffraction-order
efficiencies are η_n = abs(c_n)², where c_n are the Fourier coefficients of exp(iφ), computed
by FFT. Objective: maximize the total efficiency into the target orders, e.g. {-1,0,1},
with a uniformity penalty, or minimize -min_n η_n. The 2-D version, φ(x,y) on a torus,
generates an M×M spot array (the Fourier-hologram analogue of Gerchberg–Saxton beam
shaping).
- d=1 or 2, k=1, **periodic** in x (and y). The output φ is itself an angle.
- Optimum. 3 orders: closed form (Gori et al. 1999), efficiency 92.56%. For N orders,
  Romero & Dickey (2007) give the optimal continuous phase and an efficiency upper bound
  by solving 2N-3 nonlinear equations. 2-D separable targets give products of the
  1-D optima.
- Cost: microseconds (FFT of 256 or 128² samples).
- Why FBO: it is the cleanest periodic-input physics target with a known optimum. The
  optimal phase has steep transitions (near-jumps) inside one period, and the objective is
  a max-min, so it is non-smooth. It is easily scaled to harder targets with more orders or
  asymmetric splitting. Pairs naturally with the planned Luneburg lens as "optics".
- Refs: F. Gori et al., "Analytical derivation of the optimum triplicator", Opt. Commun.
  157 (1998/99); L. A. Romero & F. M. Dickey, "Theory of optimal beam splitting by phase
  gratings. I. One-dimensional gratings", JOSA A 24 (2007) 2280; Gerchberg & Saxton, Optik
  35 (1972); review of triplicators: Opt. Express 27 (2019) 14472
  <https://tecnopto.umh.es/files/2014/05/oe-27-10-14472.pdf>.

### P4. Distributed Poisson control (PDE-constrained, linear–quadratic)
Solve -Δv = m on (0,1)² with v=0 on the boundary. Minimize
J(m) = ½ ∫ (v - v_d)² + (α/2) ∫ m², with v_d = sin(4πx) sin(πy) as in Kundu & Wycoff.
Use a 5-point FD Laplacian with N≈64² and a sparse Cholesky factorized once, so each
evaluation is one back-solve.
- d=2, k=1, bounded. A d=1 version (the ODE -v'' = m) or d=3 (32³) is trivial to add for
  the d-sweep.
- Optimum: exact. The reduced problem is a quadratic (K^{-T} K^{-1} + α I) m = K^{-T} v_d,
  one linear solve, so regret can be reported exactly. Varying α moves the optimum from
  smooth to oscillatory (4π frequency), a knob analogous to max_frequency.
- Cost ~1–5 ms.
- Why FBO: it is used as a test function in Kundu & Wycoff (AISTATS 2026), so we compare
  on their own benchmark. It is the canonical PDE-constrained optimization example
  (hIPPYlib/FEniCS tutorials). Add box constraints on m (bang–bang) to make it non-smooth.
- Refs: Kundu & Wycoff, "Active subspaces in infinite dimension", AISTATS 2026,
  <https://arxiv.org/abs/2510.11871> (test problems "poisson", "laminar jet" and
  "kirigami"; the last two need NS/FEM solvers and are too heavy); F. Tröltzsch, Optimal
  Control of PDEs, AMS (2010); Hinze, Pinnau, Ulbrich & Ulbrich, Optimization with PDE
  Constraints, Springer (2009).

### P5. Minimum-compliance topology optimization (MBB beam)
The density field ρ(x1,x2) ∈ [0,1] on a 60×20 (or 90×30) half-MBB domain, with SIMP
stiffness E = E_min + ρ^p (E0 - E_min), p=3, and a density filter. The volume constraint
mean(ρ) = 0.5 is enforced by projection: shift u by a bisection constant before the
sigmoid, the same trick as the OC update. Objective: compliance f^T K(ρ)^{-1} f.
- d=2, k=1, bounded. A periodic variant, the microstructure / homogenization cell
  (Sigmund 1994), gives a periodic d=2 problem.
- Optimum: none in closed form. The reference is top88 (OC or MMA) at the same mesh and
  filter radius. top88 is gradient-based, so this shows the BO/gradient gap. Michell truss
  theory gives an analytical lower bound only in the limit of vanishing volume fraction.
- Cost: 1,200–2,700 elements, one sparse solve, 20–200 ms in scipy.
- Why FBO: the most famous "function as design variable" problem in engineering. The
  optimum is near-binary with thin struts (very short lengthscales) and voids (long
  ones), a stress test for per-atom lengthscales and for 256 evaluations. Expect BO to
  find coarse topologies. Present it honestly as a hard case.
- Refs: Bendsøe & Kikuchi, CMAME 71 (1988); Sigmund, "A 99 line topology optimization
  code", SMO 21 (2001); Andreassen et al., "Efficient topology optimization in MATLAB using
  88 lines of code", SMO 43 (2011) <https://doi.org/10.1007/s00158-010-0594-7>; a JAX
  differentiable version: Chandrasekhar & Suresh (arXiv 2009.10072). BO on topology-
  optimization parameterizations exists, e.g. latent-space and level-set BO, but not as a
  functional input.

### P6. Maximum-radius low-thrust orbit transfer (Bryson & Ho)
Planar two-body dynamics (r, v_r, v_θ, m) with constant thrust T = 0.1405, mass flow 0.0749
and t_f = 3.32 in canonical units. The control is the thrust direction. Maximize r(t_f)
subject to a circular final orbit: v_r(t_f)=0, v_θ(t_f)=sqrt(1/r(t_f)), via penalty.
k=2 formulation: u(t) = (u_r, u_θ), normalized to a unit vector, so the angle never wraps.
Alternatively k=1 with an angle output.
- d=1, k=2, bounded.
- Optimum: r_f* ≈ 1.525 (Bryson & Ho §2.5; reproduced in pseudospectral papers, e.g.
  1.52465 in arXiv 2505.19454, and in the YAPSS docs). The control rotates smoothly
  through about 180°, with a fast rotation near mid-course.
- Cost ~2–5 ms.
- Why FBO: the k=2 physics example (the planned qubit problem is the other) and a
  famous astrodynamics optimal-control textbook problem. It has constraint-penalty
  landscapes and a localized fast turn.
- Refs: Bryson & Ho, Applied Optimal Control (1975), §2.5; Moyer & Pinkham (1964); YAPSS
  example <https://yapss.readthedocs.io/en/stable/notebooks/orbit_raising.html>.

### Physics alternates (ranked)
7. **Blaschke–Lebesgue (constant width, minimum area).** The support function h(θ) is
   periodic on θ ∈ [0, 2π). Width w is fixed by h(θ)+h(θ+π)=w; set h = w/2 + odd-harmonic
   part of u, and penalize h+h'' < 0. Optimum: Reuleaux triangle, area (π-√3)w²/2, closed
   form, with corners. d=1, k=1, **periodic**, <1 ms. A great periodic target with a
   non-smooth known optimum; it is geometry rather than physics. Refs: Blaschke (1915),
   Lebesgue (1914); Harrell, "A direct proof of a theorem of Blaschke and Lebesgue",
   J. Geom. Anal. 12 (2002).
8. **Optimal cooling fin (Schmidt 1926).** The fin profile y(x) minimizes mass for a
   given heat dissipation (1-D conduction ODE). Optimum: closed-form parabolic profile
   with a cusp at the tip (Duffin 1959, rigorous). d=1, k=1, ~1 ms. Refs: Schmidt, Z. VDI
   70 (1926); R. J. Duffin, J. Math. Mech. 8 (1959); Kraus, Aziz & Welty, Extended Surface
   Heat Transfer (2001).
9. **Boundary control of the 1-D heat equation.** The control g(t) at x=1 drives a
   temperature profile to a target at time T. It is LQ, so the optimum is exact by a
   linear solve; strongly ill-posed (smoothing). d=1, k=1, ~2 ms. A d=2 (x,t) source
   identification variant is the inverse-problem example. Refs: Tröltzsch (2010);
   Lions (1971).
10. **Zermelo navigation / geodesics.** Ship heading θ(t) in a current field, minimizing
    arrival miss for fixed time, or a path on a torus surface (outputs periodic). There is
    a closed form for linear shear currents. It is well known but low on FBO features.
    Ref: Zermelo, ZAMM 11 (1931); Bryson & Ho §2.7.
11. **COPS elliptic/obstacle problems** (elastic–plastic torsion, journal bearing,
    minimal surface with obstacle). d=2 field, published optimal values in COPS 3.0, with
    contact-set kinks. Constraints make black-box hard. Ref: Dolan, Moré & Munson 2004.
12. **Stokes minimal drag (Pironneau 1973).** The axisymmetric radius profile has
    known 120° conical tips and drag about 0.95 of the equal-volume sphere (Bourot 1974).
    It needs an axisymmetric Stokes boundary-integral solver (a few hundred lines), so it
    is attractive but costly to implement. Refs: Pironneau, JFM 59 (1973); Bourot,
    JFM 65 (1974); Montenegro-Johnson & Lauga, PRE 92 (2015).

Not recommended: stellarator coils (SIMSOPT/heavy; a toy Biot–Savart "closed curve,
k=3, periodic" target is possible but has no reference); airfoil panel-method inverse
design (only known if the target pressure comes from a known airfoil; XFOIL dependency
for viscous drag); acoustic horn (Bängtsson, Noreland & Berggren, CMAME 192 (2003); needs
Helmholtz FEM); EIT conductivity (severely ill-posed; needs FEM; a good statistics story
but a costly build); swimming / flapping (Purcell, Taylor sheet; models either trivial or
CFD).

---

## 2. Computer science / ML (category B)

### C1. Diffusion-model sampling schedule with exact score
Data distribution: a Gaussian N(0, Σ) with a spread spectrum (e.g. eigenvalues 10^{-3}..1),
or a Gaussian mixture. In both cases the score is exact, so no network is needed. Sampler:
N=10 Euler or Heun steps of the probability-flow ODE (EDM parameterization σ ∈
[σ_min, σ_max]). The decision function is the warping g: [0,1] -> [0,1], with steps
σ_i = σ_max^{1-g(i/N)} σ_min^{g(i/N)} and g monotone via cumsum(softplus(u)). Objective:
KL or W2 between the sampler's output and the data. For Gaussian data each Euler step is
linear, so the output is exactly Gaussian and the KL is closed form and deterministic.
For mixtures, use MMD with fixed noise (common random numbers).
- d=1, k=1. k=2 variant: also learn the stochasticity (churn) schedule S(σ) of the EDM
  SDE sampler. Bounded.
- Optimum. Isotropic Gaussian N(0, c²I): closed form, arctan(σ_i/c) linear in i (Align
  Your Steps, App. A.1). Anisotropic Gaussian: computable by direct optimization
  (deterministic and differentiable). Baselines: EDM ρ=7, log-linear, cosine.
- Cost <1 ms (Gaussian); ~10 ms (mixture, 10⁴ particles).
- Why FBO: topical ML, the decision variable really is a function (a schedule), and
  there is a known optimum. The optimal warping is steep near small σ, so lengthscales
  vary.
- Refs: Karras et al., "Elucidating the design space of diffusion-based generative models"
  (EDM), NeurIPS 2022 <https://arxiv.org/abs/2206.00364>; Sabour, Fidler & Kreis, "Align
  Your Steps", ICML 2024 <https://arxiv.org/abs/2404.14507>; Nichol & Dhariwal, improved
  DDPM (cosine schedule), ICML 2021 <https://arxiv.org/abs/2102.09672>.

### C2. Wiener deconvolution filter on the frequency torus
Observation y = h * x + noise, with a known blur h and a stationary signal of power
spectrum S_x(ω). Choose the restoration filter W(ω) on the 2-D frequency torus
[-π,π)². The expected MSE is analytic:
E = Σ_ω [abs(1 - W H)² S_x + abs(W)² S_n]. Make it black-box by using the empirical MSE on
a fixed image set; the analytic expectation serves as a sanity check. Real W with
W(ω)=W(-ω) gives k=1. Complex W, or a 2-channel (colour or 2 noise levels) version,
gives k=2.
- d=2 (or d=1 for 1-D signals), k=1–2, **periodic** (DFT frequencies).
- Optimum: closed form, the Wiener filter W* = conj(H) S_x / (abs(H)² S_x + S_n). With
  natural images (1/abs(ω)² spectrum) and motion blur (zeros of H), W* has sharp
  ridges at the zeros of H: localized features on a periodic domain.
- Cost ~1 ms (FFT of 64² images, a few images).
- Why FBO: the only well-known CS target that is genuinely periodic in d=2 with a closed
  form optimum. It also connects to JCGS readers via classical signal estimation.
  Extension with an unknown optimum: replace the MSE by SSIM, which is nonlinear and has
  no closed form.
- Refs: N. Wiener, Extrapolation, Interpolation and Smoothing of Stationary Time Series
  (1949); Gonzalez & Woods, Digital Image Processing, Ch. 5.

### C3. Learning-rate schedule
(a) **Noisy quadratic model (NQM):** a diagonal quadratic with curvatures h_i (power-law
spectrum) and gradient noise ∝ h_i. The expected loss after T SGD steps with schedule
η(t) follows an exact linear recursion for the per-coordinate means and variances, so it
is deterministic and costs O(T·dim). (b) **Real:** a small MLP or CNN on Fashion-MNIST, or
a ResNet-8 on a CIFAR-10 subset, trained in JAX with fixed seeds. η(t) = η_max·sigmoid(u(t))
on t ∈ [0,1].
- d=1, k=1 (k=2 if momentum β(t) is also scheduled), bounded.
- Optimum. NQM: computable exactly by backprop through the recursion (white box), and
  the shape is known qualitatively (high constant, then ~1/t decay). Real MLP: unknown
  (baselines: cosine, step, warm-up + linear decay).
- Cost: NQM <10 ms; MLP 2–10 s on CPU.
- Why FBO: the canonical ML functional-input problem. Shilton et al. 2020 used it, so
  we can compare with the same experiment. The real version is noisy and the NQM version
  is exact. Optimal schedules have warm-up spikes (localized) plus long decays.
- Refs: Shilton et al., "Sequential subspace search for functional BO incorporating
  experimenter intuition", arXiv 2009.03543 (2020) <https://arxiv.org/abs/2009.03543>;
  Zhang et al., "Which algorithmic choices matter at which batch sizes? Insights from a
  noisy quadratic model", NeurIPS 2019 <https://arxiv.org/abs/1907.04164>; Loshchilov &
  Hutter, SGDR, ICLR 2017; Ge et al., "The step decay schedule", NeurIPS 2019.

### C4. Activation function for a task where it matters
Train a small MLP whose pointwise activation σ = u: [-a, a] -> R (linear extrapolation
outside) on (i) 1-D/2-D high-frequency regression or image fitting (SIREN setting) or
(ii) a PINN, e.g. Helmholtz or Burgers. Objective: test error after a fixed budget, with
fixed seeds. Note: d=1 here is the activation's input; normalize the pre-activations so
the domain is bounded.
- d=1, k=1, bounded. A k=2 variant parameterizes activations for 2 layers.
- Optimum unknown. Baselines: ReLU, tanh, sin (SIREN), Swish, adaptive tanh (Jagtap).
- Cost 2–10 s (JAX, small net, 1–2k steps).
- Why FBO: the exact experiment of Vien et al. 2018 (activation functions for an MLP),
  updated to a regime where the activation decides success (spectral bias). The objective
  is noisy, which tests the GP noise model.
- Refs: Vien, Zimmermann & Toussaint, "Bayesian functional optimization", AAAI 2018
  <https://ojs.aaai.org/index.php/AAAI/article/view/11830>; Sitzmann et al., SIREN, NeurIPS
  2020 <https://arxiv.org/abs/2006.09661>; Ramachandran, Zoph & Le, "Searching for
  activation functions", 2017 <https://arxiv.org/abs/1710.05941>; Jagtap, Kawaguchi &
  Karniadakis, "Adaptive activation functions accelerate convergence in deep and
  physics-informed neural networks", JCP 404 (2020).

### C5. Adaptive mesh / node-placement map (equidistribution)
1-D: a monotone map x = g(ξ) places N nodes x_i = g(i/N). The objective is the L2 or L∞
error of piecewise-linear interpolation, or of quadrature, of a target with a boundary
layer or interior front, e.g. tanh(50(x-0.3)). 2-D: a map T: [0,1]² -> [0,1]² (k=2), given
as identity plus a displacement field with a fold penalty (Jacobian > 0). The objective is
the interpolation error of a function with a curved front on the mapped 32² grid.
Optional variant: the 1-D compander for Lloyd–Max quantization.
- d=1 (k=1) or d=2 (k=2), bounded.
- Optimum. 1-D: asymptotically closed form. The optimal node density is ∝ abs(f'')^{1/3}
  for P1 interpolation in L2 (de Boor), and the compander density is ∝ p^{1/3} for
  quantization (Bennett, Panter–Dite). 2-D: reference from a Monge–Ampère /
  equidistribution moving-mesh solver.
- Cost 1–10 ms.
- Why FBO: the multi-output (k=2) CS target. The optimum has a localized feature that
  needs a short lengthscale, and the problem is classic numerical-analysis/statistics
  (design density).
- Refs: C. de Boor, "Good approximation by splines with variable knots II" (1974);
  Huang & Russell, Adaptive Moving Mesh Methods, Springer (2011); Budd, Huang & Russell,
  "Adaptivity with moving grids", Acta Numerica 18 (2009); Gersho, "Asymptotically optimal
  block quantization", IEEE TIT 25 (1979).

### CS alternates (ranked)
6. **Annealing schedule for AIS / thermodynamic integration.** β(t) between a Gaussian
   prior and a Gaussian (or mixture) posterior. For Gaussians with exact transitions, the
   variance of the log normalizing constant estimate is closed form. Optimum: the
   Fisher-metric geodesic, or "constant thermodynamic speed" (Gelman & Meng 1998; Grosse,
   Maddison & Salakhutdinov, NeurIPS 2013). d=1, k=1 (k=2: schedule plus path between
   geometric and moment averaging). <1 ms. A good statistics-flavoured replacement for C3
   or C5. A simulated-annealing temperature schedule on a fixed Ising or TSP instance is
   the noisy, no-optimum version.
7. **Position-dependent HMC step size / mass on Neal's funnel.** u(v) scales the step in
   the funnel's neck. Objective: ESS per gradient with CRN; noisy. Optimum unknown; the
   Riemannian HMC metric is the reference. Refs: Neal 2003; Girolami & Calderhead, JRSSB 2011.
8. **Variable-bandwidth KDE h(x).** The Abramson square-root law h ∝ f^{-1/2} is the known
   asymptotic optimum. Objective: exact ISE against a known Gaussian-mixture density with a
   fixed sample. d=1–2, ~5 ms. Ref: Abramson, Ann. Stat. 10 (1982).
9. **Potential-based reward shaping** Φ(s) on mountain car (d=2). Optimal Φ = V* (Ng, Harada
   & Russell 1999), but the objective (Q-learning return after a budget) is noisy and costs
   ~5–10 s. Vien 2018 had an RL policy experiment, so this is related.
- Not recommended: data-augmentation and curriculum schedules (expensive and very
  noisy); congestion-control response curves (Remy-style simulators, no reference); cache
  eviction scoring (needs traces; non-smooth piecewise-constant objective); sketch hash
  distributions and sorting relaxations (no natural function-valued decision with a
  meaningful continuum).

---

## 3. Notes on the planned targets (references for the write-up)
- **Brachistochrone:** closed-form cycloid. Use the time functional with the 1/sqrt(y)
  singularity at the start, an infinite-slope optimum at x=0: a good localized feature.
- **Newton minimal resistance:** radial: Newton 1687; for M=1 the minimum is about 0.37
  times the resistance of the flat disk (verify against Buttazzo & Kawohl, Math. Intell.
  1993). Non-radial: Brock, Ferone & Kawohl, Calc. Var. 4 (1996) show radial is not
  optimal. Better non-radial numerical values: Lachand-Robert & Peletier, Math. Nachr. 226
  (2001); Wachsmuth, "The numerical solution of Newton's problem of least resistance", Math.
  Program. 147 (2014). Wachsmuth's tables are the best
  published references for the 2-D case.
- **Rayleigh–Ritz:** ring and torus are the periodic-domain anchors. Exact eigenvalues
  for box and torus with separable potentials.
- **Catenoid / Goldschmidt:** the non-graph minimal surface with a discontinuous
  (Goldschmidt) global minimizer beyond the critical ratio is a good "non-smooth optimum"
  example, comparable to P1 and Blaschke–Lebesgue.

## 4. Prior black-box / BO use of these targets
- Vien et al. 2018: a synthetic functional, MLP activation functions (C4), and RKHS RL
  policies.
- Shilton et al. 2020: blind function matching, aluminium-alloy precipitation heat-
  treatment curve (proprietary simulator), and DNN learning-rate schedule (C3).
- Kundu & Wycoff 2026: Poisson control (P4), laminar jet inflow (NS, heavy), and kirigami
  energy (3-D FEM, heavy).
- FFBO (Huang et al., AAAI 2026; arXiv 2511.12783, withdrawn on arXiv): synthetic plus a
  bioprinting tissue-shape problem; no public simple benchmark.
- Functional-input GPs in statistics: Sung, Song & Hung, inverse scattering
  (refractive-index function; <https://arxiv.org/abs/2201.01682>). It is a natural
  "inverse problem" story, but the solver is heavy. Mention it in related work rather
  than as a target.
