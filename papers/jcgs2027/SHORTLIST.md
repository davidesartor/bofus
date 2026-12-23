# Benchmark shortlist

Twelve problems are picked, three per area (✓), plus the candidates that were considered and not picked. Each problem is a scalar J(f) to minimize over a function f: [-1,1]^d → R^k with a known optimum J* for the regret (maximization problems are negated). The input gives d, k, whether inputs wrap, and what x stands for; the map turns any f into a feasible object, so the constraints are built in and no penalty is used unless stated; the output gives J, J* and the cost of an evaluation. None of them is implemented yet; the implemented targets are in `alga.targets.TARGETS`. Each optimum still has to be verified against its source, and those marked quoted recomputed.

## Mathematics

1. ✓ **Figure-eight three-body orbit.** The closed planar loop that three equal masses chase each other around, minimizing Newton's action (Chenciner and Montgomery 2000). [Wikipedia](https://en.wikipedia.org/wiki/Three-body_problem)
   - **Input:** f: [-1,1] -> R², d = 1, k = 2, periodic. x is time along the orbit, t = T(x + 1)/2, with the period fixed at T = 6.32591398.
   - **Map:** f is the path q(t) of body 1, bodies 2 and 3 follow as q(t + T/3) and q(t + 2T/3); f is projected onto figure-eight-symmetric loops (reflection with half-period shift, time reversal), which excludes the Lagrange equilateral orbit.
   - **Output:** J = ∫₀ᵀ (3/2 |q'|² + Σ_{i<j} 1/|qᵢ − qⱼ|) dt, the action with unit masses and G = 1. J* = 24.42705, checked by integrating Simó's initial conditions at relative tolerance 1e-12. Periodic trapezoid quadrature, and colliding paths return a large value.
   - **Note:** J* scales as T^(1/3), so T stays fixed.
2. ✓ **Moving sofa.** The largest shape that can be carried around a right-angle corner of a unit-width hallway, open from 1966 to 2024, when Gerver's sofa (2.2195) was proved optimal (Gerver 1992; Baek 2024). [Wikipedia](https://en.wikipedia.org/wiki/Moving_sofa_problem)
   - **Input:** f: [-1,1] -> R², d = 1, k = 2, bounded. x is the rotation angle θ = π(x + 1)/4 ∈ [0, π/2].
   - **Map:** the translation path is the Hammersley reference path plus f(θ), and the sofa is the intersection of the hallway with all rotated and translated copies of an L, a valid carried shape for any f.
   - **Output:** J = −area. J* = −2.21953166887 (Gerver, proved optimal by Baek 2024), while f = 0 gives Hammersley's −2.2074. Exact polygon clipping over about 200 angles.
   - **Note:** With finitely many angles the area is an upper bound and can beat Gerver's constant, so use a fine grid and read J < J* as a discretization artifact.
3. ✓ **Willmore tori.** The profile curve of a torus of revolution that minimizes its bending energy ∫H²; the optimum is 2π², the Willmore conjecture (proved 2014). [Wikipedia](https://en.wikipedia.org/wiki/Willmore_conjecture)
   - **Input:** f: [-1,1] -> R², d = 1, k = 2, periodic. x is the parameter along the profile, t = π(x + 1).
   - **Map:** profile (r, z) = (softplus(√2 + cos t + f₁), sin t + f₂), a closed curve with r > 0, so any f gives a torus of revolution.
   - **Output:** J = ∫H² dA = ∫((k₁ + k₂)/2)² 2πr|γ'| dt with k₁ the profile curvature and k₂ = z'/(r|γ'|). J* = 2π² = 19.7392088, exact, at the circle of radius 1 centered at distance √2 (the Clifford torus), which the map can reach. Periodic trapezoid quadrature.
4. **Sharp Sobolev inequality.** Find the function on R³ minimising ‖∇v‖² / ‖v‖₆². The extremal is the Aubin–Talenti bubble, the basis of the Yamabe problem. [Wikipedia](https://en.wikipedia.org/wiki/Sobolev_inequality)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the radius of a radial profile, t = (x + 1)/2, r = t/(1 − t).
   - **Map:** v(r) = f·(1 + r²)^(−1/2); the envelope gives finite energy and makes f ≡ 1 the exact bubble. The quotient is scale-invariant, so no normalization.
   - **Output:** J = ∫|v'|² 4πr² dr / (∫|v|⁶ 4πr² dr)^(1/3). J* = 3(π/2)^(4/3) = 5.4779041, exact (recomputed). 1-D Gauss–Legendre in t, dr = dt/(1 − t)².
5. **Pekar polaron (Choquard).** Find the wavefunction minimising a kinetic energy plus a nonlocal self-attraction. Lieb proved the minimiser is unique. [Wikipedia](https://en.wikipedia.org/wiki/Schr%C3%B6dinger%E2%80%93Newton_equation)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the radius, t = (x + 1)/2, r = 20t/(1 − t).
   - **Map:** ψ(r) = f·e^(−r/8), divided by its L² norm, so ‖ψ‖₂ = 1 for any f ≠ 0.
   - **Output:** J = ∫|∇ψ|² − ∬ |ψ(x)|² |ψ(y)|² / |x − y|. J* = −0.108513 (Miyake 1976). The Hartree term is exact by the shell theorem, Φ(r) = Q(r)/r + 4π∫_r^∞ ρ s ds, so only cumulative 1-D integrals.
   - **Note:** J* is quoted, not recomputed; the Coulomb prefactor convention (1 or ½) changes it, so check against the source.
6. **Thomas–Fermi atom.** Find the electron density minimising the Thomas–Fermi energy functional, the prototype of density-functional theory. [Wikipedia](https://en.wikipedia.org/wiki/Thomas%E2%80%93Fermi_model)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the radius, t = (x + 1)/2, r = t/(1 − t) in units of Z^(−1/3).
   - **Map:** ρ(r) = exp(f)·r^(−3/2) (1 + r)^(−9/2): positive, with the known r^(−3/2) core and r^(−6) tail. The electron number is free (the minimiser is neutral by itself).
   - **Output:** J = (3/10)(3π²)^(2/3) ∫ρ^(5/3) − Z∫ρ/|x| + ½∬ ρρ/|x − y|, in hartree with Z = 1. J* = −0.7687 (E_TF = −0.7687 Z^(7/3)). Coulomb term by the shell theorem, as in item 5.
   - **Note:** J* is quoted (Lieb–Simon), not recomputed.
7. **Townes soliton.** Find the function minimising the Gagliardo–Nirenberg ratio in 2D. It sets the blow-up threshold of the cubic nonlinear Schrödinger equation (Weinstein 1983). [Wikipedia](https://en.wikipedia.org/wiki/Nonlinear_Schr%C3%B6dinger_equation)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the radius, t = (x + 1)/2, r = 8t/(1 − t).
   - **Map:** v(r) = f·e^(−r), matching the Townes decay so f stays bounded at the optimum; scale-invariant, no normalization.
   - **Output:** J = ‖∇v‖₂² ‖v‖₂² / ‖v‖₄⁴ with measure 2πr dr. J* = ‖Q‖₂²/2 = 5.85045. 1-D quadrature.
   - **Note:** J* is quoted (Weinstein; Fibich), not recomputed.
8. **Huber's least-favourable density.** Among ε-contaminated normals, find the density with the least Fisher information. The answer gives the Huber M-estimator (1964). [Wikipedia](https://en.wikipedia.org/wiki/Robust_statistics)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the location, s = 8x ∈ [−8, 8].
   - **Map:** contaminating density h = softplus(f) / ∫softplus(f) ds (optionally symmetrised), and p = (1 − ε)φ + εh with ε = 0.05, a density for any f.
   - **Output:** J = ∫ p'²/p ds, the Fisher information for location. J* = (1 − ε)(2Φ(k) − 1) = 0.7961001 with k = 1.3983771 (recomputed; ε = 0.1 gives 0.6712065). p' by autodiff, 1-D quadrature.
   - **Note:** The optimal h is zero on |s| ≤ k, which softplus only approaches, and the cut at ±8 drops about 1e-4, so J* holds to about that accuracy.

## Physics

1. ✓ **Euler elastica.** The shape of minimal bending energy of a rod whose pinned ends are pushed together (Euler, 1744), with elliptic-function solutions. [Wikipedia](https://en.wikipedia.org/wiki/Elastica_theory)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is arclength along a rod of length 1, s = (x + 1)/2.
   - **Map:** the tangent angle is θ(s) = c + b·f(s), with the two scalars (c, b) solved by a 2-D Newton step so that ∫cos θ = D = 0.5 and ∫sin θ = 0 hold exactly.
   - **Output:** J = ∫θ'² ds. J* = 11.401184 (modulus m = 0.4640098; 5.700592 with the ½ convention), checked numerically. 1-D quadrature.
   - **Note:** The map θ → −θ gives two mirror optima.
2. ✓ **Skyrmion.** The radial profile minimizing the energy of the baryon-number-1 Skyrmion, the soliton model of the nucleon. [Wikipedia](https://en.wikipedia.org/wiki/Skyrmion)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the radius, t = (x + 1)/2, r = t/(1 − t) in Skyrme units.
   - **Map:** F(r) = π(1 − t) + t(1 − t)f, so F(0) = π and F(∞) = 0 for any f.
   - **Output:** J = E/(12π²) with E = 4π∫[r²F'² + 2 sin²F (1 + F'²) + sin⁴F/r²] dr. J* = 1.2315 (the Faddeev–Bogomolny bound is 1). 1-D quadrature in t.
   - **Note:** J* is quoted (Adkins, Nappi and Witten 1983; Battye and Sutcliffe), and a shooting check reached 1.2308 at cutoff R = 16, still rising, so recompute it with our quadrature.
3. ✓ **Scherk minimal surface.** The surface of least area over a square with given boundary values (Plateau's problem), which is Scherk's surface. [Wikipedia](https://en.wikipedia.org/wiki/Scherk_surface)
   - **Input:** f: [-1,1]² -> R, d = 2, k = 1, bounded. (x, y) are the coordinates of the square.
   - **Map:** the height is u = g + (1 − x²)(1 − y²)f, with g a transfinite interpolant of the boundary data ln cos y − ln cos x, so the boundary values hold for any f.
   - **Output:** J = ∬ √(1 + |∇u|²) dx dy, the area. J* = 5.697512 (200×200 Gauss–Legendre), the unique minimizer. 2-D quadrature with ∇u.
4. **Gravity-train brachistochrone.** Find the fastest frictionless tunnel between two points on the surface of a uniform planet. The answer is a hypocycloid. [Wikipedia](https://en.wikipedia.org/wiki/Gravity_train)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the polar angle φ = π(x + 1)/4 ∈ [0, π/2]; units R = g = 1.
   - **Map:** r(φ) = 1 − sin(2φ)·sigmoid(f), so both ends are on the surface and 0 < r < 1 between.
   - **Output:** J = T = ∫ √(r² + r'²) / √(1 − r²) dφ, the travel time. J* = π√3/2 = 2.720699 (the straight chord gives π), at the hypocycloid of depth ½. 1-D quadrature with integrable end singularities.
   - **Note:** The time formula (Venezian 1966; Cooper 1966) was checked by arithmetic only.
5. **Hartree–Fock helium.** Find the orbital that minimises the Hartree–Fock energy of the helium atom (−2.86168 hartree). [Wikipedia](https://en.wikipedia.org/wiki/Hartree%E2%80%93Fock_method)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the radius, t = (x + 1)/2, r = t/(1 − t) in bohr.
   - **Map:** P(r) = r·exp(f)·e^(−r), divided by √∫P², so it is normalized with P(0) = 0 for any f.
   - **Output:** J = 2∫(P'²/2 − Z P²/r) dr + ∬ P(r)² P(r')² / max(r, r') dr dr', Z = 2, in hartree. J* = −2.86167999561 (HF limit; the exact energy −2.903724 is not the target). Hartree term by cumulative radial integrals.
   - **Note:** J* is the standard value (Clementi–Roetti; Bunge et al.), not re-fetched.
6. **Chaplygin's problem.** Find the heading signal that lets an aircraft flying in a steady wind enclose the most ground area in a fixed time. The answer is an ellipse. [Wikipedia](https://en.wikipedia.org/wiki/Chaplygin_problem)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, periodic. x is time, t = (x + 1)/2 over T = 1; airspeed V = 1, wind w = 0.5 along +x.
   - **Map:** heading ψ(t) = 2πt + f, integrated to the ground path ẋ = V cos ψ + w, ẏ = V sin ψ.
   - **Output:** J = −A + μ(x(1)² + y(1)²), with A = ½∮(x dy − y dx) and a fixed large μ. J* = −(V²T²/4π)(1 − w²/V²)^(3/2) = −0.051687. Cumulative 1-D quadrature.
   - **Note:** Closure is a penalty, so J* is exact only as μ → ∞; report the closure error too. A Fourier-heading optimization reached 0.0516886.
7. **Ginzburg–Landau vortex.** Find the superconducting order parameter on a disk with a winding-number-one boundary condition that minimises the Ginzburg–Landau energy. [Wikipedia](https://en.wikipedia.org/wiki/Ginzburg%E2%80%93Landau_theory)
   - **Input:** f: [-1,1]² -> R², d = 2, k = 2, bounded. (x, y) are coordinates of the unit disk inside the square; values outside the disk are unused.
   - **Map:** ψ = (x + iy) + (1 − r²)(f₁ + i f₂), equal to e^(iθ) on r = 1, so the winding-one condition holds for any f.
   - **Output:** J = ∫_disk [½|∇ψ|² + (1 − |ψ|²)² / (4ε²)] dA, ε = 0.1. J* is the energy of the radial vortex, from a 1-D radial ODE boundary-value solve. 2-D quadrature that resolves the core of width ε.
   - **Note:** No published J* for this ε: we compute it.
8. **Brachistochrone.** Find the curve of fastest frictionless descent between two points. The answer is the cycloid. [Wikipedia](https://en.wikipedia.org/wiki/Brachistochrone_curve)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the horizontal coordinate, s = π(x + 1)/2 ∈ [0, π]; the curve runs from (0, 0) to (π, 2), y downward, g = 1.
   - **Map:** depth y(s) = 2s/π + s(π − s) f, clipped below at a small positive value, which pins both ends.
   - **Output:** J = T = ∫₀^π √((1 + y'²) / (2y)) ds, the descent time. J* = π, at the cycloid. 1-D quadrature with an integrable singularity at s = 0.
   - **Note:** The cycloid starts vertically (y ~ s^(2/3)), which a smooth f cannot match, so J* is an infimum. Already built in an earlier version of this project.

## Engineering

1. ✓ **Minimum-induced-drag wing.** The chord distribution of a wing that minimizes induced drag at fixed lift (Prandtl's lifting-line theory), the elliptical wing. [Wikipedia](https://en.wikipedia.org/wiki/Lifting-line_theory)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the span position, with the root at 0 and the tips at ±1.
   - **Map:** chord c(y) = softplus(f(y)) + softplus(f(−y)), symmetric and rescaled to a fixed planform area, so span and aspect ratio are fixed; the angle of attack is solved so that C_L is fixed.
   - **Output:** J = 1/e = π AR C_Di / C_L² ≥ 1, the induced drag relative to the elliptic wing. J* = 1, exact, at the elliptic chord. Each evaluation is a Glauert lifting-line solve, a small linear system for the sine series of the circulation.
   - **Note:** The elliptic chord is zero at the tips, which softplus only approaches, so J* is an infimum.
2. ✓ **Minimum-drag body in Stokes flow.** The shape of fixed volume with the least drag in viscous flow at zero Reynolds number, Pironneau's pointed "rugby ball" with about 95% of a sphere's drag ([arXiv:1411.4783](https://arxiv.org/abs/1411.4783)).
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the polar angle θ = π(x + 1)/2 along the meridian of an axisymmetric body.
   - **Map:** meridian radius ρ(θ) = exp(f), symmetrized front to back and rescaled to the volume of the unit sphere.
   - **Output:** J = drag relative to the equal-volume sphere, J* ≈ 0.95425. Each evaluation is an axisymmetric Stokes boundary-integral solve.
   - **Note:** The value 0.95425 was only seen quoted, so check it against our own solver; the conical tips are hard to reach with a smooth star-shaped ρ.
3. ✓ **Cooling-fin profile.** The thickness profile of a fin that dissipates the most heat for a given amount of material, Schmidt's parabola ([arXiv:2012.04310](https://arxiv.org/abs/2012.04310)).
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the position along the fin, ξ = L(x + 1)/2 ∈ [0, L].
   - **Map:** thickness t(ξ) = softplus(f)(L − ξ)/L, rescaled so that ∫t = A (fixed material); the length is fixed at its optimal value L = (3kA/h)^(1/3).
   - **Output:** J = θ_root/θ*_root, the root temperature at fixed root heat Q relative to the optimal fin, so J ≥ 1 and J* = 1 at t* = (h/k)(L − ξ)², where θ*_root = Q/(hL). Each evaluation is a two-point boundary value solve of −(kt θ')' + 2hθ = 0 with a flux root and an insulated tip.
   - **Note:** The optimum needs softplus(f) ∝ L − ξ, zero at the tip, so J* is an infimum.
4. **Stiffest shaft section.** Find the cross-section of given area with maximal torsional rigidity. Saint-Venant conjectured the disk in 1856 and Pólya proved it in 1948. [Wikipedia](https://en.wikipedia.org/wiki/Saint-Venant%27s_theorem)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, periodic. x is the polar angle θ = π(x + 1).
   - **Map:** star-shaped boundary r(θ) = exp(f(θ)), rescaled to fixed area A.
   - **Output:** J = −2πP / A², minus the torsional rigidity relative to the disk. J* = −1, exact, at the disk. Each evaluation is a Poisson solve for the Prandtl stress function (−Δψ = 2, ψ = 0 on the boundary), by finite differences in polar coordinates.
5. **Aberration-free lens.** Find the lens surface that focuses a collimated beam to a perfect point. The answer is Descartes' oval (a hyperboloid). [Wikipedia](https://en.wikipedia.org/wiki/Cartesian_oval)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the aperture radius r = (x + 1)/2 ∈ [0, 1].
   - **Map:** rear-surface sag z(r) = c r²/2 + r² f(r) of a plano-convex lens, smooth on the axis; the index n and the focal plane are fixed.
   - **Output:** J = RMS transverse ray error at the focal plane over many aperture rays, relative to the aperture. J* = 0, closed form, at the hyperboloid with conic constant −n². Each evaluation is an exact Snell's-law ray trace.
6. **Batch-reactor temperature profile.** Find the temperature history that maximises the yield of the intermediate in A→B→C (Bilous–Amundson). [Wikipedia](https://en.wikipedia.org/wiki/Batch_reactor)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the batch time t = (x + 1)/2 ∈ [0, 1].
   - **Map:** T(t) = 298 + 100·sigmoid(f) K, so the temperature stays in 298–398 K.
   - **Output:** J = −x_B(1), minus the final concentration of B, J* ≈ −0.6108. Each evaluation is an ODE solve of x_A' = −k₁x_A², x_B' = k₁x_A² − k₂x_B with k₁ = 4000 exp(−2500/T), k₂ = 6.2e5 exp(−5000/T), x_A(0) = 1, x_B(0) = 0.
   - **Note:** J* is numerical. An L-BFGS check with 50 constant pieces reached 0.61071, with T falling smoothly from about 388 K to 326 K.
7. **Equal-strength hole.** Find the hole shape in a stressed plate that minimises the peak stress, as in cut-outs in aircraft skins. The answer is an ellipse with uniform hoop stress. [Wikipedia](https://en.wikipedia.org/wiki/Stress_concentration)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, periodic. x is the polar angle θ = π(x + 1) around the hole.
   - **Map:** star-shaped boundary r(θ) = exp(f(θ)), rescaled to fixed hole area, in an infinite plate under remote biaxial stress σ₁ = 1, σ₂ = 1/2 (proposal; the JSON leaves the ratio open). The optimum is an ellipse with axis ratio 2.
   - **Output:** J = max_θ σ_θθ / (σ₁ + σ₂), the peak hoop stress relative to the uniform optimum. J* = 1, closed form. Each evaluation is a Kolosov–Muskhelishvili solve on a truncated conformal map of the boundary.
   - **Note:** The truncated map makes J slightly approximate for jagged boundaries; the ellipse is a one-term map, so J* is reproduced exactly.
8. **Tapered impedance transformer.** Find the impedance profile of a transmission-line taper that minimises reflection over a band. The answer is Klopfenstein's taper. [arXiv:1709.08808](https://arxiv.org/abs/1709.08808)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the position along the taper, ξ = (x + 1)/2 ∈ [0, 1].
   - **Map:** ln Z(ξ) = ln Z₁ + (ln Z₂ − ln Z₁) ξ + ξ(1 − ξ) f, so the end impedances match for any f.
   - **Output:** J = max over the passband βL ≥ β₀L of |Γ(β)|, divided by Klopfenstein's equiripple level Γ₀ / cosh A with Γ₀ = ½ ln(Z₂/Z₁). J* ≈ 1. Each evaluation is an RK4 solve of the Riccati reflection equation on a frequency grid.
   - **Note:** Klopfenstein is exactly optimal only under small-reflection theory; with the full Riccati equation J* is about 1 and J can fall slightly below.
9. **Strongest column.** Find the cross-section profile of a column of fixed volume that maximises its buckling load. Clausen's profile is 4/3 as strong as a uniform column. [Wikipedia](https://en.wikipedia.org/wiki/Euler%27s_critical_load)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the position along a pinned–pinned column, ξ = (x + 1)/2 ∈ [0, 1].
   - **Map:** cross-section area A(ξ) = softplus(f), normalized to unit volume, with second moment I ∝ A² (similar sections).
   - **Output:** J = −P_cr / P_uniform, minus the buckling load relative to the uniform column, J* = −4/3, closed form (Clausen). Each evaluation is a finite-difference generalized eigenvalue solve for the smallest P in E·A² w'' + P w = 0, w(0) = w(1) = 0.

## CS/ML

1. ✓ **Slepian concentration.** The time-limited signal with the most energy in a given frequency band, the prolate spheroidal wave function that underlies DPSS and Kaiser windows. [Wikipedia](https://en.wikipedia.org/wiki/Prolate_spheroidal_wave_function)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is time and f is the signal.
   - **Map:** f is the signal itself; the objective is a Rayleigh quotient, so no normalization is needed.
   - **Output:** J = −∬ f(x)f(y) sin(c(x − y))/(π(x − y)) dx dy / ∫f², minus the fraction of energy in the band |ω| ≤ c, by Gauss–Legendre quadrature. J* = −λ₀(c), attained by the zeroth prolate spheroidal wave function. We take c = 2, where λ₀ = 0.880560 (a 400-node Nyström eigensolve matching the Slepian–Pollak tables); c = 1 gives 0.572582 and c = 4 gives 0.995885.
2. ✓ **Optimal KDE kernel.** The kernel shape that minimizes the asymptotic error of kernel density estimation, the Epanechnikov kernel. [Wikipedia](https://en.wikipedia.org/wiki/Kernel_(statistics))
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is the kernel argument, and since J is scale invariant the support is fixed to [-1, 1].
   - **Map:** K(x) = softplus(f_sym(x))(1 − x²) with f_sym(x) = (f(x) + f(−x))/2, divided by ∫K, so it is nonnegative, symmetric and of unit mass for any f.
   - **Output:** J = (∫K²)^(4/5) (∫x²K)^(2/5), the scale-free AMISE constant, by 1-D quadrature. J* = (3/5)^(4/5) (1/5)^(2/5) = 0.349086 at the parabola 3(1 − x²)/4.
   - **Note:** The optimum needs softplus(f_sym) constant, so J* is an infimum.
3. ✓ **Optimal transport potential.** The convex Brenier potential that maps a uniform distribution to a target, recovered by minimizing the Kantorovich semi-dual. [Wikipedia](https://en.wikipedia.org/wiki/Transportation_theory_(mathematics))
   - **Input:** f: [-1,1]² -> R, d = 2, k = 1, bounded. x is a point of the source square, u = (x + 1)/2 ∈ [0, 1]².
   - **Map:** φ(u) = |u|²/2 + f(x); the target ν is the pushforward of Uniform[0,1]² under ∇φ₀ for a planted convex potential, for instance φ₀(u) = |u|²/2 + 0.02(cos 2πu₁ + cos 2πu₂) (a proposal).
   - **Output:** J = ∫φ dμ + ∫φ* dν, with φ* the discrete Legendre transform on a 64² grid. J* = ∫u·∇φ₀(u) dμ on the same grid, attained at φ = φ₀ + const. The semi-dual with a c-transform accepts any f, so no convexity constraint is needed.
   - **Note:** J* is exact on the grid, not in the continuum.
4. **Minimum-action path (Mueller–Brown).** Find the most likely transition path between two minima of the Mueller–Brown potential (Freidlin–Wentzell action, as in the string method). [Wikipedia](https://en.wikipedia.org/wiki/Freidlin%E2%80%93Wentzell_theorem)
   - **Input:** f: [-1,1] -> R², d = 1, k = 2, bounded. x is the path parameter s = (x + 1)/2 ∈ [0,1].
   - **Map:** φ(s) = (1 − s)A + sB + s(1 − s) f(x), so the endpoints stay at the minima A and B for any f.
   - **Output:** J = ∫₀¹ (|∇V(φ)| |φ'| + ∇V(φ)·φ') ds, the geometric action, by 1-D quadrature. J* = 2[(V(S1) − V(A)) + (V(S2) − V(C))] = 229.107.
   - **Note:** No closed form: J* comes from root-finding the stationary points (V(A) = −146.6995, V(C) = −80.7678, V(S1) = −40.6648, V(S2) = −72.2489). The minimiser runs A → C → B through the intermediate minimum C and its two saddles, so A and B are the outer minima. The JSON's variant is a non-gradient double well with exact S* = 1/2.
5. **Optimal path-sampling path.** Find the path between two Gaussians that minimises the variance of thermodynamic integration (Gelman–Meng). The answer is the Fisher–Rao geodesic. [Wikipedia](https://en.wikipedia.org/wiki/Fisher_information_metric)
   - **Input:** f: [-1,1] -> R², d = 1, k = 2, bounded. x is the path time t = (x + 1)/2 ∈ [0,1]; the outputs perturb (μ, log σ).
   - **Map:** (μ, log σ)(t) = (1 − t)θ₀ + tθ₁ + t(1 − t) f(x), with θ₀ = (0, 0) for N(0,1) and θ₁ = (4, 0) for N(4,1), so the endpoints are fixed.
   - **Output:** J = ∫₀¹ θ̇ᵀ I(θ) θ̇ dt with the Fisher metric I = diag(1/σ², 2) in (μ, log σ), the path energy that sets the thermodynamic-integration variance, by 1-D quadrature. J* = (√2 arccosh 5)² = 10.5100, closed form, at the constant-speed semicircular geodesic.
6. **Maximal correlation (ACE).** Find the transformations f(X) and g(Y) with the largest correlation (Hirschfeld–Gebelein–Rényi, the Breiman–Friedman ACE algorithm). [Wikipedia](https://en.wikipedia.org/wiki/Correlation_and_dependence)
   - **Input:** f: [-1,1] -> R², d = 1, k = 2, bounded. x is a data coordinate on the probability scale; the two outputs are the transforms of X = exp(Z₁) and Y = Z₂³, with (Z₁, Z₂) bivariate normal, ρ = 0.6.
   - **Map:** X and Y are unbounded, so they enter through their CDFs: the transform of X is f₁(2Φ(Z₁) − 1) and that of Y is f₂(2Φ(Z₂) − 1). Correlation is invariant to shift and scale, so no constraint is needed.
   - **Output:** J = −Corr, by 2-D Gauss–Hermite quadrature on the latent normals. J* = −0.6 exactly (the maximal correlation of a bivariate normal is |ρ|).
   - **Note:** The optimal transforms Φ⁻¹((x + 1)/2) are unbounded at x = ±1, so J* is approached, not attained. The CDF rescaling is a proposal; the JSON leaves it open.
7. **Distortion-minimising surface parameterisation.** Find the flattening of a curved surface patch that minimises symmetric-Dirichlet distortion, as in UV mapping in geometry processing. [Wikipedia](https://en.wikipedia.org/wiki/UV_mapping)
   - **Input:** f: [-1,1]² -> R², d = 2, k = 2, bounded. x is a point of the patch z = 0.3 sin(3u₁) over u = (x + 1)/2 ∈ [0,1]² (a developable cylinder).
   - **Map:** the flattening is u ↦ u + f(x); the singular values σ₁, σ₂ of its Jacobian are taken relative to the surface metric diag(1 + h'², 1), h' = 0.9 cos(3u₁). A foldover (det ≤ 0 anywhere on the grid) returns +∞.
   - **Output:** J = ∫ (σ₁² + σ₂² + σ₁⁻² + σ₂⁻²) dA over the surface, on a grid. J* = 4·Area = 4∫₀¹ √(1 + 0.81 cos²(3x)) dx ≈ 4.6852, exact (each term is ≥ 2 with equality only for an isometry), at the unrolling.
   - **Note:** The +∞ barrier makes the target discontinuous and random designs may often fold over; the identity map is valid and a natural start.
8. **Wigner semicircle.** Find the density minimising the logarithmic energy in a quadratic field, the large-deviation rate of the Gaussian ensemble. The answer is the semicircle law. [Wikipedia](https://en.wikipedia.org/wiki/Wigner_semicircle_distribution)
   - **Input:** f: [-1,1] -> R, d = 1, k = 1, bounded. x is a position on the line, s = 3x ∈ [−3, 3], so the optimal support [−2, 2] is not imposed.
   - **Map:** μ(s) = softplus(f(x)) / ∫ softplus(f) ds, a positive unit-mass density for any f.
   - **Output:** J = ∫ (s²/2) dμ − ∬ log|s − t| dμ(s) dμ(t), with product-integration quadrature for the log kernel. J* = 3/4, at the semicircle √(4 − s²)/(2π).
   - **Note:** A strictly positive μ never reaches the compactly supported optimum, so J* is an infimum; the discretised quadrature reproduces it to about 1e-3 (the JSON's check gave 0.7496).
