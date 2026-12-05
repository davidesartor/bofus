# Benchmark shortlist: 10 per area

From a multi-agent search: 583 proposals, deduplicated to 557, each scored by two judges (appeal to its community, and feasibility as a black-box benchmark, both 0-10). In each area the 10 below are the shortlister's 5 picks plus its top alternates. Optima were re-checked against sources where the shortlister could; anything marked unverified needs checking before use.
Cross-area duplicates were moved to one area: cube capacitance goes to physics, Goddard to engineering, and the ceviche photonics suite to physics. Each area's next alternate fills the freed slot.

## Mathematics (incl. theoretical statistics)

### 1. Erdos minimum overlap problem  (`math-2`)

- **Subfield:** Additive combinatorics
- **Scores:** appeal 8.5, feasibility 9
- **Problem:** Split {1..2n} into equal halves A and B. M_k counts the solutions of a_i - b_j = k, and M(n) = min over partitions of max_k M_k. The limit M(n)/n is the minimum overlap constant. Haugland showed it equals the infimum, over step functions h:[0,2]->[0,1] with int h = 1, of sup_x int h(t)(1 - h(t+x)) dt.
- **Decision function:** u:[0,2]->R (d=1,k=1). Set h = sigmoid(u + c), choosing c by bisection so that int h = 1 exactly. J = max over shifts x of the correlation int h(t)(1-h(t+x)) dt, computed with an FFT on a grid. (d=1, k=1, domain: interval [0,2])
- **Objective:** minimize max_x int h(t)(1-h(t+x)) dt
- **Optimum / record:** Checked on the teorth page 1b (fetched). Best upper bound (construction) is about 0.38085563, from 2026 step functions (Samar, Malko, Feng; pending replay). The earlier unstarred record is 0.3808585504 (Atris 2026), and Haugland 2016 is 0.380927. Best lower bound is about 0.3806359 (SDP certificate, starred); the Lean-formalized lower bound is 0.380580 and White 2022 is 0.379005. The proposal's 'upper 0.380876 (TTT-Discover)' is out of date; use 0.3808556 as the current record and Haugland's 0.380927 as the classical baseline.
- **Why the community cares:** Classic Erdos problem (1955) and a standard benchmark from the AlphaEvolve problem list. Progress on it is publishable.
- **Black-box appeal:** Values near 0.3810 with a generic function-space optimizer would show it is competitive with specialized searches.
- **Shortlister:** An Erdos problem from 1955 with an actively tracked record table. In 2025-26 AlphaEvolve and several other groups chased it, so its community follows new constructions closely. The decision is a single 1D step function h:[0,2]->[0,1] with int h = 1, which is cheap to evaluate with an FFT. A generic black-box method reaching about 0.3809 would be a meaningful result. Merges nothing; it is distinct from the autocorrelation constants math-3 and math-92, which are kept as alternates.
- **Cost / implementation:** <1 ms; numpy FFT plus bisection for the mean constraint, about 30 lines
- **References:** Haugland, The minimum overlap problem revisited, arXiv:1609.08000; https://teorth.github.io/optimizationproblems/constants/1b.html

### 2. Reinhardt problem: worst packer among centrally symmetric convex plane bodies  (`math-96`)

- **Subfield:** Convex and discrete geometry
- **Scores:** appeal 8.5, feasibility 8
- **Problem:** Among centrally symmetric convex planar bodies K, minimize the densest lattice packing density δ_L(K)=|K|/H(K), where H(K) is the minimal area of a circumscribed centrally symmetric hexagon. Reinhardt (1934) conjectured the smoothed octagon (0.902414) is the minimizer. This is still open; Nazarov proved local optimality.
- **Decision function:** u:[0,π]->R periodic gives the radius of curvature ρ(θ)=exp(u(θ)), extended π-periodically. For any π-periodic positive ρ, ∫ρe^{iθ}dθ=0 automatically, so every u gives a closed, convex, centrally symmetric body. K is integrated from ρ. (d=1 (periodic), k=1, domain: periodic interval (support angle θ))
- **Objective:** minimize |K|/H(K). H is computed by an inner 1-2 parameter minimization over inscribed-hexagon directions (Mahler's characterization).
- **Optimum / record:** Conjectured minimum (8 - 4*sqrt2 - ln2)/(2*sqrt2 - 1) = 0.9024141830. I computed this numerically; it matches the proposal's (8 - sqrt32 - ln2)/(sqrt8 - 1) and Wikipedia's 0.902414. The disk baseline is pi/sqrt12 = 0.906899. Wikipedia confirms the conjecture is still unsolved and that Nazarov proved local optimality.
- **Why the community cares:** A famous open problem (Hales is pursuing it through optimal control). Black-box confirmation that nothing beats the smoothed octagon is meaningful evidence.
- **Black-box appeal:** Every u gives a feasible convex body (an elegant transform). The landscape is flat near the disk, and the conjectured answer has corners (bang-bang curvature).
- **Shortlister:** A conjecture open since 1934, with an explicit conjectured extremizer (the smoothed octagon) and ongoing work by Hales and Nazarov. The pi-periodic radius-of-curvature parametrization rho = exp(u) makes every u a feasible closed, convex, centrally symmetric body, so this is a genuinely function-valued problem with d=1, periodic. Recovering the smoothed octagon value from the disk start (0.9069) would interest convex geometers. Not finding anything below it is also evidence for the conjecture.
- **Cost / implementation:** ~10-50 ms; numpy/scipy; about 100 lines for the circumscribed-hexagon computation
- **References:** Hales, On the Reinhardt conjecture, arXiv:1103.4518; https://en.wikipedia.org/wiki/Smoothed_octagon

### 3. Robbins' problem: best memoryless threshold rule for minimizing expected rank  (`math-54`)

- **Subfield:** Probability / optimal stopping
- **Scores:** appeal 8.5, feasibility 7
- **Problem:** Observe iid U(0,1) values X_1..X_n sequentially and stop to minimize the expected absolute rank of the chosen value as n goes to infinity. The optimal value V is open (1.908 <= V <= 2.3266). Memoryless threshold rules (stop at the first X_i <= f(i/n)) give the best simple upper bound, about 2.3266.
- **Decision function:** u:[0,1)->R; threshold function f(t) = exp(u(t))/(n(1-t)) (the natural scaling). The limiting expected rank functional of f is evaluated by numerical integration (Assaf-Samuel-Cahn formula), or by exact finite-n recursion with n about 500. J = expected rank. (d=1, k=1, domain: interval [0,1))
- **Objective:** minimize expected rank
- **Optimum / record:** Wikipedia (fetched) gives bounds 1.908 < V < 2.329 from memoryless rules, and continuous-time bounds up to 2.33183 (Bruss-Swan 2009). The best memoryless threshold value of about 2.3266 (Assaf and Samuel-Cahn 1996 give 2.32659) and Meier-Sogner's 2.32614 could not be re-verified, because the search budget ran out. Cite them from the original papers. Wikipedia rounds the upper bound to 2.329.
- **Why the community cares:** Called the last open simple optimal-stopping problem (Bruss). Improving the threshold-rule value even slightly is publishable.
- **Black-box appeal:** A pure function-valued policy optimization with a well-documented reference value.
- **Shortlister:** Bruss calls it the last open simple optimal-stopping problem. Searching over the threshold function f(t) is exactly how its community attacks it, and the best memoryless value is a precise, documented target. The policy is a 1D function, evaluated by a limiting integral formula or an exact finite-n recursion. This pick also covers theoretical probability and statistics in the shortlist.
- **Cost / implementation:** About 10-100 ms (ODE/integral or recursion); numpy/scipy.integrate; about 40 lines
- **References:** Bruss & Ferguson, Minimizing the expected rank with full information, J. Appl. Prob. 30 (1993); Assaf & Samuel-Cahn, Adv. Appl. Prob. 28 (1996); Meier & Sogner, arXiv:1606.03348

### 4. Sharp 1D Lieb-Thirring constant for the sum of eigenvalues (gamma=1)  (`math-5`)

- **Subfield:** Sharp constants in functional inequalities / spectral theory
- **Scores:** appeal 7.5, feasibility 8
- **Problem:** For Schrodinger operators -d^2/dx^2 + V on R, maximize sum_j |E_j|^gamma / int V_-^{gamma+1/2}. For 1/2<gamma<3/2 the Lieb-Thirring conjecture says a single-bound-state sech^2 potential is optimal. At gamma=1 the conjectured constant is 4/(3 sqrt(3) pi), attained by V = -(3/4)sech^2. A 2026 preprint claims a proof.
- **Decision function:** u:[-L,L]->R (d=1, k=1). V = -softplus(u) <= 0 with Dirichlet truncation at L of about 15. Discretize -d^2/dx^2 + V with second-order finite differences on 2000 points and compute the negative eigenvalues with a sparse eigensolver. J = sum|E_j| / int |V|^{3/2}, maximized. Variants: other gamma, or the 2D version on a disk/box (d=2), which is open with numerical work by Levitt and Frank-Gontier-Lewin. (d=1 (2 for the open 2D variant), k=1, domain: bounded interval (truncation of R))
- **Objective:** maximize sum_j |E_j(V)|^gamma / int |V|^{gamma+1/2}
- **Optimum / record:** I checked the conjectured L_{1,1} = 4/(3*sqrt3*pi) = 0.2450351 by direct calculation. V = -(3/4)sech^2 x has a single eigenvalue -1/4, and int |V|^{3/2} = (3/4)^{3/2}*(pi/2) = 3*sqrt3*pi/16, so the ratio is 4/(3*sqrt3*pi). For comparison, the semiclassical constant is 2/(3*pi) = 0.2122. The claimed 2026 proof (arXiv:2609.10478) is not verified.
- **Why the community cares:** Lieb-Thirring inequalities underpin the stability of matter. The sharp constants are central open problems in mathematical physics, and numerical maximization (Levitt 2014; Frank-Gontier-Lewin 2021) revealed surprises in 2D.
- **Black-box appeal:** A potential-shape optimization with an expensive spectral evaluation and no adjoint. The community uses gradient-based numerics, so a gradient-free success would be informative.
- **Shortlister:** Sharp Lieb-Thirring constants are central open problems in mathematical physics because they underpin stability of matter. Numerical potential optimization (Levitt; Frank-Gontier-Lewin) is how the community generates and tests conjectures. Each evaluation is a cheap tridiagonal eigenproblem, and the 1D gamma = 1 case has an explicit conjectured value. The open 2D variant (d=2) is a natural extension. Merges the Benguria-Loss ovals problem (math-39), the gamma = 3/2 two-bound-state relative, which can serve as a variant.
- **Cost / implementation:** ~10-50 ms (sparse tridiagonal eigensolver); scipy.linalg.eigh_tridiagonal, about 30 lines
- **References:** Frank, Hundertmark, Jex, Nam, The Lieb-Thirring inequality revisited, arXiv:2203.06051; Levitt, J. Spectral Theory 2014

### 5. Ramsey multiplicity of K4 (Erdos' 1/33 conjecture, Thomason counterexample)  (`math-118`)

- **Subfield:** Extremal graph theory / graph limits
- **Scores:** appeal 9, feasibility 6
- **Problem:** Minimize, over 2-colourings of K_n (n to infinity), the density of monochromatic K4. Erdos conjectured the random colouring (1/32) was optimal; Thomason disproved it and the current window is 0.0296 < c4 < 0.030145. In graphon language: minimize t(K4,W)+t(K4,1-W) over symmetric measurable W:[0,1]^2->[0,1].
- **Decision function:** u:[0,1]^2->R, symmetrized u(x,y)+u(y,x), mapped through a sigmoid to W in [0,1]. Evaluate by discretizing W on an m x m step grid (m~64-128) and computing the 4-clique homomorphism density via matrix products. (d=2, k=1, domain: unit square (bounded box))
- **Objective:** min t(K4,W)+t(K4,1-W)
- **Optimum / record:** Bounds: lower 0.0296 (Grzesik-Lee-Lidicky-Volec, flag algebras); upper 0.030145 (Parczyk-Pokutta-Spiegel-Szabo, FoCM 2024); Thomason 1989 first beat 1/33 ~ 0.0303; random colouring gives 1/32 = 0.03125.
- **Why the community cares:** Classic open problem in Ramsey theory; recent upper-bound gains came from heuristic search over constructions, and the extremal-combinatorics community follows such searches closely.
- **Black-box appeal:** A generic function-space optimizer that beats 1/32, or even 1/33, from scratch with no combinatorial insight would get noticed.
- **Shortlister:** It has the highest appeal of all the proposals: beating 1/32 or 1/33 from scratch would be noticed, and the recent upper bounds came from search. It is an alternate only because the records (upper bound 0.030145) need very structured, large constructions, so a 100-500 evaluation budget may fall short.
- **Cost / implementation:** O(m^3) dense matrix products; under 10 ms for m=128; numpy only; about 30 lines
- **References:** ['Thomason, A sharp lower bound? / Ramsey multiplicity counterexample, J. London Math. Soc. 1989', 'Parczyk, Pokutta, Spiegel, Szabo, New Ramsey multiplicity bounds and search heuristics, FoCM 2024, https://arxiv.org/abs/2206.04036', 'Even-Zohar, Linial, A note on the inducibility of 4-vertex graphs / Ramsey multiplicity (upper bound 0.030285)', 'Lovasz, Large Networks and Graph Limits, AMS 2012']

### 6. Standard simplex conjecture (Gaussian noise stability, 3 parts)  (`math-82`)

- **Subfield:** Probability / Gaussian analysis
- **Scores:** appeal 8, feasibility 7
- **Problem:** Partition R^2 (Gaussian measure) into 3 sets of equal measure maximizing noise stability Σ_j P(X∈A_j, Y∈A_j) for ρ-correlated Gaussians. The conjectured optimum is three 120-degree sectors (Isaksson-Mossel). It is proven for small ρ>0 (Heilman) and open in general. It underlies Plurality-is-Stablest and MAX-3-CUT hardness.
- **Decision function:** u:[-1,1]^2->R^3 on a box covering ±4σ in the Gaussian plane (beyond the box, extrapolate by the angle). Soft partition p_j = softmax(β u_j), with a mass-balance correction by per-class offsets. (d=2, k=3, domain: bounded box (Gaussian plane truncated))
- **Objective:** maximize Σ_j E[p_j(X) p_j(Y)] with Y = ρX + sqrt(1-ρ^2)Z, via Gauss-Hermite / Ornstein-Uhlenbeck semigroup on a grid
- **Optimum / record:** Conjectured: 120-degree sectors (closed-form value via bivariate normal orthant probabilities). Two-part version: half-planes (Borell, proven).
- **Why the community cares:** A famous open conjecture linking probability, isoperimetry and hardness of approximation.
- **Black-box appeal:** It is a falsification test. The method should find the propeller and not beat it. For ρ<0 the conjecture is known to fail in some forms (Heilman-Mossel-Neeman), which is interesting to probe.
- **Shortlister:** A famous conjecture linking probability and hardness of approximation, with a natural d=2, k=3 soft-partition casting and a closed-form conjectured value. It works as a falsification test, a good complement if a probability or TCS flavour is wanted.
- **Cost / implementation:** ~10-50 ms (FFT-based Gaussian smoothing); numpy/scipy.ndimage
- **References:** ['Isaksson & Mossel, Maximally stable Gaussian partitions with discrete applications, Israel J. Math. 2012', 'Heilman, Euclidean partitions optimizing noise stability, Electron. J. Probab. 2014', 'Heilman, Mossel, Neeman, Standard simplices and pluralities are not the most noise stable, Israel J. Math. 2016']

### 7. Barnard-Steinerberger minimal autocorrelation constant  (`math-3`)

- **Subfield:** Extremal problems in analysis
- **Scores:** appeal 7.5, feasibility 8
- **Problem:** Find the smallest C such that min_{0<=t<=1} int f(x)f(x+t)dx <= C (int f)^2 for all nonnegative f in L^1(R). Constructions give lower bounds, and Fourier duality gives the upper bound 1/(2(1+theta0)) with theta0 = -min sin(x)/x. The gap is now in the fourth decimal.
- **Decision function:** u:[-L,L]->R with L about 2 (d=1). f = softplus(u), discretized. J = -min_{t in[0,1]} (autocorrelation of f)(t) / (int f)^2. The autocorrelation is computed by FFT and J is minimized. (d=1, k=1, domain: bounded interval (support truncated to [-L,L]))
- **Objective:** maximize min_{t in[0,1]} (f star f)(t) / (int f)^2
- **Optimum / record:** Open. Lower bound (constructions) 0.410378195 (2026), upper bound 0.4107675 (Barnard-Steinerberger 2020), with an unreplayed 0.410767175. Verified on the teorth page 1c.
- **Why the community cares:** Connected to additive combinatorics and Sidon-type questions. The gap is tiny and well documented, so even the third decimal is a meaningful test.
- **Black-box appeal:** Easy to state and the upper bound is known. A black-box method can be judged by how close it gets to 0.4104 within a few hundred evaluations.
- **Shortlister:** An open constant with a tiny documented gap (0.41038 vs 0.41077), a trivial FFT evaluation and a clean 1D casting. It is close in spirit to math-2, so it is an alternate to keep variety.
- **Cost / implementation:** <1 ms; numpy, about 20 lines
- **References:** ['https://teorth.github.io/optimizationproblems/constants/1c.html', 'Barnard & Steinerberger, Three convolution inequalities on the real line with connections to additive combinatorics, J. Number Theory 207 (2020), arXiv:1903.08731', 'Madrid & Ramos, arXiv:2003.06962']

### 8. Second autocorrelation inequality (L2 autoconvolution constant)  (`math-92`)

- **Subfield:** Additive combinatorics / harmonic analysis
- **Scores:** appeal 8, feasibility 7
- **Problem:** Find a nonnegative f that maximizes ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf). The supremum C2 lies in (0.96,1] and is tied to the structure of sets with many additive coincidences.
- **Decision function:** u:[-1,1]->R, with f=softplus(u) or exp(u) on a fine grid (step function). The ratio is scale invariant. (d=1, k=1, domain: [-1/2,1/2] (any interval, by scale invariance))
- **Objective:** maximize ||f*f||_2^2 / (||f*f||_1 * ||f*f||_inf)
- **Optimum / record:** Open. Lower-bound record 0.9610 (AlphaEvolve 2025). 0.9626 is reported by EinsteinArena agents (arXiv 2606.10402; unverified by me). Jaech & Joseph 2025 had 0.94136. Upper bound 1.
- **Why the community cares:** A sharp-constant problem studied by Martin–O'Bryant and Matolcsi–Vinuesa. Recent record chases by several groups make it a de facto benchmark.
- **Black-box appeal:** A step-function optimization with a nonsmooth max in the denominator, in the regime where generic methods are now competitive.
- **Shortlister:** An active record-chase benchmark (0.9610 and up). It is in the same family as math-2 and math-3, and the latest records need verification.
- **Cost / implementation:** <1 ms; numpy FFT, trivial
- **References:** ['https://arxiv.org/abs/2508.02803 (Jaech & Joseph 2025)', 'https://arxiv.org/pdf/2606.10402', 'https://arxiv.org/abs/2511.23473 (ThetaEvolve)', "Martin & O'Bryant, The supremum of autoconvolutions, with applications to additive number theory, Illinois J. Math 2009"]

### 9. Fourier +1 sign uncertainty principle (Bourgain–Clozel–Kahane), d=1  (`math-94`)

- **Subfield:** Harmonic analysis
- **Scores:** appeal 8, feasibility 7
- **Problem:** Let f be even and real with f(0)<=0, f̂(0)<=0, and f and f̂ eventually nonnegative. Let A(f) be the last sign change of f. Minimize A(f)A(f̂). The sharp constant A+(1) is unknown; only d=12 is solved, by Cohn–Gonçalves.
- **Decision function:** u:[0,1]->R gives a radial profile on [0,R]. Project it onto even Hermite functions with Fourier eigenvalue +1 (H_{4j}e^{-πx²}), so f̂=f and the product becomes A(f)^2. Enforce f(0)=0 by subtracting a multiple of H_0. A(f) is found by root-finding on a fine grid. (d=1, k=1, domain: [0,R] radial half-line, truncated)
- **Objective:** minimize A(f)^2 (the largest sign change of f)
- **Optimum / record:** Open. Upper bound 0.30349 (teorth row 93, recent). Earlier 0.3523 (Gonçalves–Oliveira e Silva–Steinerberger 2017) and 0.3521 (AlphaEvolve). Lower bound 0.2025 (GOS 2017).
- **Why the community cares:** An active topic linked to sphere packing via Cohn–Elkies (Gonçalves, Cohn, Ramos, Steinerberger). Improved upper bounds are published results.
- **Black-box appeal:** The objective is a discontinuous root location. The function-space parametrization is natural (Hermite eigenbasis), and the target is concrete.
- **Shortlister:** An open sharp constant linked to the Cohn-Elkies and sphere-packing line of work. The +1 Hermite eigenspace casting is elegant, but the normalization of the recent record must be confirmed.
- **Cost / implementation:** ~1 ms; numpy/scipy Hermite functions
- **References:** ['https://arxiv.org/abs/1602.03366 (Gonçalves, Oliveira e Silva, Steinerberger, Hermite polynomials, linear flows and sign uncertainty)', 'https://arxiv.org/abs/2003.10771 (Cohn & Gonçalves, An optimal uncertainty principle in twelve dimensions)', 'https://teorth.github.io/optimizationproblems/']

### 10. Mahler volume product for non-symmetric 3D convex bodies  (`math-98`)

- **Subfield:** Convex geometry / functional analysis
- **Scores:** appeal 8, feasibility 7
- **Problem:** Minimize vol(K)·vol(K°) over 3D convex bodies, with the polar taken at the Santalo point. The conjectured minimizer is the simplex. The symmetric 3D case was proved by Iriyeh–Shibata (2020); the general 3D case is open.
- **Decision function:** u:S^2->R gives the radial function r=exp(u), and K = convex hull of {r(x)x} on a spherical grid, so it is always convex. The polar volume is (1/3)∫h_K^{-3}dσ after translating to the Santalo point (inner convex minimization). (d=2, k=1, domain: sphere S^2)
- **Objective:** minimize vol(K)vol((K-s)°) over K, with min over the center s inside
- **Optimum / record:** Conjectured 4^4/(3!)^2 = 64/9 ≈ 7.111 (simplex). Symmetric case 4^3/3! ≈ 10.667 (cube/octahedron, proved). Ball: (4π/3)^2 ≈ 17.55.
- **Why the community cares:** One of the central open problems in convex geometry (Mahler 1939). Many local results (Nazarov–Petrov–Ryabogin–Zvavitch) show the extremizers are polytopes.
- **Black-box appeal:** The minimizer is a polytope, i.e. very non-smooth in function space. Feasibility holds by construction.
- **Shortlister:** A central open problem in convex geometry with an exact conjectured value (64/9) and feasibility by construction (convex hull). The Santalo-point inner minimization and polytope extremizers make it harder.
- **Cost / implementation:** ~10-100 ms; scipy.spatial.ConvexHull plus a small convex inner minimization
- **References:** ["Iriyeh & Shibata, Symmetric Mahler's conjecture for the volume product in the 3-dimensional case, Duke Math J. 2020", 'Tao blog, Open question: the Mahler conjecture on convex bodies (2007)', 'https://teorth.github.io/optimizationproblems/ (row 25)']

## Physics

### 1. Capacitance of the unit cube via Thomson's principle  (`physics-97`)

- **Subfield:** Electrostatics
- **Scores:** appeal 8, feasibility 9
- **Problem:** The capacitance of a unit cube has no closed form. Computing it has been a long-running precision race involving Maxwell, random walks and boundary elements. Thomson's principle says the equilibrium surface charge minimizes electrostatic energy, so any trial charge density gives a rigorous lower bound on C.
- **Decision function:** u: [-1,1]^2 -> R defines the charge density on one face, sigma = exp(u), symmetrized under the D4 group. Cube symmetry copies it to all 6 faces, and the total charge is normalized to 1. Corner and edge singularities are captured because u is free near the boundary. (d=2, k=1, domain: square face)
- **Objective:** Minimize W = (1/2) sigma^T A sigma with A the precomputed panel Coulomb matrix (6 x 40 x 40 panels, singular self-terms analytic). This gives C_lower = 1/(2W) in units 4*pi*eps0*a.
- **Optimum / record:** VERIFIED from the Helsing & Perfekt PDF (arXiv 1203.5997), Table 1: C = 0.66067815409957 in units of 4*pi*eps0*(side length), relative error about 1e-13. The 'previous result' it cites is Hwang-Mascagni's 0.66067813. CORRECTION: the proposal's claim of 'verified via arXiv 2505.13148' is wrong. That paper gives a coarse BEM value of 73.519014 pF for a 1 m cube, about 0.66076 in these units, which is only good to 4 digits. Use the Helsing-Perfekt value as ground truth.
- **Why the community cares:** This is a famous unsolved-in-closed-form constant (Feynman mentions cube capacitance). The variational bound gives a certified lower estimate.
- **Black-box appeal:** Every candidate is a rigorous bound, and the record is known to 8 digits, so it is a clear yardstick.
- **Shortlister:** The cube capacitance has no closed form and has drawn a long precision race (Maxwell, random walks, boundary elements, Helsing-Perfekt). By Thomson's principle, every admissible face charge density sigma = exp(u(x,y)) gives a certified lower bound on C, so a black-box result has a clear meaning in electrostatics. Cast: d=2, k=1, a D4-symmetrized density on one face copied to all six faces. Each evaluation is a few ms (one quadratic form with a precomputed, singularity-corrected kernel matrix). It is simple to state, but not trivial: the edge and corner singularities must be resolved to get past about 4 digits.
- **Cost / implementation:** ~5 ms after one-time matrix assembly (~10 s); numpy, half a day
- **References:** Helsing & Perfekt, 'The spectra of harmonic layer potential operators on domains with rotationally symmetric conical points', J. Math. Pures Appl. (2013), arXiv:1203.5997; also Hwang & Mascagni, J. Appl. Phys. 95 (2004) 3798

### 2. Newton's problem of minimal resistance (non-radial bodies)  (`physics-59`)

- **Subfield:** Classical mechanics / hypersonic aerodynamics
- **Scores:** appeal 9, feasibility 7
- **Problem:** Newton (1687) asked for the shape of the front of a body that meets the least resistance moving through a rarefied medium. In the modern form, find a concave height function on the unit disk, bounded by M, that minimizes the integral of 1/(1+|grad u|^2). Brock, Ferone and Kawohl (1996) showed that Newton's radial solution is NOT optimal among convex bodies. The true optimum is unknown, and the best known shapes are numerical non-radial bodies.
- **Decision function:** u: unit disk (parametrize as [-1,1]^2 and restrict, or polar [0,1] x periodic angle) -> R, k=1. Feasibility: clip to [0,M], then take the upper concave envelope (convex hull of graph points via scipy.spatial.ConvexHull on a grid), giving a concave profile of height <= M. (d=2, k=1, domain: disk (polar box with periodic angle))
- **Objective:** Minimize the resistance F(u)=∫_disk dx/(1+|∇u|^2), computed by finite differences on the concave envelope.
- **Optimum / record:** VERIFIED from arXiv 2511.09177 (Wachsmuth 2025). Values are the unnormalized J over the unit disk, which has area pi. Best known: M=0.7: 1.545460647; M=0.9: 1.2619873; M=1.0: 1.1377293; M=1.5: 0.699881606. The earlier Lokutsievskiy-Wachsmuth-Zelikin structured k=3 value at M=1 is 1.1377294. I computed Newton's radial optimum in the same normalization (my own computation, not a source value): M=0.7: 1.56850, M=0.9: 1.29400, M=1.0: 1.17752, M=1.5: 0.75259. The non-radial records are therefore about 3-7% below the radial baseline, which gives a meaningful gap to measure.
- **Why the community cares:** One of the oldest problems in the calculus of variations, and the true optimum is still open. The nonconvex concavity constraint defeats standard solvers, and new numerical records are publishable (e.g. arXiv 2511.09177, 2025).
- **Black-box appeal:** A generic function-space optimizer beating or matching non-radial records with no use of the convexity structure would be striking. Prior record-holders used dedicated convex-hull methods.
- **Shortlister:** Newton posed this in 1687, and it is one of the oldest problems in the calculus of variations. Brock-Ferone-Kawohl (1996) showed Newton's radial body is not optimal among convex bodies, and the global minimizer is still unknown, so new numerical values are still published (Wachsmuth, Nov 2025). Cast: u on the unit disk (polar box, periodic angle), d=2, k=1. Feasibility comes from clipping to [0,M] and taking the concave envelope. Each evaluation is about 10-50 ms. The objective is J(u) = integral over the disk of 1/(1+|grad u|^2). The radial-to-non-radial symmetry breaking is exactly what this community would want a generic method to find.
- **Cost / implementation:** ~10-50 ms (convex hull on a 64x64 grid plus quadrature); numpy/scipy only; ~80 lines
- **References:** Wachsmuth, 'Newton's problem of least resistance: numerical solutions' (2025), arXiv:2511.09177; Lachand-Robert & Oudet, SIAM J. Optim. 16 (2005) 368; Brock, Ferone & Kawohl, Calc. Var. PDE 4 (1996) 593

### 3. Potential shape maximizing the intrinsic first hyperpolarizability (Kuzyk limit)  (`physics-93`)

- **Subfield:** Quantum mechanics / nonlinear optics
- **Scores:** appeal 8, feasibility 8
- **Problem:** Kuzyk derived a fundamental quantum limit on the first hyperpolarizability beta of any molecule. Optimizing 1D potentials V(x) to maximize the intrinsic hyperpolarizability beta_int = beta/beta_max consistently stalls near 0.71, a ceiling that motivated a long series of papers on whether the limit is attainable.
- **Decision function:** u: [-1,1] -> R is the potential V(x) on a box of size L, with a smoothness prior from u's representation. The single-electron Schrödinger equation is solved on a 400-point finite-difference grid, the lowest ~20 states are kept, and the sum-over-states expression gives beta. beta_int is scale-invariant, so no normalization is needed. (d=1, k=1, domain: [-1,1] (box with hard walls))
- **Objective:** Maximize beta_int = beta / (3^{1/4} (e hbar / sqrt(m))^3 N^{3/2} / E10^{7/2}).
- **Optimum / record:** VERIFIED (arXiv 0704.1687 abstract): 'a broad range of potentials yield the same intrinsic hyperpolarizability ceiling of 0.709'. physics/0605187 reports optimized potentials 'within 30% of the fundamental limit'. Reference value: beta_int = 0.709. The truncation must use enough states, because few-state sum-over-states models can overestimate beta_int.
- **Why the community cares:** This connects quantum sum rules to molecular design for electro-optics. The '0.709 ceiling' is a well-known puzzle in the nonlinear-optics community.
- **Black-box appeal:** Published work used Monte Carlo or simplex searches over potentials. A principled function-space method reproducing or beating 0.709 would be noticed immediately.
- **Shortlister:** Kuzyk's sum-rule limit on beta, and the puzzling fact that numerically optimized 1D potentials all stall near beta_int ~ 0.71 (about 30% below the bound), is a well-known open question in nonlinear optics. A generic function-space optimizer reproducing or beating the ceiling would be noticed right away. Cast: V(x) on [-1,1], d=1, k=1. Evaluation is a 1D finite-difference Schrodinger eigenproblem plus a sum-over-states (about 10 ms). The objective is scale-invariant, so no normalization is needed. It is easy to implement, but the landscape is known to be flat and multimodal.
- **Cost / implementation:** ~10 ms (scipy eigh_tridiagonal); numpy/scipy, a few hours
- **References:** Zhou, Szymanski, Watkins, Kuzyk et al., Opt. Express 14 (2006), arXiv:physics/0605187; Zhou, Kuzyk, Watkins, arXiv:0704.1687 (2007)

### 4. Ceviche photonic inverse-design challenges (bend, mode converter, splitter, WDM)  (`physics-47+48`)

- **Subfield:** Integrated photonics / electromagnetism
- **Scores:** appeal 8, feasibility 8
- **Problem:** Google's ceviche_challenges suite defines four 2D integrated-photonics components (waveguide bend, mode converter, beam splitter, wavelength demultiplexer). Each specifies a design region, target transmissions and fabrication constraints. invrs-gym wraps them with a public leaderboard.
- **Decision function:** u: design region (e.g. 1.6x1.6 um for the bend; 6.4x6.4 um for the WDM) -> R; density rho = sigmoid(beta*u) after a Gaussian filter, mapped to permittivity between cladding and silicon. (d=2, k=1, domain: rectangular box)
- **Objective:** Maximise the challenge's eval metric (transmission into target ports within upper/lower bounds at specified wavelengths), via ceviche FDFD.
- **Optimum / record:** PARTIALLY VERIFIED from arXiv 2410.24132 (invrs-gym). Ceviche: the eval_metric is the minimum normalized margin of all transmissions to their target bounds, and it is positive when every spec is met. The paper tabulates no numeric leaderboard values; those must be read from the leaderboard. Reported step times on an RTX 4090 GPU: lightweight 0.29-0.51 s; standard 5.4-44.6 s, with WDM the slowest. CPU will be slower, so use the lightweight versions. Metagrating: reference-device efficiencies (FMMAX RCWA in the gym) are 0.956, 0.935, 0.947, 0.913 and 0.828. Reticolo RCWA gives 0.957, 0.933, 0.966, 0.933 and 0.841. Gym step time is 0.31 s, including the gradient.
- **Why the community cares:** These are the de-facto benchmark of the photonic inverse-design community (used in SurCo, hypersphere optimisation and other ML papers).
- **Black-box appeal:** Gradient/adjoint methods dominate; a competitive black-box result would interest both photonics and ML communities.
- **Shortlister:** This merges the ceviche challenges with the metagrating benchmark (physics-48). Together they are the photonic inverse-design community's de-facto standard suite, with a public leaderboard (invrs-gym), and they were built to compare optimizers. Adjoint gradients dominate this field, so a competitive gradient-free function-space result would interest both photonics and ML. Cast: a density field u on the 2D design region (d=2, k=1, periodic for the metagrating), density = sigmoid(beta*filter(u)). Use the 'lightweight' ceviche variants or the metagrating so that evaluations stay near or under the time limit.
- **Cost / implementation:** About 0.1-2 s per FDFD solve (lightweight versions are faster).; pip install ceviche_challenges / invrs-gym; hours.
- **References:** Schubert et al., 'invrs-gym: a toolkit for nanophotonic inverse design research', arXiv:2410.24132; Schubert et al., ACS Photonics 9 (2022) 2327 (ceviche challenges); Chen et al., JOSA B (2024) (metagrating reference devices)

### 5. Optimal stroke of Purcell's three-link swimmer  (`physics-17`)

- **Subfield:** Fluid dynamics / biophysics (low-Reynolds locomotion)
- **Scores:** appeal 7, feasibility 8
- **Problem:** Choose the periodic joint-angle cycle of Purcell's three-link swimmer to maximize net displacement per cycle or Lighthill efficiency using resistive-force theory. Tam & Hosoi (PRL 2007) published optimal strokes; Raz & Avron found better large strokes.
- **Decision function:** u: periodic [0,1) -> R^2, joint angles (θ1,θ2) bounded via π·tanh(u). (d=1 (periodic), k=2, domain: periodic interval)
- **Objective:** Maximize Lighthill efficiency (or displacement) over one stroke; resistive-force theory linear solve per time step.
- **Optimum / record:** NOT NUMERICALLY VERIFIED. The arXiv 0706.3906 abstract confirms only that Raz & Avron 'find better stroke patterns' than Tam-Hosoi for large enough aspect ratio, with no numbers in the abstract. Recommended reference: re-implement the Tam-Hosoi optimal strokes in the same RFT model and report their displacement and efficiency as the baseline. The unverified efficiency factor 1.53x is attributed to Raz-Avron and should be checked against the full comment before use.
- **Why the community cares:** Purcell's 'Life at low Reynolds number' swimmer is iconic; optimal gaits are a debated topic.
- **Black-box appeal:** Published disagreement on global optima - a fair arena for a global black-box method.
- **Shortlister:** Purcell's 'Life at low Reynolds number' swimmer is iconic in biofluid dynamics. Its optimal gait is a published, debated question: Tam & Hosoi (PRL 2007) gave optimal strokes, and Raz & Avron then reported better strokes for slender links. Cast: a periodic 1D time to two joint angles (d=1 periodic, k=2), bounded by pi*tanh(u). Resistive-force theory gives the displacement or Lighthill efficiency per cycle in about 5 ms. This adds a biophysics and fluids problem to the set. The three-sphere swimmer (physics-76) is an easy companion instance using the same code.
- **Cost / implementation:** ~5 ms; numpy RFT; ~80 lines
- **References:** Tam & Hosoi, 'Optimal stroke patterns for Purcell's three-link swimmer', PRL 98 (2007) 068105; Raz & Avron, comment, arXiv:0706.3906; Purcell, Am. J. Phys. 45 (1977) 3

### 6. ConStellaration stellarator plasma-boundary benchmarks  (`physics-35`)

- **Subfield:** Plasma physics / magnetic confinement fusion
- **Scores:** appeal 9, feasibility 6
- **Problem:** Proxima Fusion's 2025 ConStellaration benchmark (NeurIPS 2025 datasets track) defines three stellarator boundary optimization problems with public evaluation code and a leaderboard. The problems are: a geometric problem (e.g. minimise max elongation at fixed aspect ratio and triangularity), a simple-to-build quasi-isodynamic (QI) stellarator, and a multi-objective MHD-stable QI design.
- **Decision function:** u: [0,2pi)^2 -> R^2 gives (R(theta,phi), Z(theta,phi)) of the toroidal boundary as perturbations of a reference torus. It is projected onto stellarator-symmetric Fourier modes with n_fp field periods, which ConStellaration uses as decision variables. (d=2 (both periodic), k=2, domain: torus (periodic in both inputs))
- **Objective:** As defined in the benchmark: e.g. Problem 1 minimises max elongation subject to aspect ratio, average triangularity and edge rotational transform constraints. Feasibility scoring is handled by the provided evaluator (VMEC++ equilibrium).
- **Optimum / record:** Baselines (augmented Lagrangian + gradient-free evolution strategies) and a public Hugging Face leaderboard. The paper notes the baselines have already been beaten. Numbers are on the leaderboard (not copied here).
- **Why the community cares:** It is the fusion community's first open optimisation benchmark, explicitly created to attract outside optimisation/ML researchers.
- **Black-box appeal:** The equilibrium solver is a non-differentiable black box. The community's own baselines are gradient-free, so a function-space black-box optimizer is a direct comparison.
- **Shortlister:** This is the fusion community's open benchmark that explicitly invites outside optimizers, so its appeal is highest. It is an alternate rather than a pick because I verified (arXiv 2506.19583) that the baselines used 18-34 h on 96 vCPUs and VMEC++ evaluations are costly, while scores are Geometric 0.969, Simple-to-build 0.431 and MHD-stable hypervolume 130.0. A 100-500 evaluation budget would be badly mismatched.
- **Cost / implementation:** About 1-10 s per VMEC++ evaluation (geometric problem is ms).; pip install constellaration (includes VMEC++); 1-2 days to wrap.
- **References:** ['ConStellaration paper: https://arxiv.org/abs/2506.19583', 'NeurIPS 2025 poster: https://neurips.cc/virtual/2025/loc/san-diego/poster/121685']

### 7. Common apparent horizon of two black holes (Brill-Lindquist)  (`physics-82`)

- **Subfield:** General relativity / numerical relativity
- **Scores:** appeal 7, feasibility 8
- **Problem:** For time-symmetric Brill-Lindquist data of two equal-mass black holes, an apparent horizon is a minimal surface in the conformally flat 3-metric ψ^4 δ. Find the outermost closed surface enclosing both punctures that is a minimal surface, i.e. a common horizon. It exists only when the separation is below a critical value of about 1.532M.
- **Decision function:** u: θ∈[0,π] (axisymmetric, d=1) or (θ, periodic φ) (d=2) -> R, surface r(θ,φ)=exp(u) about the centre of mass. The star-shaped representation encloses both punctures by construction if r > distance to the punctures (penalty otherwise). (d=1 (axisymmetric) or 2, k=1, domain: interval or sphere (θ x periodic φ))
- **Objective:** Minimize the physical area A=∫ψ^4 dA_flat among surfaces enclosing both punctures (for time-symmetric data, the outermost stable minimal surface is the apparent horizon); alternatively minimize ∫Θ^2 dA for the expansion Θ.
- **Optimum / record:** Critical separation d_crit=1.5323948 (multigrid finder, arXiv 2404.16511), and common horizon area A=196.417 at d=1.532 (spectral finder, gr-qc/0702038, matching Thornburg to 0.005%) in that paper's mass units.
- **Why the community cares:** Horizon finding is a core numerical relativity task, and this is its standard test bed (Thornburg; Alcubierre et al.; BHaHAHA 2025).
- **Black-box appeal:** Horizon finders use dedicated Newton/flow methods. Finding the horizon by a general black-box function optimizer and reproducing d_crit near the bifurcation would interest relativists.
- **Shortlister:** It is a standard numerical-relativity test with a cheap axisymmetric 1D cast, solved as area minimization over star-shaped surfaces. The critical separation of about 1.532M was not re-verified here.
- **Cost / implementation:** ~1-10 ms (surface quadrature); numpy; ~60 lines
- **References:** ['Brill & Lindquist, Phys. Rev. 131 (1963) 471', 'https://arxiv.org/pdf/2404.16511', 'https://arxiv.org/pdf/gr-qc/0702038', 'Thornburg, Living Rev. Relativ. 10 (2007) 3', 'https://arxiv.org/pdf/gr-qc/9809004']

### 8. Maximal photonic band gap in 2D photonic crystals  (`physics-46`)

- **Subfield:** Optics / photonics
- **Scores:** appeal 8, feasibility 7
- **Problem:** Find the periodic dielectric distribution in a 2D unit cell (two materials, e.g. eps=11.4 and 1) that maximises the relative gap between bands n and n+1 for TM, TE or both polarisations. Sigmund & Hougaard (PRL 2008) conjectured geometric rules for optimal crystals; Men et al. (2010) and later work give record gaps.
- **Decision function:** u: periodic unit cell -> R; permittivity eps(x)=eps_low + (eps_high-eps_low)*sigmoid(beta*u(x)) (projection to near-binary). Lattice symmetry (square or triangular) is fixed. (d=2 (both periodic), k=1, domain: periodic unit cell)
- **Objective:** Maximise gap-to-midgap ratio (omega_{n+1,min}-omega_{n,max})/omega_mid over the irreducible Brillouin zone boundary.
- **Optimum / record:** Reference: triangular rods for TM, honeycomb for TE; complete-gap records about 52% (TE, triangular) quoted in follow-up literature; exact TM/complete gap records for eps=11.4 in Men, Nguyen, Freund, Parrilo, Peraire, Opt. Express 18 (2010). Numbers from memory/abstracts; verify.
- **Why the community cares:** The band-gap maximisation problem is the classic inverse problem of photonics, and the conjectures on optimal geometry are still being refined (Itin 2024, optimal toric packings).
- **Black-box appeal:** Highly non-convex with discrete topology changes; well-known record tables to compare against.
- **Shortlister:** This is the classic inverse problem of photonics, with geometric conjectures (Sigmund-Hougaard) and record gaps. It overlaps the photonics pick, and the record values still need checking.
- **Cost / implementation:** About 0.1-1 s (plane-wave expansion with ~200 plane waves at ~30 k-points).; numpy (own PWE) or MPB via meep's python interface; 1-2 days.
- **References:** ['Sigmund & Hougaard, Geometric properties of optimal photonic crystals, PRL 100, 153904 (2008)', 'Men et al., Bandgap optimization of two-dimensional photonic crystals using semidefinite programming and subspace methods, J. Comput. Phys. 229 (2010)', 'Itin, Optimal toric packings: https://arxiv.org/abs/2410.17424']

### 9. Optimal pupil apodization for exoplanet coronagraphy  (`physics-52`)

- **Subfield:** Astronomical optics / astrophysics
- **Scores:** appeal 7, feasibility 8
- **Problem:** Choose a circularly symmetric pupil transmission A(r) in [0,1] to maximise throughput while making the point-spread function at least 10^-10 times darker than the core in an annulus between inner and outer working angles (e.g. 4-60 lambda/D). Vanderbei, Spergel & Kasdin (2003) solved it as a linear program and found bang-bang (0/1) optima.
- **Decision function:** u: [0,1] -> R; A(r) = sigmoid(u(r)) in [0,1]. (d=1 (2 for non-symmetric shaped pupils), k=1, domain: interval (or disk))
- **Objective:** Maximise integral of A(r) r dr (throughput) subject to |PSF(rho)|/|PSF(0)| <= 1e-5 (amplitude) for rho in the dark zone, PSF from the Hankel transform; penalty or Lagrangian for constraints.
- **Optimum / record:** The LP solution is the exact global optimum for each (IWA, OWA, contrast); values are in Vanderbei, Spergel & Kasdin, ApJ 590 (2003), astro-ph/0305045 (numbers not retrieved).
- **Why the community cares:** Direct imaging of Earth-like exoplanets (HWO, Roman Coronagraph) depends on exactly these designs.
- **Black-box appeal:** Constraint of extreme dynamic range (1e-10) on a function defined over a disk; there is an exact LP optimum, so the black-box gap is measurable.
- **Shortlister:** It is relevant to exoplanet imaging. Since linprog gives the exact LP optimum, the gap from the black-box result can be measured precisely. Its weakness is that the problem is convex and LP-solvable.
- **Cost / implementation:** Milliseconds (Hankel transform by quadrature).; numpy/scipy; hours. scipy.optimize.linprog gives the exact reference.
- **References:** ['Vanderbei, Spergel, Kasdin, Circularly symmetric apodization via star-shaped masks, ApJ 599 (2003): https://arxiv.org/abs/astro-ph/0305045', 'Vanderbei, Spergel, Kasdin, Spiderweb masks for high-contrast imaging, ApJ 590 (2003): https://arxiv.org/abs/astro-ph/0303049', 'Kasdin, Vanderbei, Littman, Spergel, Optimal one-dimensional apodizations and shaped pupils (2004): https://arxiv.org/abs/astro-ph/0404388']

### 10. False-vacuum decay: bounce action of a Coleman bubble (single- and two-field)  (`physics-115`)

- **Subfield:** Cosmology / particle physics (phase transitions)
- **Scores:** appeal 7, feasibility 7
- **Problem:** The decay rate of a metastable vacuum is set by the Euclidean action of the O(4)/O(3)-symmetric bounce. The bounce is a saddle of the action, but Coleman-Glaser-Martin showed it comes from a genuine constrained minimum: minimize kinetic term T subject to V=0, or equivalently minimize a scale-free ratio. Codes such as CosmoTransitions, AnyBubble, BubbleProfiler, SimpleBounce and FindBounce are compared on standard benchmark potentials.
- **Decision function:** u(r): radial field profile phi(r) on r in [0,R] (k=1), or k=2 for a two-field potential. Map r to [-1,1]. Boundary conditions (phi'(0)=0, phi(R)=false vacuum) are imposed by construction. The scale-invariant CGM functional removes the saddle structure. (d=1, k=1-2, domain: bounded interval (radius))
- **Objective:** Minimize the CGM reduced functional T^{d/(d-2)}/(-V) (or equivalently T at fixed V), which gives S_E of the bounce.
- **Optimum / record:** Reference actions for benchmark potentials (e.g. the SimpleBounce/CosmoTransitions test models). The codes agree to about 1%, so a strong baseline exists.
- **Why the community cares:** Bounce actions set nucleation temperatures and gravitational-wave spectra from first-order phase transitions. Robust solvers are an active topic: several packages were published from 2012 to 2021.
- **Black-box appeal:** Physicists normally use shooting or path deformation, which rely on the ODE structure. Matching ~1% using only action values would be notable.
- **Shortlister:** Several competing packages (CosmoTransitions, SimpleBounce, BubbleProfiler, FindBounce) are benchmarked on standard potentials. The CGM reformulation turns the bounce into a true minimum. Each evaluation is cheap 1D quadrature.
- **Cost / implementation:** 1D quadrature, well under 1 ms; numpy only, about 50 lines. CosmoTransitions (pip) gives reference values.
- **References:** ['Coleman, PRD 15, 2929 (1977)', 'Coleman, Glaser, Martin, Commun. Math. Phys. 58, 211 (1978)', 'Wainwright, CosmoTransitions, Comput. Phys. Commun. 183, 2006 (2012)', 'Sato, SimpleBounce, arXiv:1908.10868 https://arxiv.org/abs/1908.10868', 'Athron et al., BubbleProfiler, arXiv:1901.03714 https://arxiv.org/abs/1901.03714', 'Bardsley, OptiBounce, arXiv:2103.01985 https://arxiv.org/abs/2103.01985']

## Engineering

### 1. MBB beam minimum-compliance topology optimization (top88 benchmark)  (`engineering-32`)

- **Subfield:** Structural / topology optimization
- **Scores:** appeal 8, feasibility 8
- **Problem:** Distribute a fixed volume fraction of material in a 2D design domain (half MBB beam, 3:1 aspect) to minimize compliance under a point load, using the SIMP material model and a density filter. This is the canonical test case of the topology optimization community (Sigmund 99-line, Andreassen et al. 88-line codes).
- **Decision function:** u: [-1,1]^2 -> R (k=1) evaluated on the FE grid (e.g. 60x20 or 90x30). Density rho = projection of sigmoid(u) onto the volume constraint: rho = clip(sigmoid(u + tau),rho_min,1) with tau found by bisection so mean(rho)=volfrac; apply standard density filter (r=1.5 elements) and SIMP p=3. (d=2, k=1, domain: bounded box (rectangle 3:1 mapped to [-1,1]^2))
- **Objective:** Compliance c = F^T U(rho) of the linear-elastic FE solve (minimize).
- **Optimum / record:** There is no exact optimum. The baseline comes from the gradient-based OC method in top88. I ported top88 to Python and ran it for 60x20, volfrac=0.5, penal=3, rmin=1.5. With the sensitivity filter (ft=1) the compliance is 203.19 after 94 OC iterations. With the density filter (ft=2, the variant this casting uses) it is 218.80 after 127 iterations. The proposal said about 2.0e2 from memory, so the reference should be stated per filter. I could not check these against the paper's own figure because the web-search budget was used up, so the baseline comes from my port and needs one cross-check against the MATLAB top88 output before publication.
- **Why the community cares:** Most widely used benchmark in structural optimization; non-gradient topology optimization is a long-running debate (Sigmund 2011, 'On the usefulness of non-gradient approaches in topology optimization'), so a function-space black-box method that gets within a few percent of OC in a few hundred evaluations would be directly relevant to that debate.
- **Black-box appeal:** Sigmund argued that black-box methods are hopeless for topology optimization at realistic resolutions; a credible answer at 100-500 evaluations would be noticed.
- **Shortlister:** This is the canonical benchmark of structural topology optimization. The density is naturally a function on a 2D rectangle (d=2, k=1), and one scipy sparse FE solve takes milliseconds. It speaks directly to the long-running debate on whether non-gradient methods are useful for topology optimization (Sigmund 2011), so being within a few percent of OC at 100-500 evaluations is a result that community would read.
- **Cost / implementation:** Sparse FE solve 60x20 to 120x40 grid: 5-50 ms with scipy.sparse.; numpy/scipy, port of top88 (~100 lines); a few hours.
- **References:** Andreassen, Clausen, Schevenels, Lazarov & Sigmund (2011), Efficient topology optimization in MATLAB using 88 lines of code, Struct. Multidisc. Optim. 43:1-16, doi:10.1007/s00158-010-0594-7. Context: Sigmund (2011), On the usefulness of non-gradient approaches in topology optimization, SMO 43:589-596.

### 2. Metagrating beam deflector (invrs-gym / Fan group benchmark)  (`engineering-17`)

- **Subfield:** Photonics / metasurfaces
- **Scores:** appeal 8, feasibility 7
- **Problem:** Design the silicon pattern within a periodic unit cell of a metagrating so that normally incident 1050 nm light is deflected into the +1 diffraction order at 50 degrees with maximum efficiency. A benchmark from Fan group (Sell et al. 2017, Jiang & Fan) and invrs-gym.
- **Decision function:** u(x,y): periodic in both x and y (unit cell 0.525 x 1.37 um) -> R; density rho = sigmoid(beta*filter(u)); permittivity between air and silicon; 1D variant: u(x) periodic only (pattern extruded in y). Evaluated by RCWA (FMMAX or grcwa). (d=2 (periodic x periodic) or 1 (periodic), k=1, domain: periodic torus (unit cell))
- **Objective:** Maximize polarization-averaged (or TM) diffraction efficiency into the (+1,0) order.
- **Optimum / record:** Confirmed against arXiv:2410.24132 (HTML version, Table 1, Appendix B). Spec: 1050 nm, TM, normal incidence from SiO2, 325 nm patterned Si layer, unit cell 0.525 x 1.37 um, target the (+1,0) order at 50 degrees. FMMAX efficiencies of the five reference devices: 0.956, 0.935, 0.947, 0.913, 0.828. The original Reticolo values from Fan-group work are 0.957, 0.933, 0.966, 0.933, 0.841. Target to beat: about 0.956 (FMMAX).
- **Why the community cares:** Freeform metagratings are a canonical nanophotonics inverse-design problem with published reference devices.
- **Black-box appeal:** Naturally periodic function domain; known record efficiencies; RCWA is fast at low Fourier order.
- **Shortlister:** Freeform metagratings are a flagship problem of nanophotonic inverse design, with published reference devices checked in independent solvers. The unit-cell pattern is literally a function on a torus: d=2 periodic, or d=1 for the extruded variant, with k=1. An RCWA evaluation in FMMAX/invrs-gym takes well under a second. A gradient-free method reaching about 0.95 deflection efficiency would interest a community that relies almost entirely on adjoints.
- **Cost / implementation:** RCWA ~0.1-1 s.; pip install invrs-gym (FMMAX, JAX) or grcwa; ~30 lines.
- **References:** Schubert & Hammond (2024), invrs-gym: a toolkit for nanophotonic inverse design research, arXiv:2410.24132 (pip install invrs-gym). Reference devices from Fan-group metagrating work (Sell et al., Nano Lett. 17, 2017; Jiang & Fan, Nano Lett. 19, 2019).

### 3. Hang glider range maximization (COPS / Bulirsch et al.)  (`engineering-38`)

- **Subfield:** Aerospace / flight trajectory optimization
- **Scores:** appeal 7, feasibility 8
- **Problem:** Choose the lift coefficient history of a hang glider flying through a thermal updraft to maximize horizontal range at a fixed final altitude. Introduced by Bulirsch, Nerz, Pesch and von Stryk (1993) and part of COPS; known to be very hard for direct methods due to sensitivity to the thermal.
- **Decision function:** u: [-1,1] -> R (k=1), normalized time; lift coefficient CL(t)=CLmax*sigmoid(u(t)); final time tf as an additional scalar parameter or determined by the terminal altitude condition (stop when y=900 m reached, penalize mismatch of final velocities). (d=1, k=1, domain: interval [-1,1] (normalized time))
- **Objective:** Final range x(tf) (maximize) subject to terminal conditions via penalty.
- **Optimum / record:** Confirmed on the MAPTOR hang-glider example page: literature optimum x(tf) = 1248.26 m at tf = 98.47 s. Boundary conditions: x(0)=0, y(0)=1000 m, y(tf)=900 m, vx = 13.2275675 m/s and vy = -1.28750052 m/s at both ends, 0 <= CL <= 1.4. The COPS value of about 1248.03 depends on the discretization and was not re-checked. Use 1248.26 m as the reference, with terminal conditions enforced by penalty or shooting.
- **Why the community cares:** Classic hard optimal control benchmark in COPS, PROPT, GPOPS-II examples.
- **Black-box appeal:** Ill-conditioned dynamics where direct solvers need good initial guesses; a black-box function-space method reaching 1248 m would be noticed.
- **Shortlister:** A classic hard instance of trajectory optimization. It sits in COPS and in the GPOPS/PROPT/AMPL example sets and is known to be ill-conditioned, so direct solvers need good initial guesses. The lift-coefficient history is a 1D function (d=1, k=1) with box bounds, and one evaluation is a cheap 4-state ODE. It is easy to state but not trivial, and it represents the aerospace/optimal-control side of engineering. Goddard (engineering-59) is the close alternate.
- **Cost / implementation:** ODE integration: about 20 ms.; numpy/scipy; half a day.
- **References:** Bulirsch, Nerz, Pesch & von Stryk (1993), Combining direct and indirect methods in optimal control: range maximization of a hang glider, in Optimal Control (Birkhauser ISNM 111):273-288. Also Dolan, More & Munson, COPS 3.0 (ANL/MCS-TM-273, 2004).

### 4. MRI selective excitation RF pulse design (Bloch equation, SLR benchmark)  (`engineering-129`)

- **Subfield:** Biomedical engineering / MRI hardware and pulse design
- **Scores:** appeal 7, feasibility 8
- **Problem:** Design a complex RF waveform B1(t) of fixed duration that, applied with a constant slice-select gradient, excites a slice with a flat in-slice flip angle (e.g. 90 deg), sharp transitions and minimal out-of-slice excitation. Bloch-equation simulation evaluates the excited profile. Peak B1 and SAR (energy) limits apply. The Shinnar-Le Roux algorithm is the classical small-to-large-tip design method.
- **Decision function:** u(t): t in [-1,1] -> (Re B1, Im B1) with peak amplitude bounded via tanh, k=2. Real-only (k=1) for symmetric pulses. (d=1, k=2, domain: bounded interval (pulse duration))
- **Objective:** Minimize weighted L2 or Linf profile error of the simulated transverse magnetization over a spatial grid, plus lambda * RF energy (SAR).
- **Optimum / record:** There is no single published optimum. The reference is computed: an SLR pulse from sigpy.mri.rf (e.g. a 90-degree excitation at a fixed time-bandwidth product, with passband/stopband ripple d1, d2), scored by the same Bloch-simulated profile error, peak B1 and energy as the black-box objective. Its value must be generated in the paper's setup. It was not verified against a source because the web-search budget was used up. Conolly et al. (1986) optimal-control pulses are a second reference.
- **Why the community cares:** RF pulse design is a core MRI engineering task. ISMRM ran an RF pulse design challenge, and the community actively compares design methods.
- **Black-box appeal:** The Bloch equation is nonlinear for large tip angles, where SLR is exact but other constraints (SAR, peak) are handled only indirectly. A generic black-box method matching SLR would be noticed.
- **Shortlister:** RF pulse design is a core MRI engineering task. It has a well-known classical design method (Shinnar-Le Roux), and the community has compared design methods in the ISMRM RF pulse design challenge. The waveform B1(t) is naturally a 1D function with k=1 (real) or k=2 (complex), and one rotation-based Bloch simulation takes milliseconds. The large-tip regime with peak-B1/SAR limits is not a textbook exercise. It adds a biomedical subfield to the shortlist.
- **Cost / implementation:** Rotation-matrix Bloch simulation for about 256 time steps x 200 spatial points, about 5 ms.; numpy, or pip install sigpy for the SLR baseline and Bloch simulator. About 60 lines.
- **References:** Pauly, Le Roux, Nishimura & Macovski (1991), Parameter relations for the Shinnar-Le Roux selective excitation pulse design algorithm, IEEE Trans. Med. Imaging 10:53-65. Baseline implementation: SigPy (sigpy.mri.rf).

### 5. Hydrodynamic slider bearing film profile for maximum load capacity (Rayleigh step problem)  (`engineering-120`)

- **Subfield:** Mechanical design / tribology
- **Scores:** appeal 6, feasibility 8
- **Problem:** Find the gap profile h(x) (1-D) or h(x,y) (finite-width pad) of a hydrodynamic slider bearing that maximizes load capacity for a given minimum film thickness, sliding speed and viscosity. The Reynolds lubrication equation governs the pressure. Rayleigh (1918) showed that the one-dimensional optimum is a step, not a taper. The finite-width optimum is a pocketed 'chevron' shape that has no closed form.
- **Decision function:** u(x) or u(x,y) on the pad [-1,1] or [-1,1]^2 -> film thickness h = h_min + (h_max - h_min) * sigmoid(u), k=1. (d=1 or 2, k=1, domain: bounded box (bearing pad))
- **Objective:** Maximize load W = integral of p, where p solves the Reynolds equation d/dx(h^3 dp/dx) = 6 mu U dh/dx (2-D: div(h^3 grad p) = 6 mu U dh/dx) with p = 0 on the boundary.
- **Optimum / record:** Verified by direct computation: I solved the 1D Reynolds equation and optimized step height and position. Dimensionless load W h_min^2/(mu U L^2 B) = 0.2063 at inlet/outlet film ratio h1/h2 = 1.866, with the step at 0.718 L from the inlet. The best plane taper gives 0.1602 at an inlet/outlet film ratio of 2.19. Both agree with the proposal's 0.206 vs 0.160 and with the classical textbook values. For the 2D variant, the reference is Rohde (1980) / van Ostayen (2010)-style shape optimization and should be regenerated.
- **Why the community cares:** A century-old classic in tribology. The 2-D finite-width version is still used to design textured and pocketed thrust bearings.
- **Black-box appeal:** The known optimum is discontinuous. Recovering the Rayleigh step and the finite-width pocket from load values alone is a clean, recognizable result.
- **Shortlister:** A century-old tribology classic. The 1D optimum is the discontinuous Rayleigh step (not a taper), and it is known exactly, which makes it a clean, checkable instance. The finite-width d=2 version (Rohde 1980; pocketed/chevron pads) has no closed form and is still used in thrust-bearing design. The gap profile h(x) or h(x,y) is naturally a function with k=1, and one Reynolds-equation solve costs microseconds in 1D and about 10 ms in 2D.
- **Cost / implementation:** Linear finite-difference solve: microseconds in 1-D, about 10 ms on a 2-D 100x100 grid.; numpy/scipy.sparse, about 50 lines.
- **References:** Rayleigh (1918), Notes on the theory of lubrication, Phil. Mag. 35:1-12. For 2D: Rohde (1980), A demonstration of the use of a 2-D optimization of slider bearing geometry, ASME J. Lubrication Technology; van Ostayen (2010), Tribology International 43:1786-1793.

### 6. Wind-turbine rotor blade chord and twist distribution for maximum power/AEP (BEM, NREL 5-MW)  (`engineering-117`)

- **Subfield:** Energy / wind turbine aerodynamics
- **Scores:** appeal 7, feasibility 7
- **Problem:** Choose chord c(r) and twist theta(r) along the blade span to maximize power coefficient at the design tip-speed ratio, or annual energy production over a Weibull wind distribution. Blade-element momentum (BEM) theory gives the aerodynamics. Bounds on chord and a root-bending or thrust constraint keep the design realistic, and the NREL 5-MW reference blade is the standard baseline.
- **Decision function:** u(r): normalized span r in [-1,1] -> (chord, twist), k=2, with box bounds through a sigmoid. Optional third output: relative thickness, which selects the airfoil blend. (d=1, k=2, domain: bounded interval (blade span))
- **Objective:** Maximize AEP or Cp computed by BEM (CCBlade), optionally with a constraint on flapwise root bending moment or thrust.
- **Optimum / record:** Without constraints, Glauert's ideal rotor gives a near-analytic optimal chord/twist and Cp close to Betz 16/27 minus losses. Reference values are the NREL 5-MW blade Cp (about 0.48) and WISDEM/CCBlade optimization studies.
- **Why the community cares:** Blade planform design is the core aerodynamic design task in wind energy. CCBlade inside WISDEM is the NREL community tool.
- **Black-box appeal:** BEM involves an inner nonlinear solve and tabulated polars, so engineers often treat it as a black box. Matching gradient-based WISDEM results without adjoints is directly relevant.
- **Shortlister:** This is the core aerodynamic design task of wind energy, with a natural k=2 function of span and a pip-installable community tool (CCBlade/WISDEM). Without constraints it drifts toward the Glauert ideal rotor, so it needs a load/thrust constraint to be non-trivial. That is why it ranks just below the shortlist.
- **Cost / implementation:** Milliseconds per operating point with CCBlade; AEP over about 20 wind speeds takes under 0.1 s.; pip install ccblade (or wisdem), with NREL 5-MW airfoil polars. About 100 lines.
- **References:** ['Ning (2014) A simple solution method for the blade element momentum equations with guaranteed convergence, Wind Energy 17:1327-1345', 'Jonkman et al. (2009) Definition of a 5-MW Reference Wind Turbine, NREL/TP-500-38060', 'Burton et al. Wind Energy Handbook (Glauert optimum rotor)']

### 7. Goddard rocket maximum-altitude problem (COPS / Betts)  (`engineering-59`)

- **Subfield:** Aerospace / optimal control test collections
- **Scores:** appeal 7, feasibility 8
- **Problem:** Choose the thrust history of a vertically ascending rocket with drag and mass loss so as to maximize final altitude. Classic optimal control benchmark (Goddard 1919; COPS problem; Betts Problem 4.9) known for its singular arc: full thrust, then a singular arc where thrust balances drag, then coasting.
- **Decision function:** u: t in [-1,1] (rescaled free-final-time horizon) -> R; thrust T(t) = Tmax*sigmoid(u(t)). Final time either fixed at a generous value or appended as a scalar. Dynamics (h,v,m) integrated with scipy solve_ivp or RK4 on a fixed grid; once fuel runs out thrust is forced to 0. (d=1, k=1, domain: bounded interval [0,tf], non-periodic)
- **Objective:** maximize h(tf) (normalized units, h0=1)
- **Optimum / record:** COPS normalized final altitude about 1.0128 (from memory, often quoted as 1.01283; not verified in a retrieved source). Betts/YAPSS dimensional variant gives a reference value computed with collocation; can be reproduced in minutes with CasADi/pyomo for a strong baseline.
- **Why the community cares:** Singular-arc structure makes it a standard stress test for direct and indirect methods; any black-box method that recovers the bang-singular-bang structure from values alone would interest the trajectory-optimization community.
- **Black-box appeal:** Gradient-free recovery of a singular arc is notoriously difficult; shows black-box function-space search can match collocation solvers on a classic.
- **Shortlister:** Famous singular-arc benchmark with a cheap 1D thrust control. It overlaps in subfield with the hang glider. The COPS value of about 1.0128 is from memory and should be regenerated with CasADi.
- **Cost / implementation:** ~1-10 ms (3-state ODE); numpy/scipy, <100 lines; reference via CasADi or pyomo.dae
- **References:** ['Dolan, More, Munson, Benchmarking Optimization Software with COPS 3.0, ANL/MCS-TM-273 (2004) https://optimization-online.org/2004/05/871/', 'YAPSS Goddard problem notebook https://yapss.readthedocs.io/en/stable/notebooks/goddard_problem_1_phase.html', 'Solving the Goddard problem by an influence diagram, arXiv:1703.06321 https://arxiv.org/abs/1703.06321', 'Betts, Practical Methods for Optimal Control and Estimation Using Nonlinear Programming, SIAM 2010']

### 8. Supersonic aircraft minimum time-to-climb (Bryson F-4 problem)  (`engineering-115`)

- **Subfield:** Aerospace / flight performance optimal control (GPOPS, PROPT, PSOPT examples)
- **Scores:** appeal 7, feasibility 7
- **Problem:** Find the angle-of-attack history that takes an F-4 class fighter from sea level and Mach 0.38 to 20 km altitude at Mach 1.0 with a fixed flight-path angle, in minimum time. Tabulated thrust and drag data make it a standard non-academic trajectory benchmark. The well-known optimum includes a dive through the transonic region, the 'zoom' that energy-state approximations explain.
- **Decision function:** u(t): normalized time tau in [-1,1] -> angle of attack alpha (k=1), bounded via tanh. Final time T is one extra scalar, or the problem is recast as maximizing terminal energy at fixed T. Terminal altitude, speed and flight-path angle are enforced with a penalty or by shooting on the last segment. (d=1, k=1, domain: bounded interval (time))
- **Objective:** Minimize final time T subject to the 4-state point-mass dynamics (h, v, gamma, m) and terminal conditions.
- **Optimum / record:** About 325 s in the GPOPS-II and PSOPT example documentation (Patterson & Rao 2014). Bryson, Desai & Hoffman (1969) give about 332 s with the energy-state approximation.
- **Why the community cares:** A classic flight-mechanics problem used in every major optimal-control package, where the counter-intuitive dive-then-climb strategy is the textbook illustration of energy management.
- **Black-box appeal:** The dynamics come from interpolated lookup tables (non-smooth aero data). A derivative-free method that recovers the transonic dive from J values alone would be noticed by trajectory-optimization users.
- **Shortlister:** A textbook flight-mechanics classic with the counter-intuitive transonic dive, and a GPOPS-II reference of about 325 s. It needs tabulated aero data and terminal-condition handling.
- **Cost / implementation:** One ODE integration with scipy solve_ivp, about 10-50 ms.; numpy/scipy. Aero and thrust tables are in Bryson-Desai-Hoffman and in the GPOPS-II/PSOPT examples. About 150 lines.
- **References:** ['Bryson, Desai, Hoffman (1969) Energy-state approximation in performance optimization of supersonic aircraft, J. Aircraft 6(6):481-488', 'Patterson & Rao (2014) GPOPS-II, ACM TOMS 41(1) (minimum time-to-climb example)', 'Betts (2010) Practical Methods for Optimal Control Using Nonlinear Programming, SIAM']

### 9. Dynamic soaring of a glider/albatross: minimum wind-gradient periodic loop (Zhao 2004)  (`engineering-116`)

- **Subfield:** Aerospace / UAV energy harvesting trajectories
- **Scores:** appeal 7, feasibility 7
- **Problem:** A glider extracts energy from a vertical wind-speed gradient by flying a closed loop (dynamic soaring, as albatrosses do). The benchmark asks for the periodic trajectory, given by lift-coefficient and bank-angle histories, that allows sustained flight with the smallest wind-gradient slope beta. The state must be periodic and lift and load-factor limits must hold.
- **Decision function:** u(t) for periodic time t in [0,T) -> (C_L, bank angle phi), so k=2. C_L is mapped into [0, C_Lmax] with a sigmoid. beta and T are extra scalars. Periodicity of the 6-state point-mass model is imposed by penalty, or by solving for the initial state as a small inner problem. (d=1 (periodic), k=2, domain: periodic interval)
- **Objective:** Minimize wind gradient beta such that a periodic trajectory exists (penalized periodicity error), with load-factor and altitude bounds.
- **Optimum / record:** beta* is about 0.088 1/s in the GPOPS-II example (Zhao 2004 reports a similar value). Treat this as approximate and check it against the GPOPS-II documentation.
- **Why the community cares:** Dynamic soaring is a significant research topic for long-endurance UAVs and biology (albatross flight). Zhao's problem is the standard reference instance.
- **Black-box appeal:** The control is periodic and the feasibility of periodic orbits is delicate. A method that finds feasible energy-neutral loops from objective values alone is noteworthy.
- **Shortlister:** A periodic k=2 control with a recognised UAV/albatross community. The reference beta of about 0.088 1/s needs checking, and handling periodic feasibility is delicate.
- **Cost / implementation:** One ODE integration over one loop, about 20 ms.; numpy/scipy. About 150 lines with the parameters in Zhao (2004).
- **References:** ['Zhao (2004) Optimal patterns of glider dynamic soaring, Optimal Control Applications and Methods 25:67-89', 'Patterson & Rao (2014) GPOPS-II, ACM TOMS (dynamic soaring example)', 'Sachs (2005) Minimum shear wind strength required for dynamic soaring of albatrosses, Ibis 147:1-10']

### 10. Thin-ship hull of minimum wave resistance (Michell integral)  (`engineering-11`)

- **Subfield:** Naval architecture
- **Scores:** appeal 7, feasibility 6
- **Problem:** Find the hull half-breadth function y = f(x,z) of a thin ship of given displacement (and length, draft) that minimizes wave-making resistance at a given Froude number, computed by Michell's 1898 integral. A classic of ship hydrodynamics with known numerical optima (e.g., Michell, Krein, Tuck, Lazauskas).
- **Decision function:** u(x,z): [-1,1]^2 -> R (x along length, z depth); offset f = softplus(u)*(1-x^2)*(1-z^2 tapering) rescaled to fixed displacement volume; f >= 0 ensured. Michell integral evaluated by quadrature over wave angle. (d=2, k=1, domain: bounded box (centre-plane rectangle))
- **Objective:** Minimize Michell wave resistance coefficient at fixed Froude number (e.g., F=0.3 or 0.5) and displacement.
- **Optimum / record:** No closed form; published optimal hull forms and resistance values in Lazauskas & Tuck 'Michlet' studies and Hsiung (1981). Reference: Wigley parabolic hull resistance as baseline (values computable with Michlet).
- **Why the community cares:** Wave resistance minimization is a central question in ship design since Michell; optimal thin hulls remain a studied problem.
- **Black-box appeal:** 2D function decision variable, oscillatory integrand, known baselines (Wigley hull) and literature optima.
- **Shortlister:** A classic naval-architecture question with a natural d=2 hull offset and a cheap Michell integral. It lacks a firm numeric record beyond Wigley/Michlet baselines.
- **Cost / implementation:** 2D Filon/quadrature of Michell integral: 10-100 ms.; numpy/scipy; ~80 lines.
- **References:** ['Michell, The wave resistance of a ship, Phil. Mag. 45 (1898) 106-123', 'Tuck, The wave resistance formula of J.H. Michell (1898) and its significance to recent research in ship hydrodynamics, J. Austral. Math. Soc. B 30 (1989)', 'Lazauskas, Michlet software, https://www.cyberiad.net/michlet.htm', 'Hsiung, Optimal ship forms for minimum wave resistance, J. Ship Res. 25 (1981)']

## CS / ML (incl. computational statistics)

### 1. Bermudan max-call exercise policy (Andersen-Broadie benchmark)  (`cs-107`)

- **Subfield:** Computational finance / optimal stopping
- **Scores:** appeal 8, feasibility 7
- **Problem:** A Bermudan call on the maximum of two assets (S0=100, K=100, r=5%, dividend δ=10%, σ=20%, ρ=0, T=3, 9 exercise dates) is the standard benchmark for Monte Carlo optimal stopping (Longstaff-Schwartz, dual methods, deep optimal stopping). The task is to find the exercise boundary that maximizes the lower-bound price.
- **Decision function:** u:[0,1]^3->R maps (time, log S1, log S2), normalized, to an exercise score. The holder exercises at date t_j if u>0 and the payoff is positive. The price is evaluated with 10^5 fixed-seed paths (common random numbers), giving a lower bound. (d=3, k=1, domain: box (time x log-price box); time is discrete in 9 levels)
- **Objective:** maximize the Monte Carlo lower-bound price
- **Optimum / record:** Partly verified from a primary source. A web search could not be run (the shared search budget was exhausted), but the full text of Becker, Cheridito and Jentzen (arXiv:1804.05394, Table 1) was fetched and read. For d=2, S0=100 (r=5%, delta=10%, sigma=20%, rho=0, K=100, T=3, N=9), the paper reports: lower bound 13.895, upper bound 13.903, point estimate 13.899, 95% CI [13.880, 13.910], binomial-lattice reference value 13.902. Companion values for S0=90 / 110 are 8.075 / 21.345 (binomial). The proposal's 'about 13.90' is correct. Use 13.902 (binomial) as the target and [13.880, 13.910] as the CI. The proposal's 'primal-dual interval about [13.88, 13.90]' was not checked against Andersen-Broadie 2004 itself, so do not cite it as verified.
- **Why the community cares:** This is the community's canonical test case for American/Bermudan pricing methods (LSM, dual martingales, Becker-Cheridito-Jentzen deep optimal stopping).
- **Black-box appeal:** The exercise region is a nontrivial 'symmetric wedge' that is non-convex near the diagonal. The lower bound is piecewise constant in u, which defeats gradient methods.
- **Shortlister:** This is the canonical test case for Monte Carlo optimal stopping. LSM, primal-dual and deep optimal stopping papers all report it, so a generic method's lower bound can be compared directly with the community's numbers. The exercise region is a non-convex wedge in (t, log S1, log S2), and the lower-bound price is piecewise constant in the policy. That makes black-box search natural rather than contrived. It also gives the shortlist a strong optimal-stopping / computational-finance entry. Merged here: cs-86 (full-information secretary) and cs-113 (prophet secretary), which are the same 'threshold-in-time' stopping family; cs-113 is listed as the first alternate.
- **Cost / implementation:** 0.2-1 s (10^5 paths x 9 dates, vectorized); numpy. Half a day.
- **References:** Andersen & Broadie (2004), Management Science 50(9); Becker, Cheridito & Jentzen (2019), Deep optimal stopping, JMLR, arXiv:1804.05394 (Table 1).

### 2. Optimal step-size schedule for gradient descent via performance estimation (PEP)  (`cs-33`)

- **Subfield:** Algorithm design / optimization theory
- **Scores:** appeal 8, feasibility 6
- **Problem:** For L-smooth convex f and N steps of gradient descent x_{k+1}=x_k - (h_k/L) grad f(x_k), choose the step sizes h_0..h_{N-1} to minimize the worst-case f(x_N)-f* over all functions and starting points with ||x_0-x*||<=R. The worst case is an exactly computable SDP (PEP). Optimal schedules are known numerically up to N about 25 (BnB-PEP), and long-step and silver-stepsize schedules are a recent breakthrough line.
- **Decision function:** u: [0,1] -> R, step size as a function of normalized iteration t=k/(N-1), and h_k = softplus(u(k/(N-1))) (or 3*sigmoid to stay in (0,3)). For large N, h can be viewed as a fractal-like profile, which makes the function view natural. (d=1, k=1, domain: interval [0,1])
- **Objective:** minimize the worst-case rate (f(x_N)-f*)*/(L R^2) computed by the PEPit SDP
- **Optimum / record:** Verified from the primary source (Das Gupta, Van Parys & Ryu, arXiv:2203.07305, Sec. 6, Tables 11-12), with a CORRECTION to the proposal. Certified globally optimal schedules exist only for N=1..5, not 'up to N about 25'. For N=6..50 the paper gives locally optimal schedules whose worst-case values are certifiably accurate but whose optimality is not certified. Worst-case f(x_N)-f* with L=R=1: N=3: 0.042893 (best constant step 0.045364; h=1 gives 0.0714). N=4: 0.03117 (0.033976; 0.0555). N=5: 0.024071 (0.0270701; 0.0454). The optimal N=5 schedule is h* = (1.414214, 2.0, 1.414214, 3.557647, 1.5). A log-log fit of the locally optimal rates is 0.156/N^1.178. Recommended targets are the certified values for N<=5 plus the published locally optimal values for N=10, 25, 50 (from the authors' text file), with silver stepsizes as an extra baseline.
- **Why the community cares:** Whether non-constant 'long steps' accelerate plain GD was a celebrated open question (Grimmer 2023; Altschuler-Parrilo silver stepsizes). Record schedules are produced by heavy nonconvex QCQP solves.
- **Black-box appeal:** Each evaluation is a small SDP. Reaching BnB-PEP values with a few hundred SDP calls, without the branch-and-bound structure, would interest the optimization-theory community.
- **Shortlister:** Whether 'long steps' let plain gradient descent beat the O(1/N) rate was a celebrated recent question (BnB-PEP, Grimmer, Altschuler-Parrilo silver stepsizes). Records come from heavy nonconvex QCQP / branch-and-bound solves. Each evaluation is one small PEP SDP whose worst-case value is certified exact, so the objective is deterministic. The step-size profile h(k/N) is a natural 1-D function for N of about 10-50. The optimization-theory community would directly appreciate a black-box method matching BnB-PEP values with a few hundred SDP calls.
- **Cost / implementation:** 0.1-2 s per SDP for N<=25 (PEPit + MOSEK/SCS); pip install pepit cvxpy; 1 day
- **References:** Das Gupta, Van Parys & Ryu, Branch-and-bound performance estimation programming, Math. Programming 204 (2024), arXiv:2203.07305; Altschuler & Parrilo, silver stepsizes (2023); Goujaud et al., PEPit, arXiv:2201.04040.

### 3. Capacity-achieving input distribution for the amplitude-constrained AWGN channel  (`cs-110`)

- **Subfield:** Information theory
- **Scores:** appeal 7, feasibility 7
- **Problem:** For Y = X + N with N~N(0,1) and |X|≤A, Smith (1971) proved that the capacity-achieving input distribution is discrete with finitely many mass points, which is counterintuitive. The capacity and optimal distribution must be found numerically for each A, and amplitude-constrained capacity remains an active research topic (Dytso et al.).
- **Decision function:** u:[-1,1]->R gives the input density p(x) ∝ exp(u(x/A)) on a fine grid over [-A,A], which can concentrate to approximate atoms. Mutual information I(X;Y) is computed by 1-D quadrature of the output density. (d=1, k=1, domain: interval [-A, A])
- **Objective:** maximize I(X;Y)
- **Optimum / record:** Partly verified. Dytso, Yagli, Poor & Shamai (arXiv:1901.03264), fetched and read, states that the equiprobable binary input on {±A} is optimal if and only if A <= Ā ≈ 1.665. This confirms the proposal's value, which it had flagged as 'from memory'. For each A, the reference capacity should be computed with a fine-grid Blahut-Arimoto (or dual upper bound) in the benchmark code, since no single tabulated value was checked. Recommended instances: A = 1.5 (binary regime, closed-form check), A = 3 and A = 5 (several atoms).
- **Why the community cares:** It is a classic theorem with a surprising discrete optimum, practically relevant to optical, peak-power-limited and molecular channels. Bounds on the number of mass points are recent results.
- **Black-box appeal:** A smooth-function parametrization has to discover that the optimum is atomic, which information theorists would find interesting to see. The 2-D (complex, peak-limited) version with a ring structure (Shamai-Bar-David 1995) adds difficulty.
- **Shortlister:** Smith's theorem says the optimal input under a peak constraint is discrete with finitely many atoms. It is a famous, counterintuitive result, and the number of atoms as a function of A is still an active research topic (Dytso et al.). A generic function-space optimizer would have to discover atomic structure from mutual-information values alone, which information theorists would find interesting to see. The problem is cheap and deterministic, and Blahut-Arimoto on a fine grid gives an exact reference. Merged here: cs-109 (Lloyd-Max quantizer), cs-115 (Shannon-Kotelnikov curves) and cs-19 (LDPC on the BEC) are the other information-theory candidates; cs-19 is kept as an alternate.
- **Cost / implementation:** <10 ms; numpy. A few hours.
- **References:** Smith (1971), Information and Control 18:203-219; Dytso, Yagli, Poor & Shamai (2019), arXiv:1901.03264.

### 4. Age-based scheduling priority in the M/G/1 queue (Gittins vs. heuristics)  (`cs-91`)

- **Subfield:** Scheduling and queueing
- **Scores:** appeal 7, feasibility 7
- **Problem:** Jobs arrive to a single server with an unknown size drawn from a known distribution (e.g., a hyperexponential or bimodal Pareto). A preemptive policy ranks jobs by a priority function of their attained age. Choose the priority function to minimize mean response time. The Gittins index policy is optimal, and SOAP analysis gives its exact mean response time.
- **Decision function:** u:[0,1]->R gives the rank r(a)=u(a/amax) as a function of attained service age (lower rank served first, ties FCFS). Mean response time is computed exactly with the SOAP formula of Scully et al. (numerical integration), so no simulation is needed. (d=1, k=1, domain: interval [0, amax] (log-scaled age))
- **Objective:** minimize E[T] at load ρ (e.g., 0.8)
- **Optimum / record:** Not checked against a source in this session (the web-search budget was exhausted). It rests on established theory: the Gittins policy is optimal for mean response time in the M/G/1 with unknown sizes, and SOAP (Scully, Harchol-Balter, Scheller-Wolf 2018) gives exact mean response time for any age-based rank. So the reference value is computed exactly in-house for each chosen size distribution, with FCFS, PS, FB/LAS and SERPT as baselines. There is no published number to copy; the paper should report the computed Gittins value.
- **Why the community cares:** This is a central question in performance modeling (Harchol-Balter, Scully). The Gittins rank function is often non-monotone and counterintuitive for multimodal sizes.
- **Black-box appeal:** With an exact analytical evaluator, the comparison to the Gittins optimum is noise-free, and the landscape is piecewise and nonconvex.
- **Shortlister:** Choosing a preemptive priority as a function of attained service age is a central question in performance modeling. The optimal Gittins rank is non-monotone and counterintuitive for multimodal job-size distributions, so it is not a textbook-obvious answer. With the SOAP formula, mean response time is computed exactly for any rank function, so the problem is noise-free, cheap, and 1-D. The queueing community (Harchol-Balter, Scully) would recognize both the instance and the Gittins benchmark.
- **Cost / implementation:** <0.1 s (SOAP integrals); numpy/scipy. About 1-2 days to implement the SOAP formula, or a fixed-seed discrete-event simulation as fallback.
- **References:** Scully, Harchol-Balter & Scheller-Wolf (2018), SOAP: one clean analysis of all age-based scheduling policies, POMACS 2(1); Gittins, Glazebrook & Weber (2011), Multi-armed Bandit Allocation Indices.

### 5. Variable-bandwidth kernel density estimation on the Marron-Wand densities  (`cs-64`)

- **Subfield:** Computational statistics / nonparametric smoothing
- **Scores:** appeal 6, feasibility 7
- **Problem:** Choose a bandwidth function h(x) (sample-point or balloon) for a kernel density estimator to minimize the mean integrated squared error for each of the 15 Marron-Wand normal-mixture test densities at n=100-1000. Fixed-bandwidth MISE-optimal values are computable, and Abramson's square-root law is the classical adaptive baseline.
- **Decision function:** u:[-1,1]->R on a rescaled x-range. h(x)=h0*exp(u(x)), applied at the sample points (Abramson-type) or at the evaluation points (balloon). (d=1, k=1, domain: bounded interval covering the support)
- **Objective:** MISE estimated over R=50-200 fixed-seed samples, with ISE integrated on a grid. For Gaussian kernels with normal-mixture targets, parts of the ISE are closed form.
- **Optimum / record:** Not checked against a source in this session (the web-search budget was exhausted). The reference rests on the standard exact-MISE result: for a Gaussian kernel and normal-mixture densities, the fixed-bandwidth MISE has a closed form (Marron & Wand 1992), so the MISE-optimal fixed h and its MISE are computed exactly in the benchmark code. Abramson's law is computed in the same harness. Variable-bandwidth MISE must be estimated by fixed-seed simulation (common random numbers) or by numerical integration over a fixed replicate set. No exact optimum exists, so report the improvement over the optimal fixed h and over Abramson.
- **Why the community cares:** The Marron-Wand densities are the standard benchmark of the smoothing literature. Variable bandwidth is a classic, still unsettled topic.
- **Black-box appeal:** The function-valued tuning has no simple oracle, and MISE has to be estimated by simulation.
- **Shortlister:** The 15 Marron-Wand normal mixtures are the standard benchmark of the smoothing literature and are well known to the JCGS readership. Variable-bandwidth selection is a classic, still unsettled topic: Abramson's square-root law is the theoretical baseline, and no general optimum is known. The bandwidth function h(x) is a natural 1-D decision function, and the exact fixed-bandwidth MISE (closed form for Gaussian kernels on normal mixtures) gives a hard yardstick. Beating it with an adaptive h found black-box would be a meaningful computational-statistics result. Merged here: cs-120 (optimal VST) and cs-135 (eigenvalue shrinkage) are similar 'optimal statistical transform' problems.
- **Cost / implementation:** About 0.1-1 s, vectorized over replications.; numpy/scipy. The Marron-Wand mixtures are in the R package nor1mix or easy to code. About 80 lines.
- **References:** Marron & Wand (1992), Exact mean integrated squared error, Annals of Statistics 20(2); Abramson (1982), Annals of Statistics 10(4); Terrell & Scott (1992), Annals of Statistics 20(3).

### 6. Prophet secretary: optimal blind threshold curve  (`cs-113`)

- **Subfield:** Online algorithms / optimal stopping
- **Scores:** appeal 9, feasibility 5
- **Problem:** n independent values with known distributions arrive in uniformly random order. A gambler picks one irrevocably and is compared with a prophet who takes the maximum. Correa, Saona and Ziliotto's 'blind strategies' accept a value if it exceeds the quantile alpha(t) of the max distribution at arrival time t. The best competitive ratio such a strategy can achieve is an open question with record values.
- **Decision function:** u: [0,1] (arrival time) -> R. alpha(t) = sigmoid(cumulative sum of softplus(u)) gives a nonincreasing threshold quantile in [0,1]. (d=1, k=1, domain: bounded interval [0,1])
- **Objective:** Maximize the worst-case ratio. CSZ show it reduces to a minimum over a 1-D family of explicit integral constraints in alpha. Evaluate with quadrature; no simulation needed.
- **Optimum / record:** Open. CSZ (SODA 2019) record is about 0.669 for blind strategies. Later work raised the general prophet-secretary bound slightly, to about 0.672-0.6724. The upper bound for blind strategies is about 0.675. Values are from memory and need checking.
- **Why the community cares:** Prophet secretary is a central open problem in EC/online algorithms. The best blind threshold curve was found by numerical optimization of exactly this function.
- **Black-box appeal:** A generic optimizer that matched or beat a published competitive-ratio record would interest the EC/SODA community directly.
- **Shortlister:** This is an open EC/online-algorithms problem whose record was found by numerically optimizing exactly this 1-D threshold curve, so its community appeal is the highest of the group. It is not on the shortlist because evaluating the guaranteed ratio needs the Correa-Saona-Ziliotto worst-case analysis, and the record values (about 0.669) are unverified. As a fallback, the Gilbert-Mosteller full-information secretary problem (0.580164) gives the same threshold-curve setting with a verified optimum.
- **Cost / implementation:** <0.1 s (1-D quadrature plus a grid minimum); numpy/scipy, about 1 day. The formulas come from CSZ Section 4.
- **References:** ["Correa, Saona, Ziliotto, 'Prophet secretary through blind strategies', SODA 2019 / Math. Programming 2021, arXiv:1807.07483", "Esfandiari, HajiAghayi, Liaghat, Monemizadeh, 'Prophet secretary', ESA 2015"]

### 7. LDPC degree-distribution optimization on the binary erasure channel  (`cs-19`)

- **Subfield:** Coding theory
- **Scores:** appeal 7, feasibility 7
- **Problem:** For irregular LDPC ensembles on the BEC, density evolution reduces to x_{l+1} = eps*lambda(1-rho(1-x_l)). The task is to choose degree distributions lambda, rho to maximize the decoding threshold eps* at design rate R (e.g. 1/2). Capacity-achieving sequences exist (Luby et al.), but threshold-vs-max-degree trade-offs are tabulated benchmarks.
- **Decision function:** u:[0,1]->R evaluated at nodes j/(D-1) gives the variable-edge degree weights lambda_j = softmax(u) over degrees 2..D. rho is a concentrated check distribution solved from the rate equation (or k=2 to output both). The threshold is found by bisection on eps with density-evolution fixed-point iteration. (d=1, k=1-2, domain: [0,1] (normalized degree index))
- **Objective:** maximize the BEC threshold eps* at fixed rate (gap to the Shannon limit 1-R)
- **Optimum / record:** Shannon limit eps = 1-R = 0.5 at R=1/2. Published optimized thresholds for max degree ~ 8-30 (e.g. Richardson-Shokrollahi-Urbanke 2001 tables; Modern Coding Theory) are about 0.49x. Exact values were not verified here.
- **Why the community cares:** It is the classic 'design codes that approach capacity' problem. LP-based design is standard on the BEC, but the threshold itself is a black-box function of the ensemble.
- **Black-box appeal:** The coding community routinely uses differential evolution for this (Shokrollahi-Storn), so it is a natural direct comparison.
- **Shortlister:** This is classic capacity-approaching code design. The community already uses differential evolution (Shokrollahi-Storn), so the comparison is direct, and evaluation is cheap density evolution. The decision variable is a short degree vector, and the tabulated thresholds are not yet verified.
- **Cost / implementation:** ~10 ms; numpy, ~40 lines
- **References:** ['Luby, Mitzenmacher, Shokrollahi, Spielman, Efficient erasure correcting codes, IEEE Trans. IT 47 (2001)', 'Richardson, Shokrollahi, Urbanke, Design of capacity-approaching irregular LDPC codes, IEEE Trans. IT 47 (2001)', 'Shokrollahi & Storn, Design of efficient erasure codes with differential evolution, ISIT 2000', 'Richardson & Urbanke, Modern Coding Theory (2008)']

### 8. Dispatching rule for single-machine total weighted tardiness (OR-Library wt40)  (`cs-9`)

- **Subfield:** Scheduling
- **Scores:** appeal 7, feasibility 7
- **Problem:** Sequence n=40 jobs with processing times, weights and due dates on one machine to minimize total weighted tardiness. A list-scheduling dispatching rule picks the next job by a priority index of its normalized slack and processing time, as ATC (apparent tardiness cost) does. The 125 Potts-Van Wassenhove instances have known optimal values.
- **Decision function:** u:[0,1]^2 (or [0,1]^3 with weight/proc ratio)->R gives the priority of (normalized slack, normalized p_j, w_j/p_j). Evaluation runs greedy dispatch on all 125 instances. (d=2-3, k=1, domain: box over normalized job features)
- **Objective:** minimize mean relative deviation of total weighted tardiness from the optimum over wt40
- **Optimum / record:** Optimal values are known for 124 of 125 wt40 instances (OR-Library, Crauwels-Potts-Van Wassenhove 1998). ATC and EDD/WSPT dispatching are standard baselines.
- **Why the community cares:** It is a classic NP-hard scheduling benchmark, and dispatching-rule design via genetic programming is a whole research line (hyper-heuristics).
- **Black-box appeal:** It is a direct competitor to GP hyper-heuristics with a clean, known-optimal yardstick.
- **Shortlister:** It uses a classic OR-Library instance set with known optima, and dispatching-rule design (GP hyper-heuristics) is a whole research line. It is very cheap with a clean optimality-gap yardstick, and would broaden coverage into scheduling/OR.
- **Cost / implementation:** ~50 ms for 125 instances; numpy plus the wt40 file, ~60 lines
- **References:** ['OR-Library weighted tardiness, https://people.brunel.ac.uk/~mastjjb/jeb/orlib/wtinfo.html', 'Potts & Van Wassenhove, A branch and bound algorithm for the total weighted tardiness problem, Oper. Res. 33 (1985)', 'Vepsalainen & Morton, Priority rules for job shops with weighted tardiness costs (ATC), Mgmt Sci 1987', 'Single machine total weighted tardiness - is it a solved problem?, https://arxiv.org/pdf/0907.2990']

### 9. Multidimensional nonlinear pricing (Rochet-Chone square example)  (`cs-70`)

- **Subfield:** Mechanism design / screening
- **Scores:** appeal 8, feasibility 6
- **Problem:** A monopolist sells a two-attribute product with quadratic cost to consumers whose types are uniform on a square, choosing a nonlinear tariff to maximize profit. Rochet and Chone (1998) introduced sweeping and bunching for this case. McCann and Zhang (2023) showed that the published square-case solution is not self-consistent, which makes accurate numerics topical again.
- **Decision function:** u:[a,a+1]^2->R is the consumer indirect utility, convexified and made nondecreasing as in the auction problem. The quality chosen is grad U, and profit is E[<theta, grad U>-U-|grad U|^2/2]. (d=2, k=1, domain: square type space (bounded box))
- **Objective:** Negative expected seller profit on a fine grid, under uniform types.
- **Optimum / record:** No closed form. The reference is the Rochet-Chone numerical solution as corrected by McCann and Zhang (2023), and the Carlier-Dupuis-Rochet-Thanassoulis (2024) algorithm gives a numerical benchmark.
- **Why the community cares:** It is a classic hard screening problem whose canonical numerical solution was recently found wrong. Independent numerical solutions are wanted.
- **Black-box appeal:** The convexity (IC) constraint makes gradient methods awkward. A generic method that reproduces bunching regions would interest economists.
- **Shortlister:** The canonical numerical solution was recently shown to be inconsistent (McCann-Zhang 2023), so independent numerics are wanted. The convexity projection and an unsettled reference value add implementation risk.
- **Cost / implementation:** Below 0.1 s on a 64x64 grid.; numpy/scipy (convex envelope). About 100 lines.
- **References:** ['Rochet & Chone, Ironing, Sweeping, and Multidimensional Screening, Econometrica 66(4) 1998, https://www.pims.math.ca/files/Rochet_Chone.pdf', 'McCann & Zhang, A comment on Rochet-Chone square example, 2023, https://arxiv.org/abs/2311.13012', 'Carlier, Dupuis, Rochet, Thanassoulis, TSE WP 1537 (2024), https://www.tse-fr.eu/sites/default/files/TSE/documents/doc/wp/2024/wp_tse_1537.pdf']

### 10. Noise-level schedule for diffusion-model sampling (EDM discretization)  (`cs-100`)

- **Subfield:** Machine learning / generative models
- **Scores:** appeal 7, feasibility 6
- **Problem:** Diffusion samplers integrate the probability-flow ODE from σmax to σmin in N steps. Placing the noise levels matters a great deal at small N. Karras et al. (EDM) recommend σ_i following a ρ=7 power law. On targets with an exact analytic score (e.g., 2-D Gaussian mixtures, or a mixture fitted to CIFAR-like low-dimensional data), find the time-discretization that minimizes sample error at N=5-20 steps.
- **Decision function:** u:[0,1]->R. σ(t) is the monotone map from σmax to σmin obtained by integrating softplus(u) on [0,1] and normalizing, then sampling at N equispaced t_i. An Euler or Heun sampler with the exact mixture score is run from fixed-seed noise. (d=1, k=1, domain: interval [0,1])
- **Objective:** minimize the sliced Wasserstein or MMD distance between 10^4 generated samples (common random numbers) and the target
- **Optimum / record:** No exact optimum. Baselines: EDM ρ=7 schedule, uniform-in-log-SNR, the DPM-Solver time-uniform schedule, and 'Align Your Steps' (Sabour et al. 2024) optimized schedules.
- **Why the community cares:** Few-step sampling is a top practical issue for diffusion models. Schedule-optimization papers (AYS, DMN, GITS) are recent and well cited.
- **Black-box appeal:** Practitioners tune this schedule by hand. The exact-score Gaussian mixture makes it cheap, deterministic, and free of training noise.
- **Shortlister:** This is a topical ML problem with well-known baselines (EDM rho=7, Align Your Steps). It is deterministic and cheap with exact mixture scores, but the error metric and the reference values must be built in-house.
- **Cost / implementation:** <0.5 s; numpy/JAX. A few hours.
- **References:** ['Karras, Aittala, Aila, Laine (2022) Elucidating the design space of diffusion-based generative models, https://arxiv.org/abs/2206.00364', 'Sabour, Fidler, Kreis (2024) Align Your Steps: Optimizing sampling schedules in diffusion models, https://arxiv.org/abs/2404.14507', 'Lu et al. (2022) DPM-Solver, https://arxiv.org/abs/2206.00927']


# Appendix: full ranked list

## Mathematics (incl. theoretical statistics) (142)

| # | id | problem | appeal | feas. | d | k |
|---|---|---|---|---|---|---|
| 1 | math-1 | Sidon/autoconvolution constant (Schinzel-Schmidt / Matolcsi-Vinuesa problem) | 9 | 9 | 1 | 1 |
| 2 | math-31 | First autocorrelation (autoconvolution) constant C1, the Sidon-set analogue | 9 | 9 | 1 | 1 |
| 3 | math-91 | First autocorrelation (Sidon) constant | 9 | 9 | 1 | 1 |
| 4 | math-2 | Erdos minimum overlap problem | 8.5 | 9 | 1 | 1 |
| 5 | math-62 | First autocorrelation (Sidon/autoconvolution) constant C1 | 9 | 8 | 1 | 1 |
| 6 | math-34 | Erdos minimum overlap problem (continuous formulation) | 8.5 | 8 | 1 | 1 |
| 7 | math-96 | Reinhardt problem: worst packer among centrally symmetric convex plane bodies | 8.5 | 8 | 1 (periodic) | 1 |
| 8 | math-3 | Barnard-Steinerberger minimal autocorrelation constant | 7.5 | 8 | 1 | 1 |
| 9 | math-5 | Sharp 1D Lieb-Thirring constant for the sum of eigenvalues (gamma=1) | 7.5 | 8 | 1 (2 for the open 2D variant) | 1 |
| 10 | math-52 | One-dimensional Lieb-Thirring constant L_{gamma,1} for 1/2<gamma<3/2 | 7.5 | 8 | 1 | 1 |
| 11 | math-54 | Robbins' problem: best memoryless threshold rule for minimizing expected rank | 8.5 | 7 | 1 | 1 |
| 12 | math-74 | Moving sofa problem (Gerver) and ambidextrous sofa (Romik) | 8.5 | 7 | 1 | 2 |
| 13 | math-108 | Newtonian capacity of the unit cube | 7.5 | 8 | 2 | 1 |
| 14 | math-6 | Moving sofa problem (Gerver's sofa) | 8 | 7 | 1 | 2 |
| 15 | math-11 | Minimizing Dirichlet Laplacian eigenvalues lambda_k under area constraint | 8 | 7 | 1 (star-shaped) or 2 (level set) | 1 |
| 16 | math-23 | Least favorable prior for estimating a bounded normal mean | 7 | 8 | 1 | 1 |
| 17 | math-32 | Second autocorrelation inequality (L2 vs L1 x Linf of f*f) | 8 | 7 | 1 | 1 |
| 18 | math-40 | Moving sofa problem (Hammersley/Gerver) | 8 | 7 | 1 | 2 |
| 19 | math-43 | Minimizing the k-th Dirichlet Laplacian eigenvalue under an area constraint (planar shapes) | 8 | 7 | 1 (periodic) | 1 |
| 20 | math-56 | Least favorable prior and minimax risk for a bounded normal mean | 7 | 8 | 1 | 1 |
| 21 | math-66 | Minimizing the k-th Dirichlet Laplacian eigenvalue under area constraint | 8 | 7 | 1 (periodic) | 1 |
| 22 | math-82 | Standard simplex conjecture (Gaussian noise stability, 3 parts) | 8 | 7 | 2 | 3 |
| 23 | math-85 | Least favorable prior for a bounded normal mean | 7 | 8 | 1 | 1 |
| 24 | math-92 | Second autocorrelation inequality (L2 autoconvolution constant) | 8 | 7 | 1 | 1 |
| 25 | math-94 | Fourier +1 sign uncertainty principle (Bourgain–Clozel–Kahane), d=1 | 8 | 7 | 1 | 1 |
| 26 | math-98 | Mahler volume product for non-symmetric 3D convex bodies | 8 | 7 | 2 | 1 |
| 27 | math-99 | Minimizing the k-th Dirichlet Laplacian eigenvalue among planar domains of fixed area | 8 | 7 | 1 (periodic) | 1 |
| 28 | math-118 | Ramsey multiplicity of K4 (Erdos' 1/33 conjecture, Thomason counterexample) | 9 | 6 | 2 | 1 |
| 29 | math-126 | Ideal (tight) trefoil knot: minimal ropelength | 8 | 7 | 1 (periodic) | 3 |
| 30 | math-137 | Worst-case distribution for the iid prophet inequality | 7 | 8 | 1 | 1 |
| 31 | math-17 | Reinhardt's problem: worst-packing centrally symmetric convex body | 8.5 | 6 | 1 | 1 |
| 32 | math-39 | Benguria-Loss ovals problem (Schrodinger operator on a closed curve) | 7.5 | 7 | 1 (periodic) | 1 |
| 33 | math-49 | Reinhardt problem: worst-packing centrally symmetric convex disk | 8.5 | 6 | 1 (periodic) | 1 |
| 34 | math-73 | Reinhardt problem (worst packing convex disk) | 8.5 | 6 | 1 (periodic) | 1 |
| 35 | math-109 | Bernstein's constant: best uniform polynomial approximation of /x/ | 6.5 | 8 | 1 | 1 |
| 36 | math-135 | Capacity of the amplitude-constrained Gaussian channel (Smith's problem) | 6.5 | 8 | 1 | 1 |
| 37 | math-7 | Newton's problem of minimal resistance (non-radial bodies) | 8 | 6 | 2 (1 for the radial classic) | 1 |
| 38 | math-13 | Maximizing Steklov eigenvalues of planar domains | 7 | 7 | 1 | 1 |
| 39 | math-16 | Mahler volume-product conjecture in dimension 3 | 8 | 6 | 2 | 1 |
| 40 | math-18 | Best uniform approximation suite (Remez benchmarks: /x/, Bernstein constant, Halphen/Gonchar-Rakhmanov) | 6 | 8 | 1 | 1-2 |
| 41 | math-22 | Maximal P[X1+X2+X3 < 2 X4] over iid nonnegative laws | 7 | 7 | 1 | 1 |
| 42 | math-28 | Lagrange's problem of the strongest column (clamped-clamped, Cox-Overton) | 7 | 7 | 1 | 1 |
| 43 | math-30 | Signed third-autocorrelation constant (AlphaEvolve problem list) | 7 | 7 | 1 | 1 |
| 44 | math-41 | Ambidextrous moving sofa (Conway's variant) | 8 | 6 | 1 | 2 |
| 45 | math-45 | Maximizing Steklov eigenvalues sigma_k (area-normalized) of planar domains | 7 | 7 | 1 (periodic) | 1 |
| 46 | math-48 | Mahler volume-product conjecture in R^3 (non-symmetric case) | 8 | 6 | 2 (sphere) | 1 |
| 47 | math-50 | Newton's minimal resistance problem among convex non-radial bodies | 8 | 6 | 2 | 1 |
| 48 | math-61 | Autocorrelation problem related to difference bases (min over shifts) | 7 | 7 | 1 | 1 |
| 49 | math-64 | Sign uncertainty principle (Bourgain-Clozel-Kahane / Goncalves-Oliveira e Silva-Steinerberger) | 8 | 6 | 1 | 1 |
| 50 | math-68 | Extremal Steklov eigenvalues of planar domains | 7 | 7 | 1 (periodic) | 1 |
| 51 | math-72 | Mahler volume product for non-symmetric convex bodies in 3D | 8 | 6 | 2 | 1 |
| 52 | math-75 | Newton's problem of minimal resistance (non-radial convex bodies) | 8 | 6 | 2 | 1 |
| 53 | math-93 | Signed third autocorrelation constant | 7 | 7 | 1 | 1 |
| 54 | math-101 | Maximizing Steklov eigenvalues σ_k·√/Ω/ (or σ_k·Per) in the plane | 7 | 7 | 1 | 1 |
| 55 | math-104 | Lagrange–Clausen problem of the strongest column | 7 | 7 | 1 | 1 |
| 56 | math-115 | Early-exercise boundary of the American put (optimal stopping free boundary) | 6 | 8 | 1 | 1 |
| 57 | math-119 | Razborov's minimal triangle density at given edge density | 7 | 7 | 2 | 1 |
| 58 | math-127 | Bellman's lost-in-a-forest problem (shortest escape path) | 7 | 7 | 1 | 2 |
| 59 | math-130 | Optimal two-good monopoly mechanism (Manelli-Vincent, Daskalakis-Deckelbaum-Tzamos) | 7 | 7 | 2 | 1 |
| 60 | math-26 | Approximate D-optimal (Kiefer) designs for polynomial and nonlinear regression | 5.5 | 8 | 1-2 | 1 |
| 61 | math-27 | Lloyd-Max optimal scalar quantizer for the Gaussian (and high-resolution point density) | 5.5 | 8 | 1 (2 for vector variant) | 1 (2) |
| 62 | math-36 | Cohn-Elkies linear programming bound for sphere packing in dimension 3-5 | 8.5 | 5 | 1 | 1 |
| 63 | math-51 | Newtonian capacity of the unit cube (equilibrium charge density) | 7.5 | 6 | 2 | 1 (6 faces; alternatively k=6 on one face chart) |
| 64 | math-65 | Cohn-Elkies linear programming bound for sphere packing in dimensions 3-5 | 8.5 | 5 | 1 | 1 |
| 65 | math-95 | Cohn–Elkies linear programming bound for sphere packing in dimension 3 (or 4, 5) | 8.5 | 5 | 1 (radial) | 1 |
| 66 | math-111 | Minimax estimation of a bounded normal mean | 6.5 | 7 | 1 | 1 |
| 67 | math-120 | Witsenhausen / Erdos problem: maximal density of a planar set avoiding unit distance | 8.5 | 5 | 2 (periodic) | 1 |
| 68 | math-12 | Maximizing Neumann Laplacian eigenvalues mu_k under area constraint | 7 | 6 | 1 | 1 |
| 69 | math-24 | Huber's least favorable distribution (minimal Fisher information in an epsilon-contamination neighborhood) | 6 | 7 | 1 | 1 |
| 70 | math-35 | Sign uncertainty principle constant (Bourgain-Clozel-Kahane / Goncalves-Oliveira e Silva-Steinerberger) | 8 | 5 | 1 | 1 |
| 71 | math-37 | Delsarte linear programming bound for kissing numbers (dims 3, 4) | 7 | 6 | 1 | 1 |
| 72 | math-44 | Maximizing Neumann eigenvalues mu_k /Omega/ (Szego-Weinberger beyond k=2) | 7 | 6 | 1 (periodic) | 1 |
| 73 | math-47 | Minimal volume body of constant width in 3D (Meissner conjecture / Blaschke-Lebesgue in R^3) | 8 | 5 | 2 (sphere; one periodic coordinate) | 1 |
| 74 | math-53 | Strongest column (optimal cross-section against buckling) | 7 | 6 | 1 | 1 |
| 75 | math-55 | Hodges-Lehmann bound: minimal Pitman efficiency of Wilcoxon vs t-test | 6 | 7 | 1 | 1 |
| 76 | math-63 | Second autocorrelation inequality | 8 | 5 | 1 | 1 |
| 77 | math-67 | Maximizing Neumann Laplacian eigenvalues (Szegő-Weinberger and beyond) | 7 | 6 | 1 (periodic) | 1 |
| 78 | math-71 | Minimal-volume body of constant width in 3D (Meissner conjecture) | 8 | 5 | 2 (sphere, one periodic coordinate) | 1 |
| 79 | math-76 | Optimal column against buckling (Lagrange / Tadjbakhsh-Keller / Cox-Overton) | 7 | 6 | 1 | 1 |
| 80 | math-80 | Best rational approximation of exp(-x) on [0,∞): Halphen's 1/9 problem | 6 | 7 | 1 | 2 |
| 81 | math-81 | Optimal interpolation nodes (minimal Lebesgue constant) on interval and triangle | 6 | 7 | 1 (interval) or 2 (triangle) | 1 or 2 |
| 82 | math-84 | Bayesian (pseudo-Bayesian) D-optimal designs for nonlinear regression | 6 | 7 | 1 (2 for two-factor designs) | 1 |
| 83 | math-97 | Minimal-volume 3D body of constant width (Meissner conjecture) | 8 | 5 | 2 | 1 |
| 84 | math-100 | Maximizing Neumann Laplacian eigenvalues μ_k/Ω/ in the plane | 7 | 6 | 1 | 1 |
| 85 | math-102 | Composite membrane / Krein problem: optimal two-density drum | 6 | 7 | 2 | 1 |
| 86 | math-110 | Lebesgue-optimal interpolation nodes on the triangle | 6 | 7 | 1 (or 2) | 1 (or 2) |
| 87 | math-116 | Huber's least favorable distribution (minimum Fisher information in a contamination neighborhood) | 6 | 7 | 1 | 1 |
| 88 | math-129 | Fuller's problem (chattering optimal control) | 6 | 7 | 1 | 1 |
| 89 | math-140 | Zolotarev's best rational approximation of sign(x) on two intervals | 6 | 7 | 1 | 2 |
| 90 | math-4 | Bourgain-Clozel-Kahane sign uncertainty principle in dimension 1 | 7.5 | 5 | 1 | 1 |
| 91 | math-19 | Optimal interpolation nodes: minimal Lebesgue constant on [-1,1] | 5.5 | 7 | 1 | 1 |
| 92 | math-38 | Weak (1,1) constant of the centered Hardy-Littlewood maximal operator in 1D | 7.5 | 5 | 1 | 1 |
| 93 | math-46 | Maximal Laplace-Beltrami eigenvalues on tori in a conformal class (Kao-Lai-Osting) | 6.5 | 6 | 2 (both periodic) | 1 |
| 94 | math-58 | D-optimal approximate design for cubic polynomial regression on the disk or triangle | 5.5 | 7 | 2 | 1 |
| 95 | math-69 | Polygonal Faber-Krahn (Polya-Szegő conjecture) | 7.5 | 5 | 1 | 2 |
| 96 | math-70 | Optimal spectral partitions (minimal max/sum of first eigenvalues) | 6.5 | 6 | 2 | 3 (m=3; up to 5) |
| 97 | math-103 | Optimal thermal insulation of a disk (Bucur–Buttazzo–Nitsch symmetry breaking) | 6.5 | 6 | 1 (periodic) | 1 |
| 98 | math-113 | Optimal approximate designs for quadratic response surfaces on the square and disk (D-, A-, I-optimality) | 5.5 | 7 | 2 | 1 |
| 99 | math-114 | Worst-case Value-at-Risk of a sum under dependence uncertainty (copula design) | 6.5 | 6 | 2-3 | 1 |
| 100 | math-121 | Levinson-Conrey mollifier: proportion of Riemann zeta zeros on the critical line | 7.5 | 5 | 1 | 2 |
| 101 | math-123 | Off-diagonal sharp Hardy-Littlewood-Sobolev constant in 1D | 7.5 | 5 | 1 | 2 |
| 102 | math-124 | Beurling-Selberg box minorant problem in dimension 2 | 6.5 | 6 | 2 | 1 |
| 103 | math-134 | Sylvester-Klee problem in 3D: maximize expected volume of a random tetrahedron in a convex body | 7.5 | 5 | 2 (sphere) | 1 |
| 104 | math-141 | Huber's minimax robust design for approximately linear regression | 5.5 | 7 | 1 | 1 |
| 105 | math-14 | Blaschke-Lebesgue problem: minimal-area body of constant width | 5 | 7 | 1 | 1 |
| 106 | math-15 | Meissner conjecture: minimal-volume 3D body of constant width | 8 | 4 | 2 | 1 |
| 107 | math-20 | Good interpolation nodes on the triangle (Lebesgue constant / Fekete points) | 6 | 6 | 2 | 2 |
| 108 | math-21 | Weighted equilibrium measure in an external field (logarithmic potential theory) | 5 | 7 | 1 | 1 |
| 109 | math-33 | Signed autoconvolution constant (third autocorrelation problem) | 7 | 5 | 1 | 1 |
| 110 | math-57 | Optimal interpolation nodes on the triangle via a warp function (Lebesgue constant) | 6 | 6 | 1 | 1 |
| 111 | math-59 | Sharp Fourier extension (Tomas-Stein) constant for the circle, L2 to L6 | 7 | 5 | 1 (periodic) | 1-2 |
| 112 | math-79 | Tomas-Stein extension inequality on the circle: are constants extremal? | 7 | 5 | 1 (periodic) | 2 (real and imaginary parts) |
| 113 | math-87 | Kiefer-Weiss problem: minimax expected sample size sequential test | 6 | 6 | 1 | 2 |
| 114 | math-88 | Composite membrane / Krein extremal density problem | 6 | 6 | 2 | 1 |
| 115 | math-105 | Mania's example: the Lavrentiev phenomenon | 6 | 6 | 1 | 1 |
| 116 | math-107 | Logarithmic capacity of the square (continuous energy minimization) | 5 | 7 | 1 | 1 |
| 117 | math-122 | Optimal test function for the 1-level density bound on average analytic rank (Iwaniec-Luo-Sarnak) | 6 | 6 | 1 | 1 |
| 118 | math-131 | Cantrell-Cosner optimal habitat arrangement (indefinite-weight principal eigenvalue) | 6 | 6 | 2 | 1 |
| 119 | math-136 | Exact Kendall tau / Spearman rho region of copulas | 6 | 6 | 2 | 1 |
| 120 | math-139 | Minimax optimal kernel for estimating f(0) over a Holder class (optimal recovery) | 6 | 6 | 1 | 1 |
| 121 | math-142 | Quadratic optimal transport via the Brenier potential (Monge-Ampere benchmarks) | 6 | 6 | 2 | 1 |
| 122 | math-8 | Mania's example of the Lavrentiev phenomenon | 5.5 | 6 | 1 | 1 |
| 123 | math-83 | Rochet-Choné monopolist problem | 6.5 | 5 | 2 | 1 |
| 124 | math-89 | Hot spots conjecture: search for counterexamples | 7.5 | 4 | 1 (periodic) | 1 |
| 125 | math-112 | Minimax expected-length confidence intervals for a bounded normal mean | 5.5 | 6 | 1 | 1 |
| 126 | math-128 | Ulam's floating body problem in 2D (bodies floating in equilibrium in every orientation) | 6.5 | 5 | 1 (periodic) | 1 |
| 127 | math-138 | Chernoff's Bayes sequential test of the sign of a normal mean (optimal stopping boundary) | 5.5 | 6 | 1 | 1 |
| 128 | math-10 | Cheeger constant of the unit square | 5 | 6 | 2 | 1 |
| 129 | math-106 | Plateau problem for Schwarz's skew quadrilateral | 4 | 7 | 2 | 1 |
| 130 | math-133 | Absolutely minimizing Lipschitz extension: Aronsson's singular infinity-harmonic function | 5 | 6 | 2 | 1 |
| 131 | math-60 | Polya-Szego buckling conjecture (clamped plate buckling eigenvalue) | 6.5 | 4 | 1 (periodic) | 1 |
| 132 | math-77 | Manià's Lavrentiev-gap problem | 5.5 | 5 | 1 | 1 |
| 133 | math-132 | Polya's torsion-eigenvalue functional T(Omega) lambda_1(Omega)//Omega/ for convex planar domains | 6.5 | 4 | 1 (periodic) | 1 |
| 134 | math-9 | Plateau problem for graphs: Scherk / minimal surface equation benchmarks | 4 | 6 | 2 | 1 |
| 135 | math-29 | Nash inequality sharp constant (Carlen-Loss) | 5 | 5 | 1-2 | 1 |
| 136 | math-42 | Three-dimensional moving sofa through a snake corridor with two perpendicular turns | 6 | 4 | 1 | 3 (up to 6 with free rotations) |
| 137 | math-78 | Plateau problem for a graph: Scherk-type minimal surface | 4 | 6 | 2 | 1 |
| 138 | math-90 | Huber's minimax M-estimation under Kolmogorov neighborhoods (least informative distribution) | 5 | 5 | 1 | 1 |
| 139 | math-117 | Optimal eigenvalue shrinkage in the spiked covariance model | 5 | 5 | 1 | 1 |
| 140 | math-125 | Karlin's conjecture: Landau-Kolmogorov inequality on a finite interval | 6 | 4 | 1 | 1 |
| 141 | math-86 | Approximately least favorable distributions for tests with nuisance parameters (Elliott-Müller-Watson) | 5 | 4 | 1 (2 for two nuisances) | 1 |
| 142 | math-25 | Minimal Fisher information on a bounded interval (van Trees / Bayesian Cramer-Rao prior) | 3 | 5 | 1-3 | 1 |

## Physics (139)

| # | id | problem | appeal | feas. | d | k |
|---|---|---|---|---|---|---|
| 1 | physics-97 | Capacitance of the unit cube via Thomson's principle | 8 | 9 | 2 | 1 |
| 2 | physics-47 | Ceviche photonic inverse-design challenges (bend, mode converter, splitter, WDM) | 8 | 8 | 2 | 1 |
| 3 | physics-59 | Newton's problem of minimal resistance (non-radial bodies) | 9 | 7 | 2 | 1 |
| 4 | physics-90 | Newton's body of minimal resistance (non-radial) | 9 | 7 | 2 | 1 |
| 5 | physics-93 | Potential shape maximizing the intrinsic first hyperpolarizability (Kuzyk limit) | 8 | 8 | 1 | 1 |
| 6 | physics-1 | Newton's problem of minimal resistance (non-radial convex bodies) | 9 | 6 | 2 | 1 |
| 7 | physics-3 | Goddard rocket problem (COPS #10) | 7 | 8 | 1 | 1 |
| 8 | physics-13 | Ceviche photonic inverse-design challenges (waveguide bend, mode converter, splitter, WDM) | 8 | 7 | 2 | 1 |
| 9 | physics-14 | Maximal 2D photonic band gap | 8 | 7 | 2 (periodic) | 1 |
| 10 | physics-17 | Optimal stroke of Purcell's three-link swimmer | 7 | 8 | 1 (periodic) | 2 |
| 11 | physics-35 | ConStellaration stellarator plasma-boundary benchmarks | 9 | 6 | 2 (both periodic) | 2 |
| 12 | physics-46 | Maximal photonic band gap in 2D photonic crystals | 8 | 7 | 2 (both periodic) | 1 |
| 13 | physics-52 | Optimal pupil apodization for exoplanet coronagraphy | 7 | 8 | 1 (2 for non-symmetric shaped pupils) | 1 |
| 14 | physics-68 | Maximal TM band gap of a 2D photonic crystal | 8 | 7 | 2 (periodic) | 1 |
| 15 | physics-82 | Common apparent horizon of two black holes (Brill-Lindquist) | 7 | 8 | 1 (axisymmetric) or 2 | 1 |
| 16 | physics-86 | Figure-eight three-body choreography by action minimization | 7 | 8 | 1 (periodic) | 2 |
| 17 | physics-88 | Goddard rocket maximum altitude (with singular arc) | 7 | 8 | 1 | 1 |
| 18 | physics-2 | Figure-eight three-body choreography via action minimization | 7 | 7 | 1 (periodic) | 2 |
| 19 | physics-30 | Strongest column (Lagrange-Clausen problem) | 7 | 7 | 1 | 1 |
| 20 | physics-32 | Periodic orbits of the planar three-body problem (figure-eight and beyond) | 8 | 6 | 1 (periodic) | 2 (choreography) or 4 (general) |
| 21 | physics-36 | Near-axis quasisymmetric stellarator design (pyQSC) | 7 | 7 | 1 (periodic) | 2 |
| 22 | physics-43 | Equilibrium shapes of lipid vesicles (Helfrich bending energy) | 7 | 7 | 1 | 1 |
| 23 | physics-48 | Metagrating / diffraction-grating efficiency benchmark | 7 | 7 | 1-2 (periodic) | 1 |
| 24 | physics-49 | Optimal phase grating for 1-to-N beam splitting | 6 | 8 | 1 (or 2) | 1 |
| 25 | physics-56 | Raman's harmonic drum: loading profile of a tabla/mridangam membrane | 7 | 7 | 1 (or 2) | 1 |
| 26 | physics-64 | Apodized-pupil / shaped-pupil coronagraph for exoplanet imaging | 7 | 7 | 1 (radial) or 2 | 1 |
| 27 | physics-72 | Near-axis quasisymmetric stellarator: optimal magnetic-axis shape (pyQSC) | 7 | 7 | 1 (periodic) | 2 |
| 28 | physics-80 | Marimba/xylophone bar undercut tuning (1:4:10 overtones) | 6 | 8 | 1 | 1 |
| 29 | physics-83 | Equilibrium shape of a lipid vesicle (Helfrich bending energy) | 7 | 7 | 1 | 1 |
| 30 | physics-87 | Bryson-Ho maximum-radius low-thrust orbit transfer | 6 | 8 | 1 | 1 |
| 31 | physics-96 | Broadband, B1-robust NMR/MRI inversion pulse | 7 | 7 | 1 | 2 |
| 32 | physics-99 | Optimal continuous-phase grating beam splitter (1xN fan-out) | 6 | 8 | 1 (periodic) | 1 |
| 33 | physics-102 | Apodized-pupil coronagraph for exoplanet imaging | 7 | 7 | 1 | 1 |
| 34 | physics-104 | Lighthill's optimal flagellar waveform (resistive force theory) | 6 | 8 | 1 (periodic) | 1 |
| 35 | physics-106 | Quasisymmetric stellarator design via the near-axis expansion (magnetic-axis shape) | 7 | 7 | 1 (periodic) | 2 |
| 36 | physics-112 | Red blood cell shape from Helfrich bending energy | 7 | 7 | 1 | 1 |
| 37 | physics-115 | False-vacuum decay: bounce action of a Coleman bubble (single- and two-field) | 7 | 7 | 1 | 1-2 |
| 38 | physics-116 | Skyrme model B=1 hedgehog: minimal-energy profile function | 6 | 8 | 1 | 1 |
| 39 | physics-125 | Hydrogen atom ground state in a strong magnetic field | 6 | 8 | 2 | 1 |
| 40 | physics-130 | Optimal transient growth in plane Poiseuille flow | 5 | 9 | 1 | 2 |
| 41 | physics-4 | Maximum-radius low-thrust orbit transfer (Bryson-Ho) | 6 | 7 | 1 | 1 |
| 42 | physics-7 | Metagrating diffraction-efficiency maximization | 7 | 6 | 1 (periodic) | 1 |
| 43 | physics-20 | Near-axis quasisymmetric stellarator: magnetic axis shape | 7 | 6 | 1 (periodic) | 2 |
| 44 | physics-22 | Onsager isotropic-nematic transition of hard rods | 6 | 7 | 1 | 1 |
| 45 | physics-24 | Xylophone / marimba bar undercut tuning | 6 | 7 | 1 | 1 |
| 46 | physics-27 | Minimal-work finite-time protocol for a Brownian particle (Schmiedl-Seifert) | 5 | 8 | 1 | 1 |
| 47 | physics-29 | Vesicle / red blood cell shape from Helfrich bending energy | 7 | 6 | 1 | 1 |
| 48 | physics-34 | Ground state of a rotating Bose-Einstein condensate (vortex lattice) | 6 | 7 | 2 | 2 |
| 49 | physics-37 | Stellarator coil design for the Landreman-Paul precise QA field | 7 | 6 | 1 (periodic) | 3 (per coil) |
| 50 | physics-38 | Wall-to-wall optimal heat transport | 7 | 6 | 2 (one periodic) | 1 |
| 51 | physics-41 | Optimal finite-time driving protocol of a Brownian particle (Schmiedl-Seifert) | 5 | 8 | 1 | 1 |
| 52 | physics-45 | DRAG-type pulse shaping for a superconducting transmon qubit | 6 | 7 | 1 | 2 |
| 53 | physics-55 | Marimba/xylophone bar undercut tuning | 6 | 7 | 1 | 1 |
| 54 | physics-57 | Maximum-radius low-thrust orbit transfer (Bryson's orbit-raising problem) | 6 | 7 | 1 | 1 |
| 55 | physics-58 | Volume-to-point heat conduction (Bejan's constructal problem) | 6 | 7 | 2 | 1 |
| 56 | physics-60 | Maximum-radius low-thrust orbit transfer (Bryson-Ho orbit raising) | 6 | 7 | 1 | 1 |
| 57 | physics-66 | High-efficiency large-angle diffraction grating / metagrating | 7 | 6 | 1 (periodic) or 2 (periodic) | 1 |
| 58 | physics-71 | Stellarator coil design (stage-two, SIMSOPT precise QA) | 7 | 6 | 1 (periodic) + coil index | 3 |
| 59 | physics-73 | Fast atom transport with optical tweezers (Quantum Moves 'BringHomeWater') | 7 | 6 | 1 | 2 |
| 60 | physics-76 | Optimal stroke of the Najafi-Golestanian three-sphere swimmer | 6 | 7 | 1 (periodic) | 2 |
| 61 | physics-81 | Minimum-work finite-time protocol for a Brownian particle (Schmiedl-Seifert) | 5 | 8 | 1 | 1 |
| 62 | physics-91 | Helium atom ground state with an explicitly correlated trial function | 7 | 6 | 3 | 1 |
| 63 | physics-95 | Leakage-free fast X gate on a transmon qubit (DRAG problem) | 6 | 7 | 1 | 2 |
| 64 | physics-110 | Undercut tuning of a marimba/xylophone bar | 6 | 7 | 1 | 1 |
| 65 | physics-113 | Maximum neutron-star mass under causality and GW170817 tidal constraints | 7 | 6 | 1 | 1 |
| 66 | physics-114 | Minimal-work finite-time protocol for a Brownian particle in a harmonic trap | 5 | 8 | 1 | 1 |
| 67 | physics-118 | Drive-bunch current profile maximizing the plasma-wakefield transformer ratio | 6 | 7 | 1 | 1 |
| 68 | physics-122 | Robust STIRAP pulse shapes for three-level population transfer | 6 | 7 | 1 | 2 |
| 69 | physics-129 | Nematic liquid crystal in a square well (Landau-de Gennes) | 6 | 7 | 2 | 2 |
| 70 | physics-131 | Energy-minimizing wing kinematics for hovering insect flight | 7 | 6 | 1 (periodic) | 3 |
| 71 | physics-134 | Church/carillon bell profile for harmonic partials (major-third bell) | 8 | 5 | 1 | 2 |
| 72 | physics-136 | Electron lens of minimal spherical aberration (Scherzer limit) | 6 | 7 | 1 | 1 |
| 73 | physics-5 | Graded-index lens rediscovery: Luneburg / perfect focusing | 5 | 7 | 1 | 1 |
| 74 | physics-6 | Phase-only beam shaping to a flat-top (phase retrieval) | 6 | 6 | 2 | 1 |
| 75 | physics-8 | Variational ground state of the helium atom | 7 | 5 | 3 | 1 |
| 76 | physics-10 | Quantum optimal control: spin-chain state transfer / gate synthesis (GRAPE benchmark) | 6 | 6 | 1 | 2 |
| 77 | physics-11 | Vortex lattice ground state of a rotating Bose-Einstein condensate | 6 | 6 | 2 | 2 |
| 78 | physics-16 | Minimum-drag body in Stokes flow (Pironneau-Bourot shape) | 6 | 6 | 1 | 1 |
| 79 | physics-18 | Michell ship hull of minimum wave resistance | 6 | 6 | 2 | 1 |
| 80 | physics-19 | Stellarator coil design for precise quasisymmetry (SIMSOPT stage-2) | 7 | 5 | 1 (periodic) per coil | 3 |
| 81 | physics-21 | Classical DFT: hard rods at a hard wall (Percus functional) | 4 | 8 | 1 | 1 |
| 82 | physics-26 | Volume-to-point heat conduction (constructal cooling problem) | 6 | 6 | 2 | 1 |
| 83 | physics-31 | Asteroid shape that maximizes surface gravity at a point | 5 | 7 | 1 (or 2 without assumed symmetry) | 1 |
| 84 | physics-33 | Thomas-Fermi(-Dirac-von Weizsacker) atom energy | 5 | 7 | 1 (radial); 3 for molecules | 1 |
| 85 | physics-39 | Minimum-drag body in Stokes flow (Pironneau's problem) | 6 | 6 | 1 | 1 |
| 86 | physics-42 | Finite-time Landauer erasure with minimal work | 7 | 5 | 2 | 1 |
| 87 | physics-50 | Gradient-index lens design (rediscovering the Luneburg/Maxwell fisheye lens) | 5 | 7 | 1 | 1 |
| 88 | physics-51 | Broadband omnidirectional antireflection coating (graded-index profile) | 5 | 7 | 1 | 1 |
| 89 | physics-63 | Phase-only hologram / diffractive optical element design (phase retrieval) | 6 | 6 | 2 | 1 |
| 90 | physics-65 | Broadband gradient-index antireflection coating | 5 | 7 | 1 | 1 |
| 91 | physics-74 | Shortcut to adiabaticity: minimum-time trap expansion/cooling | 5 | 7 | 1 | 1 |
| 92 | physics-75 | Minimum-drag body of revolution in Stokes flow | 6 | 6 | 1 | 1 |
| 93 | physics-84 | Shape of a planet maximizing surface gravity at one point | 5 | 7 | 1 (axisymmetric) or 2 | 1 |
| 94 | physics-85 | Ginzburg-Landau vortex lattice in a type-II superconductor | 6 | 6 | 2 (periodic) | 2 (3 with vector potential) |
| 95 | physics-89 | Hang glider range in a thermal updraft | 6 | 6 | 1 | 1 |
| 96 | physics-100 | Graded-index broadband antireflection profile | 5 | 7 | 1 | 1 |
| 97 | physics-103 | Minimum-drag body of fixed volume in Stokes flow | 6 | 6 | 1 | 1 |
| 98 | physics-107 | Stellarator coil design (stage-2 Biot-Savart coil optimization) | 7 | 5 | 1 (periodic) or 2 | 3 |
| 99 | physics-108 | Abrikosov vortex lattice from the Ginzburg-Landau functional | 6 | 6 | 2 (periodic) | 2 |
| 100 | physics-109 | Acoustic horn shape for broadband impedance matching | 5 | 7 | 1 | 1 |
| 101 | physics-111 | Volume-to-point heat conduction (Bejan) material distribution | 6 | 6 | 2 | 1 |
| 102 | physics-117 | Isolated chiral magnetic skyrmion in a thin film (Dzyaloshinskii-Moriya) | 6 | 6 | 1-2 | 1-2 |
| 103 | physics-121 | Gravity-tunnel brachistochrone through a realistic (PREM) Earth | 5 | 7 | 1 | 1 |
| 104 | physics-126 | Block-copolymer microphase morphology via the Ohta-Kawasaki functional | 6 | 6 | 2 (periodic) | 1 |
| 105 | physics-137 | Freeform illumination lens: point source to uniform rectangle | 6 | 6 | 2 | 1 |
| 106 | physics-138 | Aspheric singlet / imaging lens surface design minimizing RMS spot over the field | 6 | 6 | 1 | 2 |
| 107 | physics-139 | Superresolving pupil filter (Toraldo di Francia problem) | 6 | 6 | 1 | 2 |
| 108 | physics-9 | Hydrogen molecular ion H2+ ground state | 4 | 7 | 2 | 1 |
| 109 | physics-15 | Scattering-cancellation cloak: graded coating minimizing scattering of a cylinder | 5 | 6 | 1 | 1 |
| 110 | physics-23 | Abrikosov vortex lattice in Ginzburg-Landau theory | 6 | 5 | 2 | 2 |
| 111 | physics-25 | Acoustic horn shape optimization (Webster horn) | 5 | 6 | 1 | 1 |
| 112 | physics-54 | Acoustic horn shape for minimal reflection (Bangtsson-Noreland-Berggren) | 5 | 6 | 1 | 1 |
| 113 | physics-61 | Low-thrust interplanetary transfer (Earth-Mars, Sims-Flanagan / continuous thrust) | 6 | 5 | 1 | 3 |
| 114 | physics-67 | Scattering-cancellation cloak: radial permittivity profile | 5 | 6 | 1 | 1-2 |
| 115 | physics-77 | Optimal stirring protocol for passive-scalar mixing | 6 | 5 | 1 | 2-3 |
| 116 | physics-78 | Control of the chaotic Kuramoto-Sivashinsky equation | 6 | 5 | 1 (time) or 2-3 (feedback) | 4 (or 1 with a single actuator) |
| 117 | physics-79 | Acoustic horn profile for maximum transmission | 5 | 6 | 1 | 1 |
| 118 | physics-92 | H2+ molecular ion ground state in prolate spheroidal coordinates | 4 | 7 | 2 | 1 |
| 119 | physics-94 | Landau-Zener transition at the quantum speed limit | 5 | 6 | 1 | 1 |
| 120 | physics-119 | Shape of a developable Möbius strip (Sadowsky-Wunderlich functional) | 7 | 4 | 1 (periodic) | 2 |
| 121 | physics-123 | Laser pulse shaping for maximal field-free molecular alignment | 5 | 6 | 1 | 1 |
| 122 | physics-124 | Selective vibrational excitation of a Morse oscillator (OH bond) | 5 | 6 | 1 | 1 |
| 123 | physics-127 | Phase-field crystal (Swift-Hohenberg) ground state: stripes vs hexagons | 5 | 6 | 2 (periodic) | 1 |
| 124 | physics-128 | Polymer brush density profile (strong-stretching self-consistent field) | 5 | 6 | 1 | 1 |
| 125 | physics-28 | Maximum neutron-star mass over causal equations of state | 5 | 5 | 1 | 1 |
| 126 | physics-40 | Most efficient microswimmer: optimal squirmer slip velocity | 5 | 5 | 1 (2 for non-axisymmetric strokes) | 1 |
| 127 | physics-44 | Maximum neutron-star mass with a causal equation of state | 5 | 5 | 1 | 1 |
| 128 | physics-53 | Optimal magnetization of a permanent-magnet assembly (Halbach cylinder and beyond) | 4 | 6 | 2 (one periodic) | 1 (or 2 with material density) |
| 129 | physics-62 | Gaussian-to-flat-top refractive beam shaper | 4 | 6 | 1 (radial) or 2 (freeform) | 1 |
| 130 | physics-70 | Gradient / shim coil design on a cylinder (stream-function method) | 4 | 6 | 2 (one periodic) | 1 |
| 131 | physics-101 | Refractive-index profile of a graded-index multimode fiber minimizing intermodal dispersion | 5 | 5 | 1 | 1 |
| 132 | physics-105 | Supersonic minimum-wave-drag body with constraints (Sears-Haack and variants) | 4 | 6 | 1 | 1 |
| 133 | physics-120 | Equilibrium shapes of a rotating charged/self-gravitating liquid drop | 6 | 4 | 2 (sphere) | 1 |
| 134 | physics-132 | Minimum-mass cooling fin profile (Schmidt's problem) | 4 | 6 | 1 | 1 |
| 135 | physics-133 | Maximum-power piston trajectory of an endoreversible heat engine (finite-time thermodynamics) | 5 | 5 | 1 (periodic) | 1-2 |
| 136 | physics-135 | Optimized Schroeder diffuser well-depth profile | 5 | 5 | 1 (periodic) | 1 |
| 137 | physics-12 | Halbach-type permanent magnet: magnetization field for maximal uniform bore field | 4 | 5 | 2 | 1 |
| 138 | physics-69 | Optimal magnetization pattern of a permanent-magnet cylinder (Halbach) | 4 | 5 | 2 (one periodic) or 1 | 1 |
| 139 | physics-98 | Optimal magnetization direction in a permanent-magnet (Halbach) cylinder | 4 | 5 | 2 (one periodic) | 1 |

## Engineering (139)

| # | id | problem | appeal | feas. | d | k |
|---|---|---|---|---|---|---|
| 1 | engineering-32 | MBB beam minimum-compliance topology optimization (top88 benchmark) | 8 | 8 | 2 | 1 |
| 2 | engineering-68 | Strongest clamped-clamped column (Lagrange/Clausen problem) | 7 | 9 | 1 | 1 |
| 3 | engineering-94 | MBB-beam minimum-compliance topology optimization (Sigmund 99/88-line benchmark) | 8 | 8 | 2 | 1 |
| 4 | engineering-1 | MBB beam minimum-compliance topology optimization (88-line benchmark) | 8 | 7 | 2 | 1 |
| 5 | engineering-10 | Airfoil shape optimization for maximum L/D (NeuralFoil/XFOIL) | 8 | 7 | 1 | 2 |
| 6 | engineering-17 | Metagrating beam deflector (invrs-gym / Fan group benchmark) | 8 | 7 | 2 (periodic x periodic) or 1 (periodic) | 1 |
| 7 | engineering-33 | Strongest column (Lagrange-Clausen problem) with clamped ends | 7 | 8 | 1 | 1 |
| 8 | engineering-34 | Newton's problem of minimal resistance (nonradial convex bodies) | 8 | 7 | 2 | 1 |
| 9 | engineering-37 | Airfoil shape optimization with NeuralFoil/XFoil (max L/D at fixed lift) | 8 | 7 | 1 | 2 |
| 10 | engineering-38 | Hang glider range maximization (COPS / Bulirsch et al.) | 7 | 8 | 1 | 1 |
| 11 | engineering-59 | Goddard rocket maximum-altitude problem (COPS / Betts) | 7 | 8 | 1 | 1 |
| 12 | engineering-62 | Airfoil shape drag minimization with NeuralFoil/XFoil | 8 | 7 | 1 | 2 |
| 13 | engineering-64 | Catalyst mixing in a tubular reactor (Gunn & Thomas; COPS 14) | 6 | 9 | 1 | 1 |
| 14 | engineering-67 | MBB beam / cantilever minimum-compliance topology optimization | 8 | 7 | 2 | 1 |
| 15 | engineering-86 | Goddard rocket: maximum-altitude thrust program (COPS) | 7 | 8 | 1 | 1 |
| 16 | engineering-90 | Prandtl's bell-shaped span load: minimum induced drag under a bending-moment constraint | 7 | 8 | 1 | 1 |
| 17 | engineering-91 | Airfoil drag minimization at fixed lift (NeuralFoil / XFoil) | 8 | 7 | 1 | 2 |
| 18 | engineering-93 | The strongest column: optimal tapering against buckling (Clausen/Keller/Cox-Overton) | 7 | 8 | 1 | 1 |
| 19 | engineering-129 | MRI selective excitation RF pulse design (Bloch equation, SLR benchmark) | 7 | 8 | 1 | 2 |
| 20 | engineering-5 | Goddard rocket maximum altitude (COPS) | 7 | 7 | 1 | 1 |
| 21 | engineering-6 | Hang glider maximum range in a thermal (COPS) | 7 | 7 | 1 | 1 |
| 22 | engineering-9 | Wing span-load for minimum induced drag with root-bending constraint (Prandtl 1933) | 7 | 7 | 1 | 1 |
| 23 | engineering-16 | Ceviche challenges: photonic waveguide bend / mode converter / WDM | 8 | 6 | 2 | 1 |
| 24 | engineering-35 | Prandtl's bell-shaped spanload: minimum induced drag with root-bending constraint | 7 | 7 | 1 | 1 |
| 25 | engineering-40 | Catalyst mixing in a plug-flow reactor (COPS 14, Gunn-Thomas) | 6 | 8 | 1 | 1 |
| 26 | engineering-43 | Ceviche Challenges photonic inverse design (waveguide bend, mode converter, beam splitter, WDM) | 8 | 6 | 2 | 1 |
| 27 | engineering-44 | Metagrating beam deflector (invrs-gym metagrating, Jiang-Fan benchmark) | 8 | 6 | 2 (1 for the 1D grating variant) | 1 |
| 28 | engineering-60 | Maximum-radius low-thrust orbit transfer (Bryson & Ho) | 6 | 8 | 1 | 1 |
| 29 | engineering-61 | Hang glider range maximization in a thermal (Bulirsch et al.; COPS) | 7 | 7 | 1 | 1 |
| 30 | engineering-63 | Wing span-load design with bending-moment constraint (Prandtl 1933 bell) | 7 | 7 | 1 | 1 |
| 31 | engineering-70 | Ceviche challenges: photonic mode converter / waveguide bend / WDM | 8 | 6 | 2 | 1 |
| 32 | engineering-87 | Hang glider maximum range in a thermal updraft (COPS) | 7 | 7 | 1 | 1 |
| 33 | engineering-88 | Space Shuttle reentry with maximum crossrange | 7 | 7 | 1 | 2 |
| 34 | engineering-95 | Ceviche photonic inverse-design challenges (waveguide bend, mode converter) | 8 | 6 | 2 | 1 |
| 35 | engineering-101 | Catalyst mixing in a tubular reactor (Gunn-Thomas, COPS) | 6 | 8 | 1 | 1 |
| 36 | engineering-115 | Supersonic aircraft minimum time-to-climb (Bryson F-4 problem) | 7 | 7 | 1 | 1 |
| 37 | engineering-116 | Dynamic soaring of a glider/albatross: minimum wind-gradient periodic loop (Zhao 2004) | 7 | 7 | 1 (periodic) | 2 |
| 38 | engineering-117 | Wind-turbine rotor blade chord and twist distribution for maximum power/AEP (BEM, NREL 5-MW) | 7 | 7 | 1 | 2 |
| 39 | engineering-120 | Hydrodynamic slider bearing film profile for maximum load capacity (Rayleigh step problem) | 6 | 8 | 1 or 2 | 1 |
| 40 | engineering-136 | Capacity-achieving input distribution for the amplitude-constrained Gaussian channel (Smith 1971) | 6 | 8 | 1 | 1 |
| 41 | engineering-2 | Strongest column (Lagrange/Clausen problem) | 7 | 6 | 1 | 1 |
| 42 | engineering-7 | Space Shuttle reentry maximum crossrange (Betts) | 7 | 6 | 1 | 2 |
| 43 | engineering-11 | Thin-ship hull of minimum wave resistance (Michell integral) | 7 | 6 | 2 | 1 |
| 44 | engineering-19 | Catalyst mixing in a tubular reactor (COPS / Gunn-Thomas) | 6 | 7 | 1 | 1 |
| 45 | engineering-20 | Fed-batch bioreactor feed-rate profile (Park-Ramirez secreted protein) | 6 | 7 | 1 | 1 |
| 46 | engineering-21 | Lithium-ion battery fast-charging protocol (PyBaMM) | 7 | 6 | 1 | 1 |
| 47 | engineering-22 | Hybrid electric vehicle energy management on a standard drive cycle | 7 | 6 | 1 (open loop) or 2 (feedback on SOC) | 1 |
| 48 | engineering-23 | Wind-farm wake steering: yaw-offset lookup table (FLORIS) | 7 | 6 | 2 (direction periodic, speed) | 2-3 |
| 49 | engineering-24 | Freeway ramp metering on a cell-transmission model | 6 | 7 | 1 | 1-3 |
| 50 | engineering-25 | Anti-angiogenic cancer therapy scheduling (Hahnfeldt model, Ledzewicz-Schättler) | 6 | 7 | 1 | 1 |
| 51 | engineering-28 | Time-optimal path parameterization of a robot manipulator (TOPP) | 5 | 8 | 1 | 1 |
| 52 | engineering-31 | Pendulum swing-up feedback policy u(theta, theta_dot) | 5 | 8 | 2 (one periodic) | 1 |
| 53 | engineering-39 | Low-thrust orbit raising (Bryson-Ho maximum radius transfer) | 6 | 7 | 1 | 1 |
| 54 | engineering-41 | Park-Ramirez fed-batch bioreactor (secreted protein production) | 6 | 7 | 1 | 1 |
| 55 | engineering-46 | Low-autocorrelation polyphase radar codes (phase function design) | 7 | 6 | 1 | 1 |
| 56 | engineering-48 | Minimum-lap-time racing line | 7 | 6 | 1 (periodic) | 1 |
| 57 | engineering-49 | Wind farm layout (IEA Wind Task 37 case study, turbine density) | 8 | 5 | 2 | 1 |
| 58 | engineering-56 | Volume-to-point heat conduction (Bejan's problem) | 6 | 7 | 2 | 1 |
| 59 | engineering-75 | Lithium-ion fast-charging current profile (PyBaMM) | 7 | 6 | 1 | 1 |
| 60 | engineering-76 | Wind-farm wake steering yaw schedule (FLORIS) | 7 | 6 | 2 (direction periodic, speed) | 3 |
| 61 | engineering-89 | Low-thrust orbit raising: maximum final radius (Bryson-Ho) | 6 | 7 | 1 | 1 |
| 62 | engineering-96 | Graded-index broadband omnidirectional antireflection coating | 6 | 7 | 1 | 1 |
| 63 | engineering-97 | Klopfenstein optimal impedance taper | 5 | 8 | 1 | 1 |
| 64 | engineering-102 | Optimal temperature profile of a batch reactor with consecutive reactions | 5 | 8 | 1 | 1 |
| 65 | engineering-103 | Fed-batch bioreactor feed-rate optimization (Park-Ramirez secreted protein) | 6 | 7 | 1 | 1 |
| 66 | engineering-104 | Lithium-ion fast-charging current protocol (PyBaMM) | 7 | 6 | 1 | 1 |
| 67 | engineering-111 | Time-optimal path parameterization of a robot arm / CNC toolpath | 5 | 8 | 1 | 1 |
| 68 | engineering-119 | Energy-efficient train driving on a hilly route (Howlett-Pudney optimal train control) | 6 | 7 | 1 | 1 |
| 69 | engineering-122 | Marimba/xylophone bar undercut for harmonic tuning | 6 | 7 | 1 | 1 |
| 70 | engineering-126 | Fiber Bragg grating apodization/chirp synthesis for a target spectrum | 6 | 7 | 1 | 2 |
| 71 | engineering-8 | Minimum wave-drag body of revolution (Sears-Haack / von Karman) | 5 | 7 | 1 | 1 |
| 72 | engineering-12 | Optimum tapered transmission-line impedance transformer (Klopfenstein taper) | 5 | 7 | 1 | 1 |
| 73 | engineering-15 | Low-autocorrelation-sidelobe polyphase radar waveform | 7 | 5 | 1 | 1 |
| 74 | engineering-18 | Broadband antireflection coating refractive-index profile | 6 | 6 | 1 | 1 |
| 75 | engineering-26 | IMRT fluence map optimization on the CORT dataset | 6 | 6 | 3 (or 2 with k = #beams) | 1 |
| 76 | engineering-29 | Cart-pole swing-up minimum-effort trajectory | 5 | 7 | 1 | 1 |
| 77 | engineering-30 | Open-loop periodic gait for MuJoCo Swimmer / Hopper | 6 | 6 | 1 (periodic) | 2 (Swimmer) up to 6 |
| 78 | engineering-42 | Optimal temperature profile for consecutive reactions in a batch/tubular reactor | 5 | 7 | 1 | 1 |
| 79 | engineering-47 | Aperiodic (sparse) linear antenna array: minimum peak sidelobe via element density | 6 | 6 | 1 | 1 |
| 80 | engineering-50 | Radiotherapy fluence map optimization (TROTS) | 6 | 6 | 2 (or 3 with beam index) | 1-3 |
| 81 | engineering-53 | Freeway ramp metering on a METANET/CTM corridor | 6 | 6 | 1 (or 2 with ramp index) | 1-3 |
| 82 | engineering-55 | Acoustic horn shape optimization (Webster horn) | 6 | 6 | 1 | 1 |
| 83 | engineering-57 | Open-loop periodic gait for MuJoCo Swimmer | 6 | 6 | 1 (periodic) | 2 |
| 84 | engineering-65 | Batch reactor temperature profile for consecutive reactions A->B->C | 5 | 7 | 1 | 1 |
| 85 | engineering-66 | Park-Ramirez fed-batch bioreactor (secreted protein) | 6 | 6 | 1 | 1 |
| 86 | engineering-69 | Volume-to-point heat conduction (Bejan's constructal problem) | 6 | 6 | 2 | 1 |
| 87 | engineering-71 | Graded-index broadband anti-reflection coating | 6 | 6 | 1 | 1 |
| 88 | engineering-72 | Tapered transmission-line impedance transformer (Klopfenstein) | 5 | 7 | 1 | 1 |
| 89 | engineering-73 | Constant-envelope radar waveform with low range sidelobes (PCFM) | 6 | 6 | 1 | 1 |
| 90 | engineering-78 | Pendulum swing-up feedback policy (Gym Pendulum-v1) | 5 | 7 | 2 (one periodic) | 1 |
| 91 | engineering-80 | Minimum-time robot arm motion (COPS robot arm) | 6 | 6 | 1 | 3 |
| 92 | engineering-81 | Freeway ramp metering on a cell-transmission / METANET model | 6 | 6 | 1-2 | 1-3 |
| 93 | engineering-82 | IMRT fluence map optimization (TROTS / CORT) | 6 | 6 | 2-3 | 1-3 |
| 94 | engineering-92 | Minimum supersonic wave-drag body of revolution (Sears-Haack) | 5 | 7 | 1 | 1 |
| 95 | engineering-99 | Nonlinear-FM radar waveform design for low range sidelobes | 6 | 6 | 1 | 1 |
| 96 | engineering-100 | Target-field design of a solenoid / gradient coil winding density | 5 | 7 | 1 | 1 |
| 97 | engineering-106 | Wind farm layout (IEA Wind Task 37 case study 1), cast as a curve/density of turbines | 7 | 5 | 1 (curve) or 2 (density) | 2 (curve) or 1 (density) |
| 98 | engineering-107 | Freeway ramp metering on a METANET / cell-transmission model | 6 | 6 | 1 | 1-3 |
| 99 | engineering-110 | Radiotherapy fluence-map optimization (IMRT, small 2-D phantom) | 6 | 6 | 1-2 | 3-5 |
| 100 | engineering-114 | Particle/robot-arm minimum-time maneuver (COPS robot arm, Vanderbei) | 6 | 6 | 1 | 3 |
| 101 | engineering-118 | Container crane anti-sway transfer (Augustin-Maurer / Teo et al. benchmark) | 5 | 7 | 1 | 2 |
| 102 | engineering-121 | Roller crowning profile for uniform contact pressure (Lundberg / logarithmic profile) | 6 | 6 | 1 | 1 |
| 103 | engineering-124 | Optimal viscous damper distribution over building height (Takewaki problem) | 5 | 7 | 1 | 1 |
| 104 | engineering-125 | Plate thickness distribution maximizing the fundamental frequency (Olhoff / Cheng-Olhoff) | 6 | 6 | 2 | 1 |
| 105 | engineering-128 | Freeform illumination lens/reflector for a prescribed irradiance (LED-to-uniform-rectangle) | 6 | 6 | 2 | 1 |
| 106 | engineering-131 | Activated-sludge wastewater plant aeration control (IWA Benchmark Simulation Model No. 1, BSM1) | 7 | 5 | 1 (periodic) or 1-2 | 1-3 |
| 107 | engineering-135 | Five-link planar biped periodic walking gait (Kelly 2017 / RABBIT) | 6 | 6 | 1 | 4-5 |
| 108 | engineering-139 | Heliostat field layout for a solar power tower as a mirror density (PS10 case) | 7 | 5 | 2 (one periodic) | 1 |
| 109 | engineering-3 | Rotating disc / flywheel of maximum energy per mass | 5 | 6 | 1 | 1 |
| 110 | engineering-27 | Basal insulin profile for type-1 diabetes (UVA/Padova simulator, simglucose) | 6 | 5 | 1 (periodic) | 1-2 |
| 111 | engineering-36 | Minimum wave-drag supersonic body (Sears-Haack / von Karman ogive) with extra constraints | 5 | 6 | 1 | 1 |
| 112 | engineering-45 | Diffractive 7x7 beam splitter metasurface (invrs-gym) | 6 | 5 | 2 | 1 |
| 113 | engineering-51 | Artificial pancreas insulin profile (UVA/Padova simulator via simglucose) | 6 | 5 | 1 (periodic) | 1-2 |
| 114 | engineering-54 | High-speed cam profile design for minimum residual follower vibration | 5 | 6 | 1 | 1 |
| 115 | engineering-74 | Shaped-beam (flat-top / cosecant-squared) line-source antenna synthesis | 5 | 6 | 1 | 2 |
| 116 | engineering-77 | Building HVAC setpoint schedule under time-of-use pricing | 5 | 6 | 1 (periodic) | 1 (or 2: heating and cooling setpoints) |
| 117 | engineering-83 | Artificial pancreas basal-insulin profile (UVA/Padova, simglucose) | 6 | 5 | 1 (periodic) | 1-2 |
| 118 | engineering-98 | Aperture/array amplitude taper for minimum sidelobes at given beamwidth | 4 | 7 | 1 | 1 (or 2 for complex excitation) |
| 119 | engineering-105 | Building HVAC: 24-h heating schedule under time-of-use prices and comfort band | 4 | 7 | 1 | 1 (2 for heating + storage charging) |
| 120 | engineering-108 | Cancer chemotherapy scheduling (Martin's Gompertz tumor model) | 5 | 6 | 1 | 1 |
| 121 | engineering-109 | Insulin delivery profile for type-1 diabetes (UVA/Padova simulator, simglucose) | 6 | 5 | 1 | 1-2 |
| 122 | engineering-113 | Cam profile design for minimum residual vibration (polydyne cams) | 5 | 6 | 1 | 1 |
| 123 | engineering-123 | Piezoelectric cantilever energy harvester width/thickness profile | 5 | 6 | 1 | 2 |
| 124 | engineering-127 | Graded-index multimode fiber refractive-index profile for maximum bandwidth | 5 | 6 | 1 | 1 |
| 125 | engineering-130 | Batch cooling crystallizer temperature profile (programmed cooling, Mullin-Nyvlt / Rawlings KNO3 model) | 5 | 6 | 1 | 1 |
| 126 | engineering-132 | Groundwater hydraulic capture / pump-and-treat design (Mayer et al. community problems) | 6 | 5 | 2 | 1 |
| 127 | engineering-133 | Nuclear reactor core fuel enrichment distribution for power flattening / minimum critical mass | 5 | 6 | 1 or 2 | 1 |
| 128 | engineering-134 | Reservoir operating policy for Lake Como (EMODPS direct policy search benchmark) | 6 | 5 | 2 (one periodic) | 1 |
| 129 | engineering-137 | Coat-hanger extrusion die manifold design for uniform sheet flow | 5 | 6 | 1 | 2 |
| 130 | engineering-138 | Batch distillation optimal reflux-ratio policy (maximum distillate problem) | 5 | 6 | 1 | 1 |
| 131 | engineering-13 | Continuous-aperture antenna illumination (Taylor/Dolph-Chebyshev pattern synthesis) | 4 | 6 | 1 (2 for planar/circular aperture) | 1-2 |
| 132 | engineering-52 | Optimal chemotherapy scheduling (de Pillis-Radunskaya tumour-immune model) | 5 | 5 | 1 | 1 |
| 133 | engineering-58 | Optimal pulse patterns for medium-voltage inverters (programmed PWM) | 6 | 4 | 1 (periodic) | 1 |
| 134 | engineering-79 | Mountain Car (continuous) policy | 4 | 6 | 2 | 1 |
| 135 | engineering-84 | Cancer chemotherapy dosing schedule (de Pillis-Radunskaya model) | 5 | 5 | 1 | 1 |
| 136 | engineering-85 | Laser power schedule for uniform melt pool in additive manufacturing | 5 | 5 | 1 (or 2 if P depends on layer and position) | 1 |
| 137 | engineering-112 | Laser power modulation along a scan path in laser powder-bed fusion | 5 | 5 | 1 | 1 |
| 138 | engineering-4 | Minimum-mass cooling fin profile (Schmidt problem) | 4 | 5 | 1 | 1 |
| 139 | engineering-14 | Minimax FIR lowpass filter design (Parks-McClellan benchmark) | 3 | 6 | 1 (periodic) | 1 |

## CS / ML (incl. computational statistics) (137)

| # | id | problem | appeal | feas. | d | k |
|---|---|---|---|---|---|---|
| 1 | cs-8 | Online bin packing priority function (FunSearch benchmark) | 9 | 7 | 2 | 1 |
| 2 | cs-32 | FunSearch online bin packing priority function | 9 | 6 | 2 | 1 |
| 3 | cs-73 | Lost-sales inventory control with lead time | 8 | 7 | 2-4 (lead time L) | 1 |
| 4 | cs-87 | Optimal multi-item auction for one buyer (Manelli-Vincent two uniform items) | 8 | 7 | 2 | 1 |
| 5 | cs-107 | Bermudan max-call exercise policy (Andersen-Broadie benchmark) | 8 | 7 | 3 | 1 |
| 6 | cs-2 | Revenue-optimal mechanism for two items (Manelli-Vincent uniform square) | 8 | 6 | 2 | 1 (utility) or 2 (allocation probabilities, with payment from the envelope integral) |
| 7 | cs-4 | Rochet-Chone multidimensional screening (monopolist nonlinear pricing on the square) | 8 | 6 | 2 | 1 |
| 8 | cs-6 | Lost-sales inventory control with lead time (Zipkin benchmark) | 8 | 6 | 2-4 (lead time L) | 1 |
| 9 | cs-7 | Priority index for M/G/1 scheduling with unknown job sizes (Gittins index policy) | 7 | 7 | 1 | 1 |
| 10 | cs-9 | Dispatching rule for single-machine total weighted tardiness (OR-Library wt40) | 7 | 7 | 2-3 | 1 |
| 11 | cs-19 | LDPC degree-distribution optimization on the binary erasure channel | 7 | 7 | 1 | 1-2 |
| 12 | cs-31 | Two-item optimal auction for one additive buyer with uniform values (Manelli-Vincent / RochetNet benchmark) | 8 | 6 | 2 (3 for the 3-item variant) | 1 |
| 13 | cs-33 | Optimal step-size schedule for gradient descent via performance estimation (PEP) | 8 | 6 | 1 | 1 |
| 14 | cs-35 | Full-information best-choice (secretary) problem: optimal threshold curve | 6 | 8 | 1 | 1 |
| 15 | cs-38 | Gittins / SOAP rank function for M/G/1 scheduling with unknown job sizes | 7 | 7 | 1 | 1 |
| 16 | cs-39 | Lost-sales inventory control with positive lead time (Zipkin benchmark) | 8 | 6 | L = 2-4 | 1 |
| 17 | cs-63 | Non-reversible parallel tempering schedule | 7 | 7 | 1 | 1 |
| 18 | cs-69 | Revenue-optimal two-item mechanism (Manelli-Vincent) | 8 | 6 | 2 | 1 (utility) or 3 (allocation pair plus payment, followed by projection) |
| 19 | cs-70 | Multidimensional nonlinear pricing (Rochet-Chone square example) | 8 | 6 | 2 | 1 |
| 20 | cs-74 | Size-blind scheduling index for the M/G/1 queue (Gittins policy) | 7 | 7 | 1 | 1 |
| 21 | cs-86 | Full-information secretary problem (Gilbert-Mosteller) | 6 | 8 | 1 | 1 |
| 22 | cs-90 | Lost-sales inventory control with positive lead time | 8 | 6 | 2-4 (lead time L=2..4) | 1 |
| 23 | cs-91 | Age-based scheduling priority in the M/G/1 queue (Gittins vs. heuristics) | 7 | 7 | 1 | 1 |
| 24 | cs-101 | Annealing schedule for non-reversible parallel tempering | 7 | 7 | 1 | 1 |
| 25 | cs-105 | Full-information secretary problem: optimal threshold curve | 6 | 8 | 1 | 1 |
| 26 | cs-110 | Capacity-achieving input distribution for the amplitude-constrained AWGN channel | 7 | 7 | 1 | 1 |
| 27 | cs-113 | Prophet secretary: optimal blind threshold curve | 9 | 5 | 1 | 1 |
| 28 | cs-116 | Minimum-distortion world map projection | 7 | 7 | 2 | 2 |
| 29 | cs-10 | Step-size schedule for gradient descent on smooth convex functions (minimax-optimal via PEP) | 8 | 5 | 1 | 1 |
| 30 | cs-13 | Parallel tempering annealing ladder (round-trip rate optimization) | 7 | 6 | 1 | 1 |
| 31 | cs-14 | Annealing path schedule for AIS / thermodynamic integration (log normalizing constant) | 6 | 7 | 1 | 1 |
| 32 | cs-15 | Variable-bandwidth kernel density estimation on the Marron-Wand test densities | 6 | 7 | 1 | 1 |
| 33 | cs-18 | Capacity of the amplitude-constrained Gaussian channel (Smith 1971) | 7 | 6 | 1 | 1 |
| 34 | cs-20 | Diffusion-model sampling noise schedule (few-step sampling with an exact score) | 7 | 6 | 1 | 1 |
| 35 | cs-22 | Spectral-density kernel learning for GP regression on Mauna Loa CO2 | 6 | 7 | 1 | 1 |
| 36 | cs-23 | Monotone triangular transport map for a banana-shaped posterior | 6 | 7 | 2 | 2 |
| 37 | cs-29 | Pendulum swing-up policy (Gymnasium Pendulum-v1) | 6 | 7 | 2 (one periodic) | 1 |
| 38 | cs-37 | Capacity-achieving input density for the amplitude-constrained AWGN channel | 7 | 6 | 1 | 1 |
| 39 | cs-44 | Diffusion-model sampling time discretization (EDM / Align Your Steps) | 7 | 6 | 1 | 1 |
| 40 | cs-45 | Variable-bandwidth kernel density estimation: optimal bandwidth function | 6 | 7 | 1 (2 for bivariate) | 1 |
| 41 | cs-50 | Learning-rate schedule for SGD on the noisy quadratic model / small convex problem | 6 | 7 | 1 | 1 |
| 42 | cs-52 | Adaptive-bitrate (ABR) video streaming policy | 7 | 6 | 2-3 | 1 |
| 43 | cs-57 | Mirrlees optimal nonlinear income tax schedule (Saez calibration) | 7 | 6 | 1 | 1 |
| 44 | cs-61 | Diffusion-model sampling schedule (few-step) | 7 | 6 | 1 | 1 |
| 45 | cs-62 | Annealing schedule for annealed importance sampling (AIS) | 6 | 7 | 1 | 1 |
| 46 | cs-64 | Variable-bandwidth kernel density estimation on the Marron-Wand densities | 6 | 7 | 1 | 1 |
| 47 | cs-65 | Optimal scalar quantizer via compander (Lloyd-Max) | 6 | 7 | 1 | 1 |
| 48 | cs-71 | Optimal nonlinear income tax schedule (Mirrlees) | 7 | 6 | 1 | 1 |
| 49 | cs-83 | Pendulum swing-up feedback policy | 6 | 7 | 2 (one periodic) | 1 |
| 50 | cs-88 | Second-best bilateral trade mechanism (Myerson-Satterthwaite, uniform) | 6 | 7 | 2 | 1 |
| 51 | cs-89 | Optimal nonlinear income tax schedule (Mirrlees model) | 7 | 6 | 1 | 1 |
| 52 | cs-97 | Learning-rate schedule on the Noisy Quadratic Model | 6 | 7 | 1 | 1 |
| 53 | cs-98 | Optimal fixed-budget step sizes for gradient descent (Chebyshev / long-step schedules) | 7 | 6 | 1 | 1 |
| 54 | cs-100 | Noise-level schedule for diffusion-model sampling (EDM discretization) | 7 | 6 | 1 | 1 |
| 55 | cs-102 | Annealing path schedule for annealed importance sampling / thermodynamic integration | 6 | 7 | 1 | 1 |
| 56 | cs-109 | Scalar quantizer / compander design for Gaussian and Laplacian sources | 6 | 7 | 1 | 1 |
| 57 | cs-115 | Shannon-Kotelnikov analog mapping for bandwidth-expanding joint source-channel coding | 6 | 7 | 1 | 2 |
| 58 | cs-117 | Variable-coefficient error-diffusion halftoning (Ostromoukhov) | 6 | 7 | 1 | 3 (or 4) |
| 59 | cs-137 | State-dependent importance sampling for tandem-queue buffer overflow | 7 | 6 | 2 | 3 (2 free after normalization) |
| 60 | cs-3 | Second-best bilateral trade mechanism (Myerson-Satterthwaite, uniform values) | 6 | 6 | 2 | 1 |
| 61 | cs-5 | Dynamic pricing of finite inventory over a finite horizon (Gallego-van Ryzin) | 5 | 7 | 2 | 1 |
| 62 | cs-12 | Simulated annealing temperature schedule on TSPLIB instances | 6 | 6 | 1 | 1 |
| 63 | cs-16 | Wavelet shrinkage nonlinearity for image denoising | 6 | 6 | 1 (2 with scale level) | 1 |
| 64 | cs-17 | JPEG quantization table design on the Kodak image set | 6 | 6 | 2 | 1 (2 with separate luma/chroma tables) |
| 65 | cs-25 | Blue-noise threshold-matrix halftoning | 6 | 6 | 2 (both periodic) | 1 |
| 66 | cs-26 | Deformable image registration (FAIR / hand-to-hand benchmark) | 6 | 6 | 2 | 2 |
| 67 | cs-27 | Learned index CDF model (SOSD benchmark) | 6 | 6 | 1 | 1 |
| 68 | cs-28 | Cache eviction scoring function (recency x frequency) | 7 | 5 | 2 (3 with object size) | 1 |
| 69 | cs-34 | Polar Express: optimal polynomial iteration for the matrix sign/polar factor (Muon optimizer) | 7 | 5 | 1 | 3 |
| 70 | cs-36 | Optimal noise distribution for epsilon-differential privacy (staircase mechanism) | 6 | 6 | 1 | 1 |
| 71 | cs-40 | Dynamic pricing of a finite inventory over a finite horizon (Gallego-van Ryzin) | 5 | 7 | 2 | 1 |
| 72 | cs-41 | Myerson-Satterthwaite bilateral trade: second-best mechanism | 6 | 6 | 2 | 1 |
| 73 | cs-42 | Ski rental with predictions: optimal consistency-robustness trade-off | 6 | 6 | 1 | 2 |
| 74 | cs-43 | Annealing / tempering schedule for annealed importance sampling and parallel tempering | 6 | 6 | 1 | 1 |
| 75 | cs-47 | Optimal group-sequential stopping boundary | 7 | 5 | 1 | 2 |
| 76 | cs-48 | Normalizing-flow / transport-map variational inference on the Rezende-Mohamed 2-D potentials | 6 | 6 | 2 | 2 |
| 77 | cs-51 | Cache eviction priority function on real traces | 7 | 5 | 2-3 | 1 |
| 78 | cs-54 | JPEG quantization table optimization (rate-distortion) | 6 | 6 | 2 | 1-2 |
| 79 | cs-55 | Ordered-dithering threshold map (blue-noise mask) design | 6 | 6 | 2 (periodic) | 1 |
| 80 | cs-56 | Low-distortion mesh parameterization (UV mapping) of a disk-topology surface | 6 | 6 | 2 | 2 |
| 81 | cs-66 | Learned wavelet shrinkage function for image denoising | 6 | 6 | 1 (or 2 with scale as an input) | 1-3 |
| 82 | cs-68 | Nonrigid 2D image registration with a smooth displacement field | 6 | 6 | 2 | 2 |
| 83 | cs-72 | Dynamic pricing of perishable inventory (Gallego-van Ryzin) | 5 | 7 | 2 | 1 |
| 84 | cs-75 | Dynamic routing to two heterogeneous servers | 5 | 7 | 2 (3 with three servers) | 1 |
| 85 | cs-78 | Cache eviction priority function | 7 | 5 | 2-3 | 1 |
| 86 | cs-79 | Adaptive step-size controller for ODE solvers | 6 | 6 | 2 | 1 |
| 87 | cs-80 | Simulated annealing cooling schedule for TSPLIB instances | 6 | 6 | 1 | 1 |
| 88 | cs-85 | Index policy for the finite-horizon Bernoulli bandit | 6 | 6 | 3 | 1 |
| 89 | cs-94 | Learned cache eviction priority function | 7 | 5 | 2-3 | 1 |
| 90 | cs-95 | Learned index: monotone CDF model for sorted keys (SOSD) | 6 | 6 | 1 | 1 |
| 91 | cs-99 | Adaptive step-size controller for ODE integrators | 6 | 6 | 2 | 1 |
| 92 | cs-103 | Variational transport map for the standard 2-D energy targets | 6 | 6 | 2 | 2 |
| 93 | cs-104 | Bayes-optimal index policy for the finite-horizon Bernoulli bandit | 6 | 6 | 3 | 1 |
| 94 | cs-108 | Simulated annealing temperature schedule for spin glasses or TSP | 6 | 6 | 1 | 1 |
| 95 | cs-111 | Perceptual quantizer (PQ) transfer function design for HDR video | 6 | 6 | 1 | 1 |
| 96 | cs-112 | Deformable image registration displacement field | 6 | 6 | 2 | 2 |
| 97 | cs-114 | Optimal preprocessing function for spectral initialization in phase retrieval | 6 | 6 | 1 | 1 |
| 98 | cs-118 | Image resampling (reconstruction) filter kernel design | 6 | 6 | 1 | 1 |
| 99 | cs-120 | Optimal variance-stabilizing transform for Poisson counts (beyond Anscombe) | 6 | 6 | 1 | 1 |
| 100 | cs-128 | Optimal market-making quotes (Avellaneda-Stoikov / Gueant-Lehalle-Fernandez-Tapia) | 5 | 7 | 2 | 2 |
| 101 | cs-134 | Spectral graph filter for node classification (Cora / Citeseer) | 6 | 6 | 1 | 1 |
| 102 | cs-135 | Optimal eigenvalue shrinkage for covariance estimation in the spiked model | 6 | 6 | 1 (or 2 with aspect ratio) | 1 |
| 103 | cs-136 | Bayesian optimal experimental design for a nonlinear model (Michaelis-Menten / compartmental PK) | 6 | 6 | 1 | 1 |
| 104 | cs-1 | Lloyd-Max scalar quantizer / compander for a Gaussian source | 6 | 5 | 1 | 1 (or 2: compressor plus reconstruction offset) |
| 105 | cs-11 | Adaptive time-step controller for ODE solvers (digital-filter step-size control) | 6 | 5 | 2 (3 with the previous step ratio) | 1 |
| 106 | cs-24 | Global tone-mapping curve for HDR images (TMQI benchmark) | 5 | 6 | 1 (2 if conditioned on a local-luminance feature) | 1 |
| 107 | cs-46 | Huber minimax robust M-estimator psi-function | 5 | 6 | 1 | 1 |
| 108 | cs-53 | Global tone-mapping curve maximizing TMQI on standard HDR images | 5 | 6 | 1 (2-3 for spatially varying) | 1 |
| 109 | cs-58 | Learning-rate schedule for a fixed small training task | 6 | 5 | 1 | 1 |
| 110 | cs-67 | Global tone-mapping curve maximizing TMQI | 5 | 6 | 1 | 1 |
| 111 | cs-84 | Highly nonlinear balanced Boolean functions | 7 | 4 | 6-8 (n), at the upper limit of acceptable | 1 |
| 112 | cs-92 | Dynamic speed scaling for an energy-aware server | 5 | 6 | 1 | 1 |
| 113 | cs-106 | Randomized ski-rental and online rent-or-buy distributions | 5 | 6 | 1 | 1 |
| 114 | cs-121 | Periodizing transformation for lattice-rule quasi-Monte Carlo | 5 | 6 | 1 | 1 |
| 115 | cs-122 | Position-dependent step size for MALA on Neal's funnel | 6 | 5 | 1 | 1 |
| 116 | cs-123 | Staffing function for a time-varying many-server queue (Mt/M/st+M) | 6 | 5 | 1 (periodic) | 1 |
| 117 | cs-124 | Web-crawler / cache refresh-rate allocation | 5 | 6 | 1-2 | 1 |
| 118 | cs-125 | Age-of-information optimal sampling ('Update or wait') | 5 | 6 | 1 | 1 |
| 119 | cs-126 | Checkpointing schedule under Weibull failures | 6 | 5 | 1 | 1 |
| 120 | cs-127 | Time-varying congestion toll for the Vickrey bottleneck model | 6 | 5 | 1 | 1 |
| 121 | cs-129 | Optimal execution trajectory with nonlinear market impact (Almgren-Chriss) | 5 | 6 | 1 | 1 |
| 122 | cs-131 | Bayesian persuasion with a continuous state (Dworczak-Martini / Kolotilin) | 6 | 5 | 1 | 1 |
| 123 | cs-132 | Optimal contract under moral hazard with limited liability | 5 | 6 | 1 | 1 |
| 124 | cs-21 | Activation-function search for a small neural network | 6 | 4 | 1 | 1 |
| 125 | cs-49 | Activation function search for a small fixed network | 6 | 4 | 1 | 1 |
| 126 | cs-59 | Activation-function search | 6 | 4 | 1 | 1 |
| 127 | cs-60 | Robust loss function under label noise | 5 | 5 | 1 | 1 |
| 128 | cs-76 | Computer-generated congestion control (Remy-style) | 7 | 3 | 3 | 2-3 |
| 129 | cs-77 | Active queue management drop curve (RED profile) | 5 | 5 | 1-2 | 1 |
| 130 | cs-81 | Step-size schedule for gradient descent on ill-conditioned quadratics | 5 | 5 | 1 | 1 |
| 131 | cs-93 | Remy-style congestion-control response function | 7 | 3 | 3 | 3 |
| 132 | cs-96 | Activation function search for a small MLP/CNN | 6 | 4 | 1 | 1 |
| 133 | cs-119 | Chan-Vese active-contour segmentation (level-set function) | 5 | 5 | 2 | 1 |
| 134 | cs-30 | Potential-based reward shaping for Mountain Car Q-learning | 5 | 4 | 2 | 1 |
| 135 | cs-82 | Reward-shaping potential for MountainCar | 5 | 4 | 2 | 1 |
| 136 | cs-130 | Optimal proper scoring rule for eliciting effort (Hartline et al.) | 5 | 4 | 1 (binary) or 2 (ternary simplex) | 1 |
| 137 | cs-133 | Spectral regularization filter for linear inverse problems / kernel ridge regression | 4 | 5 | 1 | 1 |
