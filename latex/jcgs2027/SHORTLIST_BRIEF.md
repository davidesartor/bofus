# Benchmark shortlist

Full details: `SHORTLIST.md`.

## Mathematics
1. **Erdős minimum overlap.** Split {1..2n} into two equal halves so that the largest overlap between one half and a shift of the other is as small as possible. In continuous form the decision is a step function on [0,2]. Open since 1955, and a current target for AI record-chasing. [teorth list](https://teorth.github.io/optimizationproblems/constants/1b.html)
2. **Reinhardt problem.** Among centrally symmetric convex shapes, find the one whose densest lattice packing is worst. The conjecture (1934) says the smoothed octagon (0.9024). The decision is the boundary curvature, a periodic function. [Wikipedia](https://en.wikipedia.org/wiki/Smoothed_octagon)
3. **Robbins' problem.** Observe iid uniforms one at a time and stop to minimise the expected rank of the value you keep. The decision is a threshold function of time. Called "the last simple open optimal-stopping problem". [Wikipedia](https://en.wikipedia.org/wiki/Robbins%27_problem)
4. **Lieb–Thirring constant (1D).** Find the potential that maximises the sum of Schrödinger bound-state energies relative to ∫|V|^{3/2}. The sharp constants underpin stability of matter. [arXiv:2203.06051](https://arxiv.org/abs/2203.06051)
5. **Ramsey multiplicity of K4.** 2-colour the edges of a large complete graph (a graphon, i.e. a function on [0,1]²) to minimise the density of monochromatic K4s. Erdős conjectured 1/33; it was beaten by search, and the record is 0.030145. [arXiv:2206.04036](https://arxiv.org/abs/2206.04036)
6. **Gaussian noise stability, 3 parts.** Partition the plane into 3 equal-Gaussian-measure parts so that correlated Gaussian points land in the same part most often. The conjectured answer is 120° sectors ("Plurality is stablest"). [arXiv:0903.3362](https://arxiv.org/abs/0903.3362)
7. **Barnard–Steinerberger autocorrelation.** Find a function minimising the ratio of its autocorrelation's max to its squared L1 norm. The open constant sits in a tiny gap, 0.41038–0.41077. [teorth list](https://teorth.github.io/optimizationproblems/constants/1c.html)
8. **Second autocorrelation inequality (C2).** Find a non-negative f maximising ‖f∗f‖²₂ / (‖f∗f‖₁‖f∗f‖∞). AlphaEvolve-era record about 0.961. [arXiv:2508.02803](https://arxiv.org/abs/2508.02803)
9. **Fourier sign uncertainty.** Find an even function such that it and its Fourier transform are both eventually non-negative, and the sign changes happen as early as possible. Related to the Cohn–Elkies sphere-packing method. [arXiv:1602.03366](https://arxiv.org/abs/1602.03366)
10. **Mahler volume product (3D).** Minimise vol(K)·vol(K°) over convex bodies, with the support function on the sphere as the decision. Conjectured minimiser: the simplex (64/9). [Wikipedia](https://en.wikipedia.org/wiki/Mahler_volume)

## Physics
1. **Cube capacitance.** Find the surface charge on a unit cube that minimises the electrostatic energy (Thomson's principle). Kelvin's and Maxwell's problem, with no closed form; the reference is 0.66067815. [arXiv:1203.5997](https://arxiv.org/abs/1203.5997)
2. **Newton minimal resistance (non-radial).** Find the convex body shape with the least drag in a rarefied flow. Non-radial bodies beat Newton's 1687 radial solution, and the best values are from 2025. [arXiv:2511.09177](https://arxiv.org/abs/2511.09177)
3. **Kuzyk hyperpolarizability limit.** Find the 1D potential whose electrons give the largest nonlinear optical response. Numerical searches stall at about 0.709 of the theoretical limit, which is unexplained. [arXiv:0704.1687](https://arxiv.org/abs/0704.1687)
4. **Ceviche photonic design.** Choose a dielectric layout that routes light (bend, splitter, wavelength demultiplexer). The standard photonic inverse-design suite. [invrs-gym](https://invrs-io.github.io/gym/notebooks/challenges/ceviche_challenges.html)
5. **Purcell swimmer stroke.** Find the periodic joint-angle stroke of a three-link micro-swimmer at low Reynolds number that maximises speed or efficiency. [arXiv:0706.3906](https://arxiv.org/abs/0706.3906)
6. **Stellarator boundary.** Shape a toroidal plasma boundary for good fusion confinement. The ConStellaration benchmark from Proxima Fusion, with a public leaderboard. [arXiv:2506.19583](https://arxiv.org/abs/2506.19583)
7. **Common black-hole horizon.** Find the surface enclosing two black holes that satisfies the apparent-horizon condition, and the critical separation at which it appears (1.5324). [arXiv:2404.16511](https://arxiv.org/abs/2404.16511)
8. **2D photonic band gap.** Find the permittivity pattern in a periodic cell that maximises the band gap. A classic topology-optimisation problem in photonics. [arXiv:2410.17424](https://arxiv.org/abs/2410.17424)
9. **Coronagraph apodization.** Find the telescope pupil transmission profile that blocks starlight for exoplanet imaging. [astro-ph/0305045](https://arxiv.org/abs/astro-ph/0305045)
10. **False-vacuum bounce.** Find the field profile of the critical bubble in vacuum decay; its action sets the decay rate. Used in cosmology and phase-transition codes. [arXiv:1908.10868](https://arxiv.org/abs/1908.10868)

## Engineering
1. **MBB-beam topology optimization.** Distribute half the material in a beam to maximise stiffness. The textbook structural-optimisation test (top88). [top88 paper](https://doi.org/10.1007/s00158-010-0594-7)
2. **Metagrating beam deflector.** Choose a silicon nanostructure pattern that steers light to 50° as efficiently as possible. A photonics benchmark from the Fan group. [arXiv:2410.24132](https://arxiv.org/abs/2410.24132)
3. **Hang-glider range.** Find the lift-coefficient schedule that maximises the distance flown through a thermal updraft (a COPS problem). [MAPTOR example](https://maptor.github.io/maptor/examples/hang_glider.html)
4. **MRI RF pulse design.** Find the RF pulse shape that excites only a chosen slice (Bloch equation). The SLR algorithm is the standard baseline. [Pauly et al. 1991](https://doi.org/10.1109/42.75611)
5. **Slider-bearing film profile.** Find the lubricant-gap shape that maximises load capacity (Reynolds equation). Lord Rayleigh's step bearing is optimal in 1D. [Wikipedia](https://en.wikipedia.org/wiki/Reynolds_equation)
6. **Wind-turbine blade.** Find the chord and twist distributions along the span that maximise power (blade-element momentum theory, NREL 5-MW). [CCBlade](https://github.com/WISDEM/CCBlade)
7. **Goddard rocket.** Find the thrust schedule that maximises altitude under drag and fuel loss. Classic optimal control with a singular arc. [YAPSS example](https://yapss.readthedocs.io/en/stable/notebooks/goddard_problem_1_phase.html)
8. **F-4 minimum time-to-climb.** Find the angle-of-attack schedule that gets a fighter to altitude and speed fastest (Bryson 1969). [Dymos example](https://openmdao.github.io/dymos/examples/min_time_climb/min_time_climb.html)
9. **Albatross dynamic soaring.** Find the periodic flight loop that extracts energy from wind shear with the weakest wind gradient. [Wikipedia](https://en.wikipedia.org/wiki/Dynamic_soaring)
10. **Thin-ship hull.** Find the hull shape of minimum wave resistance (Michell's integral, 1898). [Michlet](https://www.cyberiad.net/michlet.htm)

## CS/ML
1. **Bermudan option exercise.** Find the exercise boundary (time × prices) for a multi-asset max-call option to maximise its value. The Andersen–Broadie benchmark. [arXiv:1804.05394](https://arxiv.org/abs/1804.05394)
2. **Gradient-descent step sizes.** Find the step-size schedule minimising worst-case error on smooth convex functions (performance estimation). Recent "long steps" results. [arXiv:2203.07305](https://arxiv.org/abs/2203.07305)
3. **Capacity-achieving input.** Find the input distribution maximising mutual information for an amplitude-limited Gaussian channel (Smith 1971). The optimum is discrete, which is surprising. [arXiv:1901.03264](https://arxiv.org/abs/1901.03264)
4. **M/G/1 scheduling.** Find the job-priority function of age that minimises mean response time when sizes are unknown (the Gittins index). [arXiv:2110.06326](https://arxiv.org/abs/2110.06326)
5. **Variable-bandwidth KDE.** Find the bandwidth as a function of location that minimises density-estimation error on the Marron–Wand test densities. [Wikipedia](https://en.wikipedia.org/wiki/Variable_kernel_density_estimation)
6. **Prophet secretary.** Find the acceptance threshold curve over time that maximises the competitive ratio against a prophet. An open problem in online algorithms. [arXiv:1807.07483](https://arxiv.org/abs/1807.07483)
7. **LDPC degree distribution.** Find the code degree profile that maximises the decodable erasure threshold, which should approach the Shannon limit. [Wikipedia](https://en.wikipedia.org/wiki/Low-density_parity-check_code)
8. **Weighted-tardiness dispatching.** Find the priority function of job features that a scheduler uses to minimise total weighted tardiness (OR-Library wt40). [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/wtinfo.html)
9. **Rochet–Choné pricing.** Find the multi-product price schedule (a convex function of buyer type) that maximises a monopolist's revenue. A classic hard problem in mechanism design. [arXiv:2311.13012](https://arxiv.org/abs/2311.13012)
10. **Diffusion noise schedule.** Find the noise-level schedule that gives the best few-step diffusion sampling. [arXiv:2404.14507](https://arxiv.org/abs/2404.14507)
