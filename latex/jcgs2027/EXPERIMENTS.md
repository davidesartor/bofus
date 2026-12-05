# JCGS experiment plan

Space is tight (~8000 words / ~35 pages incl. everything): the main text gets about 4
figures and 2 tables, the rest goes to the online supplement.

## Principle: one sweep, every claim read off it

All BO methods run the same loop, `bofus.minimize`: a JAX replica of off-the-shelf
BoTorch (SingleTaskGP defaults, MAP with BoTorch's priors, analytic LogEI, raw samples ->
Boltzmann-selected restarts -> L-BFGS-B), cross-checked against BoTorch in the tests.
A method differs only in its **representation** (fixed basis: amplitudes of fixed atoms;
free: per-atom lengthscale, centre, amplitude), its **geometry** (ARD on the parameter
vector; function-space distance in the ambient RKHS or L2) and its **sampler** (our
function-space prior or uniform parameters, for the initial design and the raw samples).
The extra modelling of earlier versions (REML / Student-t, MC qLogEI, the doubling-m
schedule) lives on branch `atom_pool` and is out of this paper.

The experiment is a single grid **methods x benchmarks x seeds**: 20 seeds, budget 256,
n_init 8. Ablations are methods in the same grid, not separate studies.

## Methods (`benchmark/methods/__init__.py: METHODS`)

| Group | Methods | Question |
|---|---|---|
| ours | `ours` (free, rkhs, prior) | main method |
| one-change ablations | `ours_fixed_l` (one shared lengthscale at the prior median), `ours_l2` (L2 geometry), `ours_uniform` (uniform-parameter sampler), `ours_no_periodic` (periodic benchmarks only: periodicity ignored) | contributions 1-4, one switch each |
| 2x2 design | `fixed_ard`, `fixed_rkhs`, `free_ard` (`free_rkhs` = `ours`) | representation vs geometry |
| baselines | `vien`, `shilton`, `kundu_rand`, `ffbo`, `cmaes` | competitors at their published defaults |
| references | `random_prior`, `random_uniform` | random search with each sampler |

Dropped: oracle lengthscale grids (replaced by `ours_fixed_l`), `kundu_asm` (spends most of
the budget on finite-difference gradients: not black box), `cmaes_ipop` (duplicate),
`botorch_fixed` (identical model to `fixed_ard`, shown by the BoTorch cross-check test; keep
one of the two), batch q > 1, the m sweep, the l0 sweep (see E3).

## Benchmarks

12 problems, 3 per area (mathematics, physics, engineering, CS/ML), chosen by one rule:
the problem is interesting in its own right and its community would appreciate seeing it
solved as a black box (simple but not trivial). Shortlist: see `TARGETS.md` (in progress).

## What the paper shows

- **E1 Main comparison** (main text: 1 figure, 1 table). Regret curves, 4 x 3 grid by
  area, for ours, the 2x2 cells and the best baselines; table of final regret and mean
  rank for every method (ablations and 2x2 included). Supplement: all curves.
- **E2 Sampling study** (main text: 1 proposition + 1 figure + 1 small table; see below).
- **E3 Ambient RKHS and the L2 limit** (main text: 1 small figure, no BO). Distances and
  GP posteriors on fixed mixtures as l0 -> 0, rescaled by prod l0^{1/2}: numerical check
  of the L2-limit proposition. In BO the question is answered by `ours_l2` in E1.
- **E4 Computation** (main text: 1 table, required by JCGS). Wall clock per evaluation
  and per acquisition from the timings every run already records.

## E2 Sampling study (contribution 3)

**A. The prior as a random function (no BO; `benchmark/studies/prior.py`).**
1. Induced covariance, closed form up to a 1-D expectation over l per dimension:
   K(x, x') = m E[a^2] prod_j E_l[g(x_j, x'_j; l)], with
   g = exp(-(x - x')^2 / (4 l)) sqrt(pi l) / (2 W) [erf((hi - xm)/sqrt l) - erf((lo - xm)/sqrt l)]
   on a bounded dimension (W = hi - lo, xm = (x + x')/2) and
   g = sqrt(pi l) / W sum_k exp(-(x - x' + k W)^2 / (4 l)) on a periodic one:
   a log-normal scale mixture of Gaussian kernels (squared lengthscale 2 l), stationary on
   periodic dimensions, attenuated within ~sqrt(l) of bounded walls. Checked against Monte
   Carlo draws of the actual sampler. Proposition in the paper.
2. Invariance: box-mean Var f(x) across m in {1..32}, d in {1..6}, bounded and periodic,
   against uniform-parameter sampling.
3. Scale: half-correlation distance vs m and d (the prior's resolution grows with m).
4. Gaussianity: excess kurtosis of f(x) vs m (sparse draws are heavy-tailed; CLT in m).
5. Sensitivity to the two knobs: lengthscale spread sigma0 in {0, 0.5, 1, 2} and coverage
   c in {0.5, 1, 2}.

**B. Samplers as random search (no surrogate).** Random search on the 12 benchmarks with
our prior, uniform parameters, GP sample paths (Matern via random Fourier features, the
kind of draws Kundu and Shilton use) and the baselines' initial-design distributions.
Isolates "is the prior a good way to explore function space".

**C. The sampler inside BO.** `ours` vs `ours_uniform` in E1. Supplement: sigma0 / coverage
sensitivity inside BO on 3-4 benchmarks; prior vs uniform separately for the initial
design and for the acquisition's raw samples.

Main text: the covariance proposition, one figure from A (variance invariance vs uniform),
B as a small table. Rest in the supplement.

## Open questions
1. Benchmark shortlist (search workflow running; 3 per area).
2. Keep `fixed_ard` (JAX replica) or `botorch_fixed` (real BoTorch) as the fixed-basis
   ARD cell.
3. Compute: 15 methods x 12 benchmarks x 20 seeds = 3600 runs, plus part B random search.
