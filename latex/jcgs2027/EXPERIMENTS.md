# JCGS experiment plan

Space is tight (~8000 words / ~35 pages incl. everything): the main text gets about 4
figures and 2 tables, the rest goes to the online supplement.

## Principle: one sweep, every claim read off it

All BO methods run the same loop, `alga.minimize`: a JAX replica of off-the-shelf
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
| one-change ablations | `ours_fixed_l` (one shared lengthscale at the prior median: the NeurIPS method), `ours_l2` (L2 geometry on the box), `ours_uniform` (uniform-parameter sampler), `ours_no_periodic` (periodic targets only: wrapping inputs treated as bounded), `ours_no_zero` (control targets: no zero function, the idle action, in the initial design) | contributions 1-4, one switch each |
| 2x2 design | `fixed_ard`, `fixed_rkhs`, `free_ard` (`free_rkhs` = `ours`) | representation vs geometry |
| baselines | `vien`, `shilton`, `kundu_rand`, `ffbo`, `cmaes` | competitors at their published defaults |
| references | `random_prior`, `random_uniform`, `random_gp` | random search with each sampler (E2 part B) |
| supplement (E2 part C) | `ours_init_uniform`, `ours_raw_uniform`, `ours_sigma0_{0,0.5,2}`, `ours_coverage_{0.5,2}` | the sampler inside BO |

Dropped (removed from the code): oracle lengthscale grids (replaced by `ours_fixed_l`),
`kundu_asm` (spends most of the budget on finite-difference gradients: not black box),
`cmaes_ipop` (duplicate), `botorch_fixed` (the same model as `fixed_ard`, shown by the BoTorch
cross-check test `tests/alga/test_botorch_replica.py`; `fixed_ard` is kept, it is the 2x2 cell
and runs in the same JAX loop as `ours`, so timings compare), batch q > 1, the m sweep, the l0
sweep (see E3).

## Benchmarks

For now: the three gymnasium control tasks Pendulum (d = 2, k = 1, angle input periodic),
Swimmer (d = 8, k = 2, heading periodic) and Ant (d = 27, k = 8), each closed loop (the
policy maps the observation to the action) and open loop (the action as a function of time,
d = 1): 6 targets (`benchmark/targets/gymnasium.py`). None has a known optimum, so results are
reported on the best-so-far value normalized per target.

Later: 3 problems per area (mathematics, physics, engineering, CS/ML), genuinely functional
(calculus of variations, optimal control, shape design) with known optima. Candidates in
`SHORTLIST_BRIEF.md` (data: `benchmark_search_functional.json`).

## What the paper shows

- **E1 Main comparison** (main text: 1 figure, 1 table). Regret curves, 4 x 3 grid by
  area, for ours, the 2x2 cells and the best baselines; table of final regret and mean
  rank for every method (ablations and 2x2 included). Supplement: all curves.
- **E2 Sampling study** (main text: 1 proposition + 1 figure + 1 small table; see below).
- **E3 Ambient RKHS and the L2 limit** (main text: 1 small figure, no BO;
  `benchmark/studies/l2_limit.py`, done). Distances and GP posteriors on fixed mixtures as
  l0 -> 0, rescaled by prod l0^{1/2}. Result: the rescaled squared RKHS distance converges to
  the L2 distance **of the mixtures extended to R^d**, with relative error ~ l0 (about 5e-6 at
  l0 = 1e-7 for d = 1, 2, 3), and so do the posterior mean and std that `alga.minimize` builds
  (max gap 5e-7 at l0 = 1e-7). It does not converge to L2 **on the box**: the gap is the atoms'
  mass outside the box (median relative gap 3% at d = 1, 46% at d = 2, 120% at d = 3 for prior
  draws). The proposition must state the limit as L2(R^d) of the extension; `ours_l2` uses
  L2 on the box, so it is a related geometry, not the l0 -> 0 limit of `ours` (open question 4).
- **E4 Computation** (main text: 1 table, required by JCGS). Seconds per evaluation of the
  target and of the method (fit and acquisition), from the timings every run already records
  (`benchmark/figures.py` writes `timings.tex`).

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

**B. Samplers as random search (no surrogate).** `random_prior`, `random_uniform` and
`random_gp` (Matern-5/2 GP sample paths by random Fourier features, lengthscale log-uniform in
[0.05, 1] box widths per draw, periodic inputs through (cos, sin): the kind of draws Shilton
and Kundu use) in the main sweep. The baselines' own initial designs need no extra runs: they
are the first n_init evaluations of their traces (`vien`: our prior; `shilton`: GP draws;
`kundu_rand`: draws from its rho; `ffbo`: its spanning design; `cmaes`: its first population).
Isolates "is the prior a good way to explore function space".

**C. The sampler inside BO.** `ours` vs `ours_uniform` in E1. Supplement, on 3 targets:
`ours_sigma0_*` and `ours_coverage_*` (the two knobs), and prior vs uniform separately for the
initial design (`ours_init_uniform`) and for the acquisition's raw samples and the feature
reference set (`ours_raw_uniform`), via `alga.minimize(init_sampler=...)`.

Main text: the covariance proposition, one figure from A (variance invariance vs uniform),
B as a small table. Rest in the supplement.

## Commands

All 2380 runs are in `benchmark/jcgs2027.sh` (the four sweeps below, as Slurm arrays on Unity):

```bash
MAIN="ours ours_fixed_l ours_l2 ours_uniform fixed_ard fixed_rkhs free_ard vien shilton kundu_rand ffbo cmaes random_prior random_uniform random_gp"
METHODS="$MAIN" SEEDS=20 benchmark/sweep.sh                                      # E1, E2 B: 15 x 6 x 20 = 1800 runs
METHODS="ours_no_zero" benchmark/sweep.sh                                        # all 6 control targets: 120 runs
METHODS="ours_no_periodic" TARGETS="Pendulum-v1 Swimmer-v5" benchmark/sweep.sh   # periodic targets only: 40 runs
METHODS="ours_init_uniform ours_raw_uniform ours_sigma0_0 ours_sigma0_0.5 ours_sigma0_2 ours_coverage_0.5 ours_coverage_2" \
  TARGETS="Pendulum-v1 Swimmer-v5 Swimmer-v5-open-loop" benchmark/sweep.sh       # E2 C supplement: 420 runs
uv run python -m benchmark.summarize && uv run python -m benchmark.figures --methods $MAIN
uv run python -m benchmark.studies.prior      # E2 A
uv run python -m benchmark.studies.l2_limit   # E3
```

### On Unity

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once; uv fetches Python 3.12 (the modules stop at 3.11)
git clone -b jcgs2027 https://github.com/davidesartor/bofus && cd bofus
BUDGET=64 PILOT=1 benchmark/jcgs2027.sh   # seed 0 of all 119 (method, target) pairs: failures and times
BUDGET=64 benchmark/jcgs2027.sh           # once the pilot is done: every run, short
BUDGET=256 benchmark/jcgs2027.sh          # later: extends every run (or one target, with sweep.sh)
uv run python -m benchmark.summarize --budget 64   # compare at a common budget
```

Runs resume and extend (`benchmark/README.md`), so a killed task loses at most 5 minutes and the
preemptible partition works too: `PARTITION=cpu-preempt SBATCH_ARGS=--requeue`.

`cpu` partition, 1 core and 8G per task, 5-day limit; the main array packs 2 runs per task to
stay under Unity's 2000 queued jobs per user. Override with `PARTITION`, `TIME`, `MEM`,
`RUNS_PER_TASK` or `SBATCH_ARGS` (e.g. `SBATCH_ARGS="--constraint=..."` to keep timings on one
node type). Failed runs show as `FAILED` in `results/jcgs2027/logs/slurm_*.out`; relaunching
starts them over and continues the rest.

## Open questions
1. Benchmark shortlist for the four areas (second pass in `SHORTLIST_BRIEF.md`); until then the
   6 gym targets.
2. Compute: 2380 runs at budget 256 on the gym targets (Ant is the slowest target).
3. Decided: the zero function (idle action) starts `ours`'s initial design on control targets;
   baselines keep their authors' recommended designs. Justification (in the paper): center points
   of response-surface designs (Montgomery), SMAC's default-configuration initial design for
   algorithm configuration (Lindauer et al. 2022, SMAC4AC), Ax's `initialize_with_center=True`
   default (Ax 1.3, Olson et al. 2025), ARS starting from theta_0 = 0 (Mania et al. 2018). Ablation
   `ours_no_zero` (cheap, 120 runs). The converse (adding the zero function to every baseline's
   design) is optional and not scheduled: it would cost another 5 baselines x 6 x 20 = 600 runs.
4. Decided: `ours_l2` keeps L2 **on the box**. It answers "does respecting the box matter",
   and the paper states the l0 -> 0 limit on R^d (E3) and says the two differ by the mass of
   the atoms outside the box.
