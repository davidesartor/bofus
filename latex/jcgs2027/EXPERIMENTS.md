# JCGS experiment plan (draft)

Space is tight (~8000 words / ~35 pages incl. everything), so the main text gets about
4 figures and 2 tables; everything else goes in the online supplement. Each experiment
below answers one question the paper claims.

## Facts about the adapt_rho code that shape the plan
- `run.py` sets `l0 = l_min = 1e-3` (squared lengthscale) on the box [-1, 1]^d. That is
  already deep in the l0 -> 0 regime, so `--distance rkhs` is essentially L2(R^d) and the
  `rkhs` vs `l2` sweep in `sweep.sh` mostly measures the box truncation of L2.
  To study l0 we must decouple it from `l_min` (new `--l0` flag).
- `l` is a SQUARED lengthscale on [-1, 1]; the NeurIPS grid {0.4, 0.2, 0.1, 0.05} was
  passed as `rho` in the old code. Map the old grid to the new parameterization before
  using it for `--fixed_l` (check old domain and whether rho was l or l^2).
- Periodicity comes only from `target_fn.periodic` (closed-loop gym angle inputs). No
  flag turns it off: add `--no_periodic` for the domain ablation.
- Ridge weights are cosines with integer frequencies on the unit box, so ridge targets
  are exactly periodic: a free synthetic periodic benchmark, and `max_frequency` is a
  known knob for how fine the optimum is.
- All baselines were deleted in `cb887b0`; they live at tag `neurips-2026-camera-ready`.

## Design principle: one BO loop, only the representation changes
Every method runs the SAME loop: same initial design budget, same surrogate model and
hyperparameter priors, same acquisition (LogEI / qLogEI), same acquisition optimizer
(probes -> Boltzmann starts -> L-BFGS-B), same box bounds and budget. A method is defined
only by
  (1) its candidate set: how parameters map to a function, and
  (2) its kernel geometry: how two candidates are compared.

This gives a 2 x 2 design that isolates our two ingredients:

|                         | parameter-space ARD kernel        | function-space kernel (RKHS/L2) |
|-------------------------|-----------------------------------|---------------------------------|
| fixed basis (grid atoms, only a free) | standard high-dim BO on coefficients | functional metric, fixed atoms |
| free atoms (x, l, a)    | naive GP on mixture parameters    | **ours**                        |

On a fixed basis the function-space distance is a Mahalanobis distance c^T G c with the
atoms' Gram matrix G, so the top row compares ARD-Euclidean vs Gram metric on the same
coefficient vector. The bottom-left cell is the naive parameterization the NeurIPS paper
argued against (atom permutations give different inputs for the same function).
The FBO baselines also become candidate-set choices under the same surrogate:
Kundu = fixed random-function subspace, Shilton = sequence of affine random subspaces,
Vien = coefficient-only search with KMP sparsification (its own acquisition optimizer is
the one exception; keep everything else shared).

DECISION: baselines on vector inputs run OFF-THE-SHELF BoTorch (SingleTaskGP defaults,
LogEI/qLogEI, optimize_acqf; SAASBO and TuRBO as published). Our functional methods run in
JAX on a loop that REPLICATES BoTorch's: standardized y, constant mean, Gaussian likelihood,
MAP with BoTorch's default log-normal priors, LogEI, raw samples -> Boltzmann-selected
restarts -> L-BFGS-B, same raw_samples / num_restarts / budget. Only the candidate set and
kernel geometry change. A test checks that the JAX loop matches BoTorch on vector inputs.
Open: BoTorch's lengthscale prior scales with input dimension; the function-space kernel
has one scale rho per output, so we need its analogue (e.g. center on the data's mean
inverse distance, as now). REML / Student-t: optional supplement ablation at most.
Functional TuRBO (trust region = ball in the kernel metric) lives on branch
`functional_turbo` as a separate contribution.

## E1  Main comparison (main text: 1 figure + 1 table)
Q: does one untuned run of our method match or beat tuned competitors?
- Ours: adaptive l, default settings, ONE configuration everywhere.
- NeurIPS method (fixed l): best l from the grid per target (oracle) AND the average
  over the grid. Our claim lives between these two.
- FBO baselines Vien, Shilton, Kundu: same treatment (oracle l and average l).
  Vellanki is 1-D only: drop or supplement only?
- Fixed basis + BO: coefficients of a fixed grid of RBF atoms (or B-splines) with
  dimension-scaled vanilla BO (Hvarfner et al. 2024); SAASBO or TuRBO if affordable.
- Non-BO references: CMA-ES on the same parameters; random search from our prior.
- Targets: 10 synthetic (5 ridge + 5 projection) + a gym subset (see open questions).
- Report: median best value / regret vs evaluations with CIs; mean ranks table;
  also total compute including the l grid search competitors need.

## E2  Adaptive vs fixed lengthscale (main text: 1 figure)
Q: does per-atom l remove the need to tune, and does it find the right scale?
- `--fixed_l` over the (mapped) grid vs adaptive, on ridge targets with
  `max_frequency` in {1, 2, 4, 8}.
- Graphic: distribution of the learned atom lengthscales at the incumbent against
  max_frequency. If learned l tracks the target's scale, that is the clean evidence.
- Also mixed-scale targets (one coarse and one fine component) where no single fixed l
  can work: the case only per-atom l solves.

## E3  Ambient RKHS and the L2 limit (main text: 1 small figure; rest supplement)
Q: is l0 a harmless choice, and does the theory hold numerically?
- No BO needed: distances / GP posterior on a fixed set of mixtures as l0 shrinks,
  rescaled by prod l0^{1/2}; show convergence to the L2(R^d) values (verifies Prop. 2).
- BO with l0 in {l_min/2^k} plus box-L2: final performance flat in l0 = harmless.
- Shows where box truncation (L2 on the box vs on R^d) matters, if anywhere.

## E4  Function-space prior (supplement, one panel in main text if striking)
Q: does the prior keep the initial design sensible as m and d change?
- Diagnostics without BO: box variance and roughness of prior draws vs LHS-in-parameter
  draws across m in {1..16}, d in {1..6}.
- BO: prior vs LHS for initial design and probes, a few targets, several m.

## E5  Bounded and periodic domains (main text: 1 figure)
Q: does modeling periodicity matter?
- Periodic ridge targets and closed-loop gym (pendulums, Swimmer, Ant) with periodic
  on vs off (`--no_periodic`). Expect seams / worse values when off.
- Graphic: a learned closed-loop policy over the angle input, with and without wrapping.

## E6  Computation (main text: 1 table, required for JCGS)
- Wall clock per acquisition vs n, m, d; peak memory; vs baselines.
- Cost of the periodic path and of the l grid search competitors need.

## Optional (supplement)
- Surrogate: Student-t (nu integrated) vs plug-in Gaussian; needs a flag.
- Number of atoms m in {1, 2, 4, 8, 16} (sweep.sh already supports M).
- Batch size q > 1 with qLogEI.

## Open questions
1. Gym subset for the paper: all 16 envs x open/closed is expensive. Proposal: open loop
   for 4-5 envs + closed loop for the periodic ones.
2. Which baselines to port: Vien, Shilton, Kundu for sure; Vellanki?
3. Fixed-basis BO: which library (BoTorch?) and which basis.
4. Seeds: 8 now; 20 would make CIs tighter for JCGS.
5. Compute: cluster hours available.
