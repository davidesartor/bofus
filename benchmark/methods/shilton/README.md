# `shilton`: S3-BFO (Sequential-Subspace-Search Bayesian Functional Optimisation)

A. Shilton, S. Gupta, S. Rana, S. Venkatesh. *Sequential Subspace Search for Functional
Bayesian Optimization Incorporating Experimenter Intuition.* arXiv:2009.03543, 2020
(AISTATS 2023).

## Code source

**Reimplemented from the paper** (Algorithm 2, Sec. "Method", supplementary sections "Caching
and Optimisation" and "Details of Experimental Procedure"; read from the arXiv source of v1).

The authors ran their experiments in SVMHeavy v7 (https://github.com/apshsh/SVMHeavy, C++,
checked at commit `3b2cac63204e1b2badf4c664923918998107a61d`). It has no license file and its
sources say "Copyright: all rights reserved", so it cannot be vendored. It has no script for the
paper's experiments. We read it only to settle details the paper leaves open (noted below). We
did not use the repo's older reimplementations at tag `neurips-2026-camera-ready`.

## Algorithm

1. Fix a point set `C` of `N` points in the box (the paper's grid). Every function is stored
   by its values on `C` and by the coefficients `alpha` of its kriging extension
   `g(x) = kappa(x, C) alpha`. So every candidate is an `RBFMixture` with `N` atoms per output,
   all with the same lengthscale.
2. Initial design `D_[0]`: `n_init` draws `g ~ GP(0, kappa)` (supplementary: "`D_[0]` are sampled
   on our grid before entering the algorithm").
3. Outer loop `s = 0, 1, ...` until the budget is spent:
   - origin `b_s` = the best function observed so far;
   - draw `h_s^0..h_s^{q-1} ~ GP(0, kappa)`, exactly on `C`, using a truncated
     Karhunen-Loeve expansion of `K_CC`;
   - inner loop: run `inner_budget` steps of GP-UCB over `lambda` in `[-lam_max, lam_max]^q`
     on `U_s = b_s + span(h_s)`. The model is fitted on all data so far, `D_[s] ∪ D_s`.
4. Model `K(g, g') = s^2 exp(-||g - g'||^2_{L2} / (2 gamma^2)) + noise`. The `L2` norm uses the
   paper's grid approximation `sum_i (g(c_i) - g'(c_i))^2 tau^m`. Its hyperparameters are fitted
   by maximum likelihood at every step. Inside a subspace, the squared distance is quadratic in
   `lambda` (the paper's Mahalanobis form), so it is evaluated in closed form.
5. Acquisition: GP-UCB on `-y`, minimising `mu - sqrt(beta_t) sigma` with Brochu et al.'s
   `beta_t = 2 log(t^{q/2+2} pi^2 / (3 delta))`. The minimiser is found with 1024 uniform
   `lambda` samples, then L-BFGS-B started from the best 8.

Multi-output targets (`k > 1`): each basis function `h` is a `k`-vector of independent
GP draws, and one shared `lambda` scales all components. The `L2` distance sums over the
outputs.

## Hyperparameters

| name | default | source |
|---|---|---|
| `subspace_dim` (paper's `d`) | 1 | supplementary, experimental details ("`d = 1` dimensional search subspace") |
| `inner_budget` (paper's `T`) | 30 | supplementary ("`T = 30` inner loop iterations (fixed budget on the inner loop)") |
| number of subspaces `S` | until the budget is spent | the paper uses `S = 4` for about 125 evaluations. We keep `T` fixed and let the budget set `S` |
| initial design | `oracle.n_init` GP draws | paper uses 5. The harness sets the size |
| `kappa_lengthscale` | 0.3 (in units of the box width, so 0.6 on [-1, 1]) | supplementary ("SE covariance prior kappa ... length-scale 0.3" on `A = [0, 1]`) |
| kappa variance | 1 | paper's kernels have no amplitude |
| model kernel `K` | L2-SE, ML lengthscale and nugget | Sec. "Modelling the Objective", approach 2; supplementary |
| acquisition | GP-UCB, Brochu `beta_t`, `nu = 1` | Sec. "Standard Bayesian Optimisation" (Brochu et al. 2010, p. 16) |
| `delta` | 0.1 | SVMHeavy default (`DEFAULT_BAYES_DELTA`). The paper gives no value |
| `t` in `beta_t` | inner-loop iteration, from 1 | each subspace is a fresh BO run in SVMHeavy. Our reading |
| `lam_max` | 1.0 | ours. The paper says `lambda in R^d`, which UCB cannot search. With unit-variance draws, one step moves the origin by about one prior draw |
| `n_points` (`N`) | 1024 max | ours, see below. The paper uses `N = 100` in 1-d, which we keep |
| `kl_tol` | 1e-10 | ours: relative eigenvalue cutoff of the Karhunen-Loeve draw. It keeps the coefficients `alpha` bounded |
| GP fit | 2 L-BFGS-B restarts, 50 iterations, `gamma^2` in `[1e-3, 1e3]` x mean pair distance, nugget in `[1e-6, 1]` | ours (compute) |

## Deviations from the paper and its reference code

- **Point set in higher dimensions.** The paper uses an even grid with `N = 100` in 1-d and
  says `nu <= 3` input dimensions. It does not cover higher dimensions. We use a cell-centre
  grid with `rho = min(100, floor(1024^(1/d)))` points per axis while the spacing is at most the
  `kappa` lengthscale. This holds for `d <= 5`: 100, 32x32, 10^3, 5^4 and 4^5 points. Above that
  (gym closed loop) we use a Latin hypercube of 1024 points. In high `d` these points are
  sparse relative to the lengthscale, so the draws are close to sums of isolated bumps, and the
  grid `L2` norm is a crude approximation.
- **Off-grid evaluation.** The paper only needs functions on its grid. The harness evaluates
  candidates anywhere, so we extend them by kriging. This is the GP posterior mean given the
  grid values, so it is exact on `C`.
- **Model mean.** We use a constant trend and integrate out the signal scale (REML,
  `bofus.gp.factorize`). The paper uses a zero-mean GP with ML hyperparameters.
- **`b_0`.** Algorithm 2 sets `g*_[0] = 0`. We follow the supplementary: `b_0` is the best
  initial observation.
- **Per-subspace initial observations.** Algorithm 2 adds random initial observations `D_s` to
  every subspace. We add none after the first. The origin `b_s` is already observed, and the
  model already conditions on `D_[s]`. The paper reports only one count of "5 initial
  observations".
- **Acquisition optimiser.** SVMHeavy uses DIRect. We use random search followed by L-BFGS-B.
- **`beta_t` exponent.** We use `t^{q/2+2}` with real division. SVMHeavy's C++ `d/2` may be
  integer division, which gives `t^2` for `q = 1`.
- **Periodicity** (`oracle.periodic`) is ignored by the model: `kappa` is a plain SE kernel on the box (the candidates still wrap when evaluated).
- **Noise.** The targets are deterministic. The nugget is still fitted, as in the paper.
