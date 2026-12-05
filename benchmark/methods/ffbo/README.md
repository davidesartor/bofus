# `ffbo`: Function-on-Function Bayesian Optimization

Jingru Huang, Haijie Xu, Manrui Jiang, Chen Zhang. *Function-on-Function Bayesian Optimization.*
AAAI 2026. https://ojs.aaai.org/index.php/AAAI/article/view/39353 (preprint arXiv:2511.12783v1,
v2 withdrawn). The surrogate builds on Function-on-Function Gaussian Process with Application in
Robust Parameter Design, INFORMS J. Computing 2024, doi:10.1287/ijoc.2024.0751.

## Code source

The authors' code is at https://github.com/aaai26-22243/Function-on-Function-Bayesian-Optimization
(commit `03d8d7e7e5c63ee5448e082645f23b36cc164ca8`). It is R scripts, one per experimental setting,
and has **no license**, so nothing is vendored. This is a reimplementation in JAX from the paper.
Where the paper leaves a setting open, it follows the official script `Setting 1-FFBO-Proposed method.R`.
Those cases are marked "(code)" below.

## Algorithm

Given n observed input functions u_i and values y_i:

1. **FFGP surrogate.** The kernel is K(u, u') = σ² k_x(u, u') T_Y. The input kernel is a Matérn
   5/2 on the L2 distance between input functions. For p = k component functions it uses one
   range per component: r² = Σ_j (‖u_j − u'_j‖²_L2 + 2e-5) / ψ_j², and k_x = (1 + r + r²/3) e^{−r}
   (the geoR parametrization of the code). The 2e-5 added to the squared distance is from the code.
   The L2 inner product is the average over the box, the uniform probability measure, as on the
   code's [0, 1] domain.
2. **Hyperparameters** (σ², λ, ψ_1..k) maximize the marginal likelihood. The objective is
   log|Σ| + gᵀΣ⁻¹g with Σ = σ²K_x + λI. They are re-estimated at every BO step from a warm start
   at the previous estimate (code). The prior mean is the sample mean of the observations
   (paper, code).
3. **UCB**: α(u) = μ_g(u) + sqrt(u_t · σ_g²(u)), where σ_g² = |σ²(1 − kᵀΣ_R⁻¹k)| + 1e-8 (code).
   The weight is u_t = β_t / n² with β_t = 2 log(t²π²/3) sqrt(log(2/δ)), δ = 0.05, t the BO step
   and n the current number of observations (code: `beta.ffgp`, `ucb.ffgp`).
4. **Functional gradient ascent (FGA).** Start from the incumbent minus the constant 0.01 (code),
   so the distance to the incumbent is not zero. Then iterate
   u ← u + γ_l ∇_F α(u). The Fréchet derivative in L2 is
   ∇_F α(u)_j = Σ_i 2 ∂α/∂D_ij · (u_j − u_ij), with D_ij = ‖u_j − u_ij‖². Here γ_l = 0.01 / √l
   (code). The loop stops when (α_l − α_{l−1})² < 1e-8 or after 50 steps (code). The last iterate
   is evaluated. ∂α/∂D is exact, by autodiff.
5. Evaluate, append, and repeat until the oracle raises `BudgetExhausted`.

### Representation of input functions

The FGA update adds a combination of (u − u_i) to u. Every iterate therefore stays in the span of
the starting function and the observed inputs. With the incumbent as the start, that is the span
of the initial design plus constants. The initial design is `bofus.rkhs.RBFMixture.sample`: n_init
draws from our RBF prior with m atoms each. So every candidate is exactly an RBF mixture over the
n_init·m initial atoms plus a constant offset per output (`ffgp.SpanFunction`). It is stored as a
coefficient array θ ∈ R^{k×(n_init·m+1)}.

L2 inner products come from a fixed Latin hypercube quadrature of `n_quad` points on the box.
This plays the role of the code's evaluation grid `s.sp`. Periodic dimensions are handled because
atoms are evaluated with `periodic`. The quadrature gives an (M+1)×(M+1) Gram matrix P_j per
output. Distances are computed in coordinates R_j θ with R_jᵀR_j = P_j. The Fréchet step is applied
to θ directly.

## Scalar-output reduction

Our output space is a single point, Ω_y = {t₀}, so Y = R.

- **Operator-valued kernel.** T_Y acts on R as multiplication by k_y(t₀, t₀) = 1. That holds for
  the exponential output kernel and for any other choice. So K(u, u') = σ² k_x(u, u'), a scalar
  kernel. The output range τ_y (ψ_y) is not identifiable and is dropped. T_Y has the single
  eigenpair (β = 1, v = 1), so the eigen-truncation keeps m = 1 term.
- **Weighted operator scalarization.** L_φ f = φ(t₀) f(u)(t₀) = w f(u). The induced GP has kernel
  c·k_x with c = w² k_y(t₀, t₀) = w², and noise τ²/c. The UCB μ_g + sqrt(u_t) σ_g scales by w > 0,
  so its argmax does not depend on w, and we take w = 1. Then g = f. This is the code's
  `pre.g.ffgp` / `ucb.ffgp` path with c = 1, where `like.ffgp` and the c-scaled noise become plain
  scalar GP regression. We maximize g = −y because the oracle minimizes.
- **p input functions.** For k > 1, a candidate u: [−1, 1]^d → R^k is the paper's p-tuple of input
  functions, with p = k and one range ψ_j per component.

## Hyperparameters

| name | default | source |
|---|---|---|
| `m` | 8 | atoms per initial-design function. Harness default, as `random_prior` |
| `n_quad` | 1024 | quadrature points for L2. Ours: the code uses a grid `s.sp` loaded from data |
| `delta` | 0.05 | code (`delta=0.05`). The paper leaves δ unspecified |
| `lr`, `lr_power` | 0.01, 0.5 | γ_l = 0.01/√l, code Settings 1–2. Paper text: 0.01/l. Code Setting 3: 0.003/√l |
| `fga_iters` | 50 | code `Ta.ffgp` (100 in Setting 3) |
| `fga_tol` | 1e-8 | code `eps.ffgp` |
| `start_shift` | 0.01 | code `x.old.ffgp <- best - 1e-2` |
| `n_restarts` | 4 | random restarts of the likelihood fit. Ours (see deviations) |
| σ² box | [1e-3, 30] | code `lower.th`/`upper.th` |
| ψ box | [1e-2, 10] | code (τ_x) |
| λ (noise) box | [1e-10, 1] | code |
| initial λ, σ², ψ | 1e-2, 1, 1 | ours |
| n_init, budget | harness | paper: 10 initial + 20 queries |

## Deviations from the paper and code

- **Initial design:** n_init draws from our function prior (`RBFMixture.sample`). The paper draws
  random parametric functions per setting.
- **Search space:** the span of the initial design's atoms plus constants. This is exactly where
  the paper's FGA iterates live given our initial functions (see above). It replaces the code's
  "sparsify" step, which refits a smoothing spline on the grid after every step; that step is not
  in the paper. No smoothing is applied.
- **Standardization:** y is negated and standardized to zero mean and unit variance before every
  fit, so the code's hyperparameter boxes and the absolute FGA step size mean the same thing
  across targets. The code uses the raw scale. Non-finite values are replaced by the worst
  finite value.
- **Likelihood optimizer:** the paper uses L-BFGS; the code uses DIRECT-L, then BOBYQA warm
  starts. Here we run BFGS (`jax.scipy.optimize`) on the logit of the position in the log-box.
  It starts from the previous estimate plus `n_restarts` uniform starts in the log-box, which
  replace DIRECT-L. SciPy's L-BFGS-B was not used because of OpenBLAS thread oversubscription
  under JAX. A nugget of 1e-9·σ² is added for Cholesky stability.
- **Gradient:** ∂α/∂D is exact (autodiff). The code's hand-derived `d.ucb.k` drops a σ²c factor
  in the variance term.
- **u_t:** the paper's Lemma 2 u_t depends on unreported constants (a, b, π_t). We use the code's
  β_t/n² schedule. FGA's sign is ascent: the paper's displayed "−γ∇" is a typo for maximization.
- **Periodicity:** respected in the quadrature, so distances are on the circle, because atoms are
  evaluated as periodic. The kernel itself has no periodic structure.
