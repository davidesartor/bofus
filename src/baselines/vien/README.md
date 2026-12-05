# vien: Bayesian Functional Optimization (BFO)

Ngo Anh Vien, Heiko Zimmermann, Marc Toussaint. *Bayesian Functional Optimization.*
AAAI 2018. https://doi.org/10.1609/aaai.v32i1.11830
([PDF](https://cdn.aaai.org/ojs/11830/11830-13-15358-1-2-20201228.pdf))

```bibtex
@inproceedings{vien2018bayesian,
  title     = {Bayesian Functional Optimization},
  author    = {Vien, Ngo Anh and Zimmermann, Heiko and Toussaint, Marc},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {32},
  number    = {1},
  pages     = {4171--4178},
  year      = {2018},
}
```

## Code source

**Reimplemented from the paper.** No official code exists as far as we could find: the paper
links none, and web and GitHub searches (Dec 2026) for the title, the authors and "BFO"
turned up nothing. The supplementary material, which has the functional gradients of
PI/EI, was not available to us; the gradients here follow from the main text (Lemma 1-2,
Proposition 1) and the chain rule.

## Algorithm (Algorithm 2 of the paper)

- **Domain.** Candidates are functions in the RKHS `H_k` of the RBF kernel
  `k(x, x') = exp(-|x - x'|^2 / (2 l1))`, written `h = sum_i alpha_i k(z_i, .)`. With `k > 1`
  outputs, each output has its own component function and the domain is the product space
  `H_k^K`, with `|h|^2 = sum_c |h_c|^2`. Every evaluated candidate is an `RBFMixture` with `m`
  atoms, all with squared lengthscale `l1`.
- **Surrogate.** A GP over `H_k` with the functional RBF kernel
  `K(h, g) = s2 exp(-|h - g|_H^2 / (2 l2))` ("Stationary kernel" / "RBF kernel" section),
  RKHS distances computed exactly from the expansions. The hyperparameters are fit by
  maximizing the marginal likelihood after every evaluation (Alg. 2 line 8).
- **Acquisition.** EI (default) or iGP-UCB, on the minimized objective.
- **Acquisition maximization.** Functional gradient ascent, Eq. (4):
  `h <- h + a_l (Du|h - lam h)`. Because the gradient of `K(h_t, h)` is `K/l2 (h_t - h)`
  (Lemma 1), the iterates stay in the span of the support centres of the random start `h{0}`
  and of all evaluated functions (paper insight 2); only the coefficients move. We get
  `Du|h = sum_t (du/dd_t) (2h - 2h_t)` exactly, with `d_t = |h_t - h|^2` and `du/dd_t`
  from autodiff of the scalar acquisition, so no Gram matrix is inverted. Multi-start from
  random `h{0}` (N random centres, random coefficients); the best iterate (by acquisition
  value) over all restarts and steps wins.
- **Sparsification.** Kernel matching pursuit with back-fitting (Vincent & Bengio 2002) in
  the RKHS norm. It greedily picks `m` centres from the support of `h`, choosing the
  dictionary atom with the largest `|<r, k(z, .)>| = |r(z)|`, then re-projects `h` onto the
  span of the chosen atoms (Alg. 2 line 5). The sparse `h~` is evaluated and stored.

## Hyperparameters

| name | default | source |
|---|---|---|
| `acquisition` | `"ei"` | paper offers PI/EI/UCB; EI is among the best in Table 1/2. `"ucb"` also available |
| `m` (centres after KMP) | 8 | our choice, matches the harness's `random_prior` default. The paper uses 2 (synthetic), 3 (MNIST), 16 (RL) |
| `l1` (RKHS bandwidth) | prior coverage lengthscale for `m` atoms (`evaluation.fixed_basis`) | our choice. The paper uses the ground-truth bandwidth (synthetic) or the median trick (RL) |
| GP kernel `K` | RBF on RKHS distance | paper, Experiments section |
| `l2`, `s2`, noise `g` | ML-II, L-BFGS-B, `gp_restarts=4` starts in a log box (`l2` in `[1e-2, 1e2] x` median squared distance, `s2` in `[0.05, 20]`, `g` in `[1e-6, 1]`) on standardized `y` | paper tunes `l2` (σ2) by marginal likelihood; `s2`, `g` and the boxes are our choice |
| `n_atoms` (N centres of `h{0}`) | 32 | paper: "large enough", unspecified |
| `h{0}` coefficients | `N(0, (m+1)/N)` | our choice, keeps `h{0}` at the prior's scale |
| `restarts` | 8 | paper: "multi-start", count unspecified |
| `steps` (gradient steps) | 100 | unspecified in paper |
| `step_size` | 0.5 | step `a_l = step_size * sqrt(l2) / (|g|_H sqrt(l+1))`, see deviations |
| `lam` (Lagrange multiplier of the norm bound) | 0.01 | paper treats λ as a hyperparameter, value unspecified |
| `ucb_nu`, `ucb_delta` | 1, 0.1 | `β_t = ν 2 log(t^{n/2+2} π²/(3δ))` as quoted in the paper, `ν=1` from paper; `δ` unspecified |
| initial design | `problem.n_init` functions | see deviations |

## Deviations and choices

1. **Step size.** The paper only says "`α_l` is a step-size". We normalize the functional
   gradient in the RKHS norm and take steps of `0.5 * sqrt(l2) / sqrt(l+1)`, i.e. a decaying
   fraction of the GP's length scale over functions. This makes the search invariant to
   the scale of the acquisition.
2. **log EI.** For EI we ascend `log EI` (the stable form of Ament et al. 2023, from
   `bofus.acquisition`) instead of EI. With normalized steps the ascent direction is the same
   wherever EI does not underflow. The λ-penalty is then applied to `log EI`.
3. **Sign of λ.** Eq. (4) writes `+ λ h`. For the norm bound `|h| <= C` to act as a
   constraint the multiplier must penalize the norm, so we ascend `u(h) - λ/2 |h|^2`
   (`λ >= 0`).
4. **Initial design.** We use `evaluation.initial_design` (centres and amplitudes from our
   function prior) but replace each atom's lengthscale with the fixed RKHS bandwidth `l1`, so
   that the initial functions lie in `H_k` and have exact RKHS distances. The paper does not
   describe its initial design.
5. **GP details.** Zero prior mean on standardized `y`, a fitted signal variance and noise
   nugget, and EI's incumbent is the best observed value. Observations with a non-finite value
   are masked out of the GP.
6. **Multi-output (`k > 1`).** One component function per output in the product RKHS; the
   paper only treats scalar functions.
7. **Periodicity is ignored** in the RKHS geometry (Euclidean RBF kernel). Candidates are still
   evaluated by the harness with `periodic`, so atoms wrap on periodic dims when evaluated.
8. **Restart selection (as in the paper).** The best restart is chosen by the acquisition of
   the *dense* iterate, and only then sparsified by KMP, so the evaluated function's
   acquisition can be lower. We keep the best iterate along each path, not only the last.
9. **No amplitude box.** Coefficients are unconstrained apart from the λ-penalty, as in the
   paper; they can leave the prior's amplitude range `A_RANGE`.

## Ambiguities in the paper

- `α_l`, `λ`, the number of restarts, `N`, and the number of gradient steps are not given.
- "sparsify h to be represented by only d centres": the meaning of `d` is unclear. The
  experiments use 2, 3 and 16 centres.
- The iGP-UCB `β_t` uses the domain dimension `n`, which is infinite for BFO. We use the input
  dimension `d` of the candidate functions.
- The paper does not say which norm KMP approximates `h` in. We use the RKHS norm, which is
  natural here and needs no data points.

## Runtime note

On a heavily loaded multi-core host, LAPACK's threaded Cholesky (used by JAX on CPU for
matrices of size >= 32) can slow down 1000x. `OMP_NUM_THREADS=1` avoids it.
