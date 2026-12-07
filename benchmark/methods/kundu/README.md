# `kundu_rand`: subspace BO from Kundu & Wycoff (AISTATS 2026)

Poorbita Kundu and Nathan Wycoff. *Active Subspaces in Infinite Dimension.* AISTATS 2026,
PMLR 300:2089-2097. arXiv:2510.11871. https://proceedings.mlr.press/v300/kundu26a.html

```bibtex
@inproceedings{kundu2026active,
  title     = {Active Subspaces in Infinite Dimension},
  author    = {Kundu, Poorbita and Wycoff, Nathan},
  booktitle = {Proceedings of the 29th International Conference on Artificial Intelligence and Statistics},
  series    = {Proceedings of Machine Learning Research},
  volume    = {300},
  pages     = {2089--2097},
  year      = {2026}
}
```

The paper's ASM variant (`kundu_asm`, basis from the leading eigenfunctions of the active
subspace operator) was implemented and dropped: without the paper's free adjoint gradients it
spent most of the budget on finite-difference gradient estimates, so it was not black-box.

## Code source

The authors' code is at https://github.com/NathanWycoff/inf_active (inspected at commit
`34b504e91d7e9bd099a57f876cd4d5c69f398e28`, 2026-08-21). It has **no license file**, so it
is not vendored: this is a **reimplementation** in JAX from the paper (Section 6.3, "Bayesian
Optimization") that follows the authors' `python/bo.py`, `python/active_lib.py` and
`python/eigenanalysis.py` where the paper is silent. Their code is FEniCS based (function
spaces are finite-element spaces, gradients come from dolfin-adjoint), nothing of it runs here.

## Algorithm

The method reduces the functional f to g(c) = f(sum_i c_i q_i) on the cube [-rad, rad]^R and runs
Ax on it, exactly as the authors' `bo.py`:

1. Draw a pool of `n_pool` functions m ~ rho. Drawing from rho is free (no oracle call).
2. Choose the basis q_1..q_R: R pool functions chosen at random (`u_inds` in `bo.py`, the
   paper's **Rand** method).
3. Coordinates of every pool function in the basis: (Q*Q)^-1 Q*M (L2 projection).
   The box half-width is rad = 1.5 max |coordinate| over the pool.
4. Initial design: the projections onto span(q) of `n_init` pool functions. They are
   evaluated by the oracle and attached to an Ax `Client`.
5. Then `client.get_next_trials(max_trials=1)` until the budget is spent. Ax's default
   generation strategy is used unchanged (center point, Sobol up to 5 initialization trials
   counting the attached ones, then "MBM defaults": BoTorch SingleTaskGP, qLogNoisyExpectedImprovement),
   with `objective="-1 * obj"` as in `bo.py`. A non-finite value is fed to Ax as the worst finite
   value seen (the authors' `NA_VAL`); the oracle still records the original value.

Candidates are `alga.rkhs.RBFMixture`s of shape (k, R m, d), the atoms of the R basis functions
concatenated.
H = L2([-1, 1]^d)^k with `alga.rkhs.inner(..., l0=None)` (L2 on the box up to a constant
factor, which cancels in every projection and normalization). For k > 1 outputs an element of H
is the k-vector of component functions: rho draws all components jointly, inner products sum
over components.

## Hyperparameters

| name | default | source |
|---|---|---|
| `R` | 4 | Paper: chosen per problem by inspecting the ASM spectrum (2 poisson, 4 laminar, 10 kiri; `get_R` in `common.py`). 4 is the middle value; there is no problem-agnostic rule in the paper. |
| `m` | 8 | Atoms per draw from rho. rho is the harness prior `RBFMixture.sample` (as `random_prior`, m = 8); the paper's rho is problem specific (e.g. a squared-exponential GP with lengthscale 0.2 for poisson). |
| `n_pool` | 10000 | Pool of free rho draws. Paper code: B = 10000 pre-run samples (`settings.py`). |
| `rad_scale` | 1.5 | Paper: "ell is 1.5 times the maximum absolute value of any coefficient". |
| `n_init` | `oracle.n_init` | Paper: N_init = 10. |
| BO | Ax `Client` defaults | Paper: Ax with expected improvement; `bo.py` uses `Client()` defaults. Seeded with `initialization_random_seed` and `torch.manual_seed`. |

## Deviations from the paper

- rho is the harness function-space prior (RBF mixtures), not the paper's problem-specific GPs.
- The paper's g(c) = sum c_i q_i / ell on [-1, 1]^R is implemented as in `bo.py`: Ax bounds
  [-rad, rad] on the raw coefficients (equivalent up to reparametrization).
- In the paper, the Rand basis and the initial design are drawn from the same set of B samples
  (possibly overlapping); here from the free pool, the same way.
- Periodic dimensions: the inner products use `alga.rkhs.inner` on mixtures carrying `oracle.periodic`, and
  candidates are evaluated with it by the target, but rho ignores periodicity.
- Ax version: the authors' Ax version is unknown; tested with ax-platform 1.3.1 (Client API).
  The paper's statement that "Ax specifically checks [the zero function] at initialization"
  holds for its default strategy here too.
- `torch.set_num_threads(1)` is set inside the method (100x faster Ax steps next to JAX on few cores).

## Dependencies

`ax-platform` (and through it torch, botorch, gpytorch, pandas) is imported lazily inside
`ax_loop`; it is not in `pyproject.toml`. Install with `uv pip install ax-platform`.
