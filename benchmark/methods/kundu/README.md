# `kundu_rand`, `kundu_asm`: subspace BO from Kundu & Wycoff (AISTATS 2026)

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

## Code source

The authors' code is at https://github.com/NathanWycoff/inf_active (inspected at commit
`34b504e91d7e9bd099a57f876cd4d5c69f398e28`, 2026-08-21). It has **no license file**, so it
is not vendored: this is a **reimplementation** in JAX from the paper (Section 6.3, "Bayesian
Optimization") that follows the authors' `python/bo.py`, `python/active_lib.py` and
`python/eigenanalysis.py` where the paper is silent. Their code is FEniCS based (function
spaces are finite-element spaces, gradients come from dolfin-adjoint), nothing of it runs here.

## Algorithm

Both methods reduce the functional f to g(c) = f(sum_i c_i q_i) on the cube [-rad, rad]^R and run
Ax on it, exactly as the authors' `bo.py`:

1. Draw a pool of `n_pool` functions m ~ rho. Drawing from rho is free (no oracle call).
2. Choose the basis q_1..q_R:
   - **Rand**: R pool functions chosen at random (`u_inds` in `bo.py`).
   - **ASM**: the R leading eigenfunctions of C_B = (1/B) sum_b grad f(m_b) (x) grad f(m_b) over
     B = `n_grad` pool functions, computed with the Gram trick of Lemma 1:
     Gamma = [<g_b, g_b'>], Gamma v_i = sigma_i v_i, w_i = sum_b v_ib g_b / sqrt(sigma_i)
     (orthonormal, as in `get_eigenfuncs`).
3. Coordinates of every pool function in the basis: (Q*Q)^-1 Q*M (L2 projection).
   The box half-width is rad = 1.5 max |coordinate| over the pool.
4. Initial design: the projections onto span(q) of `n_init` pool functions (for ASM, chosen among
   the B gradient points, as the authors choose them among their pre-run samples). They are
   evaluated by the oracle and attached to an Ax `Client`.
5. Then `client.get_next_trials(max_trials=1)` until the budget is spent. Ax's default
   generation strategy is used unchanged (center point, Sobol up to 5 initialization trials
   counting the attached ones, then "MBM defaults": BoTorch SingleTaskGP, qLogNoisyExpectedImprovement),
   with `objective="-1 * obj"` as in `bo.py`. A non-finite value is fed to Ax as the worst finite
   value seen (the authors' `NA_VAL`); the oracle still records the original value.

Candidates are `bofus.rkhs.RBFMixture`s of shape (k, ., d): Rand concatenates the atoms of the R
basis functions (k, R m, d); ASM eigenfunctions live on the fixed probe basis (k, m_grad, d).
H = L2([-1, 1]^d)^k with `bofus.rkhs.inner(..., l0=None)` (L2 on the box up to a constant
factor, which cancels in every projection and normalization). For k > 1 outputs an element of H
is the k-vector of component functions: rho draws all components jointly, inner products sum
over components.

## Hyperparameters

| name | default | method | source |
|---|---|---|---|
| `R` | 4 | both | Paper: chosen per problem by inspecting the ASM spectrum (2 poisson, 4 laminar, 10 kiri; `get_R` in `common.py`). 4 is the middle value; there is no problem-agnostic rule in the paper. `kundu_asm` also accepts `R="gap"` (largest gap in the log spectrum, the Constantine 2015 rule the paper cites in Section 6.1). |
| `m` | 8 | both | Atoms per draw from rho. rho is the harness prior `RBFMixture.sample` (as `random_prior`, m = 8); the paper's rho is problem specific (e.g. a squared-exponential GP with lengthscale 0.2 for poisson). |
| `n_pool` | 10000 | both | Pool of free rho draws. Paper code: B = 10000 pre-run samples (`settings.py`). |
| `rad_scale` | 1.5 | both | Paper: "ell is 1.5 times the maximum absolute value of any coefficient". |
| `n_init` | `oracle.n_init` | both | Paper: N_init = 10. |
| BO | Ax `Client` defaults | both | Paper: Ax with expected improvement; `bo.py` uses `Client()` defaults. Seeded with `initialization_random_seed` and `torch.manual_seed`. |
| `n_grad` | `oracle.n_init` | asm | Number B of gradients. Paper: B = 10000 adjoint gradients, free. Here each costs evaluations (below). |
| `m_grad` | 8 | asm | Atoms per output of the fixed probe basis (`bofus.fixed_basis`: Latin hypercube centers, coverage lengthscale). Not in the paper (their gradients live on the FE mesh). Must be well above R, else span(q) is the whole probe span. |
| `step` | 1e-3 | asm | Forward-difference step on a probe atom's amplitude (atoms have peak 1, rho draws amplitude ~1). Not in the paper. |

## ASM in a black-box setting

The paper's ASM is **not black-box**: C_B is built from exact functional gradients grad f(m_b)
obtained by the adjoint method in FEniCS / dolfin-adjoint, at B = 10000 pre-run samples whose
gradients and values are not counted in the BO budget (only the 10 projected initial points and
40 BO steps are). The paper describes no gradient-free estimator.

Here only f(u) is observable, so `kundu_asm` replaces each gradient by a standard
finite-difference estimate **charged to the oracle**, and otherwise follows the paper's
estimator unchanged:

- the gradient is approximated in a finite-dimensional space, as FEniCS does on its mesh: the
  span of a fixed RBF basis Phi of `m_grad` atoms per output;
- forward differences D_bj = (f(m_b + h phi_j) - f(m_b)) / h ~ <phi_j, grad f(m_b)>, then the
  L2 projection of the gradient onto span(Phi) solves (Phi*Phi) c_b = D_b;
- cost: `n_grad * (1 + k * m_grad)` evaluations, plus `n_init` for the projected initial
  design. With the defaults and n_init = 8, k = 1 this is 80 evaluations before the first BO step
  (176 BO steps at budget 256). At budget 64 the defaults leave no BO step (a warning is issued):
  use e.g. `{"n_grad": 4}` (44 evaluations).

Consequences to keep in mind when reading results: B is ~8 instead of 10000 (so C_B has rank
<= B and R <= B), the eigenfunctions are restricted to span(Phi), and the FD probes are spent
before BO starts. The FD probes are not given to Ax (they are not in the subspace).

## Deviations from the paper

- rho is the harness function-space prior (RBF mixtures), not the paper's problem-specific GPs.
- The paper's g(c) = sum c_i q_i / ell on [-1, 1]^R is implemented as in `bo.py`: Ax bounds
  [-rad, rad] on the raw coefficients (equivalent up to reparametrization).
- ASM gradients by charged finite differences on a fixed RBF basis (above) instead of free adjoints.
- The plain estimator C_B of Section 5 is used. The authors' `eigenanalysis.py` instead uses a
  subbagged estimator when B > `Br` (30 subsets of 5 gradients, 2 leading scaled eigenfunctions
  each, then a second eigenanalysis); this is not described in the paper and is not reproduced.
- In the paper, the Rand basis and the initial design are drawn from the same set of B samples
  (possibly overlapping); here from the free pool, the same way.
- Periodic dimensions: the inner products use `bofus.rkhs.inner` on mixtures carrying `oracle.periodic`, and
  candidates are evaluated with it by the target, but rho and the probe basis ignore periodicity.
- Ax version: the authors' Ax version is unknown; tested with ax-platform 1.3.1 (Client API).
  The paper's statement that "Ax specifically checks [the zero function] at initialization"
  holds for its default strategy here too.
- `torch.set_num_threads(1)` is set inside the method (100x faster Ax steps next to JAX on few cores).

## Dependencies

`ax-platform` (and through it torch, botorch, gpytorch, pandas) is imported lazily inside
`ax_loop`; it is not in `pyproject.toml`. Install with `uv pip install ax-platform`.
