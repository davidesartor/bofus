from typing import Callable, Optional

from jaxtyping import Array, Bool, Float, Int, Key, Scalar

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import jax.random as jr
import equinox as eqx
import vlse.optim
from einops import rearrange, repeat
from jax.scipy.linalg import cho_solve, cholesky

from . import rkhs, gp, utils


@jax.jit
def upper_confidence_bound(
    mu: Float[Array, "..."],
    sigma: Float[Array, "..."],
    beta: Float[Array, "..."],
) -> Float[Array, "..."]:
    return -mu + jnp.sqrt(beta) * sigma


def student_t_cdf(
    z: Float[Array, "..."],
    dof: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Student-t cdf, linearized near z = 0 (cubic error < eps) where betainc's jvp is 0 * inf."""
    EPS = utils.eps(z.dtype)
    near_zero = jnp.abs(z) < EPS ** (1 / 3)
    z2 = jnp.where(near_zero, 1.0, z**2)
    tail = 0.5 * jsp.special.betainc(dof / 2, 0.5, dof / (dof + z2))
    cdf = jnp.where(z < 0, tail, 1 - tail)
    return jnp.where(near_zero, 0.5 + jsp.stats.t.pdf(0.0, dof) * z, cdf)


@jax.jit
def log_student_t_expected_improvement(
    mu: Float[Array, "..."],
    sigma: Float[Array, "..."],
    y_best: Float[Array, "..."],
    dof: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Stable log EI under a student-t, log1mexp in the tail is safe since the ratio stays < (dof-1)/dof."""
    z = (y_best - mu) / sigma
    upper = z > -1
    log_A_pdf = jnp.log((dof + z**2) / (dof - 1)) + jsp.stats.t.logpdf(z, dof)

    # z > -1: direct
    z1 = jnp.where(upper, z, 0.0)
    log_A_pdf1 = jnp.where(upper, log_A_pdf, 0.0)
    log_h1 = jnp.log(z1 * student_t_cdf(z1, dof) + jnp.exp(log_A_pdf1))

    # z <= -1: A * pdf - |z| * cdf in log space
    z2 = jnp.where(upper, -2.0, z)
    log_A_pdf2 = jnp.where(upper, 0.0, log_A_pdf)
    log_ratio = log_A_pdf2 - jnp.log(-z2) - jnp.log(student_t_cdf(z2, dof))
    log_h2 = log_A_pdf2 + jax.nn.log1mexp(log_ratio)

    return jnp.log(sigma) + jnp.where(upper, log_h1, log_h2)


@jax.jit
def log_expected_improvement(
    mu: Float[Array, "..."],
    sigma: Float[Array, "..."],
    y_best: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Stable log EI: log(sigma) + log(pdf(z) + z * cdf(z)) (Ament et al. 2023).
    https://arxiv.org/abs/2310.20708
    """

    # sanitize inputs for the three branches to avoid NaNs and Infs in gradients
    z = (y_best - mu) / sigma
    EPS = utils.eps(z.dtype)
    z_asymptotic = -(EPS**-0.25)
    upper, lower = z > -1, z < z_asymptotic

    # branch1 (z > -1): direct evaluation
    z1 = jnp.where(upper, z, 0.0)
    log_h1 = jnp.log(jsp.stats.norm.pdf(z1) + z1 * jsp.stats.norm.cdf(z1))

    # branch2 (z_asymptotic <= z <= -1): stable log1mexp trick
    z2 = jnp.where(upper | lower, -2.0, z)
    log_h2 = (
        -(z2**2) / 2
        - jnp.log(2 * jnp.pi) / 2
        + jax.nn.log1mexp(
            -jnp.log(-z2)
            - jsp.stats.norm.logsf(-z2)
            - z2**2 / 2
            - jnp.log(2 * jnp.pi) / 2
        )
    )

    # branch3 (z < z_asymptotic): asymptotic expansion
    z3 = jnp.where(lower, z, 2.0 * z_asymptotic)
    log_h3 = -(z3**2) / 2 - jnp.log(2 * jnp.pi) / 2 - 2 * jnp.log(-z3)

    log_h = jnp.where(upper, log_h1, jnp.where(lower, log_h3, log_h2))
    return jnp.log(sigma) + log_h


@jax.jit
def q_log_expected_improvement(
    mu: Float[Array, "... q"],
    cov: Float[Array, "... q q"],
    y_best: Float[Array, "..."],
    eps: Float[Array, "s q"],
    tau_relu: Scalar | float = 1e-6,
    tau_max: Scalar | float = 1e-2,
) -> Float[Array, "..."]:
    """Stable Monte Carlo batch log EI with fat-tailed relu and smooth max (Ament et al. 2023).
    https://arxiv.org/abs/2310.20708
    """
    L = jnp.linalg.cholesky(cov)
    ys = mu[..., None, :] + jnp.einsum("sq,...rq->...sr", eps, L)

    # log softplus(y_best - y) at temperature tau_relu, branches sanitized for finite gradients
    z = (jnp.asarray(y_best)[..., None, None] - ys) / tau_relu
    z_mid, z_high = z.clip(-30.0, 30.0), jnp.where(z > 30.0, z, 1.0)
    log_softplus = jnp.where(
        z > 30.0,
        jnp.log(z_high),
        jnp.where(z < -30.0, z, jnp.log(jax.nn.softplus(z_mid))),
    )

    # cauchy tail keeps gradients alive for samples far worse than the incumbent
    log_cauchy = jnp.log(0.1) - jnp.log1p(z**2)
    log_imp = jnp.log(tau_relu) + jnp.logaddexp(log_softplus, log_cauchy)

    # smooth max over the batch at temperature tau_max, then log mean over the samples
    log_max = tau_max * jax.nn.logsumexp(log_imp / tau_max, axis=-1)
    return jax.nn.logsumexp(log_max, axis=-1) - jnp.log(len(eps))


@eqx.filter_jit
def boltzmann_select(
    key: Key,
    values: Float[Array, "n"],
    n: int,
    eta: float = 2.0,
) -> Int[Array, "n"]:
    """Sample n distinct indices with weights exp(eta * standardized values), keeping the argmax."""
    EPS = utils.eps(values.dtype)
    finite = jnp.isfinite(values)
    v = jnp.where(finite, values, jnp.nan)
    z = (v - jnp.nanmean(v)) / jnp.maximum(jnp.nanstd(v), EPS)
    logits = jnp.where(finite, eta * z, -jnp.inf).at[jnp.nanargmax(v)].set(jnp.inf)

    # gumbel top-k is sampling without replacement
    _, idx = jax.lax.top_k(logits + jr.gumbel(key, values.shape), n)
    return idx


@eqx.filter_jit
def optimize_expected_improvement(
    key: Key,
    surrogate: gp.GaussianProcess,
    active: Bool[Array, "p"],
    a_range: rkhs.ARange,
    m: int,
    batch_size: int = 1,
    multi_starts: int = 32,
    n_probes: int = 1024,
    probe_chunk: int = 32,
    gtol: float = 1e-5,
    ftol: float = 1e-5,
    n_mc: int = 512,
    n_best: int = 4,
    sigma_around_best: float = 1e-2,
    eta: float = 2.0,
    prune_rho: Optional[float] = None,
) -> Float[Array, "q o p"]:
    """Maximize batch EI over the amplitudes on the active pool atoms, probes then L-BFGS-B.
    Probes move about m atoms per output, from zero or from one of the n_best observations.
    With prune_rho, the maximizer then drops atoms as in prune_atoms.
    """
    _, o, p = surrogate.A.shape
    dtype = surrogate.y.dtype
    EPS = utils.eps(dtype)
    a_lo, a_hi = (jnp.asarray(z, dtype) for z in a_range)
    mask = jnp.isfinite(surrogate.y)

    # incumbent as the best posterior mean over the observations, consistent with the nugget
    mu_obs, _ = surrogate.predict_marginal(surrogate.A)
    y_best = jnp.where(mask, mu_obs, jnp.inf).min()

    # each probe moves a random sparse set of active atoms
    keys = jr.split(key, 6)
    key_sparse, key_cover, key_center, key_perturb, key_select, key_mc = keys
    n_cover = n_probes // 2
    n_around = n_probes - n_cover
    shape = (n_probes, batch_size, o, p)
    moved = active & (jr.uniform(key_sparse, shape) < m / active.sum())

    # half the probe batches draw prior amplitudes on their atoms
    cover = jr.normal(key_cover, (n_cover, batch_size, o, p)) * jnp.sqrt((m + 1) / m)
    cover = cover * moved[:n_cover]

    # the other half perturb the n_best observed points, relative to the amplitude range
    order = jnp.argsort(jnp.where(mask, surrogate.y, jnp.inf))
    n_top = jnp.minimum(n_best, mask.sum())
    center = order[jr.randint(key_center, (n_around, batch_size), 0, n_top)]
    noise = sigma_around_best * (a_hi - a_lo) * jr.normal(key_perturb, moved.shape)
    around = surrogate.A[center] + (noise * moved)[n_cover:]
    probes = jnp.concatenate([cover, around]).clip(a_lo, a_hi)

    # stratified normal draws, fixed so the Monte Carlo objective is deterministic
    u = utils.latin_hypercube_sample(key_mc, (n_mc, batch_size))
    eps = jsp.special.ndtri(u.clip(EPS, 1.0 - EPS))

    # student-t draws share one chi-square scale per sample across the batch
    if surrogate.dof is not None:
        chi2 = jr.chisquare(jr.fold_in(key_mc, 1), surrogate.dof, (n_mc,))
        eps = eps * jnp.sqrt(surrogate.dof / chi2)[:, None]

    # relu temperature relative to the posterior scale
    tau_relu = 1e-6 * jnp.sqrt(surrogate.nu)

    # analytic log EI for a single point, MC batch log EI else
    def loss(alpha: Float[Array, "q o p"]) -> Scalar:
        mu, cov = surrogate.predict_joint(alpha * active)
        if batch_size == 1:
            mu, sigma = mu.squeeze(), cov.squeeze() ** 0.5
            if surrogate.dof is None:
                return -log_expected_improvement(mu, sigma, y_best)
            return -log_student_t_expected_improvement(
                mu, sigma, y_best, surrogate.dof
            )
        cov = cov + 1e-6 * jnp.trace(cov) / batch_size * jnp.eye(batch_size)
        return -q_log_expected_improvement(mu, cov, y_best, eps, tau_relu)

    # screen the probe batches by the joint acquisition, Boltzmann sample the starts
    scores = -jax.lax.map(loss, probes, batch_size=probe_chunk)
    starts = probes[boltzmann_select(key_select, scores, multi_starts, eta)]

    # box constrained L-BFGS-B from each start, mapped since vmap runs every start to the slowest
    def solve(alpha: Float[Array, "q o p"]):
        return vlse.optim.minimise(loss, alpha, bounds=(a_lo, a_hi), tol=gtol, ftol=ftol)

    results = jax.lax.map(solve, starts)

    # return the batch with the best Monte Carlo EI
    all_dead = ~jnp.any(jnp.isfinite(results.f))
    results = eqx.error_if(results, all_dead, "all restarts ended with non finite loss")
    alpha = results.x[jnp.nanargmin(results.f)] * active
    if prune_rho is None:
        return alpha

    # baseline: the best acquisition among the observations, each repeated over the batch
    acquisition = lambda alpha: -loss(alpha)
    observed = lambda a: acquisition(repeat(a, "o p -> q o p", q=batch_size))
    baseline = jax.lax.map(observed, surrogate.A, batch_size=probe_chunk)
    baseline = jnp.where(mask, baseline, -jnp.inf).max()
    return prune_atoms(acquisition, alpha, baseline, prune_rho)


def prune_atoms(
    acquisition: Callable[[Float[Array, "q o p"]], Scalar],
    alpha: Float[Array, "q o p"],
    baseline: Scalar,
    rho: float,
) -> Float[Array, "q o p"]:
    """Zero atoms while the acquisition lost stays within rho times its gain over the baseline.
    BONSAI (Daulton et al. 2026, arXiv:2602.07144) with atoms as coordinates and a = 0 as default,
    greedy in the order of the single-atom losses rather than re-ranked after each drop.
    """
    q, o, p = alpha.shape
    acquisition_best = acquisition(alpha)
    budget = rho * jnp.maximum(acquisition_best - baseline, 0.0)
    used = rearrange(jnp.any(alpha != 0, axis=1), "q p -> (q p)")
    lost = lambda keep: acquisition_best - acquisition(
        alpha * rearrange(keep, "(q p) -> q 1 p", q=q)
    )

    # acquisition lost by zeroing each used atom on its own
    drop_one = lambda k: lost(used.at[k].set(False))
    single_loss = jax.lax.map(drop_one, jnp.arange(q * p), batch_size=32)
    single_loss = jnp.where(used, single_loss, jnp.inf)

    # cheapest first, keeping a drop only if the joint loss stays within budget
    def try_drop(keep: Bool[Array, "qp"], k: Int[Array, ""]):
        trial = keep.at[k].set(False)
        accept = jnp.isfinite(single_loss[k]) & (lost(trial) <= budget)
        return jnp.where(accept, trial, keep), None

    keep, _ = jax.lax.scan(try_drop, used, jnp.argsort(single_loss))
    return alpha * rearrange(keep, "(q p) -> q 1 p", q=q)


@eqx.filter_jit
def propose_atoms(
    key: Key,
    surrogate: gp.GaussianProcess,
    active: Bool[Array, "p"],
    l_range: rkhs.LRange,
    n_new: int,
    m: int,
    n_candidates: int = 256,
    jitter: float = 1e-8,
) -> rkhs.RBFMixture["n_new d"]:
    """The n_new prior atoms with the largest share of their norm outside the span of the pool.
    Norms are taken under the fitted weight summed over the outputs.
    """
    atoms, l0, x_range = surrogate.atoms, surrogate.l0, surrogate.x_range
    d = atoms.x.shape[-1]
    candidates = rkhs.RBFMixture.sample(
        key, (n_candidates, m, d), l_range, (1.0, 1.0), x_range
    )
    candidates = jax.tree.map(lambda z: z[:, 0], candidates)

    # inner products with the pool, every atom scaled to unit norm
    rho = surrogate.rho
    weight = rkhs.RBFMixture(rho.l[0], rho.x[0], rho.a.sum(0))
    product = lambda rows, cols: rkhs.gram(
        rows, cols, l0, x_range, weight, surrogate.periodic, chunk=4
    )
    G = surrogate.G.sum(0)
    pool_scale = jnp.sqrt(jnp.diag(G))
    scale = jnp.sqrt(jnp.diag(product(candidates, candidates)))
    C = product(candidates, atoms) / scale[:, None] / pool_scale[None, :] * active
    G = utils.mask_covariance(G / jnp.outer(pool_scale, pool_scale), active)

    # squared norm of each candidate left after projecting on the active atoms
    G_chol = cholesky(G + jitter * jnp.eye(len(G)), lower=True)
    residual = 1.0 - jnp.sum(C * cho_solve((G_chol, True), C.T).T, axis=-1)
    _, best = jax.lax.top_k(residual, n_new)
    return jax.tree.map(lambda z: z[best], candidates)
