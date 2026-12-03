"""GP over functions written as amplitude vectors on one shared pool of frozen RBF atoms."""

from typing import NamedTuple, Optional
from jaxtyping import Array, Bool, Float, Key, Scalar

import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jax.scipy.linalg import cho_solve, cholesky
from vlse import optim

from . import kernels, rkhs, utils


@jax.jit
def factorize(
    K: Float[Array, "n n"],
    y: Float[Array, "n"],
) -> tuple[
    Float[Array, "n n"], Float[Array, "n"], Float[Array, "n"], Scalar, Scalar, Scalar
]:
    """Cholesky factor and solves of K, with the trend b, the REML scale nu and its dof.
    A nan observation marks padding, masked to an identity block of the factor.
    """
    EPS, TINY = utils.eps(y.dtype), utils.tiny(y.dtype)

    # mask the covariance matrix and observations
    mask = jnp.isfinite(y)
    dof = jnp.maximum(mask.sum() - 1, 1).astype(y.dtype)
    K = utils.mask_covariance(K, mask)
    y = jnp.where(mask, y, 0.0)

    # one solve for K^-1 @ 1 and K^-1 @ y, the trend b weights the observations by Ki_1
    K_chol = cholesky(K, lower=True)
    Ki_1, Ki_y = cho_solve((K_chol, True), jnp.stack([1.0 * mask, y], axis=-1)).T
    b = jnp.average(y, weights=Ki_1)

    # REML scale nu, one dof spent on b
    Ki_r = Ki_y - b * Ki_1
    nu = jnp.sum(jnp.where(mask, (y - b) * Ki_r, 0.0)) / dof

    # constant observations give nu = 0, floor it at their float resolution
    resolution = EPS * jnp.max(jnp.abs(y))
    nu = jnp.maximum(nu, jnp.maximum(resolution**2, TINY))
    return K_chol, Ki_1, Ki_r, b, nu, dof


@jax.jit
def loglikelihood(
    K: Float[Array, "n n"],
    y: Float[Array, "n"],
    nu: Scalar | None = None,
) -> Scalar:
    """REML likelihood: trend integrated out under a flat prior, scale nu concentrated unless given."""
    K_chol, Ki_1, _, _, nu_hat, dof = factorize(K, y)
    logdetK = 2.0 * jnp.sum(jnp.log(jnp.diag(K_chol))) + jnp.log(Ki_1.sum())
    if nu is None:
        return -0.5 * (dof * jnp.log(nu_hat) + logdetK)

    return -0.5 * (dof * jnp.log(nu) + logdetK + dof * nu_hat / nu)


@jax.jit
def pairwise_squared_distance(
    G: Float[Array, "p p"], A: Float[Array, "n o p"]
) -> Float[Array, "n n o"]:
    """Squared distances (a_i - a_j)^T G (a_i - a_j) between the rows of A, per output."""
    GA = A @ G
    norms = jnp.sum(A * GA, axis=-1)
    d2 = norms[:, None] + norms[None, :] - 2.0 * jnp.einsum("iop,jop->ijo", A, GA)

    # cancellation can dip below zero and is not exact on the diagonal
    d2 = jnp.where(d2 > 0.0, d2, 0.0)
    return jnp.where(jnp.eye(len(A), dtype=bool)[..., None], 0.0, d2)


def fit_amplitudes(
    key: Key,
    D: Float[Array, "w n n o"],
    y: Float[Array, "n"],
    *,
    y_std: Optional[Float[Array, "n"]],
    profile: kernels.Profile,
    rho_range: Float[Array, "2"],
    nugget_range: Float[Array, "2"],
    nu_range: Float[Array, "2"],
    restarts: int,
) -> tuple:
    """MAP fit of the amplitudes a mixing the per-atom squared distances D, and of the nugget g.
    Returns (a, g, nu, dof, b, K_chol, Ki_1, Ki_r), the fitted covariance already factorized.
    """
    n = len(y)
    n_atoms, _, _, o = D.shape
    mask = jnp.isfinite(y)

    # center the amplitudes to average inverse distances, split evenly across the atoms
    valid = (mask[:, None] & mask[None, :])[None, ..., None] & jnp.isfinite(D)
    valid = eqx.error_if(valid, ~jnp.any(valid, axis=(1, 2)), "no valid distances")
    a_scale = 1 / jnp.mean(D, axis=(1, 2), where=valid).T / n_atoms

    # known measurement variances, zeroed on padding so nan never reaches the gradients
    noise = None if y_std is None else jnp.where(mask, y_std, 0.0) ** 2

    def covariance(
        a: Float[Array, "o k"], g: Scalar, nu: Scalar | None
    ) -> Float[Array, "n n"]:
        K = profile(utils.safe_sqrt(jnp.einsum("kijo,ok->ij", D, a))) + g * jnp.eye(
            n
        )
        return K if nu is None else K + jnp.diag(noise / nu)

    def unpack(params: dict[str, Float[Array, "..."]]) -> tuple:
        nu = nu_scale * jnp.exp(params["nu"]) if "nu" in params else None
        return a_scale * jnp.exp(params["a"]), jnp.exp(params["g"]), nu

    # center the nu search on the noiseless closed form at the centre of the parameter box
    g_center = jnp.sqrt(jnp.prod(nugget_range))
    *_, nu_scale, _ = factorize(covariance(a_scale, g_center, None), y)

    # log-normal priors on the amplitudes and nugget, box = ±3 std; nu flat
    ranges = dict(
        a=(jnp.log(rho_range), (o, n_atoms)), g=(jnp.log(nugget_range), ())
    )
    if y_std is not None:
        ranges |= dict(nu=(jnp.log(nu_range), ()))
    lo, hi = (
        {k: jnp.broadcast_to(r[i], s) for k, (r, s) in ranges.items()}
        for i in (0, 1)
    )
    priors = ["a", "g"]

    def map_loss(params: dict[str, Float[Array, "..."]]) -> Scalar:
        a, g, nu = unpack(params)
        z = [3 * (2 * params[k] - lo[k] - hi[k]) / (hi[k] - lo[k]) for k in priors]
        neg_log_prior = 0.5 * sum(jnp.sum(zi**2) for zi in z)
        return -loglikelihood(covariance(a, g, nu), y, nu) + neg_log_prior

    # L-BFGS-B from uniform restarts over the box
    keys = dict(zip(ranges, jr.split(key, len(ranges))))
    starts = {
        k: jr.uniform(keys[k], (restarts, *lo[k].shape), minval=lo[k], maxval=hi[k])
        for k in ranges
    }
    solve = lambda start: optim.minimise(map_loss, start, bounds=(lo, hi))
    results = jax.vmap(solve)(starts)

    # extract the optimal parameters
    dead = ~jnp.any(jnp.isfinite(results.f))
    results = eqx.error_if(results, dead, "fit ended with non finite loss")
    best = jnp.nanargmin(results.f)
    a, g, nu = unpack(jax.tree.map(lambda z: z[best], results.x))

    # condition on the observations, caching the solves predict needs
    K_chol, Ki_1, Ki_r, b, nu_hat, dof = factorize(covariance(a, g, nu), y)

    # integrating nu out leaves a student-t with n - 1 dof, a known nu a gaussian
    nu, dof = (nu_hat, dof) if nu is None else (nu, None)
    return a, g, nu, dof, b, K_chol, Ki_1, Ki_r


def posterior(
    Kqq: Float[Array, "q q"],
    Knq: Float[Array, "n q"],
    y: Float[Array, "n"],
    K_chol: Float[Array, "n n"],
    Ki_1: Float[Array, "n"],
    Ki_r: Float[Array, "n"],
    b: Scalar,
    nu: Scalar,
) -> tuple[Float[Array, "q"], Float[Array, "q q"]]:
    """Posterior location and scale from the unit-scale covariances of q points."""
    # a nan observation marks padding, zero its cross covariance
    Knq = Knq * jnp.isfinite(y)[:, None]

    # posterior mean and unit-scale covariance
    mean = b + Knq.T @ Ki_r
    cov = Kqq - Knq.T @ cho_solve((K_chol, True), Knq)

    # correction from estimating the trend on the same data
    Kbq = 1 - Knq.T @ Ki_1
    cov = cov + jnp.outer(Kbq, Kbq) / Ki_1.sum()
    return mean, nu * cov


class GaussianProcess(NamedTuple):
    """Fitted GP over amplitude vectors on a pool, compared through the rho-weighted Gram matrix."""

    profile: kernels.Profile  # kernel profile, e.g. RBF or Matern
    atoms: rkhs.RBFMixture["p d"]  # pool atoms, their amplitudes unused
    l0: Float[Array, "d"] | None  # ambient lengthscale, None compares the plain atoms
    x_range: rkhs.XRange  # input box (lo, hi)
    periodic: tuple[bool, ...] | None  # dimensions that wrap, static; None for none

    # fitted parameters
    rho: rkhs.RBFMixture["o w d"]  # input weight per output
    g: Scalar  # noise nugget
    nu: Scalar  # covariance scale
    dof: Scalar | None  # student-t degrees of freedom
    b: Scalar  # mean trend

    # observations, nan values mark padded entries
    A: Float[Array, "n o p"]
    y: Float[Array, "n"]

    # cached for posterior evaluation, K is the covariance before scaling by nu
    G: Float[Array, "o p p"]  # pool Gram matrix under rho
    GA: Float[Array, "n o p"]  # G @ a_i
    A_norm: Float[Array, "n"]  # a_i^T G a_i summed over the outputs
    K_chol: Float[Array, "n n"]
    Ki_1: Float[Array, "n"]  # K^-1 @ 1
    Ki_r: Float[Array, "n"]  # K^-1 @ (y - b)

    @staticmethod
    @eqx.filter_jit
    def fit(
        key: Key,
        atoms: rkhs.RBFMixture["p d"],
        active: Bool[Array, "p"],
        A: Float[Array, "n o p"],
        y: Float[Array, "n"],
        *,
        y_std: Optional[Float[Array, "n"]] = None,
        profile: kernels.Profile = kernels.matern52,
        x_range: rkhs.XRange,
        l0: Optional[Float[Array, "d"]] = None,
        periodic: tuple[bool, ...] | None = None,
        n_atoms: int = 1,
        rho_range: Float[Array, "2"] = jnp.array([1e-2, 1e2]),
        nugget_range: Float[Array, "2"] = jnp.array([1e-4, 1e0]),
        nu_range: Float[Array, "2"] = jnp.array([1e-2, 1e2]),
        restarts: int = 1,
    ) -> "GaussianProcess":
        """MAP fit of (rho, g) on the REML likelihood, nu integrated out unless y_std is given.
        rho is the box weight plus n_atoms - 1 prior-width atoms centred on active pool atoms.
        """
        _, o, _ = A.shape
        d = atoms.x.shape[-1]
        key_l, key_x, key = jr.split(key, 3)
        basis = rkhs.box_weight(x_range, d)
        if n_atoms > 1:
            drawn = rkhs.RBFMixture.sample(
                key_l, (n_atoms - 1, d), (0.0, jnp.inf), (1.0, 1.0), x_range
            )
            centre = jr.choice(
                key_x, len(active), (n_atoms - 1,), p=active / active.sum()
            )
            drawn = drawn._replace(x=atoms.x[centre])
            basis = jax.tree.map(lambda *z: jnp.concat(z), basis, drawn)

        # pool Gram per weight atom, then the distances it induces on the observations
        atom_gram = lambda atom: rkhs.gram(
            atoms, atoms, l0, x_range, jax.tree.map(lambda z: z[None], atom), periodic
        )
        Gk = jax.lax.map(atom_gram, basis)
        D = jax.lax.map(lambda G: pairwise_squared_distance(G, A), Gk)

        a, g, nu, dof, b, K_chol, Ki_1, Ki_r = fit_amplitudes(
            key,
            D,
            y,
            y_std=y_std,
            profile=profile,
            rho_range=rho_range,
            nugget_range=nugget_range,
            nu_range=nu_range,
            restarts=restarts,
        )
        rho = rkhs.RBFMixture(
            jnp.broadcast_to(basis.l, (o, n_atoms, d)),
            jnp.broadcast_to(basis.x, (o, n_atoms, d)),
            a,
        )

        # the weight is mixed into one Gram per output, all a candidate ever needs
        G = jnp.einsum("ok,kpq->opq", a, Gk)
        GA = jnp.einsum("opq,noq->nop", G, A)
        A_norm = jnp.sum(A * GA, axis=(-2, -1))
        return GaussianProcess(
            profile,
            atoms,
            l0,
            x_range,
            periodic,
            rho,
            g,
            nu,
            dof,
            b,
            A,
            y,
            G,
            GA,
            A_norm,
            K_chol,
            Ki_1,
            Ki_r,
        )

    @eqx.filter_jit
    def predict_joint(
        self, alpha: Float[Array, "q o p"]
    ) -> tuple[Float[Array, "q"], Float[Array, "q q"]]:
        """Posterior location and scale at alpha, student-t with self.dof dof (gaussian if None)."""
        Ga = jnp.einsum("opr,qor->qop", self.G, alpha)
        norm = jnp.sum(alpha * Ga, axis=(-2, -1))

        # cancellation only approximates the exact zeros of coincident functions
        dqq = norm[:, None] + norm[None, :] - 2.0 * jnp.einsum("iop,jop->ij", alpha, Ga)
        dqq = jnp.where(jnp.eye(len(alpha), dtype=bool), 0.0, dqq)
        dnq = self.A_norm[:, None] + norm[None, :]
        dnq = dnq - 2.0 * jnp.einsum("nop,qop->nq", self.GA, alpha)

        Kqq = self.profile(utils.safe_sqrt(dqq))
        Knq = self.profile(utils.safe_sqrt(dnq))
        return posterior(
            Kqq, Knq, self.y, self.K_chol, self.Ki_1, self.Ki_r, self.b, self.nu
        )

    @eqx.filter_jit
    def predict_marginal(
        self, alpha: Float[Array, "q o p"]
    ) -> tuple[Float[Array, "q"], Float[Array, "q"]]:
        """Posterior location and squared scale of each function on its own."""
        mean, cov = jax.vmap(self.predict_joint)(alpha[:, None])
        return mean.squeeze(-1), cov.squeeze((-2, -1))
