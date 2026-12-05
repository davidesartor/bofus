"""Faber-Krahn drum: shape a star-shaped membrane of fixed area to lower its fundamental tone.

The candidate u acts on the periodic input x in [-1, 1), the polar angle theta = pi (x + 1). The
domain is the star-shaped set {s rho(theta) e^{i theta}: 0 <= s < 1} with

    rho(theta) = exp(gamma u(x)),    rescaled to area pi (the unit disk's),

so the objective, a Dirichlet Laplacian eigenvalue of the rescaled domain, is lambda(Omega) |Omega| / pi.

Pulling back to the reference disk (s, theta), the Dirichlet form becomes, with w = (log rho)',

    a(u, v) = int int [ s (1 + w^2) u_s v_s - w (u_s v_theta + u_theta v_s) + u_theta v_theta / s ] ds dtheta,
    m(u, v) = int int s rho^2 u v ds dtheta,

discretised by Rayleigh-Ritz on the Zernike-like basis s^k (1 - s^2) P_j^(2, k)(2 s^2 - 1) {cos, sin}(k theta),
k <= K, j < J: conforming (H^1_0 of the domain), so the computed eigenvalues are upper bounds of
the exact ones up to quadrature error, and the objective cannot undercut the Faber-Krahn bound
by discretisation error. Every s-integral is exact (Gauss-Legendre on polynomials) and precomputed;
only the theta-integrals depend on u, by the trapezoid rule on n_theta points.
"""

from typing import Callable
from jaxtyping import Float, Array, Scalar

import numpy as np
from scipy.special import eval_jacobi
import jax
import jax.numpy as jnp
import equinox as eqx

J01 = 2.404825557695773  # first zero of the Bessel function J_0
J11 = 3.831705970207512  # first zero of J_1


def radial_basis(K: int, J: int, n_s: int) -> tuple[np.ndarray, ...]:
    """Gauss-Legendre nodes and weights on [0, 1], and per angular order k the radial functions
    s^k (1 - s^2) P_j^(2, k)(2 s^2 - 1) and their derivatives, orthonormal in int s R R' ds.
    """
    z, wz = np.polynomial.legendre.leggauss(n_s)
    s, ws = (z + 1) / 2, wz / 2
    R, dR = np.empty((K + 1, J, n_s)), np.empty((K + 1, J, n_s))
    t = 2 * s**2 - 1
    for k in range(K + 1):
        for j in range(J):
            # Jacobi P_j^(2, k)(t) are orthogonal for the weight (1 - t)^2 (1 + t)^k of R^2 s ds
            p = eval_jacobi(j, 2, k, t)
            dp = (j + k + 3) / 2 * eval_jacobi(j - 1, 3, k + 1, t) * 4 * s if j > 0 else 0 * s
            g = s**k * (1 - s**2)
            dg = k * s ** max(k - 1, 0) * (1 - s**2) - 2 * s ** (k + 1)
            R[k, j], dR[k, j] = g * p, dg * p + g * dp
        # orthonormalise for the disk mass (diagonal up to roundoff), the eigenproblem is then well scaled
        gram = np.einsum("in,jn,n->ij", R[k], R[k], ws * s)
        T = np.linalg.inv(np.linalg.cholesky(gram))
        R[k], dR[k] = T @ R[k], T @ dR[k]
    return s, ws, R, dR


class Drum:
    """Dirichlet eigenvalue of a star-shaped domain of area pi with boundary radius exp(gamma u).

    which=1: lambda_1, minimised by the disk, optimum j_{0,1}^2 (Faber-Krahn).
    which=2: lambda_2, whose minimiser over all domains is two equal disks, 2 j_{0,1}^2
        (Krahn-Szego), not star-shaped: the infimum over star-shaped domains is unknown and the
        optimum is None. The disk gives j_{1,1}^2.
    """

    def __init__(
        self,
        which: int = 1,
        gamma: float = 0.5,
        max_order: int = 20,
        n_radial: int = 10,
        n_theta: int = 512,
    ):
        self.d, self.k = 1, 1
        self.periodic = (True,)
        self.which, self.gamma = which, gamma
        self.optimum = J01**2 if which == 1 else None
        K, J = max_order, n_radial
        s, ws, R, dR = radial_basis(K, J, n_s=K + 2 * J + 8)

        # trigonometric basis, orthonormal on [0, 2 pi): its order and values at the nodes
        theta = 2 * np.pi * np.arange(n_theta) / n_theta
        order = np.concatenate([[0], np.repeat(np.arange(1, K + 1), 2)])
        cos_or_sin = np.concatenate([[0], np.tile([0, 1], K)])
        phase = cos_or_sin[:, None] * np.pi / 2
        T = np.cos(order[:, None] * theta - phase) / np.sqrt(np.where(order == 0, 2, 1) * np.pi)[:, None]
        dT = -order[:, None] * np.sin(order[:, None] * theta - phase) / np.sqrt(
            np.where(order == 0, 2, 1) * np.pi
        )[:, None]
        dtheta = 2 * np.pi / n_theta

        # radial integrals for every pair of orders, then spread over the trig basis (b, j)
        def pairs(a, b, weight):
            return np.einsum("kin,ljn,n->klij", a, b, ws * weight)

        def spread(S):
            return S[order][:, order]  # (b, b', j, j')

        self.S_mass = spread(pairs(R, R, s))
        self.S_ss = spread(pairs(dR, dR, s))
        self.S_st = spread(pairs(dR, R, np.ones_like(s)))
        self.S_tt = spread(pairs(R, R, 1 / s))
        self.theta_x = theta / np.pi - 1  # nodes as candidate inputs in [-1, 1)
        self.T, self.dT, self.dtheta = T, dT, dtheta
        self.n_basis = len(order) * J

    def assemble(self, f: Callable, f_kwargs: dict) -> tuple[Float[Array, "n n"], Float[Array, "n n"], Scalar]:
        """Stiffness and mass matrices of the pulled-back problem, and the domain area."""
        x = jnp.asarray(self.theta_x)[:, None]
        u, du = jax.vmap(jax.value_and_grad(lambda x: f(x, **f_kwargs)[0]))(x)
        log_rho = self.gamma * u
        w = self.gamma * du[:, 0] / jnp.pi  # d log rho / d theta
        rho2 = jnp.exp(2 * (log_rho - jnp.max(log_rho)))  # scale-free, rescaled to area pi below
        area = 0.5 * jnp.sum(rho2) * self.dtheta

        T, dT, h = jnp.asarray(self.T), jnp.asarray(self.dT), self.dtheta
        th_mass = h * (T * rho2) @ T.T
        th_ss = h * (T * (1 + w**2)) @ T.T
        th_st = h * (T * w) @ dT.T
        th_tt = h * dT @ dT.T

        def kron(S, Th):
            n = S.shape[0] * S.shape[2]
            return (S * Th[:, :, None, None]).transpose(0, 2, 1, 3).reshape(n, n)

        cross = kron(self.S_st, th_st)
        stiff = kron(self.S_ss, th_ss) - cross - cross.T + kron(self.S_tt, th_tt)
        mass = kron(self.S_mass, th_mass)
        return stiff, mass, area

    def eigenvalues(self, f: Callable, **f_kwargs) -> Float[Array, "n"]:
        """Ritz values of the domain rescaled to area pi, ascending."""
        stiff, mass, area = self.assemble(f, f_kwargs)
        L = jnp.linalg.cholesky(mass)
        A = jax.scipy.linalg.solve_triangular(L, stiff, lower=True)
        A = jax.scipy.linalg.solve_triangular(L, A.T, lower=True)
        return jnp.linalg.eigvalsh((A + A.T) / 2) * area / jnp.pi

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "1"]], **f_kwargs) -> Scalar:
        lam = self.eigenvalues(f, **f_kwargs)[self.which - 1]
        return jnp.where(jnp.isfinite(lam), lam, 1e6)
