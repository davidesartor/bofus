"""Strongest column: the area profile of given volume that maximizes the Euler buckling load.

Column of unit length on t in [0, 1] (t = (x + 1) / 2), Young's modulus and the shape factor set
to one, similar cross sections so I = A^2. The buckling load is the smallest eigenvalue P of

    (A(t)^2 w'')'' + P w'' = 0,

pinned-pinned (w = w'' = 0 at both ends) or clamped-clamped (w = w' = 0). Discretized with n
Hermite-cubic beam elements and A constant per element, giving K(A) w = P G w with
K = sum_e A_e^2 K_e and G the (fixed) geometric stiffness. With G = L L^T precomputed,
P_min = lambda_min(L^-1 K(A) L^-T) = lambda_min(Z Z^T), Z = [A_e L^-1 B_e R], K_e = R R^T.

Transform: A = s / mean(s), s = softplus(clip(u, -30, 30)), u at the element midpoints, so the
volume (mean area) is exactly one and A > 0. Objective: J(u) = -P(A) / P(1), the load relative
to the uniform column of the same volume.

Optimum. Pinned: 4/3 exactly (Keller 1960); the n=200 discrete optimum is 1.33265 (it
approaches 4/3 from below, ~n^-1.5), so J >= -4/3 holds on the discretization too. Clamped:
bimodal optimum (Olhoff & Rasmussen 1977), 52.3563 / (4 pi^2) = 1.32624 (Cox & Overton 1992;
Tadjbakhsh & Keller's 16 pi^2 / 3 is not attained). Our own SLSQP max-min solves on 50-400
elements give 1.31949, 1.32430, 1.32572, 1.32608, Richardson-extrapolated to 52.356.
"""

from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Scalar

from ._mechanics_utils import lbfgs, on_grid

# buckling load of the clamped-clamped optimal column of unit length and volume (Cox & Overton
# 1992, Olhoff & Rasmussen 1977), in units of the uniform column 4 pi^2
CLAMPED_REFERENCE = 52.3563 / (4 * np.pi**2)


def beam_matrices(n: int, bc: str) -> tuple[np.ndarray, np.ndarray]:
    """Factors BR (n, N, 2) with L^-1 K(A) L^-T = sum_e A_e^2 BR_e BR_e^T, and the free dofs."""
    h = 1.0 / n
    ke = np.array(
        [[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
         [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]]
    ) / h**3
    ge = np.array(
        [[36, 3 * h, -36, 3 * h], [3 * h, 4 * h * h, -3 * h, -h * h],
         [-36, -3 * h, 36, -3 * h], [3 * h, -h * h, -3 * h, 4 * h * h]]
    ) / (30 * h)
    n_dof = 2 * (n + 1)  # (w, w') at each node
    dofs = 2 * np.arange(n)[:, None] + np.arange(4)
    fixed = {"pinned": [0, 2 * n], "clamped": [0, 1, 2 * n, 2 * n + 1]}[bc]
    free = np.setdiff1d(np.arange(n_dof), fixed)
    g = np.zeros((n_dof, n_dof))
    for e in range(n):
        g[np.ix_(dofs[e], dofs[e])] += ge
    l_inv = np.linalg.inv(np.linalg.cholesky(g[np.ix_(free, free)]))
    # K_e has rank 2 (rigid motions in its kernel): K_e = R R^T
    lam, vec = np.linalg.eigh(ke)
    r = vec[:, 2:] * np.sqrt(lam[2:])
    index = -np.ones(n_dof, int)
    index[free] = np.arange(len(free))
    b = np.zeros((n, len(free), 4))
    for e in range(n):
        for j, dof in enumerate(dofs[e]):
            if index[dof] >= 0:
                b[e, :, j] = l_inv[:, index[dof]]
    return np.einsum("enj,jk->enk", b, r), free


class Column:
    """Negative buckling load of a unit-volume column relative to the uniform one, to minimize."""

    def __init__(self, bc: str = "pinned", n: int = 200):
        self.d, self.k = 1, 1
        self.bc, self.n = bc, n
        self.s = jnp.asarray(2 * (np.arange(n) + 0.5) / n - 1)  # element midpoints on [-1, 1]
        self.br = jnp.asarray(beam_matrices(n, bc)[0])
        self.p_uniform = float(self._loads(jnp.ones(n))[0])
        if bc == "pinned":
            self.optimum = -4.0 / 3.0  # Keller 1960, exact
            self.reference = self.optimum
        else:
            self.optimum = None  # no closed form; bimodal optimum
            self.reference = -CLAMPED_REFERENCE

    def _loads(self, area: Float[Array, "n"], m: int = 1) -> Float[Array, "m"]:
        """The m smallest buckling loads of the column with element areas `area`."""
        z = (self.br * area[:, None, None]).transpose(1, 0, 2).reshape(self.br.shape[1], -1)
        return jnp.linalg.eigvalsh(z @ z.T)[:m]

    @staticmethod
    def area(u: Float[Array, "n"]) -> Float[Array, "n"]:
        """Unconstrained values -> positive areas of mean one."""
        s = jax.nn.softplus(jnp.clip(u, -30.0, 30.0))
        return s / s.mean()

    def ratios(self, u: Float[Array, "n"], m: int = 1) -> Float[Array, "m"]:
        """The m smallest buckling loads over the uniform column's, for u at the midpoints."""
        return self._loads(self.area(u), m) / self.p_uniform

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        return -self.ratios(on_grid(f, self.s, **f_kwargs)[:, 0])[0]


def solve(target: Column, betas=(50.0, 200.0, 1e3, 5e3, 2e4), maxiter: int = 2000) -> np.ndarray:
    """Direct optimization of the midpoint values: L-BFGS on a soft-min of the 3 lowest loads,
    with increasing sharpness (the clamped optimum is a double eigenvalue). Returns u values."""
    u = 0.01 * np.cos(np.pi * np.asarray(target.s) / 2)
    for beta in betas:
        u = lbfgs(lambda u: jax.nn.logsumexp(-beta * target.ratios(u, 3)) / beta, u, maxiter)
    return u


def keller_area(s: np.ndarray) -> np.ndarray:
    """Keller's optimal pinned-pinned area at s in [-1, 1]: t = (th - sin th) / (2 pi),
    A = (2/3) (1 - cos th), of unit mean on t in [0, 1]."""
    from scipy.optimize import brentq

    t = (np.asarray(s) + 1) / 2
    theta = [brentq(lambda th: (th - np.sin(th)) / (2 * np.pi) - ti, 0, 2 * np.pi) for ti in t]
    return 2 / 3 * (1 - np.cos(np.asarray(theta)))

