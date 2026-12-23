"""Closed forms of the sampler on [-1, 1]^d: atom energies, wrapped kernels and kurtosis."""

import numpy as np
from einops import reduce
from jaxtyping import Float
from scipy.special import erf

W = 2.0
M = 16
IMAGES = np.arange(-4, 5) * W
LAMBDA_MAX = 0.25 * W**2


def lambda_floor(m: int, d: int, coverage: float = 1.0) -> float:
    """Smallest target squared lengthscale that m matched atoms cover (m v = coverage)."""
    return W**2 / np.pi * (coverage / m) ** (2 / d)


def log_uniform_nodes(lo: float, hi: float, n: int = 256) -> Float[np.ndarray, "L"]:
    """Midpoint quadrature nodes of the log-uniform law on [lo, max(hi, lo)]."""
    return lo * (max(hi, lo) / lo) ** ((np.arange(n) + 0.5) / n)


def wrapped_atom(r, l) -> Float[np.ndarray, "..."]:
    """Atom exp(-r^2 / 2l) summed over its periodic images; r and l broadcast."""
    r, l = np.broadcast_arrays(np.asarray(r, float), np.asarray(l, float))
    return np.exp(-((r[..., None] + IMAGES) ** 2) / (2 * l[..., None])).sum(-1)


def circle_energy(l) -> Float[np.ndarray, "..."]:
    """Circle mean of a wrapped atom squared, per dimension."""
    l = np.asarray(l, float)
    return np.sqrt(np.pi * l) / W * wrapped_atom(0.0, 2 * l)


def box_energy(l: Float[np.ndarray, "..."]) -> Float[np.ndarray, "..."]:
    """Mean over the interval of a unit atom squared, its centre uniform on the interval."""
    return (
        np.sqrt(np.pi * l) * W * erf(W / np.sqrt(l)) + l * np.expm1(-(W**2) / l)
    ) / W**2


def wrapped_correlation(
    r: Float[np.ndarray, "R"], lam: Float[np.ndarray, "L"]
) -> Float[np.ndarray, "R L"]:
    """Correlation of the periodic RBF kernel of squared lengthscale lam."""
    return wrapped_atom(r[:, None], lam) / wrapped_atom(0.0, lam)


def moment_ratios(lam: Float[np.ndarray, "L"], m: int, x: float = 0.0, n: int = 256):
    """Per-dimension factors of E[S^2] / (E S)^2, S = sum_i psi_i(x)^2: one atom, two LHS atoms."""
    grid = -1 + W * (np.arange(m * n) + 0.5) / (m * n)
    gap = (x - grid + W / 2) % W - W / 2
    psi2 = wrapped_atom(gap, lam[:, None] / 2) ** 2
    stratum = reduce(psi2, "L (m n) -> L m", "mean", m=m)
    mean = stratum.mean(-1)
    same = (psi2**2).mean(-1) / mean**2
    distinct = (stratum.sum(-1) ** 2 - (stratum**2).sum(-1)) / (m * (m - 1)) / mean**2
    return same, distinct


def excess_kurtosis(same, distinct, m: int, d: int, lhs: bool):
    """Exact excess kurtosis of u(x) from per-dimension factors averaged over the lengthscale law."""
    pairs = distinct**d if lhs else 1.0
    return 3 * (same**d / m + (m - 1) / m * pairs - 1)
