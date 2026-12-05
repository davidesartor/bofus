"""Ground states by the Rayleigh-Ritz principle: minimize <psi|H|psi> / <psi|psi> over psi = u.

H = -1/2 Laplacian + V in units hbar = m = 1. The candidate u: [-1, 1]^d -> R (k = 1) is the
trial wavefunction in rescaled coordinates s, the physical coordinates are x = scale * s (+ shift).
Dirichlet boxes multiply u by the window prod_j (1 - s_j^2), so psi vanishes on the walls for every
candidate; rings are periodic and the candidate wraps. The kinetic energy is the exact gradient of
the candidate (autodiff), integrated with Gauss-Legendre (boxes) or the trapezoidal rule (rings,
spectrally accurate for periodic integrands). Any trial function gives an upper bound on the ground
energy E0, so regret E - E0 >= 0 up to quadrature error. See README_quantum.md.
"""

from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float, Scalar
from numpy.polynomial import legendre
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.special import mathieu_a


class RayleighRitz:
    """Rayleigh quotient of psi = window * u for H = -1/2 Laplacian + V, divided by energy_unit."""

    def __init__(
        self,
        d: int,
        potential: Callable[[Float[Array, "... d"]], Float[Array, "..."]],
        scale: float,
        periodic: bool,
        n_quad: int,
        ground_energy: float,
        energy_unit: float,
        shift: float = 0.0,
    ):
        self.d, self.k = d, 1
        self.potential = potential
        self.scale, self.shift = scale, shift  # x = scale * s + shift
        self.box = not periodic
        self.periodic = (True,) * d if periodic else None
        self.ground_energy = ground_energy  # E0 in physical units
        self.energy_unit = energy_unit
        self.optimum = ground_energy / energy_unit

        if periodic:
            # trapezoidal rule on the circle, exact for trigonometric polynomials of degree < n
            nodes, weights = -1.0 + 2.0 * np.arange(n_quad) / n_quad, np.full(n_quad, 2.0 / n_quad)
        else:
            nodes, weights = legendre.leggauss(n_quad)
        grid = np.stack(np.meshgrid(*[nodes] * d, indexing="ij"), axis=-1).reshape(-1, d)
        w = np.prod(np.stack(np.meshgrid(*[weights] * d, indexing="ij"), axis=-1), axis=-1)
        self.s = jnp.asarray(grid)
        self.w = jnp.asarray(w.reshape(-1) / w.sum())  # quadrature for the box mean
        self.v = jnp.asarray(potential(scale * grid + shift))

        # psi = 0 has no Rayleigh quotient: (T + P + eps * fallback) / (N + eps) is smooth, equals
        # the fallback energy at psi = 0 and stays a variational upper bound since fallback >= E0
        self.eps = 1e-12
        self.fallback = ground_energy + 10.0 * energy_unit

    def window(self, s: Float[Array, "d"]) -> Scalar:
        """Dirichlet factor vanishing on the walls of the box, 1 on rings."""
        return jnp.prod(1.0 - s**2) if self.box else jnp.asarray(1.0)

    def energy(self, psi: Callable[[Float[Array, "d"]], Scalar]) -> Scalar:
        """Rayleigh quotient of the trial wavefunction psi(s) in physical units."""
        values, grads = jax.vmap(jax.value_and_grad(psi))(self.s)
        norm = self.w @ values**2
        kinetic = 0.5 * (self.w @ jnp.sum(grads**2, axis=-1)) / self.scale**2
        potential = self.w @ (self.v * values**2)
        return (kinetic + potential + self.eps * self.fallback) / (norm + self.eps)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        """Rayleigh quotient of psi = window * f in units of energy_unit."""
        return self.energy(lambda s: self.window(s) * f(s, **f_kwargs)[0]) / self.energy_unit


def shen_basis(n_modes: int, s: Float[Array, "q"]) -> tuple[np.ndarray, np.ndarray]:
    """phi_n = P_n - P_{n+2}, n < n_modes, vanishing at +-1, and their derivatives at s."""
    eye = np.eye(n_modes + 2)
    p = legendre.legvander(s, n_modes + 1)
    dp = np.stack([legendre.legval(s, legendre.legder(e)) for e in eye], axis=-1)
    return p[:, :n_modes] - p[:, 2:], dp[:, :n_modes] - dp[:, 2:]


def legendre_galerkin(
    potential: Callable, d: int, scale: float, n_modes: int, n_quad: int, n_states: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lowest energies and coefficients of H on the Dirichlet box [-scale, scale]^d, d <= 2.

    Tensor Shen-Legendre basis, orthonormalized per dimension (transform T, chi = phi @ T), potential
    integrated with n_quad Gauss-Legendre nodes per dimension. A Ritz method: every energy is an
    upper bound, converging spectrally in n_modes. Returns (energies, coefficients (n_states,
    n_modes^d), T).
    """
    s, w = legendre.leggauss(n_quad)
    phi, dphi = shen_basis(n_modes, s)
    lam, vec = np.linalg.eigh(phi.T @ (w[:, None] * phi))
    T = vec / np.sqrt(lam)
    chi, dchi = phi @ T, dphi @ T
    kinetic = 0.5 * dchi.T @ (w[:, None] * dchi) / scale**2
    grid = np.stack(np.meshgrid(*[s] * d, indexing="ij"), axis=-1)
    v = np.asarray(potential(scale * grid))
    if d == 1:
        h = kinetic + chi.T @ ((w * v)[:, None] * chi)
    elif d == 2:
        # <ab|V|cd> = sum_pq A_acp V_pq A_bdq with A_acp = w_p chi_a(p) chi_c(p), as two matmuls
        a = np.einsum("p,pa,pc->acp", w, chi, chi).reshape(n_modes**2, n_quad)
        pot = (a @ v @ a.T).reshape((n_modes,) * 4).transpose(0, 2, 1, 3)
        eye = np.eye(n_modes)
        h = np.kron(kinetic, eye) + np.kron(eye, kinetic) + pot.reshape(n_modes**2, n_modes**2)
    else:
        raise NotImplementedError("tensor Galerkin reference only for d <= 2")
    energies, coefficients = eigh(h, subset_by_index=[0, n_states - 1])
    return energies, coefficients.T, T


def finite_difference_energies(
    potential: Callable, d: int, scale: float, n: int, n_states: int = 2
) -> np.ndarray:
    """Lowest energies of H on the Dirichlet box [-scale, scale]^d, second-order finite differences.

    n interior points per dimension, h = 2 scale / (n + 1), shift-invert Lanczos (eigsh). Error
    O(h^2): an independent check of legendre_galerkin, Richardson-extrapolate two grids.
    """
    h = 2 * scale / (n + 1)
    x = -scale + h * np.arange(1, n + 1)
    lap = sparse.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]) / h**2
    eye = sparse.identity(n)
    kinetic = sparse.csr_matrix((n**d, n**d))
    for j in range(d):
        factors = [lap if i == j else eye for i in range(d)]
        term = factors[0]
        for f in factors[1:]:
            term = sparse.kron(term, f)
        kinetic = kinetic - 0.5 * term
    grid = np.stack(np.meshgrid(*[x] * d, indexing="ij"), axis=-1).reshape(-1, d)
    v = np.asarray(potential(grid))
    energies = eigsh((kinetic + sparse.diags(v)).tocsc(), k=n_states, sigma=v.min() - 1.0)[0]
    return np.sort(energies)


def legendre_state(
    coefficients: np.ndarray, T: np.ndarray, d: int
) -> Callable[[Float[Array, "d"]], Scalar]:
    """psi(s) = sum_a c_a prod_j chi_{a_j}(s_j) of a Galerkin eigenvector, in JAX."""
    n_modes = T.shape[0]
    c = jnp.asarray(coefficients.reshape((n_modes,) * d))
    T = jnp.asarray(T)

    def chi(s: Scalar) -> Float[Array, "n"]:
        p = [jnp.ones_like(s), s]
        for n in range(1, n_modes + 1):  # Bonnet recurrence up to P_{n_modes + 1}
            p.append(((2 * n + 1) * s * p[n] - n * p[n - 1]) / (n + 1))
        p = jnp.stack(p)
        return (p[:n_modes] - p[2:]) @ T

    def psi(s: Float[Array, "d"]) -> Scalar:
        out = c
        for j in range(d):
            out = chi(s[j]) @ out
        return out

    return psi


class DoubleWell(RayleighRitz):
    """d = 1 double well V = a (x^2 - b^2)^2 in a Dirichlet box [-L, L].

    The ground state is the symmetric tunnelling combination of the two well states; states
    localized in one well sit about half the tunnelling splitting above it.
    """

    def __init__(self, a: float = 1.0, b: float = 1.4, L: float = 3.5, energy_unit: float = 1.0):
        self.a, self.b = a, b
        potential = lambda x: a * (x[..., 0] ** 2 - b**2) ** 2
        energies, c, T = legendre_galerkin(potential, 1, L, n_modes=80, n_quad=200)
        self.energies = energies  # E0, E1: the tunnelling splitting is E1 - E0
        self.ground_state = legendre_state(c[0], T, 1)
        super().__init__(1, potential, L, False, 256, float(energies[0]), energy_unit)


class MathieuRing(RayleighRitz):
    """d = 1 particle on a ring of circumference L in V = V0 cos(2 pi x / L), x = L s / 2.

    With z = pi x / L the equation is Mathieu's, y'' + (a - 2 q cos 2z) y = 0, q = V0 (L / pi)^2,
    a = 2 E (L / pi)^2, so E0 = a_0(q) (pi / L)^2 / 2. The well sits on the seam s = +-1.
    """

    def __init__(self, V0: float = 3.0, L: float = 2 * np.pi, energy_unit: float = 1.0):
        self.V0, self.L = V0, L
        q = V0 * (L / np.pi) ** 2
        ground_energy = float(mathieu_a(0, q)) * (np.pi / L) ** 2 / 2
        potential = lambda x: V0 * jnp.cos(2 * jnp.pi * x[..., 0] / L)
        super().__init__(1, potential, L / 2, True, 256, ground_energy, energy_unit)

        # plane-wave check and ground state: even states in the orthonormal cos(pi n s) basis
        n = np.arange(64)
        h = np.diag(0.5 * (2 * np.pi * n / L) ** 2)
        off = np.full(63, V0 / 2)
        off[0] = V0 / np.sqrt(2)
        h += np.diag(off, 1) + np.diag(off, -1)
        energies, vecs = np.linalg.eigh(h)
        self.plane_wave_energy = float(energies[0])
        c = jnp.asarray(vecs[:, 0] * np.where(n == 0, 1.0, np.sqrt(2.0)))
        self.ground_state = lambda s: c @ jnp.cos(jnp.pi * jnp.arange(64) * s[0])


class TripleWell(RayleighRitz):
    """d = 2 three Gaussian wells of unequal depth and width in a Dirichlet box [-L, L]^2.

    V = -sum_j D_j exp(-|x - c_j|^2 / (2 sigma_j^2)) + w |x|^2 / 2, non-separable. Each well alone
    holds a local ground state; the global one sits in the deepest well with tunnelling tails.
    """

    centers = 1.3 * np.array([[np.cos(t), np.sin(t)] for t in np.pi / 2 + 2 * np.pi * np.arange(3) / 3])
    depths = np.array([6.0, 5.0, 4.5])
    widths = np.array([0.55, 0.5, 0.6])
    confinement = 0.2

    def __init__(self, L: float = 3.0, energy_unit: float = 1.0):
        c, depth, width, k = map(jnp.asarray, (self.centers, self.depths, self.widths, self.confinement))

        def potential(x):
            r2 = jnp.sum((x[..., None, :] - c) ** 2, axis=-1)
            wells = jnp.sum(depth * jnp.exp(-r2 / (2 * width**2)), axis=-1)
            return -wells + 0.5 * k * jnp.sum(x**2, axis=-1)

        energies, coefficients, T = legendre_galerkin(potential, 2, L, n_modes=40, n_quad=100)
        self.energies = energies
        self.ground_state = legendre_state(coefficients[0], T, 2)
        super().__init__(2, potential, L, False, 100, float(energies[0]), energy_unit)


class CoupledOscillator(RayleighRitz):
    """d = 3 harmonic oscillator V = x^T K x / 2 with K = R diag(omega^2) R^T, R a fixed rotation.

    Non-separable in the coordinates but exactly solvable: E0 = sum(omega) / 2 with the Gaussian
    ground state exp(-x^T R diag(omega) R^T x / 2). The Dirichlet box [-L, L]^3 raises E0 by
    ~exp(-omega_min L^2), below 1e-12 for the default L.
    """

    omega = np.array([1.0, 1.5, 2.0])

    def __init__(self, L: float = 4.5, energy_unit: float = 1.0):
        # rotation by Euler angles (0.3, 0.7, 1.1) rad, z-y-z
        def rot(axis, t):
            c, s = np.cos(t), np.sin(t)
            i, j = [(1, 2), (0, 2), (0, 1)][axis]
            r = np.eye(3)
            r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
            return r

        R = rot(2, 0.3) @ rot(1, 0.7) @ rot(2, 1.1)
        K = jnp.asarray(R @ np.diag(self.omega**2) @ R.T)
        root = jnp.asarray(R @ np.diag(self.omega) @ R.T)
        potential = lambda x: 0.5 * jnp.einsum("...i,ij,...j->...", x, K, x)
        self.ground_state = lambda s: jnp.exp(-0.5 * L**2 * s @ root @ s)
        super().__init__(3, potential, L, False, 40, float(self.omega.sum() / 2), energy_unit)
