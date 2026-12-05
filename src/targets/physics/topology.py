"""Minimum-compliance topology optimization of the half MBB beam (top88, Andreassen et al. 2011).

The candidate u on [-1, 1]^2 is read at the element centres of a nelx x nely mesh (x to the
right, y up), squashed to densities x_e = sigmoid(beta u_e + s), with the shift s found by
bisection so that the filtered (physical) densities have mean volfrac exactly, as in top88's OC
volume update. SIMP stiffness E = E_min + xPhys^p (E0 - E_min), density filter, compliance
F^T U from one sparse direct solve. See README_fields.md.
"""

from typing import Callable
from jaxtyping import Float, Array, Scalar

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import scipy.sparse as sp
from scipy.linalg import solveh_banded


def element_stiffness(nu: float = 0.3) -> np.ndarray:
    """top88's 8x8 bilinear plane-stress element stiffness for E = 1."""
    A11 = np.array([[12, 3, -6, -3], [3, 12, 3, 0], [-6, 3, 12, -3], [-3, 0, -3, 12]])
    A12 = np.array([[-6, -3, 0, 3], [-3, -6, -3, -6], [0, -3, -6, 3], [3, -6, 3, -6]])
    B11 = np.array([[-4, 3, -2, 9], [3, -4, -9, 4], [-2, -9, -4, -3], [9, 4, -3, -4]])
    B12 = np.array([[2, -3, 4, -9], [-3, 2, 9, -2], [4, 9, 2, 3], [-9, -2, 3, 2]])
    A = np.block([[A11, A12], [A12.T, A11]])
    B = np.block([[B11, B12], [B12.T, B11]])
    return 1 / (1 - nu**2) / 24 * (A + nu * B)


class MBBProblem:
    """Mesh, loads, supports, filter and solver of top88's half MBB beam (0-based top88 indices).

    Elements are numbered column-major from the top-left, e = ely + elx * nely, as in top88.
    """

    def __init__(self, nelx: int = 60, nely: int = 20, volfrac: float = 0.5, penal: float = 3.0, rmin: float = 1.5):
        self.nelx, self.nely, self.volfrac, self.penal, self.rmin = nelx, nely, volfrac, penal, rmin
        self.E0, self.Emin = 1.0, 1e-9
        self.KE = element_stiffness()
        nodenrs = np.arange((1 + nelx) * (1 + nely)).reshape(1 + nelx, 1 + nely).T
        edof_vec = (2 * nodenrs[:-1, :-1] + 2).reshape(-1, order="F")
        offsets = np.array([0, 1, 2 * nely + 2, 2 * nely + 3, 2 * nely, 2 * nely + 1, -2, -1])
        self.edof = edof_vec[:, None] + offsets[None, :]  # (nel, 8)
        self.iK = np.kron(self.edof, np.ones((8, 1), dtype=int)).ravel()
        self.jK = np.kron(self.edof, np.ones((1, 8), dtype=int)).ravel()
        ndof = 2 * (nelx + 1) * (nely + 1)
        self.F = np.zeros(ndof)
        self.F[1] = -1.0  # unit downward load at the top-left node (symmetry line)
        fixed = np.union1d(np.arange(0, 2 * (nely + 1), 2), [ndof - 1])  # x on the left, y at bottom right
        self.free = np.setdiff1d(np.arange(ndof), fixed)

        # upper banded storage of K on the free dofs (column-wise node numbering, bandwidth
        # 2 nely + 5), assembled with one bincount, solved by a banded Cholesky
        fmap = np.full(ndof, -1)
        fmap[self.free] = np.arange(len(self.free))
        i, j = fmap[self.iK], fmap[self.jK]
        self.keep = (i >= 0) & (j >= 0) & (i <= j)
        i, j = i[self.keep], j[self.keep]
        self.bandwidth = u = int((j - i).max())
        self.band_index = (u + i - j) * len(self.free) + j
        self.band_shape = (u + 1, len(self.free))

        # density filter weights max(0, rmin - dist), row sums Hs
        ex, ey = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
        cx, cy = ex.ravel(), ey.ravel()  # element e = ey + ex * nely
        dist = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :])
        H = np.maximum(0.0, rmin - dist)
        self.Hs = H.sum(axis=1)
        self.H = sp.csr_matrix(H)
        # the same filter as padded neighbour lists with row-normalized weights, for JAX
        width = int((H > 0).sum(axis=1).max())
        self.nbr = np.argsort(-H, axis=1, kind="stable")[:, :width]
        self.nbr_w = np.take_along_axis(H, self.nbr, axis=1) / self.Hs[:, None]

    def filter(self, x: np.ndarray) -> np.ndarray:
        return self.H @ x / self.Hs

    def solve(self, xphys: np.ndarray) -> tuple[float, np.ndarray]:
        """Compliance F^T U and element energies U_e^T KE U_e for physical densities."""
        E = self.Emin + xphys**self.penal * (self.E0 - self.Emin)
        sK = (self.KE.ravel()[None, :] * E[:, None]).ravel()
        n = self.band_shape[0] * self.band_shape[1]
        ab = np.bincount(self.band_index, weights=sK[self.keep], minlength=n).reshape(self.band_shape)
        U = np.zeros_like(self.F)
        U[self.free] = solveh_banded(ab, self.F[self.free])
        Ue = U[self.edof]
        ce = np.einsum("ei,ij,ej->e", Ue, self.KE, Ue)
        return float(self.F @ U), ce


def top88(problem: MBBProblem, max_iter: int = 2000, tol: float = 1e-3) -> tuple[float, np.ndarray, np.ndarray, int]:
    """top88's OC loop with the density filter (ft = 2), stopped at max |x_new - x| < tol.
    Returns the compliance, the design x, the physical densities xPhys and the iteration count."""
    p = problem
    x = np.full(p.nelx * p.nely, p.volfrac)
    xphys = x.copy()
    for it in range(1, max_iter + 1):
        c, ce = p.solve(xphys)
        dc = -p.penal * (p.E0 - p.Emin) * xphys ** (p.penal - 1) * ce
        dv = np.ones_like(x)
        dc = p.H @ (dc / p.Hs)
        dv = p.H @ (dv / p.Hs)
        l1, l2, move = 0.0, 1e9, 0.2
        while (l2 - l1) / (l1 + l2) > 1e-3:
            lmid = 0.5 * (l2 + l1)
            xnew = np.maximum(0, np.maximum(x - move, np.minimum(1, np.minimum(x + move, x * np.sqrt(-dc / dv / lmid)))))
            xphys = p.filter(xnew)
            if xphys.sum() > p.volfrac * x.size:
                l1 = lmid
            else:
                l2 = lmid
        change = np.abs(xnew - x).max()
        x = xnew
        if change < tol:
            break
    c, _ = p.solve(xphys)
    return c, x, xphys, it


# top88(60, 20, 0.5, 3, 1.5, ft=2) run to change < 0.01 (see README_fields.md and the tests)
TOP88_COMPLIANCE = 218.11443716  # top88(60, 20, 0.5, 3, 1.5, ft=2), OC to change < 1e-3: 580 iterations


class Topology:
    """log(compliance / top88's compliance) of the sigmoid-projected design, reference 0.

    The log keeps disconnected designs (compliance up to ~1e9 times larger, carried by E_min
    alone) on the same O(1)-O(10) scale as connected ones.
    """

    def __init__(self, beta: float = 4.0, **problem_kwargs):
        self.d, self.k = 2, 1
        self.optimum = None
        self.reference = 0.0  # top88's own design
        self.problem = p = MBBProblem(**problem_kwargs)
        self.beta = beta
        self.compliance_reference = TOP88_COMPLIANCE if not problem_kwargs else top88(p)[0]
        # element centres on [-1, 1]^2, element e = ely + elx * nely, ely counted from the top
        ex, ey = np.meshgrid(np.arange(p.nelx), np.arange(p.nely), indexing="ij")
        self.x = jnp.asarray(np.stack([2 * (ex.ravel() + 0.5) / p.nelx - 1, 1 - 2 * (ey.ravel() + 0.5) / p.nely], -1))
        self.nbr, self.nbr_w = jnp.asarray(p.nbr), jnp.asarray(p.nbr_w)

    @eqx.filter_jit
    def densities(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Float[Array, "nel"]:
        """Physical densities H sigmoid(beta u + s) / Hs with mean exactly volfrac."""
        u = jax.vmap(lambda x: f(x, **f_kwargs))(self.x)[:, 0]
        z = self.beta * jnp.clip(jnp.nan_to_num(u), -1e3, 1e3)
        filt = lambda x: jnp.sum(self.nbr_w * x[self.nbr], axis=1)
        volume = lambda s: jnp.mean(filt(jax.nn.sigmoid(z + s)))
        # bracket: at s = lo every density is below volfrac, at s = hi above
        lo, hi = -jnp.max(z) - 40.0, -jnp.min(z) + 40.0

        def bisect(_, bounds):
            lo, hi = bounds
            mid = (lo + hi) / 2
            above = volume(mid) > self.problem.volfrac
            return jnp.where(above, lo, mid), jnp.where(above, mid, hi)

        lo, hi = jax.lax.fori_loop(0, 100, bisect, (lo, hi))
        return filt(jax.nn.sigmoid(z + (lo + hi) / 2))

    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        xphys = np.asarray(self.densities(f, **f_kwargs), dtype=np.float64)
        c, _ = self.problem.solve(xphys)
        return jnp.log(jnp.asarray(c / self.compliance_reference))
