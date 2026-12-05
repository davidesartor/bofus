"""Study of the function-space prior (part A of the sampling study, no BO).

    uv run python -m benchmark.studies.prior --out results/jcgs2027/prior_study

The prior draws f(x) = sum_i a_i prod_j phi(x_j - c_ij; l_ij), phi(r; l) = exp(-r^2 / (2 l)),
with centres c uniform on the box, squared lengthscales log-normal around the coverage median
(bofus.rkhs.RBFMixture.sample), amplitudes normal, then l and a clipped to their ranges.
Its covariance has a closed form up to a 1-D expectation over l per dimension:

    K(x, x') = m E[a^2] prod_j E_l[ g(x_j, x'_j; l) ]
    bounded:  g = exp(-(x - x')^2 / (4 l)) sqrt(pi l) / (2 W) [erf((hi - xm) / sqrt l) - erf((lo - xm) / sqrt l)]
    periodic: g = sqrt(pi l) / W sum_k exp(-(x - x' + k W)^2 / (4 l))

with W = hi - lo and xm = (x + x') / 2: a log-normal scale mixture of Gaussian kernels with
squared lengthscale 2 l, stationary on periodic dimensions and attenuated within ~sqrt(l)
of the walls on bounded ones. This script checks the formula against Monte Carlo draws of the
actual sampler and produces the diagnostics of EXPERIMENTS.md (sampling study, part A):
variance invariance in m and d against uniform-parameter sampling, the variance profile over
the box, Gaussianity (excess kurtosis) and the correlation length.
"""

import argparse
import functools
import json
import os

import jax

jax.config.update("jax_enable_x64", True)
import jax.random as jr
import numpy as np
from scipy.special import erf
from scipy.stats import norm

from bofus import rkhs

LO, HI = -1.0, 1.0
W = HI - LO
L_MIN = 1e-3  # squared lengthscale bounds of the benchmark, half-width 1: (1e-3, d)
A_MAX = 3.0
HERMITE = np.polynomial.hermite_e.hermegauss(64)  # nodes, weights for E[h(Z)], Z ~ N(0, 1)

# reference categorical palette (dataviz skill), fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#1f1f1f", "#6b6b6b"


# ---------------------------------------------------------------------------------------------
# samplers


def sample_prior(key, n, m, d, sigma0=1.0, coverage=1.0, periodic=False):
    """n draws of the prior, as numpy arrays l, c (n, m, d) and a (n, m); all dims periodic or none."""
    f = rkhs.RBFMixture.sample(
        key,
        (n, m, d),
        x_range=(LO, HI),
        l_range=(L_MIN, float(d)),
        a_range=(-A_MAX, A_MAX),
        sigma0=sigma0,
        periodic=(True,) * d if periodic else None,
        coverage=coverage,
    )
    return np.asarray(f.l), np.asarray(f.x), np.asarray(f.a)


def sample_uniform(key, n, m, d):
    """n draws with every parameter uniform in its box (log l, centres, amplitudes)."""
    kl, kc, ka = jr.split(key, 3)
    log_l = jr.uniform(kl, (n, m, d), minval=np.log(L_MIN), maxval=np.log(d))
    c = jr.uniform(kc, (n, m, d), minval=LO, maxval=HI)
    a = jr.uniform(ka, (n, m), minval=-A_MAX, maxval=A_MAX)
    return np.exp(np.asarray(log_l)), np.asarray(c), np.asarray(a)


def evaluate(l, c, a, x, periodic=False, images=4, chunk=500):
    """f(x) for draws (n, m, d) at points x (p, d): (n, p), summing images on periodic dims."""
    if len(a) > chunk:
        parts = [evaluate(l[i : i + chunk], c[i : i + chunk], a[i : i + chunk], x, periodic, images) for i in range(0, len(a), chunk)]
        return np.concatenate(parts)
    diff = x[None, None, :, :] - c[:, :, None, :]  # n m p d
    if periodic:
        k = np.arange(-images, images + 1) * W
        log_phi = -0.5 * (diff[..., None] + k) ** 2 / l[:, :, None, :, None]
        phi = np.exp(log_phi).sum(-1)
    else:
        phi = np.exp(-0.5 * diff**2 / l[:, :, None, :])
    return np.einsum("nm,nmp->np", a, phi.prod(-1))


# ---------------------------------------------------------------------------------------------
# closed-form covariance


@functools.lru_cache(maxsize=None)
def lengthscale_nodes(sampler, m, d, sigma0=1.0, coverage=1.0, periodic=False):
    """Quadrature nodes and weights of the per-dimension law of the squared lengthscale l."""
    if sampler == "prior":
        # log l ~ N(log median, sigma0^2 / d), clipped; the coverage equation averages over that
        # spread, so the median depends on sigma0: read it off a large draw (clipping spares it)
        l_draw = sample_prior(jr.key(0), 4096, m, d, sigma0=sigma0, coverage=coverage, periodic=periodic)[0]
        l_med = float(np.exp(np.median(np.log(l_draw))))
        z, w = HERMITE
        l = np.clip(l_med * np.exp(sigma0 / np.sqrt(d) * z), L_MIN, d)
        return l, w / w.sum()
    # log-uniform on [L_MIN, d], midpoint rule
    t = (np.arange(256) + 0.5) / 256
    return np.exp(np.log(L_MIN) + t * np.log(d / L_MIN)), np.full(256, 1 / 256)


def second_moment_a(sampler, m, coverage=1.0):
    if sampler == "uniform":
        return A_MAX**2 / 3
    s2 = (m + 1) / (m * coverage)  # normal before clipping at +-A_MAX
    t = A_MAX / np.sqrt(s2)
    return s2 * (2 * norm.cdf(t) - 1 - 2 * t * norm.pdf(t)) + 2 * A_MAX**2 * norm.sf(t)


def g_dim(x1, x2, l, periodic):
    """E_c[phi(x1 - c) phi(x2 - c)] for one dimension and one l, broadcasting."""
    if periodic:
        k = np.arange(-4, 5) * W
        r = (x1 - x2)[..., None] + k
        return np.sqrt(np.pi * l) / W * np.exp(-(r**2) / (4 * l[..., None])).sum(-1)
    xm, sl = (x1 + x2) / 2, np.sqrt(l)
    return np.exp(-((x1 - x2) ** 2) / (4 * l)) * sl * np.sqrt(np.pi) / (2 * W) * (erf((HI - xm) / sl) - erf((LO - xm) / sl))


def kernel_1d(x1, x2, sampler, m, d, periodic=False, sigma0=1.0, coverage=1.0):
    """Per-dimension factor E_l[g] on a pair of point arrays (any broadcastable shapes)."""
    l, w = lengthscale_nodes(sampler, m, d, sigma0, coverage, periodic)
    g = g_dim(np.asarray(x1)[..., None], np.asarray(x2)[..., None], l, periodic)
    return g @ w


def covariance(x1, x2, sampler, m, periodic=False, sigma0=1.0, coverage=1.0):
    """K(x1, x2) for points (..., d), every dimension bounded or every dimension periodic."""
    d = x1.shape[-1]
    factors = [kernel_1d(x1[..., j], x2[..., j], sampler, m, d, periodic, sigma0, coverage) for j in range(d)]
    return m * second_moment_a(sampler, m, coverage) * np.prod(factors, axis=0)


def box_mean_variance(sampler, m, d, periodic=False, sigma0=1.0, coverage=1.0, n_grid=512):
    """Mean over the box of Var f(x): the per-dimension factor averages independently."""
    x = LO + W * (np.arange(n_grid) + 0.5) / n_grid
    per_dim = kernel_1d(x, x, sampler, m, d, periodic, sigma0, coverage).mean()
    return m * second_moment_a(sampler, m, coverage) * per_dim**d


def correlation_length(sampler, m, d, sigma0=1.0, coverage=1.0):
    """Euclidean distance from the box centre, along the diagonal, at which the correlation of
    f drops to 1/2, as a fraction of the half-diagonal (1 when it never drops that far)."""
    s = np.linspace(0, W / 2, 4001)  # per-dimension offset, the diagonal point is (s, ..., s)
    k = kernel_1d(np.zeros_like(s), s, sampler, m, d, False, sigma0, coverage) ** d
    k0 = kernel_1d(np.zeros(1), np.zeros(1), sampler, m, d, False, sigma0, coverage)[0] ** d
    rho = k / np.sqrt(k0 * kernel_1d(s, s, sampler, m, d, False, sigma0, coverage) ** d)
    if rho.min() > 0.5:
        return 1.0
    return float(np.interp(0.5, rho[::-1], s[::-1]) / (W / 2))


# ---------------------------------------------------------------------------------------------
# checks and figures


def check_formula(n=20000, ms=(2, 8, 32)):
    """Max relative error of the closed form against Monte Carlo, d = 1 and d = 2."""
    out = {}
    key = jr.key(1)
    for periodic in (False, True):
        for d in (1, 2):
            for m in ms:
                key, k = jr.split(key)
                x = np.stack(np.meshgrid(*[np.linspace(LO, HI, 21 if d == 1 else 9)] * d, indexing="ij"), -1).reshape(-1, d)
                f = evaluate(*sample_prior(k, n, m, d, periodic=periodic), x, periodic)
                emp = np.cov(f, rowvar=False)
                ana = covariance(x[:, None, :], x[None, :, :], "prior", m, periodic)
                # Monte Carlo standard error of a covariance entry ~ sqrt((K11 K22 + K12^2) / n)
                se = np.sqrt((np.outer(np.diag(emp), np.diag(emp)) + emp**2) / n)
                out[f"{'periodic' if periodic else 'bounded'}_d{d}_m{m}"] = dict(
                    max_abs_error=float(np.abs(emp - ana).max()),
                    max_z=float((np.abs(emp - ana) / se).max()),
                    mean_variance_mc=float(np.diag(emp).mean()),
                    mean_variance_formula=float(np.diag(ana).mean()),
                )
    return out


def excess_kurtosis(sampler, ms, d=1, n=40000):
    """Excess kurtosis of f(x) at the box centre: 0 for a Gaussian process."""
    out = []
    for i, m in enumerate(ms):
        k = jr.fold_in(jr.key(2), i)
        draws = sample_prior(k, n, m, d) if sampler == "prior" else sample_uniform(k, n, m, d)
        f = evaluate(*draws, np.zeros((1, d)))[:, 0]
        f = f - f.mean()
        out.append(float((f**4).mean() / (f**2).mean() ** 2 - 3))
    return out


def figures(out_dir, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})
    ms = np.array(results["ms"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))

    # (a) box-mean variance vs m, for each d: prior flat at ~1, uniform drifts
    ax = axes[0]
    for d, color in zip((1, 3, 6), (BLUE, ORANGE, AQUA)):
        ax.plot(ms, results["variance"]["prior"][str(d)], color=color, label=f"prior, d={d}")
        ax.plot(ms, results["variance"]["uniform"][str(d)], color=color, linestyle="--", label=f"uniform, d={d}")
    ax.set(xscale="log", yscale="log", xlabel="atoms m", ylabel="box mean of Var f(x)")
    ax.set_xticks(ms, [str(v) for v in ms])
    ax.legend(frameon=False, fontsize=7, ncol=2)

    # (b) variance profile over a bounded and a periodic dimension, d = 1
    ax = axes[1]
    x = np.linspace(LO, HI, 401)
    for m, color in zip((2, 8, 32), (BLUE, ORANGE, AQUA)):
        v = covariance(x[:, None], x[:, None], "prior", m)
        vp = covariance(x[:, None], x[:, None], "prior", m, periodic=True)
        ax.plot(x, v, color=color, label=f"m={m}, bounded")
        ax.plot(x, vp, color=color, linestyle=":", label=f"m={m}, periodic")
    ax.set(xlabel="x (d = 1)", ylabel="Var f(x)")
    ax.legend(frameon=False, fontsize=7)

    # (c) correlation length vs m: the prior's scale shrinks as atoms are added
    ax = axes[2]
    for d, color in zip((1, 3, 6), (BLUE, ORANGE, AQUA)):
        ax.plot(ms, results["correlation_length"]["prior"][str(d)], color=color, label=f"prior, d={d}")
        ax.plot(ms, results["correlation_length"]["uniform"][str(d)], color=color, linestyle="--", label=f"uniform, d={d}")
    ax.set(xscale="log", yscale="log", xlabel="atoms m", ylabel="half-correlation distance / half-diagonal")
    ax.set_xticks(ms, [str(v) for v in ms])
    ax.legend(frameon=False, fontsize=7, ncol=2)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_dir}/prior_diagnostics.{ext}", dpi=200)

    # kurtosis on its own small figure
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(ms, results["kurtosis"]["prior"], color=BLUE, marker="o", markersize=4, label="prior")
    ax.plot(ms, results["kurtosis"]["uniform"], color=ORANGE, marker="o", markersize=4, label="uniform")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set(xscale="log", xlabel="atoms m", ylabel="excess kurtosis of f(0), d = 1")
    ax.set_xticks(ms, [str(v) for v in ms])
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_dir}/prior_kurtosis.{ext}", dpi=200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/jcgs2027/prior_study")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ms = [1, 2, 4, 8, 16, 32]
    ds = [1, 2, 3, 4, 5, 6]
    results = dict(ms=ms, ds=ds)
    results["formula_check"] = check_formula()
    print(json.dumps(results["formula_check"], indent=1))
    for name, fn in (("variance", box_mean_variance), ("correlation_length", correlation_length)):
        results[name] = {s: {str(d): [float(fn(s, m, d)) for m in ms] for d in ds} for s in ("prior", "uniform")}
    results["variance_periodic"] = {str(d): [float(box_mean_variance("prior", m, d, periodic=True)) for m in ms] for d in ds}
    results["kurtosis"] = {s: excess_kurtosis(s, ms) for s in ("prior", "uniform")}
    results["sensitivity"] = {
        f"sigma0={s0},coverage={c}": [float(box_mean_variance("prior", m, 2, sigma0=s0, coverage=c)) for m in ms]
        for s0 in (0.0, 0.5, 1.0, 2.0)
        for c in (0.5, 1.0, 2.0)
    }
    with open(f"{args.out}/prior_study.json", "w") as fh:
        json.dump(results, fh, indent=1)
    figures(args.out, results)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
