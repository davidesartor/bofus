"""Our method, its ablations and the 2x2 cells: alga.methods specs, run by alga.Optimizer."""

from dataclasses import dataclass, replace

import alga
from alga import gp, rkhs, spaces
from alga.methods import ARD, RKHS, DrawSpec, FixedAmplitudes, FreeAtoms, Method, Prior, Uniform
from benchmark import X_RANGE, Oracle


def run(
    seed: int,
    oracle: Oracle,
    m: int = 16,
    coverage: float = 1.0,
    use_periodic: bool = True,
    include_zero: bool = True,
    prune: float | None = 0.2,
    around_best: bool = True,
    kernel: gp.Family = "matern52",
) -> None:
    """Ours (alga.methods.OURS at m atoms and the sampler's coverage); use_periodic=False
    treats wrapping inputs as bounded, include_zero=False drops the idle action from the
    design of control targets, prune rho zeroes amplitudes EI can spare (None: no pruning),
    around_best doubles the raw samples with points around the best ones, kernel is the
    GP's family."""
    method = Method(
        FreeAtoms(m), Prior(coverage), prune=prune, around_best=around_best, kernel=kernel
    )
    domain = oracle.domain if use_periodic else rkhs.Domain(*X_RANGE)
    optimize(seed, oracle, method, domain, include_zero)


def run_fixed_l(seed: int, oracle: Oracle, m: int = 16) -> None:
    """The NeurIPS method: ours with one shared lengthscale, the prior's coverage for m atoms."""
    optimize(seed, oracle, Method(FreeAtoms(m, shared_l=True)))


def run_rkhs(seed: int, oracle: Oracle, m: int = 16) -> None:
    """Ours compared in the ambient RKHS at the smallest lengthscale instead of L2 on the box."""
    optimize(seed, oracle, Method(FreeAtoms(m), geometry=RKHS()))


def run_uniform(seed: int, oracle: Oracle, m: int = 16) -> None:
    """Ours with every draw uniform in the parameter box instead of from the prior."""
    optimize(seed, oracle, Method(FreeAtoms(m), Uniform()))


def run_init_uniform(seed: int, oracle: Oracle, m: int = 16) -> None:
    """Ours with a uniform initial design; raw samples and reference set from the prior."""
    optimize(seed, oracle, Method(FreeAtoms(m), init_draw=Uniform()))


def run_raw_uniform(seed: int, oracle: Oracle, m: int = 16) -> None:
    """Ours with uniform raw samples and reference set; initial design from the prior."""
    optimize(seed, oracle, Method(FreeAtoms(m), Uniform(), init_draw=Prior()))


def run_free_ard(seed: int, oracle: Oracle, m: int = 16) -> None:
    """Free atoms from the prior, BoTorch's ARD kernel on the parameters."""
    optimize(seed, oracle, Method(FreeAtoms(m), geometry=ARD()))


def run_fixed_ard(seed: int, oracle: Oracle, m: int = 16, kernel: gp.Family = "matern52") -> None:
    """Vanilla BoTorch on cmaes's coefficients: uniform amplitudes of a fixed basis, ARD, no
    pruning, all raw samples uniform; kernel "rbf" is the one BoTorch ships."""
    method = Method(
        FixedAmplitudes(m), Uniform(), ARD(), prune=None, around_best=False, kernel=kernel
    )
    optimize(seed, oracle, method)


def run_fixed_rkhs(seed: int, oracle: Oracle, m: int = 16) -> None:
    """Uniform amplitudes of a fixed basis, compared in the ambient RKHS."""
    optimize(seed, oracle, Method(FixedAmplitudes(m), Uniform(), geometry=RKHS()))


@dataclass(frozen=True)
class ZeroFirst:
    """draw with the first point's amplitudes at zero: the idle action of control targets."""

    draw: DrawSpec

    def build(self, space: spaces.Space) -> spaces.Draw:
        draw = self.draw.build(space)
        n_amplitudes = space.to_function(space.lo).a.numel()

        def zero_first(generator, n):
            z = draw(generator, n)
            z[0, -n_amplitudes:] = 0.0
            return z

        return zero_first


def optimize(
    seed: int,
    oracle: Oracle,
    method: Method,
    domain: rkhs.Domain | None = None,
    include_zero: bool = True,
) -> None:
    """alga.Optimizer on the oracle (domain defaults to the oracle's), logging each
    suggestion's diagnostics; on control targets the design starts from the zero function.
    Resumed runs retell the saved evaluations and go on."""
    if include_zero and hasattr(oracle._target, "env_id"):
        method = replace(method, init_draw=ZeroFirst(method.init_draw or method.draw))
    domain = oracle.domain if domain is None else domain
    optimizer = alga.Optimizer(oracle.d, oracle.k, method, domain, n_init=oracle.n_init, seed=seed)
    for u, y in oracle.resume():
        optimizer.tell(u, y)
    while oracle.remaining > 0:
        n_steps = len(optimizer.steps)
        u = optimizer.ask()
        diagnostics = {}
        if len(optimizer.steps) > n_steps:
            info = optimizer.steps[-1]
            diagnostics = dict(
                log_ei=info.log_ei,
                restarts_moved=info.moved,
                gp_lengthscale=info.hyper.ls,
                gp_mean=info.hyper.mean,
                gp_noise=info.hyper.noise,
                fit_time=info.fit_time,
                acquisition_time=info.acquisition_time,
            )
        optimizer.tell(u, oracle(u, **diagnostics))
