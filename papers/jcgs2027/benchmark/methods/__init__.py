"""Every method, ours and baselines: METHODS maps a name to run(seed, oracle).

One name = one method = one results folder, so names must be unique and stable. Variants are
functools.partial of a method's run with fixed hyperparameters. One module per
method; third-party code goes under baselines/vendor/<method>/ with its license.
The paper appendix says which question each method answers.
"""

from functools import partial
from typing import Callable

from . import ours, random
from .baselines import cmaes, ffbo, kundu, shilton, vien

METHODS: dict[str, Callable] = {
    # ours: free atoms compared in L2 on the box, our prior
    "ours": ours.run,
    # one-change ablations
    "ours_fixed_l": ours.run_fixed_l,  # the NeurIPS method
    "ours_rkhs": ours.run_rkhs,
    "ours_uniform": ours.run_uniform,
    "ours_no_periodic": partial(ours.run, use_periodic=False),
    "ours_no_zero": partial(ours.run, include_zero=False),  # control: no idle action in the design
    "ours_no_prune": partial(ours.run, prune=None),  # no BONSAI pruning of amplitudes
    "ours_no_around_best": partial(ours.run, around_best=False),  # raw samples only from the prior
    "ours_matern32": partial(ours.run, kernel="matern32"),  # GP kernel family, default matern52
    "ours_rbf": partial(ours.run, kernel="rbf"),
    # number of atoms per output, default 16
    "ours_m4": partial(ours.run, m=4),
    "ours_m8": partial(ours.run, m=8),
    "ours_m32": partial(ours.run, m=32),
    # the other cells of the 2x2 design (fixed basis with ARD is the botorch baseline)
    "fixed_rkhs": ours.run_fixed_rkhs,
    "free_ard": ours.run_free_ard,
    # baselines
    "botorch": ours.run_fixed_ard,  # vanilla BoTorch on the coefficients cmaes searches
    "botorch_rbf": partial(ours.run_fixed_ard, kernel="rbf"),  # with the kernel BoTorch ships
    "vien": vien.run,
    "shilton": shilton.run,
    "kundu_rand": kundu.run_rand,
    "ffbo": ffbo.run,
    "cmaes": cmaes.run,
    # references: random search with each sampler (sampling study, part B)
    "random_prior": random.run_prior,
    "random_uniform": random.run_uniform,
    "random_gp": random.run_gp,
    # supplement, sampling study part C: the sampler inside BO
    "ours_init_uniform": ours.run_init_uniform,
    "ours_raw_uniform": ours.run_raw_uniform,
    "ours_coverage_0.5": partial(ours.run, coverage=0.5),
    "ours_coverage_2": partial(ours.run, coverage=2.0),
}

