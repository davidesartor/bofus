"""Every method, ours and baselines: METHODS maps a name to run(key, oracle).

One name = one method = one results folder, so names must be unique and stable. Variants are
functools.partial of a method's run with fixed hyperparameters. One module or subpackage per
method; third-party code goes under <method>/vendor/ with its license.
See latex/jcgs2027/EXPERIMENTS.md for which question each method answers.
"""

from functools import partial
from typing import Callable

from . import cmaes, ffbo, kundu, ours, random_gp, random_prior, random_uniform, shilton, vien

METHODS: dict[str, Callable] = {
    # ours: free atoms in the ambient RKHS, our prior (the free_rkhs cell of the 2x2 design)
    "ours": ours.run,
    # one-change ablations
    "ours_fixed_l": partial(ours.run, fixed_l="prior"),  # the NeurIPS method
    "ours_l2": partial(ours.run, geometry="l2"),
    "ours_uniform": partial(ours.run, sampler="uniform"),
    "ours_no_periodic": partial(ours.run, use_periodic=False),
    "ours_no_zero": partial(ours.run, include_zero=False),  # control: no idle action in the design
    # the other cells of the 2x2 design
    "fixed_ard": partial(ours.run, representation="fixed", geometry="ard"),
    "fixed_rkhs": partial(ours.run, representation="fixed", geometry="rkhs"),
    "free_ard": partial(ours.run, representation="free", geometry="ard"),
    # baselines
    "vien": vien.run,
    "shilton": shilton.run,
    "kundu_rand": kundu.run_rand,
    "ffbo": ffbo.run,
    "cmaes": cmaes.run,
    # references: random search with each sampler (sampling study, part B)
    "random_prior": random_prior.run,
    "random_uniform": random_uniform.run,
    "random_gp": random_gp.run,
    # supplement, sampling study part C: the sampler inside BO
    "ours_init_uniform": partial(ours.run, init_sampler="uniform"),  # uniform design, prior raw samples
    "ours_raw_uniform": partial(ours.run, sampler="uniform", init_sampler="prior"),
    "ours_sigma0_0": partial(ours.run, sigma0=0.0),
    "ours_sigma0_0.5": partial(ours.run, sigma0=0.5),
    "ours_sigma0_2": partial(ours.run, sigma0=2.0),
    "ours_coverage_0.5": partial(ours.run, coverage=0.5),
    "ours_coverage_2": partial(ours.run, coverage=2.0),
}

