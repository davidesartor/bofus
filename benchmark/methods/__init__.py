"""Every method, ours and baselines: METHODS maps a name to run(key, oracle).

One name = one method = one results folder, so names must be unique and stable. Variants are
functools.partial of a method's run with fixed hyperparameters. One module or subpackage per
method; third-party code goes under <method>/vendor/ with its license.
"""

from functools import partial
from typing import Callable

from . import botorch_fixed, cmaes, ffbo, kundu, ours, random_prior, random_uniform, shilton, vien

METHODS: dict[str, Callable] = {
    # ours: free atoms in the ambient RKHS (the free_rkhs cell of the 2x2 design), and ablations
    "ours": ours.run,
    "ours_l2": partial(ours.run, geometry="l2"),
    "ours_uniform": partial(ours.run, sampler="uniform"),
    # the NeurIPS method: one fixed squared lengthscale. Placeholder grid until the NeurIPS
    # lengthscales are mapped to squared lengthscales on [-1, 1] (latex/jcgs2027/EXPERIMENTS.md)
    "ours_fixed_l0.16": partial(ours.run, fixed_l=0.16),
    "ours_fixed_l0.04": partial(ours.run, fixed_l=0.04),
    "ours_fixed_l0.01": partial(ours.run, fixed_l=0.01),
    "ours_fixed_l0.0025": partial(ours.run, fixed_l=0.0025),
    # the other cells of the 2x2 design
    "fixed_ard": partial(ours.run, representation="fixed", geometry="ard"),
    "fixed_rkhs": partial(ours.run, representation="fixed", geometry="rkhs"),
    "free_ard": partial(ours.run, representation="free", geometry="ard"),
    # references
    "random_prior": random_prior.run,
    "random_uniform": random_uniform.run,
    # baselines
    "vien": vien.run,
    "shilton": shilton.run,
    "kundu_rand": kundu.run_rand,
    "kundu_asm": kundu.run_asm,
    "ffbo": ffbo.run,
    "botorch_fixed": botorch_fixed.run,
    "cmaes": cmaes.run,
    "cmaes_ipop": cmaes.run_ipop,
}
