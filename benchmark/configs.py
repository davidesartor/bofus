"""Named experiment configurations: (method, hyperparameters).

A config name is also the results folder of its runs, so names must be unique and stable.
python -m benchmark.run --config NAME runs one; benchmark/sweep.sh sweeps lists of them.
"""

# NeurIPS grid of lengthscales, still to be mapped to squared lengthscales on [-1, 1]
# (see latex/jcgs2027/EXPERIMENTS.md); placeholder values until that mapping is fixed
NEURIPS_FIXED_L = (0.16, 0.04, 0.01, 0.0025)

CONFIGS: dict[str, tuple[str, dict]] = {
    # ours and its ablations
    "ours": ("ours", {}),
    "ours_l2": ("ours", {"geometry": "l2"}),
    **{f"ours_fixed_l{l:g}": ("ours", {"fixed_l": l}) for l in NEURIPS_FIXED_L},
    # references
    "random_prior": ("random_prior", {}),
    # baselines (registered once their packages land)
    "vien": ("vien", {}),
    "shilton": ("shilton", {}),
    "kundu_rand": ("kundu_rand", {}),
    "kundu_asm": ("kundu_asm", {}),
    "ffbo": ("ffbo", {}),
    "botorch_fixed": ("botorch_fixed", {}),
    "cmaes": ("cmaes", {}),
    "cmaes_ipop": ("cmaes_ipop", {}),
    # the other 2x2 cells (ours is free_rkhs)
    "fixed_ard": ("ours", {"representation": "fixed", "geometry": "ard"}),
    "fixed_rkhs": ("ours", {"representation": "fixed", "geometry": "rkhs"}),
    "free_ard": ("ours", {"representation": "free", "geometry": "ard"}),
}
