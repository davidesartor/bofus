"""Helpers shared by the tests, imported explicitly: from tests.helpers import ..."""

import torch

from alga.rkhs import Domain, RBFMixture

BOX = (-1.0, 1.0)
L_RANGE = (0.05**2, 0.4**2)
A_RANGE = (-3.0, 3.0)


def sample_functions(shape, l_range=L_RANGE, periodic=None, seed=0):
    """Mixtures of shape (*b, m, d) from the prior on BOX."""
    generator = torch.Generator().manual_seed(seed)
    return RBFMixture.sample(shape, Domain(*BOX, periodic), l_range, A_RANGE, generator=generator)


def random_functions(n, d, k=1, m=4, seed=0, periodic=None):
    """n random candidates (n, k, m, d) with squared lengthscales in [0.01, 1]."""
    return sample_functions((n, k, m, d), (0.01, 1.0), periodic, seed)
