"""Helpers shared by the tests, imported explicitly: from tests.helpers import ..."""

import jax.random as jr

from bofus.rkhs import RBFMixture

BOX = (-1.0, 1.0)
L_RANGE = (0.05**2, 0.4**2)
A_RANGE = (-3.0, 3.0)


def sample_functions(key, shape, l_range=L_RANGE, periodic=None):
    """Mixtures of shape (*b, m, d) from the prior on BOX."""
    return RBFMixture.sample(key, shape, BOX, l_range, A_RANGE, periodic=periodic)


def random_functions(n, d, k=1, m=4, seed=0, periodic=None):
    """n random candidates (n, k, m, d) with squared lengthscales in [0.01, 1]."""
    return sample_functions(jr.key(seed), (n, k, m, d), (0.01, 1.0), periodic)
