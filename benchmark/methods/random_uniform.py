import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Key

from bofus import rkhs
from benchmark import X_RANGE, Oracle


def run(key: Key, oracle: Oracle, m: int = 8) -> None:
    """Random search: free atoms drawn uniformly in the parameter box, as
    bofus.minimize(sampler="uniform") draws them: log l uniform in [log 1e-3, log d],
    x uniform in the box, a uniform in [-3, 3]."""
    k, d = oracle.k, oracle.d
    l_min, l_max = 1e-3, float(d)  # bofus's default squared lengthscale range on [-1, 1]
    lo, hi = X_RANGE
    while True:
        key, key_l, key_x, key_a = jr.split(key, 4)
        log_l = jr.uniform(key_l, (k, m, d), minval=jnp.log(l_min), maxval=jnp.log(l_max))
        x = jr.uniform(key_x, (k, m, d), minval=lo, maxval=hi)
        a = jr.uniform(key_a, (k, m), minval=-3.0, maxval=3.0)
        oracle(rkhs.RBFMixture(jnp.exp(log_l), x, a, X_RANGE, oracle.periodic))
