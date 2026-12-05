import jax
import jax.random as jr
from jaxtyping import Key

from bofus import rkhs
from benchmark import X_RANGE, Oracle


def run(key: Key, oracle: Oracle, m: int = 8) -> None:
    """Random search: independent draws from the function-space prior, n_init at a time."""
    while True:
        key, sub = jr.split(key)
        shape = (oracle.n_init, oracle.k, m, oracle.d)
        fs = rkhs.RBFMixture.sample(sub, shape, X_RANGE, periodic=oracle.periodic)
        for i in range(oracle.n_init):
            oracle(jax.tree.map(lambda z: z[i], fs))
