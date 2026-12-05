import jax
import jax.random as jr
from jaxtyping import Key

from evaluation import Oracle, Problem, initial_design, register


@register("random_prior")
def run(key: Key, oracle: Oracle, problem: Problem, m: int = 8) -> None:
    """Random search: independent draws from the function-space prior."""
    while True:
        key, sub = jr.split(key)
        fs = initial_design(sub, problem, m)
        for i in range(problem.n_init):
            oracle(jax.tree.map(lambda z: z[i], fs))
