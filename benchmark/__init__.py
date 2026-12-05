"""Shared evaluation harness: every method, ours and baselines, runs through it.

A method is a function registered with @register(name):

    def run(key: Key, oracle: Oracle, problem: Problem, **hparams) -> None

It proposes candidate functions u: [lo, hi]^d -> R^k and evaluates them with oracle(u),
which returns the (to be minimized) objective as a float and records everything.
The oracle raises BudgetExhausted once problem.budget evaluations are spent; the
harness catches it, so a method may simply loop forever.

Candidate functions are pytrees (an equinox Module or NamedTuple with array leaves,
e.g. bofus.rkhs.RBFMixture) callable as u(x, x_range=..., periodic=...) -> (k,) on a
single point x of shape (d,), and JAX-traceable. Plain Python closures work but force a
recompile of jitted targets on every evaluation.
"""

import jax

# experiments run in float64; set before bofus is imported anywhere in the harness
jax.config.update("jax_enable_x64", True)

from .problem import Problem, make_problem, TARGETS
from .oracle import Oracle, BudgetExhausted
from .registry import register, METHODS, get_method
from .design import initial_design, fixed_basis, FixedBasis

__all__ = [
    "Problem",
    "make_problem",
    "TARGETS",
    "Oracle",
    "BudgetExhausted",
    "register",
    "METHODS",
    "get_method",
    "initial_design",
    "fixed_basis",
    "FixedBasis",
]
