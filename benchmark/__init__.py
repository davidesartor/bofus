"""Shared evaluation harness: every method, ours and baselines, runs through it.

A method is a plain function, listed by name in benchmark.methods.METHODS:

    def run(key: Key, oracle: Oracle, **hparams) -> None

It proposes candidate functions u: X_RANGE^d -> R^k and evaluates them with oracle(u),
which returns the (to be minimized) objective as a float and records everything. The
oracle tells the method d, k, periodic, budget and n_init, and raises BudgetExhausted
once the budget is spent; benchmark/run.py catches it, so a method may simply loop forever.

Candidate functions are pytrees (an equinox Module with array leaves, e.g.
bofus.rkhs.RBFMixture, which carries its box X_RANGE and the periodic dims as static fields)
callable as u(x) -> (k,) on a single point x of shape (d,), and JAX-traceable. Plain Python
closures work but force a recompile of jitted targets on every evaluation.
"""

import jax

# experiments run in float64; set before bofus is imported anywhere in the harness
jax.config.update("jax_enable_x64", True)

from .oracle import X_RANGE, BudgetExhausted, Oracle  # noqa: E402

__all__ = ["X_RANGE", "BudgetExhausted", "Oracle"]
