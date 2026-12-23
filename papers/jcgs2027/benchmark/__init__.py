"""Shared evaluation harness: every method, ours and baselines, runs through it.

A method is a plain function, listed by name in benchmark.methods.METHODS:

    def run(seed: int, oracle: Oracle, **hparams) -> None

It proposes candidate functions u: X_RANGE^d -> R^k and evaluates them with oracle(u),
which returns the (to be minimized) objective as a float and records everything. The
oracle tells the method d, k, periodic, budget and n_init, and raises BudgetExhausted
once the budget is spent; benchmark/run.py catches it, so a method may simply loop forever.

Candidate functions are picklable callables u(x) -> (..., k) on points x of shape (..., d),
e.g. alga.rkhs.RBFMixture, which carries its domain (oracle.domain); targets may
call them one point at a time with numpy arrays.
"""

import torch

# experiments run in float64
torch.set_default_dtype(torch.float64)

from .oracle import X_RANGE, BudgetExhausted, Oracle, Timer  # noqa: E402

__all__ = ["X_RANGE", "BudgetExhausted", "Oracle", "Timer"]
