import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

pytest.importorskip("ax")  # Ax runs the BO on the cube, as in the paper

from benchmark.methods.kundu import subspace
from benchmark import BudgetExhausted, Oracle, get_method, make_problem

# small runs: asm needs n_init (1 + m_grad) + n_init evaluations before its first BO step
CASES = {
    "kundu_rand": dict(budget=12, hparams=dict(R=2, n_pool=200)),
    "kundu_asm": dict(budget=20, hparams=dict(R=2, m_grad=2, n_pool=200)),
}


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
@pytest.mark.parametrize("method", list(CASES))
def test_spends_the_budget(method, target):
    case = CASES[method]
    problem, target_fn = make_problem(target, budget=case["budget"], n_init=4)
    oracle = Oracle(problem, target_fn)
    with pytest.raises(BudgetExhausted):
        get_method(method)(jr.key(0), oracle, problem, **case["hparams"])
    assert oracle.n == problem.budget
    assert np.all(np.isfinite(oracle.ys))


def test_projection_and_eigenfunctions_are_consistent():
    problem, _ = make_problem("ackley_ridge", budget=1, n_init=1)
    pool = subspace.sample_rho(jr.key(0), problem, 6, 4)
    Q = subspace.take(pool, jnp.arange(3))
    # projecting the basis onto itself gives the identity
    assert np.allclose(subspace.coordinates(Q, Q, problem), np.eye(3), atol=1e-8)

    # eigenfunctions of C_B from random "gradients" are orthonormal, eigenvalues decreasing
    phi = subspace.take(pool, 0)._replace(a=jnp.zeros((1, 4)))
    C = np.asarray(jr.normal(jr.key(1), (5, 1, 4)))
    eig, lam = subspace.active_subspace(phi, C, problem)
    G = np.asarray(subspace.gram(eig, eig, problem))
    assert np.allclose(G, np.eye(eig.a.shape[0]), atol=1e-6)
    assert np.all(np.diff(lam) <= 1e-12)
