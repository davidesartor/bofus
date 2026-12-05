"""The shared loop must match off-the-shelf BoTorch on vector inputs (ARD geometry)."""

import jax.numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("botorch")

from botorch.acquisition import LogExpectedImprovement  # noqa: E402
from botorch.fit import fit_gpytorch_mll  # noqa: E402
from botorch.models import SingleTaskGP  # noqa: E402
from botorch.models.transforms.outcome import Standardize  # noqa: E402
from gpytorch.mlls import ExactMarginalLogLikelihood  # noqa: E402

from benchmark.methods.shared import Hyper, Posterior, fit, neg_log_posterior, standardize  # noqa: E402
from bofus import acquisition  # noqa: E402


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(12, 3))
    y = np.sin(3 * X).sum(-1) + 0.1 * rng.normal(size=12)
    return X, y


def features(X1, X2):
    return jnp.square(jnp.asarray(X1)[:, None, :] - jnp.asarray(X2)[None, :, :])


def botorch_model(X, y_std, h: Hyper | None = None):
    model = SingleTaskGP(
        torch.tensor(X), torch.tensor(y_std)[:, None], outcome_transform=None
    ).double()
    if h is not None:
        model.covar_module.lengthscale = torch.tensor(np.asarray(h.ls))[None]
        model.mean_module.constant.data.fill_(float(h.mean))
        model.likelihood.noise = torch.tensor([float(h.noise)])
    return model


def test_standardize_matches_botorch(data):
    _, y = data
    t = Standardize(m=1)
    expected, _ = t(torch.tensor(y)[:, None])
    actual, _, _ = standardize(jnp.asarray(y))
    np.testing.assert_allclose(np.asarray(actual), expected[:, 0].numpy(), rtol=1e-10)


def test_loss_posterior_and_log_ei_match_botorch_at_fixed_hyperparameters(data):
    X, y = data
    y_std = np.asarray(standardize(jnp.asarray(y))[0])
    h = Hyper(jnp.array([0.3, 0.7, 1.4]), jnp.asarray(0.1), jnp.asarray(0.02))
    model = botorch_model(X, y_std, h)

    # loss: gpytorch's exact MLL includes the log priors and divides by n
    model.train()
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    out = model(*model.train_inputs)
    expected = -mll(out, model.train_targets).item()
    actual = float(neg_log_posterior(h, features(X, X), jnp.asarray(y_std)))
    assert actual == pytest.approx(expected, rel=1e-8)

    # noiseless posterior and LogEI at test points
    model.eval()
    Xq = np.random.default_rng(1).uniform(size=(5, 3))
    best_f = y_std.max()
    post_bt = model.posterior(torch.tensor(Xq))
    logei_bt = LogExpectedImprovement(model, best_f=best_f)(torch.tensor(Xq)[:, None, :])
    post = Posterior.condition(h, features(X, X), jnp.asarray(y_std))
    for i in range(len(Xq)):
        mean, var = post.predict(features(X, Xq[i : i + 1]))
        assert float(mean) == pytest.approx(post_bt.mean[i, 0].item(), rel=1e-6)
        assert float(var) == pytest.approx(post_bt.variance[i, 0].item(), rel=1e-6)
        logei = acquisition.log_expected_improvement(-mean, jnp.sqrt(var), -best_f)
        assert float(logei) == pytest.approx(logei_bt[i].item(), rel=1e-6, abs=1e-8)


def test_map_fit_reaches_botorch_optimum(data):
    X, y = data
    y_std = np.asarray(standardize(jnp.asarray(y))[0])
    model = botorch_model(X, y_std)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    h_bt = Hyper(
        jnp.asarray(model.covar_module.lengthscale.detach().numpy()[0]),
        jnp.asarray(model.mean_module.constant.item()),
        jnp.asarray(model.likelihood.noise.item()),
    )
    F, yj = features(X, X), jnp.asarray(y_std)
    h = fit(F, yj)
    # same optimum up to optimizer tolerance: our loss is no worse than botorch's
    assert float(neg_log_posterior(h, F, yj)) <= float(neg_log_posterior(h_bt, F, yj)) + 1e-4
    np.testing.assert_allclose(np.asarray(h.ls), np.asarray(h_bt.ls), rtol=0.05)
