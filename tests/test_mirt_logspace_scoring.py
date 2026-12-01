"""No-fit contracts for multidimensional exact PCM/GPCM scoring."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

import mirt
from mirt.models.polytomous import GeneralizedPartialCredit
from mirt.results import FitResult
from mirt.scoring.eap import EAPScorer

from core.irt_mirt_scoring import scoring_fit, scoring_marginal_loglik


def fixed_fit(*, unit=False, q=2):
    model = GeneralizedPartialCredit(2, [3, 4], n_factors=q,
                                     item_names=["A", "B"])
    a = np.array([[1.3, 0.0], [0.4, 1.0]]) if q == 2 else np.array([1.3, 1.0])
    if unit:
        a = np.array([[1.0, 0.0], [0.0, 1.0]])
    model.set_parameters(
        discrimination=a,
        steps=np.array([[-0.5, 0.5, 0.0], [-1.0, 0.0, 1.0]]),
    )
    if unit:
        model.set_free_parameter_masks({
            "discrimination": np.zeros_like(a, dtype=bool)
        })
    model._is_fitted = True
    return FitResult(
        model=model, log_likelihood=-123.0, n_iterations=0, converged=True,
        standard_errors={}, aic=250.0, bic=260.0,
        n_observations=10, n_parameters=model.n_parameters,
        latent_mean=np.array([0.2, -0.1]) if q == 2 else None,
        latent_covariance=np.array([[1.0, 0.3], [0.3, 1.0]]) if q == 2 else None,
    )


def manual_loglik(model, responses, theta):
    """Independent category-score logits (not the adapter likelihood)."""
    responses = np.asarray(responses)
    result = np.zeros((len(responses), len(theta)))
    p = model.parameters
    for j, count in enumerate(model.n_categories):
        a = p["discrimination"][j]
        cats = np.arange(count)
        intercept = np.r_[0.0, -np.sum(a) * np.cumsum(p["steps"][j, :count - 1])]
        z = (theta @ a)[:, None] * cats[None, :] + intercept[None, :]
        lp = z - logsumexp(z, axis=1, keepdims=True)
        for n, code in enumerate(responses[:, j]):
            if code >= 0:
                result[n] += lp[:, int(code)]
    return result


@pytest.mark.parametrize("unit", [False, True])
def test_probability_parameters_and_calibration_unchanged(unit):
    original = fixed_fit(unit=unit)
    before = original.model.parameters
    stable = scoring_fit(original)
    assert stable is not original and stable.model is not original.model
    assert type(original.model) is GeneralizedPartialCredit
    assert (stable.log_likelihood, stable.aic, stable.bic) == (-123.0, 250.0, 260.0)
    assert stable.n_parameters == original.n_parameters
    for name, value in before.items():
        np.testing.assert_array_equal(original.model.parameters[name], value)
        np.testing.assert_array_equal(stable.model.parameters[name], value)
        assert not np.shares_memory(stable.model._parameters[name],
                                    original.model._parameters[name])
    for name, mask in original.model.free_parameter_masks.items():
        np.testing.assert_array_equal(stable.model.free_parameter_masks[name], mask)
    theta = np.array([[-6., 4.], [0., 0.], [6., -4.]])
    np.testing.assert_array_equal(stable.model.probability(theta),
                                  original.model.probability(theta))
    np.testing.assert_array_equal(stable.model.test_information_matrix(theta),
                                  original.model.test_information_matrix(theta))
    assert scoring_fit(stable) is stable


def test_extreme_category_probability_is_not_likelihood_floored():
    original = fixed_fit()
    original.model.set_parameters(
        discrimination=np.array([[5., 0.], [0., 5.]]),
        steps=np.zeros((2, 3)),
    )
    theta = np.array([[6.5, 6.5]])
    responses = np.array([[-1., 0.]])
    probability = original.model.probability(theta, 1)[0, 0]
    assert 1e-44 < probability < 1e-41
    stable = scoring_fit(original)
    actual = stable.model.log_likelihood(responses, theta)[0]
    np.testing.assert_allclose(actual, np.log(probability), rtol=0, atol=1e-13)
    assert actual < -90.
    assert original.model.log_likelihood(responses, theta)[0] > -24.


def test_aligned_batched_broadcast_missing_and_fully_missing():
    model = scoring_fit(fixed_fit()).model
    x = np.array([[2., 0.], [1., 3.], [np.nan, 1.], [np.nan, -1.]])
    theta = np.array([[-2., 1.], [0., 0.], [2., -1.], [1., 2.]])
    expected = manual_loglik(model, x, theta)
    np.testing.assert_allclose(model.log_likelihood_batch(x, theta), expected,
                               rtol=0, atol=2e-14)
    np.testing.assert_allclose(model.log_likelihood(x, theta), expected.diagonal(),
                               rtol=0, atol=2e-14)
    np.testing.assert_allclose(model.log_likelihood(x[:1], theta), expected[0],
                               rtol=0, atol=2e-14)
    np.testing.assert_allclose(model.log_likelihood(x, theta[:1]), expected[:, 0],
                               rtol=0, atol=2e-14)
    np.testing.assert_array_equal(model.log_likelihood_batch(x[-1:], theta),
                                  np.zeros((1, len(theta))))


@pytest.mark.parametrize("bad", [
    np.array([[0., 4.]]), np.array([[0.5, 1.]]),
    np.array([[np.inf, 1.]]), np.array([0., 1.]),
    np.array([[0., 1., 2.]]), np.array([["A", "B"]]),
])
def test_invalid_responses_keep_native_validation(bad):
    model = scoring_fit(fixed_fit()).model
    theta = np.zeros((1, 2))
    with pytest.raises(ValueError):
        model.log_likelihood(bad, theta)
    with pytest.raises(ValueError):
        model.log_likelihood_batch(bad, theta)


def test_native_fscores_and_posterior_match_independent_logspace_moments():
    original = fixed_fit()
    stable = scoring_fit(original)
    x = np.array([[2., 0.], [1., 3.], [np.nan, 1.], [np.nan, np.nan]])
    ids = ["p9", "p2", "p8", "missing"]
    scorer = EAPScorer(n_quadpts=15, prior_mean=original.latent_mean,
                       prior_cov=original.latent_covariance)
    points, weights = scorer._quadrature(stable.model)
    log_joint = manual_loglik(stable.model, x, points) + np.log(weights)
    log_marginal = logsumexp(log_joint, axis=1)
    post = np.exp(log_joint - log_marginal[:, None])
    mean = post @ points
    sd = np.sqrt(np.einsum("np,npq->nq", post,
                           (points[None, :, :] - mean[:, None, :]) ** 2))
    before = original.model.parameters
    result = mirt.fscores(stable, x, method="EAP", n_quadpts=15,
                           batch_size=1, person_ids=ids)
    posterior = mirt.ability_posterior(stable, x, n_quadpts=15,
                                      batch_size=2, person_ids=ids)
    np.testing.assert_allclose(result.theta, mean, rtol=0, atol=2e-13)
    np.testing.assert_allclose(result.standard_error, sd, rtol=0, atol=2e-13)
    np.testing.assert_allclose(posterior.mean, mean, rtol=0, atol=2e-13)
    np.testing.assert_allclose(posterior.standard_error, sd, rtol=0, atol=2e-13)
    np.testing.assert_allclose(posterior.log_marginal_likelihood, log_marginal,
                               rtol=0, atol=2e-13)
    np.testing.assert_allclose(result.theta[-1], original.latent_mean,
                               rtol=0, atol=2e-13)
    np.testing.assert_allclose(result.standard_error[-1], [1., 1.],
                               rtol=0, atol=2e-13)
    assert list(result.person_ids) == ids
    assert list(posterior.person_ids) == ids
    assert abs(posterior.log_marginal_likelihood[-1]) < 2e-14
    np.testing.assert_allclose(scoring_marginal_loglik(original, x, n_quadpts=15),
                               np.sum(log_marginal), rtol=0, atol=3e-13)
    for name, value in before.items():
        np.testing.assert_array_equal(original.model.parameters[name], value)


def test_other_families_unidimensional_and_custom_hooks_unchanged():
    original = fixed_fit(q=1)
    assert scoring_fit(original) is original
    not_gpcm = SimpleNamespace(model=SimpleNamespace(n_factors=2))
    assert scoring_fit(not_gpcm) is not_gpcm

    class CustomGPCM(GeneralizedPartialCredit):
        pass

    custom = SimpleNamespace(model=CustomGPCM(2, 4, n_factors=2))
    assert scoring_fit(custom) is custom
