"""Scoring-only log-space evaluation of fitted multidimensional PCM/GPCM.

python-mirt 1.2.0's category probabilities are stable, but its generic
polytomous likelihood floors them at 1e-10. That floor is inappropriate for
posterior scoring of rare response patterns. This adapter copies the fitted
model and overrides only its likelihood evaluations; native fscores and
ability_posterior still supply integration, priors and posterior summaries.

Calibration, stored native logLik/AIC/BIC, probabilities, information, masks
and the original FitResult/model are never changed. This is not a calibration
model or an uncertainty certification.
"""
from __future__ import annotations

from copy import copy

import numpy as np
from scipy.special import logsumexp

from mirt.exceptions import MirtDataError
from mirt.models.polytomous import GeneralizedPartialCredit


class _LogSpacePartialCredit(GeneralizedPartialCredit):
    """Exact cumulative adjacent logits in the library's parameterization."""

    def _log_category_probabilities(self, theta, item_idx):
        theta = self._ensure_theta_2d(theta)
        item_idx = self._validate_item_index(item_idx)
        if not np.all(np.isfinite(theta)):
            raise ValueError("theta must contain finite values")
        count = self._n_categories[item_idx]
        a = self._parameters["discrimination"][item_idx]
        steps = self._parameters["steps"][item_idx, :count - 1]
        if self.n_factors == 1:
            increments = a * (theta[:, 0, None] - steps[None, :])
        else:
            increments = (theta @ a)[:, None] - np.sum(a) * steps[None, :]
        logits = np.zeros((len(theta), count), dtype=np.float64)
        logits[:, 1:] = np.cumsum(increments, axis=1)
        return logits - logsumexp(logits, axis=1, keepdims=True)

    def log_likelihood(self, responses, theta):
        responses = self._validate_polytomous_responses(responses)
        theta = self._ensure_theta_2d(theta)
        nr, nt = len(responses), len(theta)
        if nr != nt and nr != 1 and nt != 1:
            raise MirtDataError(
                "responses and theta must have matching row counts or a single row"
            )
        n = max(nr, nt)
        result = np.zeros(n, dtype=np.float64)
        for item in range(self.n_items):
            codes = np.broadcast_to(responses[:, item], (n,))
            observed = codes >= 0
            if not np.any(observed):
                continue
            lp = self._log_category_probabilities(theta, item)
            lp = np.broadcast_to(lp, (n, lp.shape[1]))
            rows = np.flatnonzero(observed)
            result[rows] += lp[rows, codes[rows].astype(np.intp)]
        return result

    def log_likelihood_batch(self, responses, theta):
        responses = self._validate_polytomous_responses(responses)
        theta = self._ensure_theta_2d(theta)
        result = np.zeros((len(responses), len(theta)), dtype=np.float64)
        for item in range(self.n_items):
            observed_rows = np.flatnonzero(responses[:, item] >= 0)
            if not len(observed_rows):
                continue
            lp = self._log_category_probabilities(theta, item)
            chunk = max(1, 131072 // max(1, len(theta)))
            for start in range(0, len(observed_rows), chunk):
                rows = observed_rows[start:start + chunk]
                result[rows] += lp[:, responses[rows, item].astype(np.intp)].T
        return result


def scoring_fit(fit):
    """Return an isolated scoring view; return other model families unchanged.

    Multidimensional PCM uses the same native GPCM class with fixed unit
    loading masks. Exact-class dispatch avoids altering custom probability
    hooks or unidimensional paths. No fitting function is called.
    """
    model = fit.model
    if type(model) is not GeneralizedPartialCredit or model.n_factors < 2:
        return fit
    stable = _LogSpacePartialCredit(
        model.n_items, model.n_categories,
        n_factors=model.n_factors, item_names=model.item_names.copy(),
    )
    stable._parameters = model.parameters
    model._copy_parameter_restrictions_to(stable)
    stable._is_fitted = model.is_fitted
    result = copy(fit)
    result.model = stable
    return result


def scoring_marginal_loglik(fit, responses, **posterior_settings):
    """Exact observed-response marginal diagnostic at fixed fitted items.

    Uses native ability_posterior and its explicitly supplied/default latent
    population and quadrature. Does not replace the calibration objective or
    relabel native fit statistics. Fully missing responses contribute log1=0.
    """
    import mirt
    posterior = mirt.ability_posterior(
        scoring_fit(fit), responses, **posterior_settings
    )
    return float(np.sum(posterior.log_marginal_likelihood))
