"""Fail-closed joint-DIF safeguards; numerical equivalence is not certification."""
import numpy as np


def planned_holm(p, planned_family_size):
    """R p.adjust(p, 'holm', n=planned_family_size), retaining unavailable members."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or isinstance(planned_family_size, bool) or not isinstance(planned_family_size, (int, np.integer)) or planned_family_size < len(p):
        raise ValueError('Planned family size must be an integer at least the supplied vector length')
    if np.isinf(p).any() or ((p[np.isfinite(p)] < 0) | (p[np.isfinite(p)] > 1)).any():
        raise ValueError('Invalid probability')
    out = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    values = p[valid]
    order = np.argsort(values, kind='stable')
    adjusted = np.minimum(1., np.maximum.accumulate((planned_family_size - np.arange(len(values))) * values[order]))
    restored = np.empty(len(values)); restored[order] = adjusted
    out[valid] = restored
    return out


def native_latent_bounds(fit, tol=1e-6):
    """Default mirt 1.2.0: unbounded means, covariance moment update plus 1e-6 ridge.

    No finite sd box is imposed by that default update. The ordered-mean optimizer
    is not used by analyze_joint. Dedicated RSM instead checks its own full x box.
    """
    from mirt.constants import REGULARIZATION_EPSILON
    hits = []
    for label, distribution in zip(fit.group_labels, fit.latent_distributions):
        if label == 'reference':
            continue
        mean, cov = np.asarray(distribution.mean), np.asarray(distribution.cov)
        if not np.isfinite(mean).all() or not np.isfinite(cov).all():
            hits.append(f'{label}/invalid_latent')
        elif np.linalg.eigvalsh(cov).min() <= REGULARIZATION_EPSILON + tol:
            hits.append(f'{label}/covariance_floor')
    return hits
