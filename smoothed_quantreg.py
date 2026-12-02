"""Smoothed quantile regression prototype for statsmodels (issue #9182).

Replaces the check function with a Huber-type smoothing that is quadratic on
[(q - 1) * gamma, q * gamma] and linear outside, as in Chen (2007), then fits
with a generic optimizer while shrinking gamma toward zero.
"""

import numpy as np
from statsmodels.base.model import GenericLikelihoodModel


def check_loss(u, q):
    u = np.asarray(u, dtype=float)
    return np.where(u >= 0, q * u, (q - 1) * u)


def smoothed_check(u, q, gamma):
    """q*u - q**2*gamma/2 above q*gamma, (q-1)*u - (q-1)**2*gamma/2 below
    (q-1)*gamma, u**2 / (2*gamma) in between."""
    u = np.asarray(u, dtype=float)
    hi = q * gamma
    lo = (q - 1) * gamma
    return np.where(
        u > hi,
        q * u - q**2 * gamma / 2,
        np.where(
            u < lo,
            (q - 1) * u - (q - 1) ** 2 * gamma / 2,
            u**2 / (2 * gamma),
        ),
    )


def smoothed_check_deriv(u, q, gamma):
    u = np.asarray(u, dtype=float)
    return np.clip(u / gamma, q - 1, q)


def smoothed_check_deriv2(u, q, gamma):
    """1 / gamma on [(q - 1) * gamma, q * gamma], 0 elsewhere."""
    u = np.asarray(u, dtype=float)
    inside = (u >= (q - 1) * gamma) & (u <= q * gamma)
    return inside / gamma


class QuantRegSmoothed(GenericLikelihoodModel):
    """Maximizes loglike = -sum(smoothed_check(y - X @ params))."""

    def __init__(self, endog, exog, q=0.5, gamma=0.1, **kwds):
        super().__init__(endog, exog, **kwds)
        self.q = q
        self.gamma = gamma

    def _resid(self, params):
        return self.endog - self.exog @ params

    def loglikeobs(self, params):
        return -smoothed_check(self._resid(params), self.q, self.gamma)

    def score_obs(self, params):
        return smoothed_check_deriv(self._resid(params), self.q, self.gamma)[:, None] * self.exog

    def score(self, params):
        return self.score_obs(params).sum(0)

    def hessian(self, params):
        w = smoothed_check_deriv2(self._resid(params), self.q, self.gamma)
        return -(self.exog.T * w) @ self.exog

    def fit_continuation(self, gamma_start=1.0, gamma_end=1e-4, shrink=4.0,
                         start_params=None, method="bfgs", maxiter=200):
        """Fit at gamma_start, divide gamma by shrink and refit from the previous
        params, until gamma_end. Starts from OLS when start_params is None."""
        if shrink <= 1:
            raise ValueError("shrink must be > 1")
        if start_params is None:
            start_params = np.linalg.lstsq(self.exog, self.endog, rcond=None)[0]
        params = np.asarray(start_params, dtype=float)
        n_stages = 0
        gamma = float(gamma_start)
        while True:
            self.gamma = gamma
            res = self.fit(start_params=params, method=method, maxiter=maxiter,
                           disp=0, skip_hessian=True)
            params = res.params
            n_stages += 1
            if gamma <= gamma_end:
                break
            gamma = max(gamma / shrink, gamma_end)

        res.n_stages = n_stages
        return res
