import warnings

import numpy as np
import pytest
import statsmodels.api as sm
from scipy.optimize import approx_fprime
from statsmodels.regression.quantile_regression import QuantReg

from smoothed_quantreg import (
    QuantRegSmoothed,
    check_loss,
    quantreg_cov,
    smoothed_check,
    smoothed_check_deriv,
    smoothed_check_deriv2,
)

QUANTILES = [0.1, 0.5, 0.9]


def make_data(n=2000, k=5, seed=0):
    rng = np.random.RandomState(seed)
    X = np.column_stack([np.ones(n), rng.randn(n, k)])
    y = X @ rng.randn(k + 1) + rng.standard_t(df=3, size=n)
    return y, X


@pytest.mark.parametrize("q", QUANTILES)
def test_smoothed_check_close_to_check(q):
    gamma = 0.1
    u = np.linspace(-5, 5, 1001)
    err = np.abs(smoothed_check(u, q, gamma) - check_loss(u, q))
    assert np.all(err <= max(q, 1 - q) ** 2 * gamma / 2 + 1e-12)


@pytest.mark.parametrize("q", QUANTILES)
def test_deriv_matches_finite_differences(q):
    gamma, eps = 0.2, 1e-6
    u = np.linspace(-2, 2, 401)
    numeric = (smoothed_check(u + eps, q, gamma) - smoothed_check(u - eps, q, gamma)) / (2 * eps)
    np.testing.assert_allclose(smoothed_check_deriv(u, q, gamma), numeric, atol=1e-5)


@pytest.mark.parametrize("q", QUANTILES)
def test_deriv2_matches_finite_differences(q):
    gamma, eps = 0.2, 1e-6
    u = np.linspace(-2, 2, 400)
    away = (np.abs(u - q * gamma) > 1e-3) & (np.abs(u - (q - 1) * gamma) > 1e-3)
    u = u[away]
    numeric = (
        smoothed_check_deriv(u + eps, q, gamma) - smoothed_check_deriv(u - eps, q, gamma)
    ) / (2 * eps)
    np.testing.assert_allclose(smoothed_check_deriv2(u, q, gamma), numeric, atol=1e-5)


@pytest.mark.parametrize("q", QUANTILES)
def test_score_and_hessian_match_numerical(q):
    y, X = make_data(n=300)
    mod = QuantRegSmoothed(y, X, q=q, gamma=0.5)
    params = np.linalg.lstsq(X, y, rcond=None)[0]

    num_score = approx_fprime(params, lambda p: mod.loglike(p), 1e-6)
    np.testing.assert_allclose(mod.score(params), num_score, rtol=1e-4, atol=1e-3)

    num_hess = approx_fprime(params, lambda p: mod.score(p), 1e-6)
    np.testing.assert_allclose(mod.hessian(params), num_hess, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("q", QUANTILES)
def test_continuation_matches_quantreg(q):
    y, X = make_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = QuantReg(y, X).fit(q=q)
        res = QuantRegSmoothed(y, X, q=q).fit_continuation()

    obj_ref = check_loss(y - X @ ref.params, q).mean()
    obj = check_loss(y - X @ res.params, q).mean()
    assert (obj - obj_ref) / obj_ref < 1e-5
    np.testing.assert_allclose(res.params, ref.params, atol=1e-2)


def test_continuation_runs_all_stages():
    y, X = make_data(n=500)
    res = QuantRegSmoothed(y, X).fit_continuation(gamma_start=1.0, gamma_end=1e-2, shrink=10)
    assert res.n_stages == 3


@pytest.mark.parametrize(
    "q, bse_r",
    [
        (0.25, [24.16391949, 0.02954882232]),
        (0.5, [30.21531585, 0.03731703545]),
        (0.75, [29.11875602, 0.03621606536]),
    ],
)
def test_robust_bse_matches_r_quantreg(q, bse_r):
    # Reference values from statsmodels' test_robust_vcov_rquantreg, R quantreg 6.1:
    # data(engel)
    # summary(rq(foodexp ~ income, tau=q, data=engel), se="ker")
    data = sm.datasets.engel.load_pandas().data
    X = sm.add_constant(data["income"].values)
    y = data["foodexp"].values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = QuantRegSmoothed(y, X, q=q).fit_continuation(kernel="gau")
    np.testing.assert_allclose(res.bse, bse_r, rtol=1e-5)


@pytest.mark.parametrize("q", QUANTILES)
def test_iid_bse_matches_quantreg(q):
    y, X = make_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = QuantReg(y, X).fit(q=q, vcov="iid")
        res = QuantRegSmoothed(y, X, q=q).fit_continuation(vcov="iid")
    np.testing.assert_allclose(res.bse, ref.bse, rtol=1e-3)


def test_robust_bse_larger_under_heteroskedasticity():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 2, size=2000)
    X = sm.add_constant(x)
    y = 1 + x + (0.2 + x) * rng.standard_normal(2000)
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    robust = quantreg_cov(X, y, resid, 0.5, vcov="robust")
    iid = quantreg_cov(X, y, resid, 0.5, vcov="iid")
    assert np.sqrt(robust[1, 1]) > 1.2 * np.sqrt(iid[1, 1])
