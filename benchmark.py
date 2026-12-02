"""Compare QuantReg (IRLS) with QuantRegSmoothed.fit_continuation."""

import time
import warnings

import numpy as np
from statsmodels.regression.quantile_regression import QuantReg

from smoothed_quantreg import QuantRegSmoothed, check_loss


def make_data(n, k=5, seed=0):
    rng = np.random.RandomState(seed)
    X = np.column_stack([np.ones(n), rng.randn(n, k)])
    y = X @ rng.randn(k + 1) + rng.standard_t(df=3, size=n)
    return y, X


def timed(fn, repeats=3):
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5, help="number of features")
    k = parser.parse_args().k

    warnings.simplefilter("ignore")
    print(f"k = {k}")
    print(f"{'n':>7} {'q':>4} {'IRLS (s)':>9} {'smoothed (s)':>13} {'rel. obj. diff':>15}")
    for n in [500, 5_000, 50_000, 200_000]:
        y, X = make_data(n, k)
        for q in [0.1, 0.5, 0.9]:
            ref, t_ref = timed(lambda: QuantReg(y, X).fit(q=q))
            res, t_sm = timed(lambda: QuantRegSmoothed(y, X, q=q).fit_continuation())
            obj_ref = check_loss(y - X @ ref.params, q).mean()
            obj = check_loss(y - X @ res.params, q).mean()
            print(f"{n:>7} {q:>4} {t_ref:>9.3f} {t_sm:>13.3f} {(obj - obj_ref) / obj_ref:>15.1e}")
