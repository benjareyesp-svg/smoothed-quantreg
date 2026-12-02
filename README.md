# Smoothed quantile regression (prototype)

A prototype `QuantRegSmoothed` for statsmodels, in the context of [statsmodels#9182](https://github.com/statsmodels/statsmodels/issues/9182).

The check function is replaced by a Huber-type smoothing with width `gamma`, quadratic on `[(q - 1) * gamma, q * gamma]` and linear outside, as in Chen (2007). The model subclasses `GenericLikelihoodModel` with analytic score and Hessian, and `fit_continuation` shrinks `gamma` toward zero, warm starting each stage from the previous solution, and reports `QuantReg`'s kernel-based standard errors.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install statsmodels pytest
pytest -v test_smoothed_quantreg.py
python benchmark.py
```

`benchmark.py` compares fit time and objective value against `QuantReg` (IRLS) for several sample sizes and quantiles. Use `--k` to set the number of features (default 5).

## Results

Base M5 MacBook Pro, Student t(3) noise, best of 3 runs. The last column is the relative difference in the mean check loss against `QuantReg`; negative means the smoothed fit found a lower objective.

`python benchmark.py` (k = 5)

```
      n    q  IRLS (s)  smoothed (s)  rel. obj. diff
    500  0.1     0.006         0.007         5.4e-07
    500  0.5     0.002         0.004        -1.3e-06
    500  0.9     0.030         0.013        -1.8e-06
   5000  0.1     0.008         0.013        -4.3e-07
   5000  0.5     0.014         0.008         1.1e-08
   5000  0.9     0.020         0.018         3.5e-08
  50000  0.1     0.067         0.058         6.5e-09
  50000  0.5     0.086         0.029         9.3e-10
  50000  0.9     0.133         0.066         8.0e-09
 200000  0.1     0.404         0.179         3.4e-09
 200000  0.5     0.353         0.070         1.1e-09
 200000  0.9     0.442         0.187         4.9e-09
```

`python benchmark.py --k 50`

```
      n    q  IRLS (s)  smoothed (s)  rel. obj. diff
    500  0.1     0.102         0.035         4.5e-06
    500  0.5     0.096         0.028         6.9e-07
    500  0.9     0.066         0.035         4.5e-06
   5000  0.1     0.234         0.086         4.1e-07
   5000  0.5     0.247         0.071         6.5e-08
   5000  0.9     0.239         0.095         3.9e-07
  50000  0.1     0.620         0.324         4.8e-08
  50000  0.5     0.388         0.194         3.5e-09
  50000  0.9     0.533         0.347         4.6e-08
 200000  0.1     2.024         0.989         1.5e-08
 200000  0.5     1.193         0.544         9.9e-10
 200000  0.9     2.620         0.994         2.1e-08
```

## Notes

- The Hessian of the smoothed objective is singular once few residuals fall inside the quadratic band, so stages use BFGS with `skip_hessian=True`.
- Standard errors use `QuantReg`'s kernel covariance (`vcov="robust"` for the Powell sandwich, or `vcov="iid"`) at the final params, in place of the inverse Hessian. The robust standard errors match R's `summary(rq(...), se = "ker")` on the Engel data. The Powell sandwich is on statsmodels `main` and is not yet in the 0.15.0 release. Related: [statsmodels#9184](https://github.com/statsmodels/statsmodels/issues/9184).
- Related prototype for scikit-learn using SAGA: [quantile-saga](https://github.com/benjareyesp-svg/quantile-saga).

## References

- Chen, C. (2007). A Finite Smoothing Algorithm for Quantile Regression. *Journal of Computational and Graphical Statistics* 16(1), 136 to 164.
