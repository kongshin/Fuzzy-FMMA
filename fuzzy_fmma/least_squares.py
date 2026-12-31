"""Fuzzy least squares estimation (FLSE) and its inference.

Under the L2 metric the squared distance between two triangular fuzzy numbers is
the sum of squared differences of their endpoints. Minimising the total squared
distance gives normal equations with a closed-form solution, exactly as in
ordinary least squares, but with inner products taken over (l, m, r).
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class FuzzyFit:
    names: tuple
    coef: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    r2: float
    f: float
    f_p: float
    mse: float
    df_model: int
    df_resid: int

    def rows(self):
        for row in zip(self.names, self.coef, self.se, self.t, self.p):
            yield row


def solve(design, outcome):
    """Closed-form L2 estimate. Works for crisp (p, n) and fuzzy (p, n, 3) input."""
    p = design.shape[0]
    flat = design.reshape(p, -1)
    gram = flat @ flat.T
    return np.linalg.inv(gram) @ (flat @ outcome.reshape(-1)), gram


def predict(design, coef):
    return np.tensordot(coef, design, axes=1)


def _infer(names, design, outcome, decimals):
    coef, gram = solve(design, outcome)
    if decimals is not None:
        coef = np.round(coef, decimals)
    n, p = outcome.shape[0], design.shape[0]
    df_model, df_resid = p - 1, n - p

    fitted = predict(design, coef)
    centre = outcome.mean()
    sse = ((outcome - fitted) ** 2).sum()
    ssr = ((fitted - centre) ** 2).sum()
    sst = ((outcome - centre) ** 2).sum()

    mse = sse / df_resid
    se = np.sqrt(np.diag(np.linalg.inv(gram)) * mse)
    t = coef / se
    f = (ssr / df_model) / mse
    return FuzzyFit(
        names=names, coef=coef, se=se, t=t, p=2 * stats.t.sf(np.abs(t), df_resid),
        r2=1 - sse / sst, f=f, f_p=stats.f.sf(f, df_model, df_resid),
        mse=mse, df_model=df_model, df_resid=df_resid,
    )


def fit_fuzzy(equation, variables, decimals=None):
    """Fit one equation to fuzzy variables of shape (n, 3).

    decimals rounds the coefficients before the test statistics are computed.
    The numbers in the paper were produced with decimals=4.
    """
    return _infer(equation.names, equation.design(variables),
                  variables[equation.outcome], decimals)


def fit_crisp(equation, variables, decimals=None):
    """Ordinary least squares on the modes of the same variables."""
    modes = {k: v[:, 1] if v.ndim == 2 else v for k, v in variables.items()}
    return _infer(equation.names, equation.design(modes),
                  modes[equation.outcome], decimals)
