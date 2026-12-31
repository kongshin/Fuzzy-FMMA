"""Triangular fuzzy numbers.

A fuzzy variable with n observations is an (n, 3) array whose columns hold the
left endpoint, the mode and the right endpoint (l, m, r). Sums and products of
fuzzy variables are taken endpoint by endpoint, so plain NumPy operators work.
"""

import numpy as np


def crisp(values):
    """Embed exact values as degenerate fuzzy numbers with l = m = r."""
    values = np.asarray(values, dtype=float)
    return np.column_stack([values, values, values])


def from_rating(values, low=None, high=None, spread=1.0):
    """Fuzzify answers on an ordinal scale.

    A rating x becomes (x - spread, x, x + spread). Endpoints that fall outside
    the scale [low, high] are clipped to it.
    """
    values = np.asarray(values, dtype=float)
    fuzzy = np.column_stack([values - spread, values, values + spread])
    if low is not None or high is not None:
        fuzzy = np.clip(fuzzy, low, high)
    return fuzzy


def from_sequence(values):
    """Fuzzify a time series by its local variation.

    The spread at time i is |x[i+1] - x[i]| / 2. The last observation has no
    successor, so it reuses the spread of the one before it.
    """
    values = np.asarray(values, dtype=float)
    spread = np.abs(np.diff(values)) / 2
    spread = np.append(spread, spread[-1])
    return np.column_stack([values - spread, values, values + spread])
