"""Accuracy measures for fuzzy predictions."""

import numpy as np


def fmse(actual, predicted):
    """Fuzzy mean squared error: endpoint-wise squared error, averaged over n."""
    return ((actual - predicted) ** 2).sum() / len(actual)


def fmae(actual, predicted):
    """Fuzzy mean absolute error: endpoint-wise absolute error, averaged over n."""
    return np.abs(actual - predicted).sum() / len(actual)
