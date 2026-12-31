"""Coefficient estimation with a single-layer network trained by gradient descent.

The endpoints l, m and r each train their own linear layer on the full batch.
The three sets of weights are then averaged into one set of coefficients, which
keeps the fuzzy prediction interpretable as a regression equation.
"""

import numpy as np
import torch

OPTIMIZERS = {
    "SGD": lambda p: torch.optim.SGD(p, lr=0.01),
    "Momentum": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    "Adagrad": lambda p: torch.optim.Adagrad(p, lr=0.01),
    "Adam": lambda p: torch.optim.Adam(p, lr=0.01),
}


def _train_endpoint(x, y, optimizer, epochs, checkpoints):
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    weight = torch.zeros((x.shape[1], 1), requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    step = OPTIMIZERS[optimizer]([weight, bias])

    history = {}
    for epoch in range(epochs + 1):
        loss = torch.mean((x @ weight + bias - y[:, None]) ** 2)
        step.zero_grad()
        loss.backward()
        step.step()
        if epoch in checkpoints:
            history[epoch] = torch.cat([bias, weight[:, 0]]).detach().numpy().copy()
    return history


def fit_neural(design, outcome, optimizer="Adam", epochs=1000, checkpoints=None):
    """Return {epoch: coefficients}. The intercept in design[0] becomes the bias."""
    checkpoints = set(checkpoints or [epochs])
    runs = [
        _train_endpoint(design[1:, :, k].T, outcome[:, k], optimizer, epochs, checkpoints)
        for k in range(3)
    ]
    return {e: np.mean([run[e] for run in runs], axis=0) for e in sorted(checkpoints)}
