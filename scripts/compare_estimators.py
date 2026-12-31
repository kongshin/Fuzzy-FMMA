"""Compare nine ways of estimating model 11 on the solar data (FMSE and FMAE)."""

import json

import numpy as np

from _path import ROOT
from fuzzy_fmma import MODEL_11, datasets, fit_fuzzy, fmae, fmse
from fuzzy_fmma.genetic import fit_genetic
from fuzzy_fmma.neural import OPTIMIZERS, fit_neural

EPOCHS = [200, 400, 600, 800, 1000]

variables = datasets.load_solar()
eq_m, eq_y = MODEL_11.equations
design_m, design_y = eq_m.design(variables), eq_y.design(variables)
m, y = variables["M"], variables["Y"]


def score(coef_m, coef_y):
    """Predict M first, then feed the prediction into the equation of Y."""
    coef_m, coef_y = np.round(coef_m, 4), np.round(coef_y, 4)
    chained = {**variables, "M": np.tensordot(coef_m, design_m, axes=1)}
    fitted = np.tensordot(coef_y, eq_y.design(chained), axes=1)
    return fmse(y, fitted), fmae(y, fitted)


def add(metric, method, coef_m, coef_y):
    mse, mae = score(coef_m, coef_y)
    print(f"{metric}  {method:12s} FMSE {mse:.4f}  FMAE {mae:.4f}")


add("L2", "Closed form", fit_fuzzy(eq_m, variables).coef, fit_fuzzy(eq_y, variables).coef)

for metric in ("l2", "l1"):
    add(metric.upper(), "GA", fit_genetic(design_m, m, metric),
        fit_genetic(design_y, y, metric, init_range=(1, -1)))

# The harmony search ran in a spreadsheet. Its solutions are stored, not recomputed.
stored = json.loads((ROOT / "data" / "harmony_search.json").read_text())
for metric, coef in stored.items():
    add(metric, "HS", np.array(coef["M"]), np.array(coef["Y"]))

for name in OPTIMIZERS:
    path_m = fit_neural(design_m, m, name, checkpoints=EPOCHS)
    path_y = fit_neural(design_y, y, name, checkpoints=EPOCHS)
    add("L2", name, path_m[1000], path_y[1000])
    for epoch in EPOCHS[:-1]:
        print(f"      epoch {epoch:4d}: FMSE {score(path_m[epoch], path_y[epoch])[0]:.4f}")
