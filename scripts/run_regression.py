"""Fit a model with crisp OLS (CMMA) and fuzzy least squares (FMMA)."""

import argparse

import pandas as pd

import _path  # noqa: F401
from fuzzy_fmma import MODEL_11, MODEL_16, MODEL_2, MODEL_3, datasets, fit_crisp, fit_fuzzy

MODELS = {
    2: (MODEL_2, datasets.load_climate),
    3: (MODEL_3, datasets.load_climate),
    11: (MODEL_11, datasets.load_solar),
    16: (MODEL_16, datasets.load_bike),
}


def run(number):
    model, load = MODELS[number]
    variables = load()
    for equation in model.equations:
        # As in the paper, the fuzzy tests use coefficients rounded to four decimals.
        for method, fit, decimals in [("CMMA", fit_crisp, None), ("FMMA", fit_fuzzy, 4)]:
            result = fit(equation, variables, decimals)
            print(f"\nModel {number}, outcome {equation.outcome}, {method}: "
                  f"R2 = {result.r2:.4f}, F({result.df_model}, {result.df_resid}) = {result.f:.2f}, "
                  f"p = {result.f_p:.3g}")
            table = pd.DataFrame(result.rows(), columns=["term", "coef", "se", "t", "p"])
            print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=int, choices=sorted(MODELS), default=16)
    run(parser.parse_args().model)
