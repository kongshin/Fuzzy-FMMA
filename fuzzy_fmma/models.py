"""Regression equations of the four conditional process models.

The model numbers follow the PROCESS templates of Hayes (2018):

    2   two moderators act on X -> Y independently (additive moderation)
    3   W moderates X -> Y and Z moderates W (moderated moderation)
    16  two moderators act on M -> Y (partial moderated mediation)
    11  W and Z jointly moderate X -> M (moderated moderated mediation)

A term such as "XWZ" is the product of the variables X, W and Z.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Equation:
    outcome: str
    terms: tuple

    @property
    def names(self):
        return ("const",) + self.terms

    def design(self, variables):
        """Return the design array of shape (p, n, 3), intercept first.

        Crisp input of shape (n,) gives an array of shape (p, n).
        """
        columns = [np.ones_like(variables[self.outcome], dtype=float)]
        for term in self.terms:
            product = np.ones_like(columns[0])
            for name in term:
                product = product * variables[name]
            columns.append(product)
        return np.stack(columns)


@dataclass(frozen=True)
class Model:
    number: int
    title: str
    equations: tuple


MODEL_2 = Model(2, "Multiple additive moderation", (
    Equation("Y", ("X", "W", "Z", "XW", "XZ")),
))
MODEL_3 = Model(3, "Moderated moderation", (
    Equation("Y", ("X", "W", "Z", "XW", "XZ", "WZ", "XWZ")),
))
MODEL_16 = Model(16, "Partial moderated mediation", (
    Equation("M", ("X",)),
    Equation("Y", ("X", "M", "W", "Z", "MW", "MZ")),
))
MODEL_11 = Model(11, "Moderated moderated mediation", (
    Equation("M", ("X", "W", "Z", "XW", "XZ", "WZ", "XWZ")),
    Equation("Y", ("X", "M")),
))
