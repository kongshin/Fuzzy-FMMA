"""Coefficient search with a genetic algorithm (PyGAD).

metric="l2" minimises the fuzzy least squares objective. metric="l1" minimises
the fuzzy least absolute deviation (FLAD) objective, which has no closed form.
"""

import warnings

import numpy as np

SETTINGS = {
    "l2": {"sol_per_pop": 100, "num_generations": 100},
    "l1": {"sol_per_pop": 200, "num_generations": 200},
}


def fit_genetic(design, outcome, metric="l2", seed=18, init_range=(-1, 1)):
    import pygad

    def objective(coef):
        residual = outcome - np.tensordot(coef, design, axes=1)
        return (residual ** 2).sum() if metric == "l2" else np.abs(residual).sum()

    def fitness(ga, solution, index):
        return 1 / objective(solution)

    with warnings.catch_warnings():
        # 5 % of eight genes rounds to zero; PyGAD then mutates one gene and warns.
        warnings.simplefilter("ignore")
        search = pygad.GA(
            fitness_func=fitness,
            num_genes=design.shape[0],
            gene_type=float,
            init_range_low=init_range[0],
            init_range_high=init_range[1],
            num_parents_mating=5,
            parent_selection_type="rws",
            keep_parents=3,
            crossover_type="single_point",
            mutation_type="random",
            mutation_percent_genes=5,
            random_seed=seed,
            **SETTINGS[metric],
        )
        search.run()
    return search.best_solution()[0]
