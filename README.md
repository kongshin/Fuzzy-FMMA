# Fuzzy Multiple Moderation and Moderated-Mediation Analysis

[![Paper](https://img.shields.io/badge/Paper-IJFS%202026-0072B2)](https://doi.org/10.1007/s40815-025-02145-3)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-2E7D32)](LICENSE)

Code for **[Fuzzy Multiple Moderation and Moderated-Mediation Analysis Based on L1 and L2 Metrics with Evolutionary Algorithms and Neural-Networks](https://doi.org/10.1007/s40815-025-02145-3)**<br>
Kyung Jin Shin, Beom Seok Kim, Zong Woo Geem, Geon Hee Lee, Sung Wook Baik, Jin Hee Yoon<br>
*International Journal of Fuzzy Systems*, 28(8), 3403–3429, 2026

![Fuzzified temperature series, path diagram of the bike model, and its conditional indirect effects under the crisp (CMMA) and fuzzy (FMMA) analysis](assets/overview.png)

Moderation and mediation models explain when and through what an effect happens. They usually treat every measurement as exact, although a survey answer of "4" or an hourly temperature is only approximately that number. This work replaces such values with triangular fuzzy numbers *(l, m, r)* and extends the analysis to models with **two moderators**. The crisp analysis is called CMMA and the fuzzy one FMMA.

## Models

| Model 2: additive moderation | Model 3: moderated moderation |
|:---:|:---:|
| ![Path diagram of model 2: sex and age each moderate the effect of emotions on support](assets/model_2.png) | ![Path diagram of model 3: age moderates the moderating effect of sex](assets/model_3.png) |
| **Climate survey (n = 815).** Emotions → support for policy, moderated by sex and age | **Climate survey (n = 815).** Same path, with age moderating the effect of sex |

| Model 16: partial moderated mediation | Model 11: moderated moderated mediation |
|:---:|:---:|
| ![Path diagram of model 16: weather and humidity moderate the path from temperature to rentals](assets/model_16.png) | ![Path diagram of model 11: sky cover moderates the path from temperature to humidity, and wind moderates sky cover](assets/model_11.png) |
| **Bike sharing (n = 10,948).** Hour → temperature → rentals, moderated by weather and humidity | **Solar power (n = 1,332).** Temperature → humidity → output, moderated by sky cover and wind |

## Estimators

- **Closed form.** Fuzzy least squares under the L2 metric, with fuzzy *t*-tests, *F*-test and *R*².
- **Genetic algorithm.** Works for L2 and for L1 (least absolute deviation), which has no closed form.
- **Harmony search.** Also L1 and L2. The search was run in a spreadsheet, so its solutions are stored in [`data/harmony_search.json`](data/harmony_search.json).
- **Neural network.** One linear layer per endpoint, trained with SGD, Momentum, Adagrad or Adam.

## Quick start

```bash
git clone https://github.com/kongshin/Fuzzy-FMMA.git
cd Fuzzy-FMMA
pip install -r requirements.txt

python scripts/run_regression.py --model 16   # the bike data is included
```

Use it on your own data:

```python
from fuzzy_fmma import MODEL_16, crisp, fit_fuzzy, from_rating, from_sequence

variables = {
    "X": crisp(df["hour"]),               # exact values
    "M": from_sequence(df["temp"]),       # time series: spread = |x[i+1] - x[i]| / 2
    "Y": crisp(df["rentals"]),
    "W": from_rating(df["weather"], 1, 4),  # ordinal scale from 1 to 4: spread = 1
    "Z": from_sequence(df["humidity"]),
}
for equation in MODEL_16.equations:
    fit = fit_fuzzy(equation, variables)
    print(fit.names, fit.coef, fit.p, fit.r2)
```

The solar and climate data cannot be redistributed. [`data/README.md`](data/README.md) explains how to get them. After that:

```bash
python scripts/prepare_data.py solar
python scripts/run_regression.py --model 11
python scripts/compare_estimators.py      # all estimators, about 40 s on a CPU
```

## Results

**Crisp and fuzzy analysis disagree on the solar data (model 11).** The coefficient of sky cover on humidity is −0.0035 in CMMA and 0.0116 in FMMA, so the sign changes. The indirect effect of temperature on power also reacts less to sky cover and wind in FMMA.

![Conditional indirect effects of temperature on solar power at three levels of sky cover, for CMMA and FMMA](assets/conditional_effects.png)

**Model fit**

| Model | R² (CMMA) | Fuzzy R² (FMMA) | F (CMMA) | Fuzzy F (FMMA) |
|---|---|---|---|---|
| 2, climate | 0.368 | 0.460 | 94.40 | 138.78 |
| 3, climate | 0.372 | 0.462 | 68.11 | 98.96 |
| 11, solar | 0.662 | 0.645 | 1299.55 | 1206.08 |
| 16, bike | 0.332 | 0.331 | 906.95 | 902.22 |

**Estimators on the solar data (Table 5 of the paper).** Lower is better.

| Metric | Method | FMSE | FMAE |
|---|---|---|---|
| L2 | Closed form | **0.098** | **0.437** |
| L2 | Genetic algorithm | 0.107 | 0.456 |
| L2 | Harmony search | **0.098** | 0.438 |
| L2 | Neural network, SGD | 0.106 | 0.465 |
| L2 | Neural network, Momentum | **0.098** | 0.438 |
| L2 | Neural network, Adagrad | 0.122 | 0.509 |
| L2 | Neural network, Adam | **0.098** | 0.438 |
| L1 | Genetic algorithm | 0.121 | 0.492 |
| L1 | Harmony search | **0.098** | **0.433** |

![FMSE and FMAE of every estimator, and FMSE of the neural estimators over 1,000 epochs](assets/estimators.png)

## Repository

```text
fuzzy_fmma/         the package
  fuzzy.py            triangular fuzzy numbers
  models.py           equations of models 2, 3, 11 and 16
  least_squares.py    closed-form estimation and inference
  genetic.py          genetic algorithm (L1, L2)
  neural.py           gradient-based estimation
  datasets.py         loading, preprocessing, fuzzification
scripts/            command-line entry points
r/                  crisp baseline with the PROCESS macro
data/               bike data, harmony search solutions, download notes
```

## Citation

```bibtex
@article{shin2026fuzzy,
  title   = {Fuzzy Multiple Moderation and Moderated-Mediation Analysis Based on L1 and L2 Metrics
             with Evolutionary Algorithms and Neural-Networks},
  author  = {Shin, Kyung Jin and Kim, Beom Seok and Geem, Zong Woo and Lee, Geon Hee
             and Baik, Sung Wook and Yoon, Jin Hee},
  journal = {International Journal of Fuzzy Systems},
  volume  = {28},
  number  = {8},
  pages   = {3403--3429},
  year    = {2026},
  doi     = {10.1007/s40815-025-02145-3}
}
```

The model numbers follow the PROCESS templates in Hayes, A. F. (2018), *Introduction to Mediation, Moderation, and Conditional Process Analysis*.

## License

The code is released under the [MIT License](LICENSE). The files in [`data/`](data/README.md) keep the terms of their sources.
