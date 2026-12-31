# Data

| File | Used for | In this repository | Source |
|---|---|---|---|
| `bike_raw.csv`, `bike.csv` | Model 16 | Yes | [Bike users predict](https://www.kaggle.com/datasets/kukuroo3/bike-users-predict) (CC0), a split of [Bike Sharing in Washington D.C.](https://www.kaggle.com/datasets/marklvl/bike-sharing-dataset) |
| `solar.csv` | Model 11 | No, build it | [Solar panel output](https://www.kaggle.com/datasets/fvcoppen/solarpanelspower) and [weather in Antwerp](https://www.kaggle.com/datasets/ramima/weather-dataset-in-antwerp-belgium) |
| `glbwarm.csv` | Models 2 and 3 | No | Example data of Hayes (2018), from [afhayes.com](https://www.afhayes.com/introduction-to-mediation-moderation-and-conditional-process-analysis.html) |

The solar and climate files carry no licence that allows redistribution, so you need to download them yourself.

## Building `solar.csv`

1. Download `PV_Elec_Gas2.csv` and `weather_in_Antwerp.csv` from the two Kaggle pages above and put them in this folder.
2. Run `python scripts/prepare_data.py solar`.

The script turns the cumulative meter readings into daily production, averages the half-hourly weather by day, fills 21 missing values with cubic interpolation, and min-max scales the result. It keeps 1,332 days from January 2016 to November 2019. The sky status at 15:20 becomes a cloudiness score from 1 (clear) to 8 (overcast).

`harmony_search.json` holds the coefficients found by the harmony search for model 11.

## Columns

| Variable | `bike.csv` | `solar.csv` | `glbwarm.csv` |
|---|---|---|---|
| X | `hr`, hour of day | `temp` | `negemot`, negative emotions (1 to 6) |
| M | `temp` | `humidity` | |
| Y | `cnt`, rentals | `day_power`, solar output | `govact`, support for government action (1 to 7) |
| W | `weathersit` (1 to 4) | `sky_cover` (1 to 8) | `sex` |
| Z | `hum`, humidity | `wind` | `age` |

Bike data citation: Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*. https://doi.org/10.1007/s13748-013-0040-3
