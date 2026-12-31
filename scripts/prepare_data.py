"""Build data/bike.csv and data/solar.csv from the raw Kaggle files."""

import argparse

import pandas as pd

from _path import ROOT
from fuzzy_fmma.datasets import prepare_bike, prepare_solar

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=["bike", "solar"])
args = parser.parse_args()
data = ROOT / "data"

if args.dataset == "bike":
    table = prepare_bike(pd.read_csv(data / "bike_raw.csv"))
else:
    weather = pd.read_csv(data / "weather_in_Antwerp.csv", sep=";")
    power = pd.read_csv(data / "PV_Elec_Gas2.csv")
    table = prepare_solar(weather, power)

table.to_csv(data / f"{args.dataset}.csv", index=False)
print(f"data/{args.dataset}.csv: {len(table)} rows")
