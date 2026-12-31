"""Load each data set and fuzzify it the way the paper does."""

from pathlib import Path

import numpy as np
import pandas as pd

from .fuzzy import crisp, from_rating, from_sequence

DATA = Path(__file__).resolve().parents[1] / "data"


def load_bike(path=DATA / "bike.csv"):
    """Model 16. Hour -> temperature -> rentals, moderated by weather and humidity."""
    df = pd.read_csv(path)
    return {
        "X": crisp(df["hr"]),
        "M": from_sequence(df["temp"]),
        "Y": crisp(df["cnt"]),
        "W": from_rating(df["weathersit"], 1, 4),
        "Z": from_sequence(df["hum"]),
    }


def load_solar(path=DATA / "solar.csv"):
    """Model 11. Temperature -> humidity -> solar power, moderated by sky cover and wind."""
    df = pd.read_csv(path)
    return {
        "X": from_sequence(df["temp"]),
        "M": from_sequence(df["humidity"]),
        "Y": crisp(df["day_power"]),
        "W": from_rating(df["sky_cover"], 1, 8),
        "Z": from_sequence(df["wind"]),
    }


def load_climate(path=DATA / "glbwarm.csv"):
    """Models 2 and 3. Negative emotions -> support for government action.

    The outcome keeps its full spread at the ends of the 1-7 scale, as in the
    analysis behind the published estimates.
    """
    df = pd.read_csv(path)
    return {
        "X": from_rating(df["negemot"], 1, 6),
        "Y": from_rating(df["govact"]),
        "W": crisp(df["sex"]),
        "Z": crisp(df["age"]),
    }


def prepare_bike(raw):
    """Sort the hourly records in time and min-max scale the rental count."""
    df = raw.iloc[:, 1:].copy()
    df["cnt"] = (df["cnt"] - df["cnt"].min()) / (df["cnt"].max() - df["cnt"].min())
    return df.sort_values(["dteday", "hr"])


# Cloudiness from clear (1) to overcast (8).
SKY_COVER = {
    "Clear": 1, "Sunny": 2, "Partly sunny": 3, "Passing clouds": 4,
    "Scattered clouds": 5, "Broken clouds": 6, "Fog": 7, "Ice fog": 7,
    "Haze": 7, "Overcast": 8,
}


def _number(series, unit):
    return pd.to_numeric(series.replace({"No wind": "0"}).str.replace(unit, "", regex=False).str.strip())


def _sky_status(text):
    """'Sprinkles. Broken clouds.' -> 'Broken clouds'. Rain and snow are dropped."""
    parts = text.split(".")
    if len(parts) > 2:
        return parts[1].strip()
    return parts[0].strip()


def prepare_solar(weather, power):
    """Merge half-hourly Antwerp weather with daily solar output, 2016-2019."""
    power = power.rename(columns={power.columns[0]: "date"})
    power["date"] = pd.to_datetime(power["date"])
    cumulative = power.set_index("date")["cum_power"]
    # A meter reading is taken in the morning, so it belongs to the day before.
    produced = cumulative.shift(-1, freq="D")
    day_power = (produced - produced.shift(1, freq="D")).reindex(produced.index)

    w = pd.DataFrame({
        "temp": _number(weather["temp"], "°C"),
        "wind": _number(weather["wind"], "km/h"),
        "humidity": _number(weather["humidity"], "%"),
        "barometer": _number(weather["barometer"], "mbar"),
        "weather": weather["weather"],
        "clock": weather["clock"],
        "day": pd.to_datetime(weather[["year", "month", "day"]]),
    })
    # A new day starts at the 00:20 record.
    w["block"] = (w["clock"] == "00:20").cumsum()
    groups = w.groupby("block")
    numeric = ["temp", "wind", "humidity", "barometer"]
    # A missing reading makes the daily mean missing. It is interpolated below.
    daily = groups[numeric].agg(lambda s: s.sum(skipna=False) / len(s))
    daily["date"] = groups["day"].last()
    # Panels produce most in the afternoon, so 15:20 stands for the day's sky.
    noon = w[w["clock"] == "15:20"].groupby("block")["weather"].last()
    daily["weather"] = noon.reindex(daily.index).ffill()

    df = daily.set_index("date").join(day_power.rename("day_power"), how="inner")
    df = df.loc["2016-01-01":"2019-11-19"]
    df["weather"] = df["weather"].map(_sky_status)
    columns = numeric + ["day_power"]
    # Cubic interpolation over calendar time, since some days have no record.
    df[columns] = df[columns].interpolate("cubic")

    out = (df[columns] - df[columns].min()) / (df[columns].max() - df[columns].min())
    out["sky_cover"] = df["weather"].map(SKY_COVER)
    return out
