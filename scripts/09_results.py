"""Score every forecast, write the results tables and draw the map."""
import re
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FIGURES, FORECASTS, QUANTILES, RAW, RESULTS, ROWS, beds, hospitals, rolling

KEY = ROWS + ["weeks_ahead"]
COLUMNS = [f"q{v}" for v in QUANTILES]


def flag(d, score):
    """The 10% of hospitals with the highest score each week."""
    week = d.groupby(["weeks_ahead", "week"])[score]
    return week.rank(ascending=False, method="first") <= np.maximum(1, np.round(0.10 * week.transform("size")))


def caught(d, score):
    """Share of the hospitals that filled up that were on the list, by weeks ahead."""
    return d[flag(d, score)].groupby("weeks_ahead")["filled"].sum() / d.groupby("weeks_ahead")["filled"].sum()


def interval_score(d, size):
    """Weighted interval score over the 10% to 90% levels, divided by the hospital's usual patient count."""
    levels, q, y = np.array(QUANTILES[2:11]), d[COLUMNS[2:11]].to_numpy(float), d["actual"].to_numpy(float)[:, None]
    return (((y < q) - levels) * (q - y)).sum(axis=1) / 4.5 / size


def filling_up():
    d = pd.read_parquet(FORECASTS / "filling_up.parquet")
    d = d.merge(pd.read_parquet(FORECASTS / "filling_up_simple.parquet"), on=KEY)
    names = {"chance": "This model", "closest": "Closest to full right now"}
    t = pd.DataFrame({name: caught(d, c) for c, name in names.items()}).T
    t.columns = [f"{w}_weeks_ahead" for w in t.columns]
    return t.assign(average=t.mean(axis=1)).rename_axis("method")


def patients():
    ours = pd.read_parquet(FORECASTS / "patients.parquet")
    usual = rolling(beds()["used"], 52, "mean", 26).stack(future_stack=True)
    size = np.maximum(usual.reindex(pd.MultiIndex.from_frame(ours[ROWS])).to_numpy(), 1)
    simple = ours[KEY].merge(pd.read_parquet(FORECASTS / "patients_simple.parquet"), on=KEY, how="left")
    miss, score = {}, {}
    for name, file in (("This model", None), ("Google TimesFM 2.5", "google"), ("Amazon Chronos-2", "amazon")):
        d = ours
        if file:
            d = ours[KEY + ["actual"]].merge(pd.read_parquet(FORECASTS / f"patients_{file}.parquet"), on=KEY, how="left")
        miss[name] = (d["q0.5"] - ours["actual"]).abs().groupby(ours["weeks_ahead"]).mean()
        score[name] = pd.Series(interval_score(d, size)).groupby(ours["weeks_ahead"]).mean().mean()
    for name, c in (("Average of now, 8 weeks and 26 weeks", "average"), ("No change", "no_change")):
        miss[name] = (simple[c] - ours["actual"]).abs().groupby(ours["weeks_ahead"]).mean()
    t = pd.DataFrame(miss).T
    t.columns = [f"{w}_weeks_ahead" for w in t.columns]
    return t.assign(average=t.mean(axis=1), interval_score=pd.Series(score)).rename_axis("method")


def state_lines():
    """State borders from the Census Bureau, as lists of longitude and latitude."""
    with zipfile.ZipFile(RAW / "states.zip") as z:
        text = z.read(next(n for n in z.namelist() if n.endswith(".kml"))).decode()
    for line in re.findall(r"<coordinates>(.*?)</coordinates>", text, re.S):
        yield np.array([p.split(",")[:2] for p in line.split()], float)


def flat(lon, lat):
    """Albers equal-area projection for the lower 48 states."""
    lon, lat, a, b = np.radians(lon), np.radians(lat), np.radians(29.5), np.radians(45.5)
    n = (np.sin(a) + np.sin(b)) / 2
    c = np.cos(a) ** 2 + 2 * n * np.sin(a)
    r = np.sqrt(c - 2 * n * np.sin(lat)) / n
    angle = n * (lon - np.radians(-96))
    return r * np.sin(angle), -r * np.cos(angle)


def draw_map():
    """The model's list and the hospitals that filled up, for the week in which the most did."""
    d = pd.read_parquet(FORECASTS / "filling_up.parquet")
    d["flagged"] = flag(d, "chance")
    weeks_ahead, week = d.groupby(["weeks_ahead", "week"])["filled"].sum().idxmax()
    d = d[(d["weeks_ahead"] == weeks_ahead) & (d["week"] == week)].set_index("hospital_pk")
    place = hospitals().set_index("hospital_pk")["geocoded_hospital_address"]
    place = place.str.extract(r"POINT \((\S+) (\S+)\)").astype(float).dropna()
    place = place[place[0].between(-125, -66) & place[1].between(24, 50)]
    x, y = (pd.Series(v, index=place.index) for v in flat(place[0], place[1]))
    filled, flagged = (d.index[d[c] == 1].intersection(place.index) for c in ("filled", "flagged"))

    fig, ax = plt.subplots(figsize=(9, 6))
    for line in state_lines():
        if line[:, 0].min() > -125 and line[:, 0].max() < -66 and line[:, 1].min() > 24:
            ax.plot(*flat(line[:, 0], line[:, 1]), color="#d9d8d2", lw=0.7, zorder=1)
    caught, missed, extra = filled.intersection(flagged), filled.difference(flagged), flagged.difference(filled)
    rest = place.index.difference(filled.union(flagged))
    ax.scatter(x[rest], y[rest], s=4, color="#c3c2b7", lw=0, zorder=2, label="Other hospitals")
    ax.scatter(x[extra], y[extra], s=24, color="#9ec5f4", ec="white", lw=0.4, zorder=3, label="On the list, didn't fill up")
    ax.scatter(x[missed], y[missed], s=34, color="white", ec="#2a78d6", lw=1.3, zorder=4, label="Filled up, not on the list")
    ax.scatter(x[caught], y[caught], s=52, color="#2a78d6", ec="white", lw=0.8, zorder=5, label="Filled up, on the list")
    order = [3, 2, 1, 0]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, 0.04),
              ncol=4, frameon=False, fontsize=9.5, labelcolor="#52514e", handletextpad=0.2, columnspacing=1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(FIGURES / "map.png", dpi=220, bbox_inches="tight", facecolor="white")
    print(f"map: {weeks_ahead} weeks ahead from {week.date()}, {int(d['flagged'].sum())} on the list, "
          f"{int(d['filled'].sum())} filled up, {int((d['flagged'] & (d['filled'] == 1)).sum())} caught")


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    full, count = filling_up(), patients()
    full.round(3).to_csv(RESULTS / "filling_up.csv")
    count.round(4).to_csv(RESULTS / "patients.csv")
    print(full.round(3).to_string(), "\n", count.round(4).to_string())

    draw_map()


if __name__ == "__main__":
    main()
