"""Paths, seasons and small helpers shared by every script.

Most of the work is done on wide tables with one row per hospital (or state) and one column per week.
A week is named by its Sunday. Nothing in a column may use a later column.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
INPUTS = PROCESSED / "inputs"
FORECASTS = PROCESSED / "forecasts"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# The public hospital file comes out about three weeks late. A forecast 1, 2 or 4 weeks ahead of
# today is therefore 4, 5 or 7 weeks past the last week in the file.
STEPS = (4, 5, 7)
WEEKS_AHEAD = {4: 1, 5: 2, 7: 4}

# First and last forecast week of each season (the last week of data the forecast can see).
SEASONS = {
    "2021-22": ("2021-11-28", "2022-03-27"),
    "2022-23": ("2022-08-01", "2023-07-31"),
    "2023-24": ("2023-08-01", "2024-04-21"),
}
ROWS = ["hospital_pk", "week"]
QUANTILES = [0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975]


def wide(table, column):
    """One row per hospital, one column per week."""
    return table.pivot(index="hospital_pk", columns="week", values=column)


def long(matrices):
    """Turn {name: wide table} into one table with a row per hospital and week."""
    out = pd.concat({k: m.stack(future_stack=True) for k, m in matrices.items()}, axis=1)
    out.index.names = ROWS
    return out


def lag(m, weeks):
    return m.shift(weeks, axis=1)


def change(m, weeks):
    return m - m.shift(weeks, axis=1)


def ahead(m, weeks):
    return m.shift(-weeks, axis=1)


def rolling(m, weeks, how="mean", least=1):
    """Statistic over the last `weeks` columns, including the current one."""
    return getattr(m.T.rolling(weeks, min_periods=least), how)().T


def spread_rows(by_state, state, index):
    """Give every hospital its state's row."""
    return by_state.reindex(state).set_axis(index)


def same_for_all(values, like):
    """Give every hospital the same weekly series."""
    return pd.DataFrame(np.tile(np.asarray(values, float), (len(like), 1)), index=like.index, columns=like.columns)


def hospitals():
    return pd.read_parquet(PROCESSED / "hospitals.parquet")


def states(index):
    """State of each hospital in `index`."""
    return hospitals().set_index("hospital_pk")["state"].reindex(index).fillna("NA").astype(str).to_numpy()


def panel():
    return pd.read_parquet(PROCESSED / "panel.parquet")


def beds():
    """Cleaned bed counts as wide tables, plus the ones derived from them."""
    table = pd.read_parquet(PROCESSED / "beds.parquet")
    m = {c: wide(table, c).astype(float) for c in table.columns if c not in ROWS}
    m["resp"] = wide(panel(), "resp_patients").reindex_like(m["occ"])
    m["other_occ"] = ((m["used"] - m["resp"]) / m["beds"]).where(m["occ"].notna())
    m["p90"] = lag(m["occ"].T.rolling(52, min_periods=26).quantile(0.9).T, 1)
    return m


def save_inputs(name, matrices):
    """Write one group of model inputs."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    out = long(matrices).replace([np.inf, -np.inf], np.nan).astype("float32")
    out.reset_index().to_parquet(INPUTS / f"{name}.parquet", index=False)
    print(f"wrote {name}: {out.shape[1]} inputs, {len(out):,} hospital-weeks")


def load_inputs(name):
    return pd.read_parquet(INPUTS / f"{name}.parquet").set_index(ROWS)


GROUPS = ["own", "hub", "wastewater", "er", "trends", "epidemic", "growth_split", "flu_history", "latest",
          "projections", "bed_history"]


def model_inputs():
    """Every input side by side, one row per hospital and week."""
    x = pd.concat([load_inputs(g) for g in GROUPS], axis=1)
    names = [c for c in x if c != "epi_cross5"]
    names.insert(names.index("now_ww_st_rel"), "epi_cross5")
    return x[names]


def names_for(step, names):
    """Inputs for one forecast step. Names that end in _h4, _h5 or _h7 belong to that step only."""
    other = tuple(f"_h{s}" for s in STEPS if s != step)
    return [c for c in names if not c.endswith(other)]
