"""Forecast which hospitals are about to pass 90% full, 1, 2 and 4 weeks ahead.

A hospital counts as filling up when it is under 87% full now, hasn't been at 90% in the last four weeks, and then
spends two weeks in a row at 90% or more with at least two more patients than now.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FORECASTS, SEASONS, STEPS, WEEKS_AHEAD, ahead, beds, model_inputs, names_for, rolling

SEASON = "2023-24"
FULL = 0.90
REFIT = 4
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=6)


def outcomes(occ, used, step):
    """1 if the hospital fills up at this step, 0 if it stays under 90%. Anything in between is left out."""
    first, second = ahead(occ, step), ahead(occ, step + 1)
    watch = (occ < 0.87) & (rolling(occ, 4, "max") < FULL) & first.notna()
    more = (ahead(used, step) - used >= 2) & (ahead(used, step + 1) - used >= 2)
    fills = watch & (first >= FULL) & (second >= FULL) & more
    stays = watch & (first < FULL)
    y = pd.DataFrame(np.where(fills, 1.0, np.where(stays, 0.0, np.nan)), index=occ.index, columns=occ.columns)
    y = y.stack(future_stack=True).dropna()
    y.index.names = ["hospital_pk", "week"]
    return y


def main():
    m, x = beds(), model_inputs()
    start, end = (pd.Timestamp(d) for d in SEASONS[SEASON])
    gap = start - pd.Timedelta(weeks=12)
    out = []
    for step in STEPS:
        y = outcomes(m["occ"], m["used"], step)
        y = y[y.index.isin(x.index)]
        week = y.index.get_level_values("week")
        known = week + pd.Timedelta(weeks=step + 1)  # when the outcome is known
        # rows whose outcome falls across the season start, or the date 12 weeks before it, are left out
        keep = (known < gap) | ((week >= gap) & (known < start)) | ((week >= start) & (week <= end))
        y, week, known = y[keep], week[keep], known[keep]
        columns = names_for(step, x.columns)
        season = week[week >= start].unique().sort_values()
        for n in range(0, len(season), REFIT):
            block = season[n:n + REFIT]
            train, now = (known <= block[0]) & (week < block[0]), week.isin(block)
            x_train, x_now = x.loc[y.index[train], columns], x.loc[y.index[now], columns]
            chance = np.mean([lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(x_train, y[train])
                              .predict_proba(x_now)[:, 1] for seed in (0, 1, 2)], axis=0)
            out.append(pd.DataFrame({"weeks_ahead": WEEKS_AHEAD[step], "filled": y[now].astype("int8"),
                                     "chance": chance}).reset_index())
        print(f"{WEEKS_AHEAD[step]} weeks ahead: {int(y[week >= start].sum()):,} hospitals filled up", flush=True)
    out = pd.concat(out, ignore_index=True)
    FORECASTS.mkdir(parents=True, exist_ok=True)
    out.to_parquet(FORECASTS / "filling_up.parquet", index=False)
    print(f"wrote filling_up.parquet: {len(out):,} forecasts")


if __name__ == "__main__":
    main()
