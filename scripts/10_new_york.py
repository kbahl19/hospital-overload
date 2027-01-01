"""Forecast which New York hospitals are about to pass 90% full, from the state's own daily bed reports.

The model is trained only on the federal hospital file, which ends in April 2024 and covers hospitals in every state,
New York included. It is then run on the bed counts that hospitals report to New York State every day, from the week
of April 28, 2024 on. It uses only inputs that both files have.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FORECASTS, RAW, RESULTS, STEPS, WEEKS_AHEAD, ahead, beds, change, lag, rolling, states

FULL = 0.90
TRAIN_END = pd.Timestamp("2024-04-21")
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=8)
COLUMNS = {"acute_beds": "total_staffed_acute_care", "acute_used": "total_staffed_acute_care_1",
           "icu_beds": "total_staffed_icu_beds_1", "icu_used": "total_staffed_icu_beds_3"}


def weekly_reports():
    """Mean of each week's daily reports, one wide table per column, and the number of reports."""
    d = pd.read_csv(RAW / "ny" / "herds.csv", dtype={"facility_pfi": str},
                    usecols=["as_of_date", "facility_pfi", *COLUMNS.values()])
    day = pd.to_datetime(d["as_of_date"])
    d = d.rename(columns={v: k for k, v in COLUMNS.items()})
    d[list(COLUMNS)] = d[list(COLUMNS)].apply(pd.to_numeric, errors="coerce")
    d["week"] = day - pd.to_timedelta((day.dt.day_of_week + 1) % 7, unit="D")
    g = d.groupby(["facility_pfi", "week"])
    table = g[list(COLUMNS)].mean().assign(reports=g.size())
    weeks = pd.date_range(d["week"].min(), d["week"].max(), freq="7D", name="week")
    return {c: table[c].unstack("week").reindex(columns=weeks) for c in table}


def share_full(used, staffed, reports):
    """Share of beds in use, without weeks that have under three reports or a sudden jump in staffed beds."""
    usual = staffed.T.rolling(6, min_periods=3).median().shift(-1).T
    ok = (staffed > 0) & (reports >= 3) & (staffed / usual >= 0.67) & (staffed / usual <= 1.5)
    share = (used / staffed).where(ok)
    return share.where(share <= 1.25)


def new_york_beds():
    """New York's reports in the same form as the federal bed tables."""
    r = weekly_reports()
    reports = r["reports"].fillna(0)
    # acute plus ICU beds: closer to the federal counts for the same hospitals than acute beds alone
    staffed = (r["acute_beds"] + r["icu_beds"].fillna(0)).where(r["acute_beds"].notna())
    used = (r["acute_used"] + r["icu_used"].fillna(0)).where(r["acute_used"].notna())
    occ = share_full(used, staffed, reports)
    usual = lambda m: rolling(m, 8, "median")
    m = {"occ": occ, "used": used.where(occ.notna()), "beds": staffed, "usual_beds": usual(staffed),
         "icu_occ": share_full(r["icu_used"], r["icu_beds"], reports), "icu_beds": r["icu_beds"],
         "usual_icu_beds": usual(r["icu_beds"])}
    size = staffed.where(occ.notna()).loc[:, :TRAIN_END].median(axis=1)
    return {k: v[size >= 20] for k, v in m.items()}


def bed_inputs(m, state):
    """Each hospital's recent, usual and year-ago fullness, and its state's. Only weeks up to the current one."""
    occ, icu, staffed = m["occ"], m["icu_occ"], m["beds"]
    at90, at85 = ((occ >= v).astype(float).where(occ.notna()) for v in (FULL, 0.85))
    year = lambda q: lag(occ.T.rolling(52, min_periods=26).quantile(q).T, 1)
    p90 = year(0.9)
    x = {"occ": occ, **{f"occ_d{w}": change(occ, w) for w in (1, 2, 4, 8)}, "occ_m4": rolling(occ, 4),
         "occ_max8": rolling(occ, 8, "max"), "occ_sd8": rolling(occ, 8, "std", 4), "occ_m26": rolling(occ, 26, "mean", 8),
         "p90": p90, "p50": year(0.5), "occ_mp90": occ - p90, "frac90_52": rolling(at90, 52, "mean", 8),
         "frac90_all": at90.T.expanding(min_periods=8).mean().T, "frac85_52": rolling(at85, 52, "mean", 8),
         "ly_occ": lag(occ, 52)}
    for h in STEPS:
        x[f"ly_dH{h}"] = lag(occ, 52 - h) - lag(occ, 52)
        x[f"ly2_dH{h}"] = lag(occ, 104 - h) - lag(occ, 104)
    x |= {"used": m["used"], "beds": staffed, "beds_r4": staffed / lag(staffed, 4),
          "beds_r26": staffed / rolling(staffed, 26, "median"),
          "logbeds": np.log(m["usual_beds"].where(m["usual_beds"] > 0)), "icu": icu, "icu_d1": change(icu, 1),
          "icu_d4": change(icu, 4),
          "icu_frac90_52": rolling((icu >= FULL).astype(float).where(icu.notna()), 52, "mean", 8),
          "icu_beds": m["usual_icu_beds"]}

    total = lambda table: table.groupby(state).sum(min_count=1)
    icu_staffed = m["icu_beds"].where(icu.notna())
    st_occ = total(m["used"].where(occ.notna())) / total(staffed.where(occ.notna()))
    st_icu, st_90 = total(icu * icu_staffed) / total(icu_staffed), at90.groupby(state).mean()
    by_state = {"st_occ": st_occ, "st_occ_d1": change(st_occ, 1), "st_occ_d4": change(st_occ, 4), "st_frac90": st_90,
                "st_frac90_d4": change(st_90, 4), "st_icu": st_icu, "st_icu_d4": change(st_icu, 4),
                **{f"st_ly_dH{h}": lag(st_occ, 52 - h) - lag(st_occ, 52) for h in STEPS}}
    x |= {k: v.reindex(state).set_axis(occ.index) for k, v in by_state.items()}
    x["rel_st"] = occ - x["st_occ"]
    week = pd.DatetimeIndex(occ.columns).isocalendar().week.to_numpy().astype(float)
    x["woy"] = pd.DataFrame(np.tile(week, (len(occ), 1)), index=occ.index, columns=occ.columns)
    x = pd.concat({k: v.stack(future_stack=True) for k, v in x.items()}, axis=1).astype("float32")
    return x.replace([np.inf, -np.inf], np.nan)


def outcomes(occ, used, step):
    """1 if the hospital fills up at this step, 0 if it stays under 90%. Anything in between is left out."""
    first, second = ahead(occ, step), ahead(occ, step + 1)
    watch = (occ < 0.87) & (rolling(occ, 4, "max") < FULL) & first.notna()
    more = (ahead(used, step) - used >= 2) & (ahead(used, step + 1) - used >= 2)
    fills = watch & (first >= FULL) & (second >= FULL) & more
    stays = watch & (first < FULL)
    y = pd.DataFrame(np.where(fills, 1.0, np.where(stays, 0.0, np.nan)), index=occ.index, columns=occ.columns)
    return y.stack(future_stack=True).dropna()


def caught(d):
    """Share of the hospitals that filled up that were in the top 10% of the week's list, by weeks ahead."""
    g = d.groupby(["weeks_ahead", "week"])["chance"]
    flagged = g.rank(ascending=False, method="first") <= np.maximum(1, np.round(0.10 * g.transform("size")))
    return d[flagged].groupby("weeks_ahead")["filled"].sum() / d.groupby("weeks_ahead")["filled"].sum()


def main():
    us, ny = beds(), new_york_beds()
    x_us = bed_inputs(us, states(us["occ"].index))
    x_ny = bed_inputs(ny, np.full(len(ny["occ"]), "NY"))
    out = []
    for step in STEPS:
        y = outcomes(us["occ"], us["used"], step)
        y = y[y.index.get_level_values(1) + pd.Timedelta(weeks=step + 1) <= TRAIN_END].astype(int)
        now = outcomes(ny["occ"], ny["used"], step)
        now = now[now.index.get_level_values(1) > TRAIN_END].rename_axis(["facility_pfi", "week"])
        x_train, x_now = x_us.reindex(y.index), x_ny.reindex(now.index)
        chance = np.mean([lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(x_train, y)
                          .predict_proba(x_now)[:, 1] for seed in (0, 1, 2)], axis=0)
        out.append(pd.DataFrame({"weeks_ahead": WEEKS_AHEAD[step], "filled": now.astype("int8"),
                                 "chance": chance}).reset_index())
        print(f"{WEEKS_AHEAD[step]} weeks ahead: {len(now):,} forecasts, {int(now.sum())} hospitals filled up", flush=True)
    out = pd.concat(out, ignore_index=True)
    FORECASTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    out.to_parquet(FORECASTS / "new_york.parquet", index=False)
    share = caught(out)
    table = pd.DataFrame([share.to_numpy()], index=["This model"], columns=[f"{w}_weeks_ahead" for w in share.index])
    table = table.assign(average=table.mean(axis=1)).rename_axis("method")
    table.round(3).to_csv(RESULTS / "new_york.csv")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
