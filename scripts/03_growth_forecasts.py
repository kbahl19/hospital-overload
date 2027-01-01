"""Forecast how fast COVID and flu patients will grow in each state over the next five weeks.

  flu_history    a model trained on the 2010-2019 flu seasons, applied to flu reports as first published
  growth_split   separate COVID and flu growth for each state, recombined with each hospital's own mix

Every report is used as it stood on the Saturday that ends the hospital week, not as later corrected.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RAW, hospitals, lag, panel, save_inputs, spread_rows, wide

REGIONS = {
    1: "CT ME MA NH RI VT", 2: "NJ NY PR VI", 3: "DE DC MD PA VA WV", 4: "AL FL GA KY MS NC SC TN",
    5: "IL IN MI MN OH WI", 6: "AR LA NM OK TX", 7: "IA KS MO NE", 8: "CO MT ND SD UT WY",
    9: "AZ CA HI NV AS GU MP", 10: "AK ID OR WA",
}
REGION = {s: r for r, names in REGIONS.items() for s in names.split()}
STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
    "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Puerto Rico": "PR", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
    "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "Virgin Islands": "VI",
    "New York City": "NY",
}
DAY, WEEK = pd.Timedelta(days=1), pd.Timedelta(weeks=1)
HISTORY_END = pd.Timestamp("2019-09-29")
STEP = 5  # weeks from the last hospital week to the forecast week


def week_start(year, week):
    """Sunday that starts a CDC epidemiological week."""
    jan4 = pd.to_datetime(dict(year=np.asarray(year, int), month=1, day=4))
    first = jan4 - pd.to_timedelta((jan4.dt.day_of_week + 1) % 7, unit="D")
    return pd.DatetimeIndex(first + pd.to_timedelta(7 * (np.asarray(week, int) - 1), unit="D"))


# ---- reports as first published

def read_versions(folder):
    """Every published version of a weekly flu report, by state. New York City reports apart from the state."""
    out = {}
    for f in sorted((RAW / folder).glob("*.json")):
        d = pd.DataFrame(json.loads(f.read_text()))
        if len(d):
            d["start"] = week_start(d["epiweek"] // 100, d["epiweek"] % 100)
            d["released"] = pd.to_datetime(d["release_date"])
            out[f.stem.upper()] = d.sort_values("issue")
    return out


def as_published(d, week):
    """Newest version of each report that was out by the end of this hospital week."""
    return None if d is None else d[d["released"] <= week + 6 * DAY].groupby("start").last()


def two_week_signal(level, name):
    """Level of the newest report and its growth over one and two reports."""
    if level is None or len(level) < 3:
        return {}
    v = level.iloc[-3:] + 0.5
    return {f"{name}_lvl": level.iloc[-1], f"{name}_g1": np.log(v.iloc[2] / v.iloc[1]),
            f"{name}_g2": np.log(v.iloc[2] / v.iloc[0])}


def percent_positive(x, part=("total_a", "total_b")):
    if x is None:
        return None
    hits = sum(x[c].astype(float) for c in part).rolling(2, min_periods=1).sum()
    return 100 * hits / x["total_specimens"].astype(float).rolling(2, min_periods=1).sum().replace(0, np.nan)


def flu_signals(weeks, labs, visits):
    """Flu test positivity and flu-like visits by state and week. Thin state labs use the region's pooled labs."""
    counts = ["total_specimens", "total_a", "total_b"]
    rows = []
    for week in weeks:
        now = {s: as_published(labs.get(s), week) for s in [*REGION, "NAT"]}
        now = {s: x for s, x in now.items() if x is not None and len(x)}
        pooled = {}
        for s in now:
            if s != "NAT":
                pooled.setdefault(REGION[s], []).append(now[s][counts].astype(float))
        pooled = {r: pd.concat(x).groupby(level=0).sum() for r, x in pooled.items()}
        nation = two_week_signal(percent_positive(now.get("NAT")), "fpos_nat")
        ili_nation = two_week_signal(ili_level(as_published(visits.get("NAT"), week)), "ili_nat")
        for s, region in REGION.items():
            x = now.get(s)
            if x is None or len(x) < 3 or not x["total_specimens"].iloc[-1] >= 30:
                x = pooled.get(region)
            row = two_week_signal(percent_positive(x), "fpos")
            if row:
                row["fpos_a_lvl"] = percent_positive(x, ("total_a",)).iloc[-1]
            row.update(two_week_signal(ili_level(as_published(visits.get(s), week)), "ili"))
            rows.append({"state": s, "week": week, **row, **nation, **ili_nation})
    return pd.DataFrame(rows).set_index(["state", "week"]).astype("float32")


def ili_level(x):
    return None if x is None else x["wili"].astype(float).rolling(2, min_periods=1).mean()


# ---- COVID variants and test positivity

def variant_growth(d):
    """Growth that one release of variant shares implies for the coming weeks."""
    shares = d.pivot_table(index="week_ending", columns="variant", values="share")
    shares = shares.fillna(0.0)
    shares = shares.div(shares.sum(axis=1), axis=0)
    last = shares.index.max()
    recent = shares[shares.index >= last - 6 * WEEK].tail(3)
    if len(recent) < 2:
        return None
    t = ((recent.index - last).days / 7.0).to_numpy()
    t = t - t.mean()
    y = np.log(recent.clip(lower=1e-3).to_numpy())
    slope = (t[:, None] * (y - y.mean(axis=0))).sum(axis=0) / (t**2).sum()
    now = shares.loc[last].to_numpy()
    edge = slope - (now * slope).sum()  # growth of each variant against the mix
    later = now * np.exp(4 * edge)
    before = shares[shares.index <= last - 8 * WEEK]
    return {"mult4": np.log(later.sum()), "gmax": edge[now >= 0.01].max(), "fisher": (now * edge**2).sum(),
            "proj4": (later / later.sum())[(edge > 0) & (now < 0.5)].sum(),
            "newsh": now[before.iloc[-1].to_numpy() < 0.10].sum() if len(before) else np.nan}


def variant_signals(weeks):
    """Newest release of CDC variant shares each week, for the state's region and the country."""
    files = sorted((RAW / "variants").glob("*.csv"))
    d = pd.concat([pd.read_csv(f, dtype={"usa_or_hhsregion": str}) for f in files])
    d = d.assign(released=pd.to_datetime(d["creation_date"]), week_ending=pd.to_datetime(d["week_ending"]),
                 share=pd.to_numeric(d["share"], errors="coerce")).dropna(subset=["share"])
    growth = {}
    for (place, released), g in d.groupby(["usa_or_hhsregion", "released"]):
        # measured shares, continued with CDC's nowcast for the newest weeks
        measured = g[g["modeltype"] == "weighted"]
        nowcast = g[g["modeltype"] == "smoothed"]
        if len(measured):
            nowcast = nowcast[nowcast["week_ending"] > measured["week_ending"].max()]
        both = pd.concat([measured, nowcast])
        if both["week_ending"].nunique() >= 2:
            growth[place, released] = variant_growth(both)
    growth = pd.DataFrame({k: v for k, v in growth.items() if v}).T
    releases = growth.index.get_level_values(1).unique().sort_values()
    rows = []
    for week in weeks:
        out = releases[releases <= week + 5 * DAY]
        if len(out) == 0:
            continue
        newest = growth.xs(out[-1], level=1)
        for s, region in REGION.items():
            row = {"state": s, "week": week}
            if str(region) in newest.index:
                row.update(newest.loc[str(region)].add_prefix("var_reg_"))
            if "USA" in newest.index:
                row["var_us_mult4"] = newest.loc["USA", "mult4"]
            rows.append(row)
    return pd.DataFrame(rows).set_index(["state", "week"]).astype("float32")


def positivity_signals(weeks, h):
    """COVID test positivity and cases as posted by CDC each week, counties weighted by hospital beds."""
    d = pd.concat([pd.read_csv(f, dtype=str) for f in sorted((RAW / "positivity").glob("*.csv"))])
    d["report"] = pd.to_datetime(d["report_date"]).dt.normalize()
    d["fips"] = d["fips_code"].str.zfill(5)
    d["pos"] = pd.to_numeric(d["percent_test_results_reported"], errors="coerce")
    d["cases"] = np.log1p(pd.to_numeric(d["cases_per_100k_7_day_count"].str.replace(",", ""), errors="coerce"))
    county = h.dropna(subset=["fips_code"])
    county = county.assign(fips=county["fips_code"].astype(int).astype(str).str.zfill(5))
    county = county.groupby("fips").agg(state=("state", "first"), beds=("median_beds", "sum")).reset_index()
    d = d.merge(county, on="fips")

    def bed_mean(column, by):
        x = d[d[column].notna() & (d["beds"] > 0)]
        return (x[column] * x["beds"]).groupby([x[c] for c in by]).sum() / x.groupby(by)["beds"].sum()

    pos = bed_mean("pos", ["state", "report"]).unstack("report")
    cases = bed_mean("cases", ["state", "report"]).unstack("report").reindex_like(pos)
    nation = bed_mean("pos", ["report"])
    reports = d["report"].drop_duplicates().sort_values().to_numpy()
    rows = []
    for week in weeks:
        i = np.searchsorted(reports, np.datetime64(week + 6 * DAY), side="right") - 1
        if i < 2 or (week + 6 * DAY - pd.Timestamp(reports[i])).days > 14:
            continue
        new, mid, old = reports[i], reports[i - 1], reports[i - 2]
        rows.append(pd.DataFrame({
            "week": week, "cpos_pos": pos[new], "cpos_pos_g1": np.log((pos[new] + 0.5) / (pos[mid] + 0.5)),
            "cpos_pos_g2": np.log((pos[new] + 0.5) / (pos[old] + 0.5)), "cpos_cases": cases[new],
            "cpos_cases_g2": cases[new] - cases[old],
            "cpos_nat_pos_g2": np.log((nation[new] + 0.5) / (nation[old] + 0.5))}))
    return pd.concat(rows).rename_axis("state").set_index("week", append=True).astype("float32")


# ---- flu model trained on 2010-2019

def read_flu_history():
    """Flu-like visits, flu positivity and their product by state and week since 2010, as logs."""
    folder = RAW / "flu_history"
    options = dict(skiprows=1, na_values="X")
    v = pd.read_csv(folder / "ILINet.csv", **options)
    v["state"] = v["REGION"].map(STATE_ABBR)
    v = v[v["state"].notna() & v["%UNWEIGHTED ILI"].notna()]
    v = v.assign(week=week_start(v["YEAR"], v["WEEK"]), ili=v["ILITOTAL"].astype(float),
                 patients=v["TOTAL PATIENTS"].astype(float))
    v = v.groupby(["state", "week"])[["ili", "patients"]].sum()
    visits = 100 * v["ili"] / v["patients"].replace(0, np.nan)

    old = pd.read_csv(folder / "ICL_NREVSS_Combined_prior_to_2015_16.csv", **options)
    new = pd.read_csv(folder / "ICL_NREVSS_Clinical_Labs.csv", **options)
    old["hits"] = old["TOTAL SPECIMENS"] * old["PERCENT POSITIVE"] / 100
    new["hits"] = new["TOTAL A"] + new["TOTAL B"]
    t = pd.concat([x[["REGION", "YEAR", "WEEK", "TOTAL SPECIMENS", "hits"]] for x in (old, new)])
    t["state"] = t["REGION"].map(STATE_ABBR)
    t = t[t["state"].notna()]
    t["week"] = week_start(t["YEAR"], t["WEEK"])
    t = t.rename(columns={"TOTAL SPECIMENS": "tests"}).groupby(["state", "week"])[["tests", "hits"]].sum()
    region = t.groupby([t.index.get_level_values("state").map(REGION), "week"]).sum()
    region = 100 * region["hits"] / region["tests"].replace(0, np.nan)
    d = pd.DataFrame({"ili": visits, "patients": v["patients"]}).join(t)
    key = pd.MultiIndex.from_arrays([d.index.get_level_values("state").map(REGION), d.index.get_level_values("week")])
    enough = (d["tests"] >= 30).to_numpy()
    d["pos"] = np.where(enough, 100 * d["hits"] / d["tests"].replace(0, np.nan), region.reindex(key).to_numpy())
    d["flu"] = d["ili"] * d["pos"] / 100

    d = d[d.index.get_level_values("state").isin(list(REGION))]
    weeks = pd.date_range(d.index.get_level_values("week").min(), d.index.get_level_values("week").max(), freq="7D")
    table = lambda c: d[c].unstack("state").reindex(weeks)
    g = d.assign(a=d["ili"] * d["patients"], b=d["pos"] * d["tests"]).groupby("week")[["a", "patients", "b", "tests"]]
    g = g.sum().reindex(weeks)
    nation = g["a"] / g["patients"] * (g["b"] / g["tests"]) / 100
    return np.log(table("flu") + 0.05), np.log(table("ili") + 0.1), np.log(table("pos") + 1), np.log(nation + 0.05)


def flu_season(weeks):
    """Year in which the season of each week started (late September)."""
    return np.where((weeks.month > 9) | ((weeks.month == 9) & (weeks.day >= 28)), weeks.year, weeks.year - 1)


def week_number(weeks):
    return np.minimum((weeks + 6 * DAY).isocalendar().week.to_numpy().astype(int), 52)


class FluHistory:
    """Growth of flu over the next six weeks, learned from nine seasons before COVID."""

    columns = ["now", "d1", "d2", "d4", "ili_d2", "pos", "pos_d2", "nation", "nation_d2", "region", "region_d2",
               "woy_sin", "woy_cos", "usual_now", "usual_then", "usual_growth", "above_usual", "early"]
    horizon = 6  # newest flu report is a week behind the hospital week

    def __init__(self):
        self.flu, self.ili, self.pos, self.nation = read_flu_history()
        past = self.flu.index < HISTORY_END
        season = flu_season(self.flu.index)
        self.low = self.flu[past].quantile(0.10)
        self.peak = self.flu[past].groupby(season[past]).max().mean()
        self.nation_low = self.nation[past].quantile(0.10)
        self.nation_peak = self.nation[past].groupby(season[past]).max().mean()
        self.scaled = self.scale(self.flu)
        self.early = self.onset_offsets(self.scaled[past], season[past])
        self.usual = {None: self.usual_season()}

        starts = [w for w in self.flu.index if pd.Timestamp("2010-11-01") <= w < HISTORY_END]
        for s in np.unique(flu_season(pd.DatetimeIndex(starts))):
            self.usual[s] = self.usual_season(leave_out=s)
        train = self.frame(self.flu, self.ili, self.pos, self.nation, starts, own_season=True)
        train = train[train["y"].notna() & train["now"].notna()]
        settings = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                        subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4)
        self.models = [lgb.LGBMRegressor(**settings, random_state=seed).fit(train[self.columns], train["y"])
                       for seed in (0, 1, 2)]

    def scale(self, flu):
        """0 is a quiet week in that state and 1 its usual winter peak."""
        return (flu - self.low) / (self.peak - self.low)

    def usual_season(self, leave_out=None):
        """Average level by week of the year, smoothed over three weeks."""
        season = flu_season(self.scaled.index)
        keep = (self.scaled.index < HISTORY_END) & (season != (leave_out or 0))
        m = self.scaled[keep].groupby(week_number(self.scaled.index[keep])).mean().reindex(range(1, 53))
        return (m.shift(1).fillna(m.iloc[-1]) + m + m.shift(-1).fillna(m.iloc[0])) / 3

    @staticmethod
    def onset_offsets(scaled, season):
        """Weeks by which each state's season usually starts before or after the median state."""
        start = {}
        for s in np.unique(season):
            x = scaled[season == s]
            if len(x) >= 40:
                start[s] = (x >= 0.5).to_numpy().argmax(axis=0).astype(float)
                start[s][~(x >= 0.5).to_numpy().any(axis=0)] = np.nan
        start = pd.DataFrame(start, index=scaled.columns)
        return (start - start.median()).mean(axis=1)

    def frame(self, flu, ili, pos, nation, starts, own_season=False):
        """One row per state and week. With own_season, the usual season leaves out the row's own year."""
        level = self.scale(flu).to_numpy()
        ili, pos = ili.to_numpy(), pos.to_numpy()
        nation = ((nation - self.nation_low) / (self.nation_peak - self.nation_low)).to_numpy()
        region = np.array([REGION[s] for s in flu.columns])
        region_mean = lambda a: pd.Series(a).groupby(region).transform("mean").to_numpy()
        h = self.horizon
        rows = []
        for start in starts:
            i = flu.index.get_loc(start)
            if i < 4:
                continue
            here, then = week_number(pd.DatetimeIndex([start, start + h * WEEK]))
            usual = self.usual[flu_season(pd.DatetimeIndex([start]))[0] if own_season else None]
            usual_now, usual_then = usual.loc[here].to_numpy(), usual.loc[then].to_numpy()
            now, r = level[i], region_mean(level[i])
            y = (level[i + h] + level[i + h + 1]) / 2 - now if i + h + 1 < len(level) else np.nan
            rows.append(pd.DataFrame({
                "state": flu.columns, "now": now, "d1": now - level[i - 1], "d2": now - level[i - 2],
                "d4": now - level[i - 4], "ili_d2": ili[i] - ili[i - 2], "pos": pos[i], "pos_d2": pos[i] - pos[i - 2],
                "nation": nation[i], "nation_d2": nation[i] - nation[i - 2], "region": r,
                "region_d2": r - region_mean(level[i - 2]), "woy_sin": np.sin(2 * np.pi * here / 52),
                "woy_cos": np.cos(2 * np.pi * here / 52), "usual_now": usual_now, "usual_then": usual_then,
                "usual_growth": usual_then - usual_now, "above_usual": now - usual_now,
                "early": self.early.to_numpy(), "y": y}))
        return pd.concat(rows, ignore_index=True)

    def as_reported(self, week, labs, visits):
        """The four series with the newest six weeks replaced by what had been published."""
        flu, ili, pos, nation = (x.copy() for x in (self.flu, self.ili, self.pos, self.nation))
        seen = {}
        for s in flu.columns:
            v = [as_published(visits.get(x), week) for x in ([s, "JFK"] if s == "NY" else [s])]
            v = [x[["num_ili", "num_patients"]].astype(float) for x in v if x is not None and len(x)]
            t = as_published(labs.get(s), week)
            seen[s] = (pd.concat(v).groupby(level=0).sum() if v else None,
                       t[["total_specimens", "total_a", "total_b"]].astype(float) if t is not None and len(t) else None)
        pooled = {}
        for s, (_, t) in seen.items():
            if t is not None:
                pooled.setdefault(REGION[s], []).append(t)
        pooled = {r: pd.concat(x).groupby(level=0).sum() for r, x in pooled.items()}
        hits = lambda t, w: t.loc[w, "total_a"] + t.loc[w, "total_b"]
        for w in pd.date_range(week - 6 * WEEK, week - WEEK, freq="7D"):
            if w < pd.Timestamp("2020-06-01"):
                continue
            sums = np.zeros(4)
            for s, (v, t) in seen.items():
                rate = share = np.nan
                if v is not None and w in v.index:
                    sums[:2] += v.loc[w]
                    if v.loc[w, "num_patients"] > 0:
                        rate = 100 * v.loc[w, "num_ili"] / v.loc[w, "num_patients"]
                if t is not None and w in t.index:
                    sums[2:] += hits(t, w), t.loc[w, "total_specimens"]
                if t is None or w not in t.index or not t.loc[w, "total_specimens"] >= 30:
                    t = pooled.get(REGION[s])
                if t is not None and w in t.index and t.loc[w, "total_specimens"] > 0:
                    share = 100 * hits(t, w) / t.loc[w, "total_specimens"]
                flu.loc[w, s] = np.log(rate * share / 100 + 0.05)
                ili.loc[w, s], pos.loc[w, s] = np.log(rate + 0.1), np.log(share + 1)
            nation.loc[w] = np.log(100 * sums[0] / max(sums[1], 1) * sums[2] / max(sums[3], 1) + 0.05)
        return flu, ili, pos, nation

    def forecast(self, weeks, labs, visits):
        rows = []
        for week in weeks:
            x = self.frame(*self.as_reported(week, labs, visits), [week - WEEK])
            growth = np.mean([m.predict(x[self.columns]) for m in self.models], axis=0)
            rows.append(pd.DataFrame({"state": x["state"], "week": week, "growth": growth, "level": x["now"] + growth}))
        return pd.concat(rows).set_index(["state", "week"])


# ---- COVID and flu growth by state, and each hospital's mix

def state_burden(p, h):
    """Patients and admissions per bed by state, over the hospitals that reported both."""
    state = p["hospital_pk"].map(h.set_index("hospital_pk")["state"])
    out = {}
    for c in ("covid", "flu", "covid_adm", "flu_adm"):
        ok = p[c].notna() & (p["beds"] > 0)
        total = p[c].where(ok).groupby([state, p["week"]]).sum(min_count=1)
        out[c] = (total / p["beds"].where(ok).groupby([state, p["week"]]).sum(min_count=1)).unstack("week")
    return out


def recent_trend(patients, admissions, name):
    a, b = np.log(patients + 1e-3), np.log(admissions + 1e-3)
    m = {"lvl": a, "g1": a - lag(a, 1), "g2": a - lag(a, 2), "adm_g1": b - lag(b, 1), "adm_g2": b - lag(b, 2)}
    x = pd.concat({f"{name}_{k}": v.stack(future_stack=True) for k, v in m.items()}, axis=1)
    x.index.names = ["state", "week"]
    angle = 2 * np.pi * x.index.get_level_values("week").isocalendar().week.to_numpy().astype(float) / 52
    return x.assign(woy_sin=np.sin(angle), woy_cos=np.cos(angle))


def rolling_growth(x, patients):
    """Forecast log growth over the next five weeks, refitting every eight weeks on finished weeks only."""
    a = np.log(patients + 1e-3)
    y = (a.shift(-STEP, axis=1) - a).stack(future_stack=True).reindex(x.index)
    week = x.index.get_level_values("week").to_numpy()
    weeks = np.unique(week)
    out = pd.Series(np.nan, index=x.index)
    for i in range(26 + STEP, len(weeks), 8):
        train = (week + np.timedelta64(7 * STEP, "D") <= weeks[i]) & y.notna().to_numpy()
        now = (week >= weeks[i]) & ((week < weeks[i + 8]) if i + 8 < len(weeks) else True)
        model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4,
                                  random_state=0)
        model.fit(x[train].to_numpy(float), y[train].to_numpy())
        out[now] = model.predict(x[now].to_numpy(float))
    return out


def split_inputs(p, h, burden, growth):
    """Growth of each hospital's COVID and flu patients together, given its own mix of the two."""
    state, index = h["state"], h["hospital_pk"]
    own = {c: wide(p, c) / wide(p, "beds") for c in ("covid", "flu")}
    st = {c: spread_rows(burden[c], state, index) for c in ("covid", "flu")}
    g = {k: spread_rows(v.unstack("week"), state, index) for k, v in growth.items()}
    empty = own["covid"].fillna(0) + own["flu"].fillna(0) <= 0  # no such patients: use the state's mix
    covid = own["covid"].fillna(0).where(~empty, st["covid"])
    flu = own["flu"].fillna(0).where(~empty, st["flu"].fillna(0))

    def together(c, f, flu_growth):
        total = (c + f).where(c + f > 0)
        return np.log((c * np.exp(g["covid"].fillna(0)) + f * np.exp(g[flu_growth].fillna(0))) / total)

    both = together(covid, flu, "flu")
    return {"split_growth": both, "split_growth_recent": together(covid, flu, "flu_recent"),
            "split_share": wide(p, "resp_share") * np.exp(both), "split_covid": g["covid"],
            "split_covid_trend": g["covid_trend"], "split_flu": g["flu"], "split_flu_recent": g["flu_recent"],
            "split_state_growth": together(st["covid"], st["flu"].fillna(0), "flu")}


def main():
    p, h = panel(), hospitals()
    weeks = pd.DatetimeIndex(sorted(p["week"].unique()), name="week")
    labs, visits = read_versions("flu_labs"), read_versions("ili")
    history = FluHistory().forecast(weeks, labs, visits)
    save_inputs("flu_history", {f"fluhist_{c}": spread_rows(history[c].unstack("week"), h["state"], h["hospital_pk"])
                                for c in history.columns})

    burden = state_burden(p, h)
    covid = recent_trend(burden["covid"], burden["covid_adm"], "covid")
    flu = recent_trend(burden["flu"], burden["flu_adm"], "flu")
    variants = variant_signals(weeks)[["var_reg_mult4", "var_reg_gmax", "var_reg_fisher", "var_reg_proj4",
                                       "var_reg_newsh", "var_us_mult4"]]
    flu_reports = flu_signals(weeks, labs, visits)[["fpos_lvl", "fpos_g1", "fpos_g2", "fpos_a_lvl", "fpos_nat_lvl",
                                                    "fpos_nat_g2", "ili_lvl", "ili_g1", "ili_g2", "ili_nat_g2"]]
    growth = {
        "covid": rolling_growth(covid.join(variants).join(positivity_signals(weeks, h)), burden["covid"]),
        "covid_trend": rolling_growth(covid, burden["covid"]),
        "flu": history["growth"],
        "flu_recent": rolling_growth(flu.join(flu_reports), burden["flu"]),
    }
    save_inputs("growth_split", split_inputs(p, h, burden, growth))


if __name__ == "__main__":
    main()
