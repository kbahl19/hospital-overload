"""Turn the public outside signals into weekly inputs for each hospital.

  hub         CDC ensemble forecasts of state COVID and flu admissions
  wastewater  SARS-CoV-2 in wastewater, by state
  er          share of ER visits for COVID, flu and RSV
  latest      wastewater, ER visits and state hospital totals as they stood on the forecast date

The first three use what was public by the Saturday that ends the hospital week. The fourth uses what
came out during the three weeks it takes the hospital file to be published.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import PROCESSED, RAW, change, hospitals, lag, panel, save_inputs, spread_rows, wide

STATE_CODES = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09", "DE": "10", "DC": "11",
    "FL": "12", "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18", "IA": "19", "KS": "20", "KY": "21",
    "LA": "22", "ME": "23", "MD": "24", "MA": "25", "MI": "26", "MN": "27", "MS": "28", "MO": "29", "MT": "30",
    "NE": "31", "NV": "32", "NH": "33", "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39",
    "OK": "40", "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49",
    "VT": "50", "VA": "51", "WA": "53", "WV": "54", "WI": "55", "WY": "56", "AS": "60", "GU": "66", "PR": "72",
    "VI": "78",
}
STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "PR": "Puerto Rico", "GU": "Guam",
    "VI": "Virgin Islands", "AS": "American Samoa", "MP": "Northern Mariana Islands",
}
DAY = pd.Timedelta(days=1)


# ---- CDC ensemble forecasts

def read_hub():
    """Weekly state admissions from every ensemble file: disease, published, location, week_end, quantile, value."""
    parts = []
    for f in sorted((RAW / "hub" / "covid").glob("*.csv")):
        d = pd.read_csv(f, dtype={"location": str})
        d["quantile"] = pd.to_numeric(d["quantile"], errors="coerce").round(3)
        d = d[(d["type"] == "quantile") & d["quantile"].isin([0.1, 0.5, 0.9])]
        day = d["target"].str.extract(r"^(\d+) day")[0].astype(int)
        d, day = d[day <= 14], day[day <= 14]  # daily forecasts, days 1-7 and 8-14 summed to weeks
        d = d.assign(week_end=pd.Timestamp(f.stem) + pd.to_timedelta(5 + 7 * ((day + 6) // 7), unit="D"))
        d = d.groupby(["location", "week_end", "quantile"])["value"].agg(["sum", "count"]).reset_index()
        d = d[d["count"] == 7].rename(columns={"sum": "value"}).drop(columns="count")
        parts.append(d.assign(published=pd.Timestamp(f.stem) + DAY, disease="covid"))
    for folder, level, delay in (("flu_old", "quantile", 2), ("flu_new", "output_type_id", -2)):
        for f in sorted((RAW / "hub" / folder).glob("*.csv")):
            d = pd.read_csv(f, dtype={"location": str})
            d["quantile"] = pd.to_numeric(d[level], errors="coerce").round(3)
            d = d[d["quantile"].isin([0.1, 0.5, 0.9])]
            d["week_end"] = pd.to_datetime(d["target_end_date"])
            d = d[["location", "week_end", "quantile", "value"]]
            parts.append(d.assign(published=pd.Timestamp(f.stem) + delay * DAY, disease="flu"))
    return pd.concat(parts, ignore_index=True)


def hub_inputs(p, h):
    """Level, growth and width of the newest CDC forecast, next to what the state's hospitals report now."""
    weeks = pd.DatetimeIndex(sorted(p["week"].unique()))
    f = read_hub()
    f["state"] = f["location"].map({v: k for k, v in STATE_CODES.items()})
    f = f.pivot_table(index=["disease", "published", "week_end", "state"], columns="quantile", values="value")
    by_state = p.assign(state=p["hospital_pk"].map(h.set_index("hospital_pk")["state"])).groupby(["state", "week"])
    seen = {"covid": by_state["covid_adm"].sum(min_count=1).unstack("week"),
            "flu": by_state["flu_adm"].sum(min_count=1).unstack("week")}
    bed_total = by_state["beds"].sum(min_count=1).unstack("week")

    table = {}  # (disease, weeks ahead, quantile) -> state x week
    for disease, horizons in (("covid", (1, 2)), ("flu", (1, 2, 3))):
        published = f.loc[disease].index.get_level_values("published").unique().sort_values()
        for week in weeks:
            cutoff = week + 6 * DAY
            known = published[published <= cutoff]
            if len(known) == 0 or (cutoff - known[-1]).days >= 14:
                continue
            newest = f.loc[(disease, known[-1])]
            for k in horizons:
                end = cutoff + 7 * k * DAY
                if end in newest.index.get_level_values("week_end"):
                    for q in (0.1, 0.5, 0.9):
                        table.setdefault((disease, k, q), {})[week] = newest.loc[end, q]
    table = {key: pd.DataFrame(v).reindex(index=bed_total.index, columns=weeks).astype(float)
             for key, v in table.items()}

    out = {}
    for disease, last in (("covid", 2), ("flu", 3)):
        mid = {k: table[disease, k, 0.5] for k in range(1, last + 1)}
        now = seen[disease]
        out[f"hub_{disease}_lvl1"] = mid[1] / bed_total
        for k in mid:
            out[f"hub_{disease}_gr{k}"] = np.log((mid[k] + 1) / (now + 1))
        out[f"hub_{disease}_slope"] = np.log((mid[last] + 1) / (mid[1] + 1))
        for k in (1, last):
            out[f"hub_{disease}_spread{k}"] = np.log((table[disease, k, 0.9] + 1) / (table[disease, k, 0.1] + 1))
        out[f"hub_{disease}_up"] = np.log((table[disease, last, 0.9] + 1) / (now + 1))
    for k in (1, 2):
        both = table["covid", k, 0.5] + table["flu", k, 0.5]
        out[f"hub_resp_gr{k}"] = np.log((both + 1) / (seen["covid"] + seen["flu"] + 1))
    return {k: spread_rows(m, h["state"], h["hospital_pk"]) for k, m in out.items()}


# ---- wastewater

def read_wastewater():
    """One row per sample. A sample counts for the first week that starts after the day it was taken."""
    d = pd.read_csv(RAW / "wastewater.csv", dtype=str)
    d["day"] = pd.to_datetime(d["sample_collect_date"])
    per_person = pd.to_numeric(d["pcr_target_flowpop_lin"], errors="coerce")
    plain = pd.to_numeric(d["pcr_target_avg_conc_lin"], errors="coerce")
    d["measure"] = np.where(per_person.notna(), "fp", "conc")
    d["value"] = per_person.where(per_person.notna(), plain)
    d = d[(d["value"] > 0) & d["day"].notna()].copy()
    d["value"] = np.log10(d["value"])
    d["people"] = pd.to_numeric(d["population_served"], errors="coerce").fillna(1e4).clip(lower=1e3)
    d["state"] = d["state_territory"].str.upper()
    # Levels can only be compared within one site, lab method and unit.
    d["series"] = d["site"] + "|" + d["source"] + "|" + d["major_lab_method"].fillna("na") + "|" + d["measure"]
    next_day = d["day"] + DAY
    d["week"] = next_day + pd.to_timedelta((6 - next_day.dt.day_of_week) % 7, unit="D")
    return d


def site_signals(d, weeks):
    """Each site's two-week level against its own past, and its growth."""
    g = d.groupby(["series", "week"])["value"].agg(["sum", "count"])
    total = g["sum"].unstack().reindex(columns=weeks).fillna(0)
    count = g["count"].unstack().reindex(columns=weeks).fillna(0)
    level = (total + lag(total, 1).fillna(0)) / (count + lag(count, 1).fillna(0)).replace(0, np.nan)
    rel, pct = np.full(level.shape, np.nan), np.full(level.shape, np.nan)
    for i, row in enumerate(level.to_numpy()):
        past = []
        for j in np.flatnonzero(np.isfinite(row)):
            if len(past) >= 8:
                rel[i, j] = row[j] - np.median(past)
                pct[i, j] = (np.asarray(past) < row[j]).mean()
            past.append(row[j])
    like = dict(index=level.index, columns=weeks)
    return {"rel": pd.DataFrame(rel, **like), "pct": pd.DataFrame(pct, **like),
            "g1": change(level, 1), "g2": change(level, 2)}


def weighted_mean(signal, sites, key):
    """Mean over the sites of each state or county, weighted by people served."""
    m = signal.reindex(sites["series"].to_numpy()).to_numpy()
    weight = sites["people"].to_numpy()[:, None] * np.isfinite(m)
    top = pd.DataFrame(np.nan_to_num(m) * weight, columns=signal.columns).groupby(sites[key].to_numpy()).sum()
    bottom = pd.DataFrame(weight, columns=signal.columns).groupby(sites[key].to_numpy()).sum()
    return top / bottom.replace(0, np.nan)


def wastewater_signals(h, weeks):
    """State means, and the county mean where the county has a site (state mean otherwise)."""
    d = read_wastewater()
    signals = site_signals(d, pd.date_range(min(d["week"].min(), weeks[0]), weeks[-1], freq="7D"))
    sites = d.groupby("series").agg(people=("people", "median"), state=("state", "first"),
                                    county=("county_fips", "first")).reset_index()
    by_county = sites.assign(county=sites["county"].fillna("").str.split(",")).explode("county")
    by_county["county"] = by_county["county"].str.strip()
    by_county = by_county[by_county["county"].str.fullmatch(r"\d{5}")]
    county = h["fips_code"].map(lambda x: f"{int(x):05d}" if pd.notna(x) else "")

    out = {}
    for name, signal in signals.items():
        near = spread_rows(weighted_mean(signal, by_county, "county"), county, h["hospital_pk"])[weeks]
        state = spread_rows(weighted_mean(signal, sites, "state"), h["state"], h["hospital_pk"])[weeks]
        out[f"ww_st_{name}"] = state
        out[f"ww_best_{name}"] = near.where(near.notna(), state)
        if name == "rel":
            out["ww_local"] = near.notna().astype(float)
    return out


# ---- ER visits

def with_changes(name, m, growth):
    out = {name: m, f"{name}_d1": change(m, 1), f"{name}_d2": change(m, 2)}
    if growth:
        out[f"{name}_g2"] = np.log((m + 0.005) / (lag(m, 2) + 0.005))
    return out


def share_of_others(covid, total, group):
    """COVID share of ER visits at the other hospitals of the group."""
    c, t = covid.fillna(0).to_numpy(), total.fillna(0).to_numpy()
    c = pd.DataFrame(c).groupby(group).transform("sum").to_numpy() - c
    t = pd.DataFrame(t).groupby(group).transform("sum").to_numpy() - t
    return pd.DataFrame(np.where(t > 0, c / np.maximum(t, 1), np.nan), index=covid.index, columns=covid.columns)


def er_signals(h, weeks):
    """COVID share of ER visits from the hospital file, and CDC's weekly shares by state and county."""
    table = pd.read_parquet(PROCESSED / "beds.parquet", columns=["hospital_pk", "week", "er_visits", "er_covid_visits"])
    covid, total = wide(table, "er_covid_visits").astype(float), wide(table, "er_visits").astype(float)
    region = np.where(h["hrr"].notna(), "h" + h["hrr"].astype(str), "only " + h["hospital_pk"])
    out = {**with_changes("er_cov_share", covid / total, True),
           **with_changes("er_st_cov_share", share_of_others(covid, total, h["state"].to_numpy()), True),
           **with_changes("er_hrr_cov_share", share_of_others(covid, total, region), True)}

    d = pd.read_csv(RAW / "er_visits.csv")
    d["week"] = pd.to_datetime(d["week_end"]).dt.normalize() + 8 * DAY  # comes out about a week later
    state = d[(d["trend_source"] == "State") & (d["county"] == "All")]
    county = d[d["trend_source"] == "HSA"].dropna(subset=["fips"]).astype({"fips": int})
    for short, column in (("cov", "percent_visits_covid"), ("flu", "percent_visits_influenza"),
                          ("rsv", "percent_visits_rsv"), ("comb", "percent_visits_combined")):
        m = state.pivot_table(index="geography", columns="week", values=column).reindex(columns=weeks)
        m = spread_rows(m, h["state"].map(STATE_NAMES), h["hospital_pk"])
        out.update(with_changes(f"cdc_er_st_{short}", m, short == "comb"))
        m = county.pivot_table(index="fips", columns="week", values=column).reindex(columns=weeks)
        m = spread_rows(m, h["fips_code"].fillna(-1).astype(int), h["hospital_pk"])
        out.update(with_changes(f"cdc_er_cty_{short}", m, short == "comb"))
    return out


# ---- what was public on the forecast date

def state_daily(weeks):
    """State COVID and flu patients per bed from the daily state file, as it stood 21 days after each Sunday."""
    files = {w: RAW / "state_daily" / f"asof_{w:%Y%m%d}.parquet" for w in weeks}
    daily = pd.concat({w: pd.read_parquet(f) for w, f in files.items() if f.exists()}, names=["week"])
    daily = daily.reset_index("week").astype({c: float for c in ("cov_a", "cov_p", "flu", "beds")})
    daily["state"] = daily["state"].str.upper()
    daily["date"] = pd.to_datetime(daily["date"].astype(str))
    daily["cov"] = daily["cov_a"] + daily["cov_p"].fillna(0)
    # Some old versions have shifted columns. Drop rows whose bed count is far from the state's usual one.
    usual = daily.groupby("state")["beds"].transform("median")
    daily = daily[(daily["beds"] > 0.5 * usual) & (daily["beds"] < 2 * usual)
                  & ~(daily["cov"] + daily["flu"].fillna(0) > daily["beds"])]

    rows = []
    for (week, state), g in daily.groupby(["week", "state"]):
        if len(g) < 7:
            continue
        g = g.sort_values("date").set_index("date")
        newest = g.index.max()

        def share(first, last, column):
            x = g.loc[first:last]
            x = x[x[column].notna()]
            return x[column].sum() / x["beds"].sum() if x["beds"].sum() > 0 else np.nan

        spans = {"now": (newest - 6 * DAY, newest), "o": (week, week + 6 * DAY),
                 "before": (newest - 13 * DAY, newest - 7 * DAY)}
        r = {f"{p}_{t}": share(*span, p) for t, span in spans.items() for p in ("cov", "flu")}
        for t in spans:
            r[f"resp_{t}"] = r[f"cov_{t}"] + (0 if np.isnan(r[f"flu_{t}"]) else r[f"flu_{t}"])
        log_ratio = lambda a, b: np.log((r[a] + 0.002) / (r[b] + 0.002))
        rows.append({
            "state": state, "week": week, "now_state_age": (week + 22 * DAY - newest).days,
            "now_state_cov_now": r["cov_now"], "now_state_flu_now": r["flu_now"],
            "now_state_resp_now": r["resp_now"], "now_state_resp_o": r["resp_o"],
            "now_state_resp_gap": log_ratio("resp_now", "resp_o"), "now_state_cov_gap": log_ratio("cov_now", "cov_o"),
            "now_state_flu_gap": log_ratio("flu_now", "flu_o"), "now_state_resp_g1": log_ratio("resp_now", "resp_before"),
        })
    return pd.DataFrame(rows)


def latest_inputs(p, h, ww, er, state_table, weeks):
    """Newest public value of each signal on the forecast date, and how far it moved since the hospital week."""
    out = {}
    later = {"ww": (ww, 2), "cdc_er": (er, 3)}  # weeks of extra data by the forecast date
    names = {"ww": ["st_rel", "st_pct", "st_g1", "st_g2", "best_rel", "best_pct", "best_g1", "best_g2", "local"],
             "cdc_er": ["st_cov", "st_flu", "st_comb", "st_comb_d1", "cty_cov", "cty_flu", "cty_comb", "cty_comb_d1"]}
    for source, (table, extra) in later.items():
        for n in names[source]:
            out[f"now_{source}_{n}"] = lag(table[f"{source}_{n}"], -extra)
    for n in ("st_rel", "best_rel"):
        out[f"now_ww_{n}_gap"] = out[f"now_ww_{n}"] - ww[f"ww_{n}"]
    for n in ("st_comb", "cty_comb", "st_cov", "st_flu", "cty_cov", "cty_flu"):
        out[f"now_cdc_er_{n}_gap"] = np.log((out[f"now_cdc_er_{n}"] + 0.1) / (er[f"cdc_er_{n}"] + 0.1))
    table = state_table.set_index(["state", "week"])
    for c in table.columns:
        m = table[c].unstack("week").reindex(columns=weeks)
        out[c] = spread_rows(m, h["state"], h["hospital_pk"])
    share = wide(p, "resp_share")
    out["now_state_proj"] = (share + 0.005) * np.exp(out["now_state_resp_gap"]) - 0.005
    return out


def main():
    p, h = panel(), hospitals()
    weeks = pd.DatetimeIndex(sorted(p["week"].unique()), name="week")
    save_inputs("hub", hub_inputs(p, h))
    ww = wastewater_signals(h, weeks)
    save_inputs("wastewater", {k: m for k, m in ww.items() if k.startswith("ww_st")})
    er = er_signals(h, weeks)
    save_inputs("er", {k: m for k, m in er.items() if "cty" not in k and k != "cdc_er_st_flu_d2"
                       and k not in ("cdc_er_st_cov_d2", "cdc_er_st_rsv_d2")})
    table = state_daily(weeks)
    table.to_parquet(PROCESSED / "state_daily.parquet", index=False)
    save_inputs("latest", latest_inputs(p, h, ww, er, table, weeks))


if __name__ == "__main__":
    main()
