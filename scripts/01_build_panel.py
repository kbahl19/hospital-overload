"""Clean the federal hospital file into weekly tables.

Writes to data/processed:
  panel.parquet       patients, beds and admissions for each hospital and week
  beds.parquet        the same bed counts with reporting errors removed, used for every target
  hospitals.parquet   one row per hospital, with its Dartmouth service area and referral region
  neighbours.parquet  the 10 nearest hospitals within 150 km of each hospital
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import PROCESSED, RAW, ROWS, rolling

FIRST_WEEK = "2020-08-02"
HIDDEN = -999999  # the file hides weekly sums of 1 to 3 patients
COLUMNS = {
    "inpatient_beds_7_day_avg": "beds",
    "inpatient_beds_used_7_day_avg": "used",
    "inpatient_beds_used_7_day_coverage": "days",
    "all_adult_hospital_inpatient_beds_7_day_avg": "adult_beds",
    "all_adult_hospital_inpatient_bed_occupied_7_day_avg": "adult_used",
    "total_staffed_adult_icu_beds_7_day_avg": "icu_beds",
    "staffed_adult_icu_bed_occupancy_7_day_avg": "icu_used",
    "staffed_adult_icu_bed_occupancy_7_day_coverage": "icu_days",
    "staffed_icu_adult_patients_confirmed_covid_7_day_avg": "covid_icu",
    "total_adult_patients_hospitalized_confirmed_covid_7_day_avg": "covid",
    "total_pediatric_patients_hospitalized_confirmed_covid_7_day_avg": "covid_child",
    "total_patients_hospitalized_confirmed_influenza_7_day_avg": "flu",
    "previous_day_admission_adult_covid_confirmed_7_day_sum": "covid_adm",
    "previous_day_admission_influenza_confirmed_7_day_sum": "flu_adm",
    "previous_day_total_ed_visits_7_day_sum": "er",
    "previous_day_covid_ed_visits_7_day_sum": "covid_er",
}
PATIENTS = ["covid_icu", "covid", "covid_child", "flu", "covid_adm", "flu_adm", "er", "covid_er"]
WEEKLY_SUMS = ["covid_adm", "flu_adm", "er", "covid_er"]
ABOUT = ["hospital_name", "state", "city", "zip", "fips_code", "geocoded_hospital_address"]


def read_raw():
    d = pd.read_csv(RAW / "hospital_capacity.csv", low_memory=False, dtype={"hospital_pk": str},
                    usecols=["hospital_pk", "collection_week", "hospital_subtype", "is_corrected", *ABOUT, *COLUMNS])
    d = d.rename(columns=COLUMNS)
    d["week"] = pd.to_datetime(d["collection_week"]).dt.normalize()
    d = d[d["week"] >= FIRST_WEEK].copy()
    d[list(COLUMNS.values())] = d[list(COLUMNS.values())].apply(pd.to_numeric, errors="coerce")
    return d


def last_report(d):
    """Some hospital-weeks appear twice. Keep the corrected one."""
    return d.sort_values([*ROWS, "is_corrected"]).drop_duplicates(ROWS, keep="last")


def build_panel(raw):
    """Short-term hospitals with at least 20 beds that reported in at least 70% of weeks."""
    d = raw[raw["hospital_subtype"] == "Short Term"].copy()
    for c in COLUMNS.values():
        hidden = d[c] == HIDDEN
        if c in PATIENTS:  # a hidden count is 1 to 3 patients, so use 2
            d.loc[hidden, c] = 2.0 if c in WEEKLY_SUMS else 2.0 / 7
        else:
            d.loc[hidden, c] = np.nan

    d["occ"] = (d["used"] / d["beds"]).where((d["beds"] > 0) & (d["days"] >= 4))
    d["icu_occ"] = (d["icu_used"] / d["icu_beds"]).where(d["icu_beds"] > 0)
    # Blank flu or adult COVID means the hospital did not report it, not that it had no patients.
    d["resp_patients"] = d[["covid", "covid_child", "flu"]].sum(axis=1, min_count=1)
    d["resp_patients"] = d["resp_patients"].where(d["covid"].notna() & d["flu"].notna())
    d["resp_share"] = (d["resp_patients"] / d["beds"]).where(d["beds"] > 0)
    for c in ("occ", "icu_occ", "resp_share"):
        d.loc[d[c] > 1.5, c] = np.nan

    hidden = raw.loc[raw["hospital_subtype"] == "Short Term", [*ROWS, "covid", "flu"]]
    hidden = hidden.assign(covid_hidden=hidden["covid"].eq(HIDDEN).astype("float32"),
                           flu_hidden=hidden["flu"].eq(HIDDEN).astype("float32"))
    hidden = hidden.groupby(ROWS)[["covid_hidden", "flu_hidden"]].first()

    d = last_report(d)
    weeks = pd.date_range(d["week"].min(), d["week"].max(), freq="7D")
    size = d.groupby("hospital_pk").agg(median_beds=("beds", "median"), reported=("occ", "count"))
    keep = size.index[(size["median_beds"] >= 20) & (size["reported"] >= 0.7 * len(weeks))]
    d = d[d["hospital_pk"].isin(keep)]
    grid = pd.MultiIndex.from_product([keep, weeks], names=ROWS)
    columns = ["occ", "icu_occ", "resp_share", "resp_patients", "beds", "used", "covid", "flu", "covid_adm",
               "flu_adm", "er"]
    panel = d.set_index(ROWS)[columns].reindex(grid).join(hidden)

    about = d.sort_values("week").groupby("hospital_pk")[ABOUT].last()
    about["median_beds"] = size["median_beds"]
    return panel.reset_index(), about.reset_index()


def steady(count, days):
    """Weeks with a believable bed count: 4+ days reported and no sudden jump in the number of beds."""
    usual = count.T.rolling(6, min_periods=3).median().shift(-1).T
    return (count > 0) & (days >= 4) & (count / usual >= 0.67) & (count / usual <= 1.5)


def build_beds(raw, panel):
    """Bed counts with hidden values left blank and reporting errors removed."""
    grid = pd.MultiIndex.from_frame(panel[ROWS])
    d = last_report(raw[raw["hospital_pk"].isin(panel["hospital_pk"].unique())])
    d = d.set_index(ROWS)[list(COLUMNS.values())].reindex(grid)
    visits = d[["er", "covid_er"]].replace(HIDDEN, 2.0)
    visits = visits.where((visits["er"] > 0) & visits["covid_er"].between(0, visits["er"]))
    d = d.replace(HIDDEN, np.nan)
    w = {c: d[c].unstack("week") for c in d.columns}

    occ = (w["used"] / w["beds"]).where(steady(w["beds"], w["days"]))
    icu = (w["icu_used"] / w["icu_beds"]).where(steady(w["icu_beds"], w["icu_days"].fillna(w["days"])))
    out = {"occ": occ.where(occ <= 1.25), "icu_occ": icu.where(icu <= 1.25)}
    out["used"] = w["used"].where(out["occ"].notna())
    out["beds"] = w["beds"]
    out["usual_beds"] = rolling(w["beds"], 8, "median")
    out["icu_beds"] = w["icu_beds"]
    out["usual_icu_beds"] = rolling(w["icu_beds"], 8, "median")
    out["adult_occ"] = (w["adult_used"] / w["adult_beds"]).where(w["adult_beds"] > 0).clip(upper=1.25)
    out["covid_icu"] = w["covid_icu"]
    out["adm"] = w["covid_adm"] + w["flu_adm"].fillna(0)
    out["er"] = w["er"]
    out["er_visits"] = visits["er"].unstack("week")
    out["er_covid_visits"] = visits["covid_er"].unstack("week")
    table = pd.DataFrame({k: m.stack(future_stack=True) for k, m in out.items()}).reindex(grid)
    return table.astype("float32").reset_index()


def add_regions(h):
    """Dartmouth Atlas hospital service area (hsa) and referral region (hrr), matched by zip code."""
    with zipfile.ZipFile(RAW / "ZipHsaHrr19.csv.zip") as z:
        regions = pd.read_csv(z.open("ZipHsaHrr19.csv"), usecols=["zipcode19", "hsanum", "hrrnum"])
    regions["zip5"] = regions["zipcode19"].astype(int).astype(str).str.zfill(5)
    h["zip5"] = h["zip"].astype(str).str.extract(r"(\d{1,5})")[0].str.zfill(5)
    h = h.merge(regions[["zip5", "hsanum", "hrrnum"]], on="zip5", how="left").drop(columns="zip5")
    return h.rename(columns={"hsanum": "hsa", "hrrnum": "hrr"})


def nearest_hospitals(h, k=10, max_km=150, scale_km=50):
    """Edges from each hospital to its nearest neighbours, weighted down with distance."""
    points = h["geocoded_hospital_address"].str.extract(r"POINT \(([-\d.]+) ([-\d.]+)\)").astype(float)
    xy = np.radians(points[[1, 0]].to_numpy())
    dist, near = BallTree(xy, metric="haversine").query(xy, k=k + 1)
    e = pd.DataFrame({"hospital": np.repeat(np.arange(len(h)), k), "neighbour": near[:, 1:].ravel(),
                      "km": dist[:, 1:].ravel() * 6371.0})
    e = e[e["km"] <= max_km].reset_index(drop=True)
    e["weight"] = np.exp(-e["km"] / scale_km)
    return e


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    raw = read_raw()
    panel, about = build_panel(raw)
    beds = build_beds(raw, panel)
    about = add_regions(about)
    panel.to_parquet(PROCESSED / "panel.parquet", index=False)
    beds.to_parquet(PROCESSED / "beds.parquet", index=False)
    about.to_parquet(PROCESSED / "hospitals.parquet", index=False)
    nearest_hospitals(about).to_parquet(PROCESSED / "neighbours.parquet", index=False)
    print(f"wrote {len(about):,} hospitals, {panel['week'].nunique()} weeks, {beds['occ'].notna().sum():,} "
          "hospital-weeks with a usable bed count")


if __name__ == "__main__":
    main()
