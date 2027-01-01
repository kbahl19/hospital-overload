"""Download the public files the models use into data/raw/. Files that are already there are kept.

HHS took the hospital file off its site, so that one has to be saved by hand first. data/raw/README.md has the link.

Carnegie Mellon's Delphi API works without a key but is slow. With a free key, set DELPHI_EPIDATA_KEY first.
"""
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import RAW

DELPHI = "https://api.delphi.cmu.edu/epidata"
STATES = ("al ak az ar ca co ct de dc fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh "
          "ok or pa pr ri sc sd tn tx ut vt va wa wv wi wy").split()
# CDC ensemble forecasts: repository, branch, folder, first and last file
HUBS = {
    "covid": ("reichlab/covid19-forecast-hub", "master", "data-processed/COVIDhub-ensemble", "2020-11-30", "2024-04-29"),
    "flu_old": ("cdcepi/Flusight-forecast-data", "master", "data-forecasts/Flusight-ensemble", "2022-01-01",
                "2023-07-31"),
    "flu_new": ("cdcepi/FluSight-forecast-hub", "main", "model-output/FluSight-ensemble", "2023-08-01", "2024-05-04"),
}


def get(url, params=None, **options):
    """GET with retries. Waits longer when the server asks us to slow down."""
    for attempt in range(8):
        r = requests.get(url, params=params, timeout=300, **options)
        if r.ok:
            return r
        time.sleep(300 if r.status_code == 429 else 10 * (attempt + 1))
    r.raise_for_status()


def table(site, dataset, path, page=200_000, **query):
    """A full table from data.cdc.gov or health.data.ny.gov. One file, or one per page if the name has {}."""
    if (RAW / path.format("00")).exists():
        return
    (RAW / path).parent.mkdir(parents=True, exist_ok=True)
    query = {"$order": ":id", **{f"${k}": v for k, v in query.items()}}
    n, parts = 0, []
    while True:
        r = get(f"https://{site}/resource/{dataset}.csv", {**query, "$limit": page, "$offset": n * page})
        parts.append(pd.read_csv(io.StringIO(r.text), dtype=str))
        n += 1
        print(f"{dataset}: {sum(map(len, parts)):,} rows", flush=True)
        if len(parts[-1]) < page:
            break
    if "{}" in path:
        for k, d in enumerate(parts):
            d.to_csv(RAW / path.format(f"{k:02d}"), index=False)
    else:
        pd.concat(parts).to_csv(RAW / path, index=False)


def delphi(endpoint, params):
    key = os.environ.get("DELPHI_EPIDATA_KEY")
    r = get(f"{DELPHI}/{endpoint}/", params, auth=("epidata", key) if key else None).json()
    return r.get("epidata") or []


def flu_reports():
    """Every published version of the weekly flu reports, 2020 to 2024."""
    for endpoint, folder, places in (("fluview_clinical", "flu_labs", STATES + ["nat"]),
                                     ("fluview", "ili", STATES + ["jfk", "nat"])):
        (RAW / folder).mkdir(parents=True, exist_ok=True)
        for place in places:
            path = RAW / folder / f"{place}.json"
            if not path.exists():
                rows = delphi(endpoint, {"regions": place, "epiweeks": "202001-202425", "issues": "202001-202430"})
                path.write_text(json.dumps(rows))
                print(f"{endpoint} {place}: {len(rows):,} rows", flush=True)


def state_hospital_reports():
    """Daily state totals as they stood 21 days after the start of each hospital week."""
    folder = RAW / "state_daily"
    folder.mkdir(parents=True, exist_ok=True)
    fields = ["state", "date", "issue", "total_adult_patients_hosp_confirmed_covid",
              "total_pediatric_patients_hosp_confirmed_covid", "total_patients_hospitalized_confirmed_influenza",
              "inpatient_beds"]
    weeks = pd.read_csv(RAW / "hospital_capacity.csv", usecols=["collection_week"])["collection_week"]
    for week in sorted(pd.to_datetime(weeks.unique())):
        path = folder / f"asof_{week:%Y%m%d}.parquet"
        if not path.exists():
            seen = week + pd.Timedelta(days=21)
            rows = delphi("covid_hosp_state_timeseries", {
                "states": ",".join(STATES), "dates": f"{week - pd.Timedelta(days=14):%Y%m%d}-{seen:%Y%m%d}",
                "as_of": f"{seen:%Y%m%d}", "fields": ",".join(fields)})
            d = pd.DataFrame(rows, columns=fields)
            d.columns = ["state", "date", "issue", "cov_a", "cov_p", "flu", "beds"]
            d.to_parquet(path, index=False)


def ensemble_forecasts():
    for name, (repo, branch, folder, first, last) in HUBS.items():
        (RAW / "hub" / name).mkdir(parents=True, exist_ok=True)
        files = get(f"https://api.github.com/repos/{repo}/contents/{folder}", {"ref": branch}).json()
        for f in (f["name"] for f in files):
            path = RAW / "hub" / name / f"{f[:10]}.csv"
            if f.endswith(".csv") and first <= f[:10] <= last and not path.exists():
                text = get(f"https://raw.githubusercontent.com/{repo}/{branch}/{folder}/{f}").text
                d = pd.read_csv(io.StringIO(text), dtype={"location": str})
                d = d[d["target"].str.contains("hosp") & (d["location"].str.len() == 2)]
                if name == "flu_new":
                    d = d[d["output_type"] == "quantile"]
                d.to_csv(path, index=False)
        print(f"ensemble forecasts: {name}", flush=True)


def flu_history():
    """State flu reports since the 2010-11 season, from CDC FluView."""
    folder = RAW / "flu_history"
    if folder.exists():
        return
    folder.mkdir(parents=True)
    for number, name in ((1, "ILINet"), (0, "WHO_NREVSS")):
        body = {"AppVersion": "Public", "DatasourceDT": [{"ID": number, "Name": name}], "RegionTypeId": 5,
                "SubRegionsDT": [{"ID": i, "Name": str(i)} for i in range(1, 60)],
                "SeasonsDT": [{"ID": s, "Name": str(s)} for s in range(50, 65)]}
        r = requests.post("https://gis.cdc.gov/flu2/PostPhase02DataDownload", json=body, timeout=600)
        r.raise_for_status()
        files = zipfile.ZipFile(io.BytesIO(r.content))
        for f in files.namelist():
            (folder / Path(f).name).write_bytes(files.read(f))


def main():
    if not (RAW / "hospital_capacity.csv").exists():
        sys.exit("Save the HHS hospital file as data/raw/hospital_capacity.csv first (link in data/raw/README.md)")
    areas = RAW / "ZipHsaHrr19.csv.zip"
    if not areas.exists():
        areas.write_bytes(get("https://data.dartmouthatlas.org/downloads/geography/ZipHsaHrr19.csv.zip").content)
    borders = RAW / "states.zip"
    if not borders.exists():
        borders.write_bytes(get("https://www2.census.gov/geo/tiger/GENZ2018/kml/cb_2018_us_state_20m.zip").content)
    table("data.cdc.gov", "j9g8-acpt", "wastewater.csv",
          select="site,state_territory,source,county_fips,population_served,sample_collect_date,sample_location,"
                 "pcr_target_avg_conc_lin,pcr_target_flowpop_lin,pcr_target_mic_lin,pcr_gene_target_agg,"
                 "major_lab_method,date_updated")
    table("data.cdc.gov", "rdmq-nq56", "er_visits.csv")
    table("data.cdc.gov", "jr58-6ysp", "variants/jr58_{}.csv", 400_000, where="creation_date < '2024-07-01'",
          select="usa_or_hhsregion,week_ending,variant,share,share_lo,share_hi,modeltype,time_interval,creation_date")
    counties = "fips_code,report_date,cases_per_100k_7_day_count,percent_test_results_reported"
    table("data.cdc.gov", "8396-v7yb", "positivity/8396-v7yb_{}.csv", select=counties,
          where="date_extract_dow(report_date) = 5")
    table("data.cdc.gov", "dt66-w6m6", "positivity/dt66-w6m6_{}.csv", select=counties, where="report_date > '2022-01-01'")
    table("health.data.ny.gov", "jw46-jpb7", "ny/herds.csv")
    ensemble_forecasts()
    flu_history()
    flu_reports()
    state_hospital_reports()


if __name__ == "__main__":
    main()
