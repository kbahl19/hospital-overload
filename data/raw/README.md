# Raw data

None of these files are in the repo.

HHS has taken the main hospital file off its site. The Internet Archive has a
[saved copy](https://web.archive.org/web/20241210045000/https://healthdata.gov/api/views/anag-cw7u/rows.csv?accessType=DOWNLOAD).
Save it here as `hospital_capacity.csv`, then run `scripts/00_download.py` to get the rest.

| File | Source |
|---|---|
| `hospital_capacity.csv` | HHS, COVID-19 Reported Patient Impact and Hospital Capacity by Facility (`anag-cw7u`) |
| `ZipHsaHrr19.csv.zip` | Dartmouth Atlas, 2019 zip code to hospital service area crosswalk |
| `states.zip` | Census Bureau, 2018 state borders (only for the map) |
| `wastewater.csv` | CDC, [wastewater data for SARS-CoV-2](https://data.cdc.gov/d/j9g8-acpt) |
| `er_visits.csv` | CDC, [ER visits for COVID-19, flu and RSV](https://data.cdc.gov/d/rdmq-nq56) |
| `variants/` | CDC, [SARS-CoV-2 variant proportions](https://data.cdc.gov/d/jr58-6ysp) |
| `positivity/` | CDC, county COVID-19 tests and cases as first posted ([daily](https://data.cdc.gov/d/8396-v7yb), [weekly](https://data.cdc.gov/d/dt66-w6m6)) |
| `hub/` | CDC ensemble forecasts for [COVID-19](https://github.com/reichlab/covid19-forecast-hub), [flu to 2023](https://github.com/cdcepi/Flusight-forecast-data) and [flu from 2023](https://github.com/cdcepi/FluSight-forecast-hub) |
| `flu_history/` | CDC [FluView](https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html), state reports since 2010 |
| `flu_labs/`, `ili/` | The same flu reports as first published, from [Delphi Epidata](https://cmu-delphi.github.io/delphi-epidata/) |
| `state_daily/` | Daily state hospital totals as first published, from Delphi Epidata |
| `ny/herds.csv` | New York State, [hospital beds by facility](https://health.data.ny.gov/d/jw46-jpb7) |
