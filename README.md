# Hospital Overload

Predicts which US hospitals are about to fill up, and how many patients each one will have, 1, 2 and 4 weeks ahead.

By Karan Bahl.

CDC's flu and COVID forecasts are made by state, but hospitals fill up one at a time. This forecasts each hospital on its
own, and it learns from about 2,900 of them at once, so a small hospital gets the benefit of everyone else's history.

1. **Filling up** (`scripts/07_filling_up.py`): ranks every hospital each week by its chance of passing 90% full. The top
   10% of that list catches 72% of the hospitals that actually fill up.
2. **Patient counts** (`scripts/06_patient_counts.py`): predicts how many patients each hospital will have, with a range.
   It's off by about 8 patients on average, at hospitals that average 168. Google's and Amazon's forecasting models are
   both further off.

![Map of US hospitals in one week of the 2023-24 season](figures/map.png)

*The week of January 7, 2024. 79 hospitals passed 90% full, and 59 of them were on the list made four weeks earlier.*

## Results

These are from the 2023-24 season.

**Filling up.** Share of the hospitals that filled up that were in the top 10% of the list.

| | 1 week ahead | 2 weeks | 4 weeks |
|---|---|---|---|
| **This model** | **74%** | **72%** | **71%** |
| The hospitals closest to full right now | 57% | 54% | 51% |

I also ran a smaller version on New York State's own daily bed reports. Trained on the national data through April
2024, it caught 56% over the 16 months after that. Checking just the top 10 hospitals each week caught
54%, compared to 32% for the 10 closest to full.

**Patient counts.** Average miss in patients per hospital, over 266,604 forecasts.

| | 1 week ahead | 2 weeks | 4 weeks |
|---|---|---|---|
| **This model** | **7.57** | **7.90** | **8.39** |
| Google TimesFM 2.5 | 7.85 | 8.15 | 8.79 |
| Amazon Chronos-2 | 8.17 | 8.53 | 9.28 |
| Average of now, the last 8 weeks and the last 26 | 8.27 | 8.58 | 9.25 |
| No change from now | 9.09 | 9.35 | 10.19 |

It's also 2.6% better than TimesFM on the weighted interval score, which grades the whole range and not just the best
guess. It was ahead in 31 of the 33 weeks.

## How it works

1. **The data.** Weekly bed counts for every US hospital from HHS, plus CDC wastewater, ER visits, COVID variants and lab
   tests, flu reports since 2010, and the CDC ensemble forecasts. The HHS file comes out about three weeks late, so a
   forecast for next week is really four weeks past the last numbers it has.
2. **Growth of COVID and flu.** Two smaller models estimate how fast each is growing in every state, and each hospital's
   own mix of patients turns that into a forecast for the hospital.
3. **Filling up.** LightGBM on 294 inputs, refitted every 4 weeks. A hospital counts if it is under 87% full now and then
   spends two weeks in a row at 90% or more.
4. **Patient counts.** XGBoost on the 80 most useful inputs, refitted every 13 weeks. The part I added is that it measures
   each hospital's changes against its own usual ups and downs, so a jump of 10 patients means more at a steady hospital
   than at a jumpy one. That made the forecasts 1.6% better than the same model without it.

## Running it

Requires Python 3.11+ and an NVIDIA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/00_download.py
python run_all.py
```

The main hospital file has to be saved by hand first. The link is in `data/raw/README.md`.

## Files

```
data/raw/               public data, not included (sources in data/raw/README.md)
data/patient_inputs.txt the 80 inputs the patient model uses
src/common.py           paths, seasons and shared helpers
scripts/                run in order by run_all.py
results/                results tables
figures/                the map above
```

| Script | What it does |
|---|---|
| `01_build_panel.py` | Cleans the hospital file into one weekly table |
| `02_outside_signals.py` | Wastewater, ER visits and CDC ensemble forecasts |
| `03_growth_forecasts.py` | How fast COVID and flu are growing in each state |
| `04_epidemic_model.py` | Simulates COVID and flu spread in each state |
| `05_build_inputs.py` | Each hospital's own history |
| `06_patient_counts.py` | Patient count model |
| `07_filling_up.py` | Filling up model |
| `08_comparisons.py` | TimesFM, Chronos-2 and the simple methods |
| `09_results.py` | Tables and map |
| `10_new_york.py` | Filling up in New York State |

## Data

All of it is public and none of it is included here. Hospitals stopped sending this data to HHS in April 2024, so the
results are on past seasons.
