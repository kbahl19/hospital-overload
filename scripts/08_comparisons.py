"""Forecasts from other methods, for the same hospitals and weeks.

Google's TimesFM 2.5 and Amazon's Chronos-2 forecast each hospital from its own history.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timesfm
import torch
from chronos import BaseChronosPipeline
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FORECASTS, QUANTILES, ROWS, WEEKS_AHEAD, beds, rolling

HISTORY, BATCH = 256, 512
COLUMNS = [f"q{v}" for v in QUANTILES]
STEP = {weeks: step for step, weeks in WEEKS_AHEAD.items()}


def google():
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=HISTORY, max_horizon=8, normalize_inputs=True,
                                         use_continuous_quantile_head=True, fix_quantile_crossing=True,
                                         per_core_batch_size=256))

    def forecast(history):
        _, q = model.forecast(horizon=8, inputs=list(history))
        q = np.sort(np.asarray(q)[:, :, 1:10], axis=2)
        # it gives the 10% to 90% levels, so the outer ones come from a normal curve
        sd = (q[:, :, 8:] - q[:, :, :1]) / 2.563
        low, high = (q[:, :, 4:5] + sd * norm.ppf(v) for v in ([0.025, 0.05], [0.95, 0.975]))
        return np.concatenate([low, q, high], axis=2)
    return forecast


def amazon():
    model = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cuda", torch_dtype=torch.float32)

    def forecast(history):
        x = torch.tensor(history, dtype=torch.float32).unsqueeze(1)
        q, _ = model.predict_quantiles(x, prediction_length=8, quantile_levels=QUANTILES)
        return np.stack([v[0].cpu().numpy() for v in q])
    return forecast


def from_history(forecast, rows, patients):
    """One forecast per row, from the hospital's last 256 weeks."""
    out = np.full((len(rows), len(QUANTILES)), np.nan)
    y, step = patients.to_numpy(float), rows["weeks_ahead"].map(STEP).to_numpy()
    i, t = patients.index.get_indexer(rows["hospital_pk"]), patients.columns.get_indexer(rows["week"])
    for now in np.unique(t):
        here = np.unique(i[t == now])
        history = np.full((len(here), HISTORY), np.nan)
        past = y[here, max(0, now - HISTORY + 1):now + 1]
        history[:, HISTORY - past.shape[1]:] = past
        q = np.concatenate([forecast(history[n:n + BATCH]) for n in range(0, len(here), BATCH)])
        at = t == now
        out[at] = q[np.searchsorted(here, i[at]), step[at] - 1]
    return np.maximum(np.sort(out, axis=1), 0)


def simple_methods(m, rows):
    """Patients: no change, and the average of now, the last 8 weeks and the last 26. Filling up: closest to full now."""
    y = np.log1p(m["used"])
    average = np.expm1((y + rolling(y, 8, "mean", 3) + rolling(y, 26, "mean", 8)) / 3)
    at = pd.MultiIndex.from_frame(rows[ROWS])
    value = lambda table, at: table.stack(future_stack=True).reindex(at).to_numpy()
    rows = rows.assign(no_change=value(m["used"], at), average=value(average, at))
    rows["average"] = rows["average"].fillna(rows["no_change"])
    rows.to_parquet(FORECASTS / "patients_simple.parquet", index=False)

    rows = pd.read_parquet(FORECASTS / "filling_up.parquet", columns=ROWS + ["weeks_ahead"])
    rows["closest"] = value(m["occ"], pd.MultiIndex.from_frame(rows[ROWS]))
    rows.to_parquet(FORECASTS / "filling_up_simple.parquet", index=False)
    print("wrote the simple methods")


def main():
    m = beds()
    rows = pd.read_parquet(FORECASTS / "patients.parquet", columns=ROWS + ["weeks_ahead"])
    for name, load in (("google", google), ("amazon", amazon)):
        q = pd.DataFrame(from_history(load(), rows, m["used"]), columns=COLUMNS).astype("float32")
        pd.concat([rows, q], axis=1).to_parquet(FORECASTS / f"patients_{name}.parquet", index=False)
        print(f"wrote patients_{name}.parquet", flush=True)
        torch.cuda.empty_cache()
    simple_methods(m, rows)


if __name__ == "__main__":
    main()
