"""Forecast how many patients each hospital will have 1, 2 and 4 weeks ahead.

One model is trained on every hospital at once. It learns the change in patients compared with how much that hospital
usually moves, so a jump of 10 patients counts for more at a steady hospital than at a jumpy one. It is refitted every
13 weeks on the three years before, and gives a range as well as a best guess.

The 80 inputs in data/patient_inputs.txt were picked by one early fit on weeks before December 2021.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FORECASTS, QUANTILES, ROOT, SEASONS, STEPS, WEEKS_AHEAD, beds, model_inputs, names_for, states

SEASON = "2023-24"
LEVELS = [0.025, 0.1, 0.3, 0.5, 0.7, 0.9, 0.975]  # fitted levels, the others are interpolated
REFIT, TRAIN_WEEKS, TRAIN_ROWS, TREES = 13, 156, 400_000, 200
PARAMS = dict(objective="reg:quantileerror", tree_method="hist", device="cuda", learning_rate=0.1, max_depth=5,
              min_child_weight=200, colsample_bytree=0.8, subsample=0.8, max_bin=64,
              quantile_alpha=np.array(LEVELS))


def roll(a, weeks, how="mean"):
    return getattr(pd.DataFrame(a.T).rolling(weeks, min_periods=1), how)().to_numpy().T


def moved(a, weeks):
    out = np.full(a.shape, np.nan)
    out[:, weeks:] = a[:, weeks:] - a[:, :-weeks]
    return out


def usual_swing(y):
    """How far each hospital's log patient count usually moves over the forecast window, from the last 52 weeks.

    Hospitals with little history are pulled toward hospitals of the same size. Also returns the usual swing for that
    size and the number of weeks of history.
    """
    means, counts = [], []
    for step in STEPS:
        move = np.abs(moved(y, step))
        cap = 4 * np.maximum(roll(move, 52, "median"), 0.02)  # one reporting glitch can't set the swing
        means.append(roll(np.minimum(move, cap), 52))
        counts.append(roll(np.isfinite(move).astype(float), 52, "sum"))
    own, history, size = np.nanmean(means, axis=0), np.mean(counts, axis=0), roll(y, 52)
    same_size = np.full(y.shape, np.nan)
    for t in range(y.shape[1]):
        ok = np.isfinite(own[:, t]) & np.isfinite(size[:, t])
        if ok.sum() < 500:
            same_size[:, t] = 0.07 + 0.9 / np.sqrt(np.exp(size[:, t]) + 1)
            continue
        bins = np.array_split(np.flatnonzero(ok)[np.argsort(size[ok, t])], 25)
        same_size[:, t] = np.interp(size[:, t], [np.median(size[b, t]) for b in bins],
                                    [np.median(own[b, t]) for b in bins])
    swing = np.where(np.isfinite(own), (history * np.nan_to_num(own) + 12 * same_size) / (history + 12), same_size)
    return np.clip(swing, 0.02, 0.8), same_size, history


def swing_inputs(y, patients, state, swing, same_size, history):
    """Recent moves measured against the hospital's usual swing, alone and compared with its state."""
    move = {w: moved(y, w) for w in (1, 2, 4)}
    both = np.isfinite(y) & np.isfinite(np.column_stack([np.full((len(y), 4), np.nan), y[:, :-4]]))
    count = np.nan_to_num(patients)
    state_move = np.full(y.shape, np.nan)
    for s in np.unique(state):
        here = state == s
        now = (count[here] * both[here]).sum(axis=0)
        before = np.r_[np.full(4, np.nan), (count[here][:, :-4] * both[here][:, 4:]).sum(axis=0)]
        state_move[here] = np.log((now + 1) / (before + 1))
    own_move = move[4] - state_move
    clip = lambda a: np.clip(a, -6, 6)
    x = [np.log(swing), np.log(same_size), np.minimum(history, 52),
         roll(np.minimum(np.abs(move[1]), 4 * swing), 26) / swing,
         roll(np.minimum(np.abs(move[4]), 4 * swing), 8) / swing,
         roll(np.minimum(np.abs(own_move), 4 * swing), 26) / swing,
         clip(roll(np.clip(own_move, -4 * swing, 4 * swing), 26) / swing)]
    x += [clip(move[w] / swing) for w in move] + [clip(own_move / swing)]
    x += [clip((y - roll(y, w)) / swing) for w in (4, 13, 52)]
    return np.stack(x, axis=2).astype(np.float32)


class PatientModel:
    def __init__(self):
        patients = beds()["used"].loc[:, :SEASONS[SEASON][1]]
        self.hospitals, self.weeks = patients.index, pd.DatetimeIndex(patients.columns)
        self.patients = patients.to_numpy("float32")
        self.y = np.log1p(np.maximum(self.patients, 0))
        swing, same_size, history = usual_swing(self.y)
        self.swing = swing_inputs(self.y, self.patients, states(self.hospitals), swing, same_size, history)
        self.spread = np.sqrt(swing / 0.09)
        self.weight = np.clip(self.spread * self.patients / np.maximum(roll(self.patients, 52), 1), 0.05, 8)

        x = model_inputs()
        picked = set((ROOT / "data" / "patient_inputs.txt").read_text().split())
        self.columns = {s: [c for c in names_for(s, x.columns) if c.removesuffix(f"_h{s}") in picked] for s in STEPS}
        used = list(dict.fromkeys(c for s in STEPS for c in self.columns[s]))
        rows = pd.MultiIndex.from_product([self.hospitals, self.weeks])
        self.place = {c: j for j, c in enumerate(used)}
        self.inputs = x[used].reindex(rows).to_numpy(np.float32).reshape(len(self.hospitals), len(self.weeks), -1)

    def table(self, i, t, step):
        """Inputs for hospitals i at weeks t."""
        target = pd.DatetimeIndex(self.weeks[0] + pd.to_timedelta((t + step) * 7, unit="D"))
        angle = (target.day_of_year.to_numpy() - 1) / 365.25 * 2 * np.pi
        columns = [self.place[c] for c in self.columns[step]]
        x = np.column_stack([self.inputs[i, t][:, columns], self.swing[i, t], np.sin(angle), np.cos(angle),
                             np.full(len(i), step)]).astype(np.float32)
        x[~np.isfinite(x)] = np.nan
        return x

    def fit(self, now):
        """Train on forecasts whose outcome was known by week `now`."""
        known, rows = np.isfinite(self.patients), []
        for step in STEPS:
            t = np.arange(max(0, now - TRAIN_WEEKS), now - step + 1)
            i, j = np.nonzero(known[:, t] & known[:, t + step])
            rows.append(np.column_stack([i, t[j], np.full(len(i), step)]))
        rows, rng = np.concatenate(rows), np.random.default_rng(now)
        rows = rows[np.sort(rng.choice(len(rows), min(len(rows), TRAIN_ROWS), replace=False))]
        x, z, w = [], [], []
        for step in STEPS:
            i, t = rows[rows[:, 2] == step][:, :2].T
            x.append(self.table(i, t, step))
            z.append((self.y[i, t + step] - self.y[i, t]) / self.spread[i, t])
            w.append(self.weight[i, t])
        data = xgb.QuantileDMatrix(np.concatenate(x), np.concatenate(z), weight=np.concatenate(w),
                                   max_bin=PARAMS["max_bin"])
        return xgb.train({**PARAMS, "seed": 7 * now}, data, TREES)

    def predict(self, model, i, now, step):
        z = np.sort(model.inplace_predict(self.table(i, np.full(len(i), now), step)), axis=1)
        at, want = norm.ppf(LEVELS), norm.ppf(QUANTILES)
        j = np.clip(np.searchsorted(at, want) - 1, 0, len(at) - 2)
        part = (want - at[j]) / (at[j + 1] - at[j])
        z = z[:, j] * (1 - part) + z[:, j + 1] * part
        q = np.exp(self.y[i, now])[:, None] * np.exp(z * self.spread[i, now][:, None]) - 1
        return np.maximum(np.sort(q, axis=1), 0)


def main():
    m = PatientModel()
    enough = pd.DataFrame(m.patients.T).rolling(52, min_periods=26).count().to_numpy().T >= 26
    first, last = SEASONS[SEASON]
    season = [t for t in np.flatnonzero((m.weeks >= first) & (m.weeks <= last)) if t + STEPS[0] < len(m.weeks)]
    out = []
    for n, now in enumerate(season):
        if n % REFIT == 0:
            model = m.fit(now)
            print(f"fitted on weeks up to {m.weeks[now].date()}", flush=True)
        for step in STEPS:
            if now + step >= len(m.weeks):
                continue
            i = np.flatnonzero(np.isfinite(m.patients[:, now]) & np.isfinite(m.patients[:, now + step]) & enough[:, now])
            if len(i):
                q = pd.DataFrame(m.predict(model, i, now, step), columns=[f"q{v}" for v in QUANTILES]).astype("float32")
                q.insert(0, "hospital_pk", m.hospitals[i])
                q.insert(1, "week", m.weeks[now])
                q.insert(2, "weeks_ahead", WEEKS_AHEAD[step])
                out.append(q.assign(actual=m.patients[i, now + step]))
    out = pd.concat(out, ignore_index=True)
    FORECASTS.mkdir(parents=True, exist_ok=True)
    out.to_parquet(FORECASTS / "patients.parquet", index=False)
    print(f"wrote patients.parquet: {len(out):,} forecasts for {out['hospital_pk'].nunique():,} hospitals")


if __name__ == "__main__":
    main()
