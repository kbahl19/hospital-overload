"""Small epidemic model for COVID and flu in each state, and how each hospital follows its state.

For every state it tracks how many people can still catch each virus, rolls admissions forward six weeks and
turns them into patients. A second part learns how strongly each hospital moves with its state and gives the
chance that COVID and flu patients fill 5% or 10% of its beds. The model is refitted every 13 weeks, and every
forecast comes from a fit that only saw earlier weeks.

Writes data/processed/inputs/epidemic.parquet.
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import PROCESSED, hospitals, panel, save_inputs, wide

torch.set_num_threads(4)
SEED = 0
AHEAD = 6  # weeks rolled forward
STEPS, EPOCHS, BATCH = 300, 6, 6
TRAIN_DRAWS, DRAWS = 16, 64
MIN_ADM, MIN_SHARE = 1e-3, 0.005  # added before taking logs
LINES = (0.10, 0.05)  # share of beds with COVID or flu patients
LABEL_WEEKS = (2, 3, 5)
FIRST_TRAIN = pd.Timestamp("2020-11-15")
FIRST_FIT = pd.Timestamp("2021-03-07")
LAST_FIT = pd.Timestamp("2023-08-01") - pd.Timedelta(weeks=12)
LAST_WEEK = pd.Timestamp("2024-04-21")


# ---- how each hospital behaved in past waves

def later(a, weeks):
    """Move every column `weeks` to the right (left if negative), with blanks at the edge."""
    out = np.full_like(a, np.nan, dtype=float)
    if weeks > 0:
        out[:, weeks:] = a[:, :-weeks]
    elif weeks < 0:
        out[:, :weeks] = a[:, -weeks:]
    else:
        out[:] = a
    return out


def mean_of_others(m, state):
    """State mean without the hospital itself."""
    value, seen = np.nan_to_num(m), (~np.isnan(m)).astype(float)
    total = pd.DataFrame(value).groupby(state).transform("sum").to_numpy() - value
    count = pd.DataFrame(seen).groupby(state).transform("sum").to_numpy() - seen
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def past_covariance(x, y):
    """Covariance and variances of x and y over all earlier weeks, once there are 26 of them."""
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)

    def before(a):
        total = np.cumsum(a, axis=1)
        out = np.zeros_like(total, dtype=float)
        out[:, 1:] = total[:, :-1]
        return out

    n, sx, sy, sxx, syy, sxy = (before(a) for a in (ok.astype(float), x, y, x * x, y * y, x * y))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (sxy - sx * sy / n) / n, sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
    return [np.where(n >= 26, a, np.nan) for a in out]


def has_steady_link(own, state):
    """True once the hospital's correlation with its state can be measured at every shift of up to four weeks."""
    ok = np.ones(own.shape, bool)
    for shift in range(-4, 5):
        pair = (later(own, shift), state) if shift >= 0 else (own, later(state, -shift))
        _, vx, vy = past_covariance(*pair)
        with np.errstate(invalid="ignore"):
            ok &= (vx > 1e-10) & (vy > 1e-10)
    return ok


def runs(on):
    """First and last position of every stretch of True."""
    step = np.diff(np.r_[0, on.astype(int), 0])
    return list(zip(np.flatnonzero(step == 1), np.flatnonzero(step == -1) - 1))


def find_waves(f, least):
    """Waves in the share of a state's hospitals above the line, split where it falls and clearly rises again."""
    f = np.nan_to_num(f)
    on = f >= least
    for a, b in runs(~on):
        if a > 0 and b < len(f) - 1 and b - a + 1 <= 3:  # bridge gaps of up to three weeks
            on[a:b + 1] = True
    waves = []
    for start, end in runs(on):
        t = start + 1
        while t < end:
            top, coming = f[start:t].max(), f[t + 1:min(t + 7, end + 1)]
            if (f[t] <= 0.6 * top and len(coming) and coming.max() >= f[t] + 0.5 * (top - f[t])
                    and f[t] <= f[max(start, t - 1)] and f[t] <= f[t + 1]):
                waves.append((start, t))
                start = t + 1
                t = start + 1
                continue
            t += 1
        waves.append((start, end))
    return [(a, b) for a, b in waves if b - a >= 1 and f[a:b + 1].max() >= least]


def wave_size(own, others, state, line, least):
    """Mean height of each hospital's past waves against its state's, and whether it has been through one."""
    height, n, seen = (np.zeros(own.shape) for _ in range(3))
    above = pd.DataFrame(np.where(np.isnan(own), np.nan, (own >= line).astype(float))).groupby(state).mean()
    weeks = own.shape[1]
    for s in np.unique(state):
        i = np.flatnonzero(state == s)
        if len(i) < 5:
            continue
        for a, b in find_waves(above.loc[s].to_numpy(), least):
            first = a - 4
            if first < 7 or b + 1 >= weeks or b + 7 >= weeks:
                continue
            below = own[i, first - 1] < line - 0.1 * line
            if below.sum() < 5:
                continue
            span = slice(first - 2, min(b + 3, weeks - 5))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                size = np.log((np.nanmax(own[i, span], axis=1) + 0.005) / (np.nanmax(others[i, span], axis=1) + 0.005))
            use = ~np.isnan(own[i, first - 1])
            good = use & ~np.isnan(size)
            # a wave can be used from seven weeks after it ends
            height[i[good], b + 7] += size[good]
            n[i[good], b + 7] += 1
            seen[i[use & below], b + 7] += 1
    height, n = np.cumsum(height, axis=1), np.cumsum(n, axis=1)
    return np.where(n > 0, height / np.maximum(n, 1), np.nan), (np.cumsum(seen, axis=1) > 0).astype(float)


def past_behaviour(own, state):
    """Seven traits of each hospital from earlier weeks only: hospital x week x trait."""
    others = mean_of_others(own, state)
    size10, had10 = wave_size(own, others, state, 0.10, 0.10)
    size5, had5 = wave_size(own, others, state, 0.05, 0.20)
    linked = has_steady_link(own, others)
    cov, _, var = past_covariance(own, others)
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(var > 1e-10, cov / var, np.nan)
        top = [np.fmax.accumulate(np.where(np.isnan(a), -np.inf, a), axis=1) for a in (own, others)]
        peak = np.log((later(top[0], 1) + 0.005) / (later(top[1], 1) + 0.005))
    traits = [size10, size5, np.where(linked, peak, np.nan), slope, linked.astype(float), had10, had5]
    return np.stack(traits, axis=-1).astype(np.float32)


# ---- data

def tensor(a):
    return torch.tensor(np.asarray(a, dtype=np.float32))


def read_data():
    p, h = panel(), hospitals()
    share = wide(p, "resp_share")
    beds = wide(p, "beds")
    state = h["state"].to_numpy()
    assert (h["hospital_pk"].to_numpy() == share.index.to_numpy()).all()
    names, place = np.unique(state, return_inverse=True)

    def per_bed(count, bed_count):
        return (count.groupby(state).sum(min_count=1) / bed_count.groupby(state).sum(min_count=1)).reindex(names)

    sick, flu = wide(p, "resp_patients"), wide(p, "flu")
    ok = sick.notna() & beds.notna()
    sick_share = per_bed(sick.where(ok), beds.where(ok))
    flu_share = per_bed(flu.fillna(0).where(ok), beds.where(ok))
    adm = []
    for c in ("covid_adm", "flu_adm"):
        m = wide(p, c)
        adm.append(per_bed(m.where(beds.notna()), beds.where(m.notna())))
    adm[1] = adm[1].mask(np.broadcast_to(share.columns < "2021-10-01", adm[1].shape))  # hardly reported before then
    size = np.log(np.nan_to_num(h["median_beds"].to_numpy(float), nan=100) + 1)

    near = pd.read_parquet(PROCESSED / "neighbours.parquet")
    return {
        "index": share.index, "weeks": pd.DatetimeIndex(share.columns), "share": share, "place": place,
        "adm": tensor(np.stack([a.to_numpy() for a in adm])),  # virus x state x week
        "patients": tensor(np.stack([(sick_share - flu_share).to_numpy(), flu_share.to_numpy()])),
        "state_share": tensor(sick_share.to_numpy()),
        "own": tensor(np.log(np.nan_to_num(share.to_numpy(), nan=0.0).clip(min=0) + MIN_SHARE)),
        "size": tensor((size - size.mean()) / size.std()),
        "traits": past_behaviour(share.to_numpy(float), state),
        "edges": (torch.tensor(near["hospital"].to_numpy()), torch.tensor(near["neighbour"].to_numpy()),
                  tensor(near["weight"].to_numpy())),
    }


def crossings(share):
    """1 if the hospital rises from below the line to above it and stays there a week, 0 if it stays below."""
    out = np.full((len(LINES), len(LABEL_WEEKS), *share.shape), np.nan, np.float32)
    for i, line in enumerate(LINES):
        gap = 0.1 * line
        for j, h in enumerate(LABEL_WEEKS):
            then, after = share.shift(-h, axis=1), share.shift(-(h + 1), axis=1)
            y = np.where((then >= line + gap) & (after >= line + gap), 1.0, np.where(then < line, 0.0, np.nan))
            out[i, j] = np.where((share < line - gap) & then.notna(), y, np.nan)
    return out


# ---- model

class StateModel(nn.Module):
    """Admissions grow with transmission times the share still susceptible. Patients follow admissions."""

    def __init__(self):
        super().__init__()
        self.log_rho = nn.Parameter(torch.log(torch.tensor([0.5, 1.0])))  # infections per admission
        self.logit_omega = nn.Parameter(torch.logit(torch.tensor([1 / 40, 1 / 52])))  # immunity lost per week
        self.logit_s0 = nn.Parameter(torch.logit(torch.tensor([0.9, 0.7])))
        self.logit_phi = nn.Parameter(torch.logit(torch.tensor([0.7, 0.7])))  # how fast growth returns to normal
        self.season = nn.Parameter(torch.zeros(2, 5))
        self.stay = nn.Parameter(torch.log(torch.expm1(torch.tensor([[0.6, 0.3, 0.1, 0.05, 0.02]] * 2))))
        self.log_su = nn.Parameter(torch.log(torch.tensor([0.15, 0.15])))
        self.log_se = nn.Parameter(torch.log(torch.tensor([0.08, 0.08])))

    def susceptible(self, adm):
        """Share of each state still susceptible at the start of every week."""
        rho, omega = torch.exp(self.log_rho)[:, None], torch.sigmoid(self.logit_omega)[:, None]
        s = torch.sigmoid(self.logit_s0)[:, None].expand(adm.shape[0], adm.shape[1])
        out = [s]
        for t in range(1, adm.shape[2]):
            s = (s - rho * adm[:, :, t - 1] + omega * (1 - s)).clamp(0.02, 1.0)
            out.append(s)
        return torch.stack(out, -1)

    def usual_growth(self, week):
        w = 2 * math.pi * week / 52
        waves = [torch.ones_like(w), torch.sin(w), torch.cos(w), torch.sin(2 * w), torch.cos(2 * w)]
        return torch.stack(waves, -1) @ self.season.T

    def forward(self, adm, patients, week, start, draws):
        """Roll forward from each start week. Returns growth now, log susceptible share, log admissions and
        log share of beds with COVID or flu patients, the last two for weeks 0 to 6."""
        adm = torch.nan_to_num(adm, nan=0.0)
        viruses, states, weeks = adm.shape
        shape = (draws, viruses, states, len(start))
        left = self.susceptible(adm)[:, :, start]
        log_adm = torch.log(adm[:, :, start] + MIN_ADM)
        growth = (log_adm - torch.log(adm[:, :, (start - 2).clamp(min=0)] + MIN_ADM)) / 2
        now = torch.nan_to_num(growth) - torch.log(left)
        per_virus = lambda x: x[None, :, None, None]
        u = now[None].expand(shape) + per_virus(torch.exp(self.log_su)) * torch.randn(shape)
        phi, rho = per_virus(torch.sigmoid(self.logit_phi)), per_virus(torch.exp(self.log_rho))
        omega, noise = per_virus(torch.sigmoid(self.logit_omega)), per_virus(torch.exp(self.log_se))

        path = [log_adm[None].expand(shape)]
        s, last = left[None].expand(shape), adm[:, :, start][None].expand(shape)
        for h in range(1, AHEAD + 1):
            then = (start + h).clamp(max=weeks - 1)
            usual = self.usual_growth(week[then] + (start + h - then).float()).permute(1, 0)[None, :, None, :]
            g = phi**h * u + (1 - phi**h) * usual + torch.log(s)
            path.append(path[-1] + (g + noise * torch.randn(shape)))
            s = (s - rho * last + omega * (1 - s)).clamp(0.02, 1.0)
            last = (torch.exp(path[-1]) - MIN_ADM).clamp(min=0)
        path = torch.stack(path, -1)

        # Patients scale with the last five weeks of admissions.
        stay = nn.functional.softplus(self.stay)
        k = stay.shape[1]
        recent = adm[:, :, (start[:, None] - torch.arange(k)).clamp(min=0)].flip(-1)[None].expand(*shape, k)
        full = torch.cat([recent[..., :-1], (torch.exp(path) - MIN_ADM).clamp(min=0)], -1)
        load = [(full[..., h:h + k].flip(-1) * stay[None, :, None, None, :]).sum(-1) for h in range(AHEAD + 1)]
        load = torch.stack(load, -1)
        today = torch.nan_to_num(patients[:, :, start], nan=0.0)[None, ..., None]
        total = ((today + 1e-4) * (load + 2e-3) / (load[..., :1] + 2e-3)).sum(1)
        return now, torch.log(left), path, torch.log(total + MIN_SHARE)


class HospitalModel(nn.Module):
    """Each hospital moves with its state, by its own amount and towards its own level."""

    def __init__(self, n, traits):
        super().__init__()
        self.level = nn.Parameter(torch.zeros(n))
        self.trait_net = nn.Sequential(nn.Linear(2 * traits + 1, 16), nn.Tanh(), nn.Linear(16, 2))
        nn.init.zeros_(self.trait_net[-1].weight)
        nn.init.zeros_(self.trait_net[-1].bias)
        self.width_net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))
        self.pull = nn.Parameter(torch.tensor(0.5))
        self.eta = nn.Parameter(torch.tensor(-1.0))
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.lam = nn.Parameter(torch.tensor(2.0))
        self.rho = nn.Parameter(torch.tensor(1.5))
        self.base = nn.Parameter(torch.tensor(0.0))

    def forward(self, state_path, own, size, traits):
        """Chance of crossing each line by each label week: line x label week x hospital x start week."""
        flat = size[:, None].expand(own.shape)
        out = self.trait_net(torch.cat([traits, flat[..., None]], -1))
        level = self.base + self.level[:, None] + out[..., 0]
        pull = nn.functional.softplus(self.pull + out[..., 1])
        eta, tau = torch.sigmoid(self.eta), nn.functional.softplus(self.tau) + 0.1
        lam, rho = torch.sigmoid(self.lam), torch.sigmoid(self.rho)
        path = torch.cat([state_path[..., :1], lam * state_path[..., 1:] + (1 - lam) * state_path[..., :-1]], -1)
        below = lambda z: 0.5 * (1 + torch.erf(z / math.sqrt(2)))
        result = []
        for line in LINES:
            line = float(np.log(line * 1.1 + MIN_SHARE))
            row = []
            for first in LABEL_WEEKS:
                z = []
                for h in (first, first + 1):
                    drift = (1 - torch.exp(-h / tau)) * eta * (level + path[..., h] - own)
                    middle = own + pull * (path[..., h] - state_path[..., 0]) + drift
                    about = [flat, own, torch.full_like(own, h / AHEAD), torch.full_like(own, line)]
                    width = nn.functional.softplus(self.width_net(torch.stack(about, -1)))[..., 0] + 0.02
                    z.append((middle - line) / width)
                together, apart = below(torch.minimum(*z)), below(z[0]) * below(z[1])
                row.append((rho * together + (1 - rho) * apart).mean(0))
            result.append(torch.stack(row))
        return torch.stack(result)


def crps(draws, y, ok):
    """Mean distance between a set of draws and what happened (0 is perfect)."""
    n = draws.shape[0]
    rank = torch.arange(1, n + 1, dtype=draws.dtype).view(-1, *([1] * (draws.dim() - 1)))
    spread = ((2 * rank - n - 1) * torch.sort(draws, 0)[0]).sum(0) / (n * n)
    ok = ok.float()
    return (((draws - y[None]).abs().mean(0) - spread) * ok).sum() / ok.sum().clamp(min=1)


def scale_traits(traits, known):
    """Standardise on the training weeks, clip, and flag missing values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # early on, some traits have no values yet
        mean, sd = np.nanmean(traits[:, known], axis=(0, 1)), np.nanstd(traits[:, known], axis=(0, 1)) + 1e-6
    z = np.clip((traits - mean) / sd, -5, 5)
    return tensor(np.concatenate([np.nan_to_num(z, nan=0.0), np.isnan(z)], axis=-1))


def fit(d, labels, cut):
    """Fit on weeks before `cut`. First the states alone, then states and hospitals together."""
    torch.manual_seed(SEED)
    weeks, n_weeks = d["weeks"], len(d["weeks"])
    end = int(np.searchsorted(weeks, cut))
    week = tensor(weeks.isocalendar().week.to_numpy().astype(float))
    traits = scale_traits(d["traits"], np.asarray(weeks < cut))
    state_model, hospital_model = StateModel(), HospitalModel(len(d["index"]), d["traits"].shape[2])

    log_adm, adm_ok = torch.log(torch.nan_to_num(d["adm"], nan=0.0) + MIN_ADM), ~torch.isnan(d["adm"])
    log_share = torch.log(torch.nan_to_num(d["state_share"], nan=0.0).clamp(min=0) + MIN_SHARE)
    share_ok = ~torch.isnan(d["state_share"])
    steps = torch.arange(1, AHEAD + 1)

    def state_loss(start):
        _, _, path, share = state_model(d["adm"], d["patients"], week, start, TRAIN_DRAWS)
        then = start[:, None] + steps
        known = then < end
        then = then.clamp(max=n_weeks - 1)
        a = crps(path[..., 1:], log_adm[:, :, then], adm_ok[:, :, then] & adm_ok[:, :, start][..., None] & known)
        b = crps(share[..., 1:], log_share[:, then], share_ok[:, then] & share_ok[:, start][..., None] & known)
        return a + 2 * b, share

    starts = np.flatnonzero((weeks >= FIRST_TRAIN) & (weeks + pd.Timedelta(weeks=AHEAD + 1) < cut))
    starts = torch.tensor(starts)
    optimizer = torch.optim.Adam(state_model.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(STEPS):
        loss, _ = state_loss(starts)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(state_model.parameters(), 5.0)
        optimizer.step()

    last_label = torch.arange(n_weeks) + torch.tensor(LABEL_WEEKS)[:, None] + 1
    y_all = torch.where((last_label < end)[None, :, None, :], torch.tensor(labels), torch.nan)
    has_label = (~torch.isnan(y_all)).any(0).any(0).any(0).numpy()
    starts = torch.tensor(np.flatnonzero(has_label & (weeks >= FIRST_TRAIN)))
    a, b, weight = d["edges"]
    parameters = [*state_model.parameters(), *hospital_model.parameters()]
    optimizer = torch.optim.Adam([{"params": state_model.parameters(), "lr": 0.003},
                                  {"params": hospital_model.parameters(), "lr": 0.01}])
    for _ in range(EPOCHS):
        order = starts[torch.randperm(len(starts))]
        for start in order.split(BATCH):
            loss, share = state_loss(start)
            chance = hospital_model(share[:, d["place"]], d["own"][:, start], d["size"], traits[:, start])
            chance = chance.clamp(1e-6, 1 - 1e-6)
            y = y_all[:, :, :, start]
            ok = ~torch.isnan(y)
            y = torch.nan_to_num(y)
            miss = -(y * torch.log(chance) + (1 - y) * torch.log(1 - chance))
            miss = (miss * ok).sum() / ok.sum().clamp(min=1)
            level = hospital_model.level  # neighbours should have similar levels
            smooth = (weight * (level[a] - level[b]) ** 2).sum() / weight.sum()
            loss = loss + 10 * miss + 0.01 * (level**2).mean() + smooth
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            optimizer.step()
    return state_model, hospital_model, week, traits


def forecast(d, models, start, out):
    """Fill the output tables for the given weeks."""
    state_model, hospital_model, week, traits = models
    place = d["place"]
    with torch.no_grad():
        for s in torch.tensor(start).split(8):
            now, left, path, share = state_model(d["adm"], d["patients"], week, s, DRAWS)
            chance = hospital_model(share[:, place], d["own"][:, s], d["size"], traits[:, s])
            path, share, s = path.median(0).values, share.median(0).values, s.numpy()
            for h in (2, 3, 5, 6):
                out[f"epi_strain_d{h}"][:, s] = (share[..., h] - share[..., 0])[place]
            for v, virus in enumerate(("covid", "flu")):
                for h in (2, 5):
                    out[f"epi_{virus}_d{h}"][:, s] = (path[v, ..., h] - path[v, ..., 0])[place]
                out[f"epi_{virus}_u"][:, s] = now[v][place]
                out[f"epi_{virus}_left"][:, s] = left[v][place]
            out["epi_cross10"][:, s], out["epi_cross5"][:, s] = chance[0, 2], chance[1, 2]


def main():
    d = read_data()
    labels = crossings(d["share"])
    weeks = d["weeks"]
    names = ["epi_strain_d2", "epi_strain_d3", "epi_strain_d5", "epi_strain_d6", "epi_covid_d2", "epi_flu_d2",
             "epi_covid_d5", "epi_flu_d5", "epi_covid_u", "epi_flu_u", "epi_covid_left", "epi_flu_left",
             "epi_cross10", "epi_cross5"]
    out = {n: np.full(d["share"].shape, np.nan, np.float32) for n in names}
    cuts = [*pd.date_range(FIRST_FIT, LAST_FIT, freq="91D", inclusive="left"), LAST_FIT]
    for cut, end in zip(cuts, [*cuts[1:], LAST_WEEK + pd.Timedelta(days=1)]):
        models = fit(d, labels, cut)
        forecast(d, models, np.flatnonzero((weeks >= cut) & (weeks < end)), out)
        print(f"fitted on weeks before {cut.date()}, used until {end.date()}", flush=True)
    save_inputs("epidemic", {n: pd.DataFrame(a, index=d["index"], columns=weeks) for n, a in out.items()})


if __name__ == "__main__":
    main()
