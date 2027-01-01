"""Build the inputs that come from the hospital file itself.

  own          each hospital's recent weeks, and the average of the other hospitals in its state
  trends       how full of COVID and flu patients it usually gets, how noisy its counts are, where the wave is
  projections  simple growth projections of its COVID and flu patients 4, 5 and 7 weeks past the last week
  bed_history  how full it has been over the past two years, next to its state and the country

Every value in a week uses that week and earlier ones only. state_daily.parquet was already out on the forecast date.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import (PROCESSED, STEPS, beds, change, hospitals, lag, panel, rolling, same_for_all, save_inputs,
                        spread_rows, states, wide)


def week_of_year(m):
    return pd.DatetimeIndex(m.columns).isocalendar().week.to_numpy().astype(float)


def mean_of_others(m, group):
    """Mean over the other hospitals of the group."""
    value, seen = m.fillna(0).to_numpy(), m.notna().to_numpy().astype(float)
    total = pd.DataFrame(value).groupby(group).transform("sum").to_numpy() - value
    count = pd.DataFrame(seen).groupby(group).transform("sum").to_numpy() - seen
    return pd.DataFrame(np.where(count > 0, total / np.maximum(count, 1), np.nan), index=m.index, columns=m.columns)


# ---- own

def read_weekly(p):
    """Occupancy, respiratory share and patients per bed, one row per hospital."""
    m = {c: wide(p, c) for c in ("occ", "icu_occ", "resp_share", "beds")}
    m["thr"] = lag(m["occ"].T.rolling(52, min_periods=26).quantile(0.9).T, 1)
    for name, column in (("covid_pts", "covid"), ("flu_pts", "flu"), ("covid_adm", "covid_adm"),
                         ("flu_adm", "flu_adm"), ("er", "er")):
        m[name] = wide(p, column) / m["beds"]
    return m


def own_inputs(m, state):
    occ, resp = m["occ"], m["resp_share"]
    per_bed = ("covid_pts", "flu_pts", "covid_adm", "flu_adm", "er")
    out = {"occ": occ, **{f"occ_lag{k}": lag(occ, k) for k in (1, 2, 3, 4)}}
    out.update(occ_d1=change(occ, 1), occ_d4=change(occ, 4), thr=m["thr"], gap_to_thr=occ - m["thr"],
               occ_mean8=rolling(occ, 8, "mean", 4), occ_std8=rolling(occ, 8, "std", 4),
               occ_max8=rolling(occ, 8, "max", 4), resp_share=resp)
    out.update({f"resp_d{k}": change(resp, k) for k in (1, 2, 4)})
    out["resp_growth2"] = np.log((resp + 0.005) / (lag(resp, 2) + 0.005))
    out.update(icu_occ=m["icu_occ"], icu_d1=change(m["icu_occ"], 1), log_beds=np.log(m["beds"]))
    for name in per_bed:
        out.update({name: m[name], f"{name}_d1": change(m[name], 1), f"{name}_d2": change(m[name], 2)})
    angle = 2 * np.pi * week_of_year(occ) / 52
    out.update(woy_sin=same_for_all(np.sin(angle), occ), woy_cos=same_for_all(np.cos(angle), occ))

    above = (occ > m["thr"]).astype(float).where(occ.notna() & m["thr"].notna())
    shared = {"occ": occ, "gap_to_thr": occ - m["thr"], "in_surge": above, "resp_share": resp,
              **{name: m[name] for name in per_bed}}
    for name, x in shared.items():
        x = mean_of_others(x, state)
        out.update({f"st_{name}": x, f"st_{name}_d1": change(x, 1), f"st_{name}_d2": change(x, 2)})
    return out


# ---- trends

def log_ratio(a, b):
    return np.log((a + 1e-3) / (b + 1e-3))


def count_change(a, b):
    """Change in a patient count next to the noise expected for a count that size."""
    return (a - b) / np.sqrt(a + b + 1)


def trend_inputs(p, m, state):
    resp, bed = m["resp_share"], m["beds"]
    seen = resp.notna()
    patients, covid, flu = resp * bed, m["covid_pts"] * bed, m["flu_pts"] * bed
    at5, at10 = (resp >= 0.05).astype(float).where(seen), (resp >= 0.10).astype(float).where(seen)
    by_state = lambda x: x.where(seen).groupby(state).sum(min_count=1)
    to_hospitals = lambda x: spread_rows(x, state, resp.index)
    st, st_covid, st_flu = (by_state(x) / by_state(bed) for x in (patients, covid, flu))

    # how often and how high
    out = {"fw5": at5.T.expanding(min_periods=4).mean().T, "fw10": at10.T.expanding(min_periods=4).mean().T,
           "fw5_52": rolling(at5, 52, "mean", 8), "fw10_52": rolling(at10, 52, "mean", 8),
           "rmean52": rolling(resp, 52, "mean", 8), "rq90_52": resp.T.rolling(52, min_periods=8).quantile(0.9).T,
           "pmax_old": lag(resp, 8).T.expanding(min_periods=1).max().T, "max8": rolling(resp, 8, "max")}
    out["r_over_max8"] = resp / out["max8"].where(out["max8"] > 0)
    here = to_hospitals(st)
    out["relst52"] = rolling(resp / here.where(here > 0.005), 52, "mean", 8)

    # size of the counts and of their usual noise
    smooth, step = rolling(resp, 3, "mean", 2), change(resp, 1)
    noise = rolling(step, 12, "std", 6)
    noise = noise.mask(noise < 1e-7, 0)  # a share that never moved has no noise, only rounding error
    need = {n: (share * 1.1 - resp) * bed for n, share in (("5", 0.05), ("10", 0.10))}
    flu_hidden = wide(p, "flu_hidden")
    out.update(pts=patients, pz1=count_change(patients, lag(patients, 1)), pz2=count_change(patients, lag(patients, 2)),
               rs3=smooth, rs3_d2=change(smooth, 2), sd12=noise, gz=change(resp, 2) / noise.where(noise > 0),
               need5=need["5"], need10=need["10"], need5_z=need["5"] / np.sqrt(patients + 1),
               need10_z=need["10"] / np.sqrt(patients + 1), cov_sup=wide(p, "covid_hidden"), flu_sup=flu_hidden,
               flu_sup4=rolling(flu_hidden, 4, "sum"))

    # where the state and the country are in the wave, and which virus drives it
    growth = {k: log_ratio(x, lag(x, 1)) for k, x in (("all", st), ("flu", st_flu), ("covid", st_covid))}
    high, low = rolling(st, 12, "max"), rolling(st, 12, "min")
    weeks_since = st.T.rolling(12, min_periods=1).apply(lambda a: len(a) - 1 - np.nanargmax(a), raw=True).T
    of_state = {"st_g1": growth["all"], "st_g2": log_ratio(st, lag(st, 2)), "st_acc": change(growth["all"], 1),
                "st_flufrac": st_flu / (st_flu + st_covid), "st_flu_g2": log_ratio(st_flu, lag(st_flu, 2)),
                "st_cov_g2": log_ratio(st_covid, lag(st_covid, 2)), "st_flu_acc": change(growth["flu"], 1),
                "st_cov_acc": change(growth["covid"], 1), "st_over_max12": st / high,
                "st_wks_since_max12": weeks_since, "st_over_min12": log_ratio(st, low)}
    out.update({k: to_hospitals(x) for k, x in of_state.items()})
    nation, nat_covid, nat_flu = (x.where(seen).sum() / bed.where(seen).sum() for x in (patients, covid, flu))
    out["nat_flufrac"] = same_for_all(nat_flu / (nat_flu + nat_covid), resp)
    out["nat_g2"] = same_for_all(log_ratio(nation, nation.shift(2)), resp)
    out["nat_over_max12"] = same_for_all(nation / nation.rolling(12, min_periods=1).max(), resp)
    out.update(flufrac=flu / (flu + covid), flu_pz2=count_change(flu, lag(flu, 2)),
               cov_pz2=count_change(covid, lag(covid, 2)), acc=change(step, 1))
    return {f"trend_{k}": x for k, x in out.items()}


# ---- projections, on plain arrays with one row per hospital or state

def back(a, weeks):
    out = np.full_like(a, np.nan)
    out[:, weeks:] = a[:, :-weeks]
    return out


def last_weeks(a, weeks, how, least):
    return rolling(pd.DataFrame(a), weeks, how, least).to_numpy()


def growth_rate(a, floor, weeks=2):
    """Log growth per week over the last `weeks` weeks, held between -0.5 and 0.5."""
    return np.clip((np.log(a + floor) - np.log(back(a, weeks) + floor)) / weeks, -0.5, 0.5)


def damped(weeks, keep=0.75):
    """Weeks of growth left when it fades by a quarter each week."""
    weeks = np.maximum(weeks, 0.0)
    return keep * (1 - keep**weeks) / (1 - keep)


def stay_and_arrive(census, admissions):
    """Each week, fit census = stay * last census + arrive * admissions on the past 26 weeks of each state."""
    stay, arrive = np.full_like(census, np.nan), np.full_like(census, np.nan)
    for i in range(len(census)):
        for t in range(27, census.shape[1]):
            y, before, new = census[i, t - 25:t + 1], census[i, t - 26:t], admissions[i, t - 25:t + 1]
            ok = ~(np.isnan(y) | np.isnan(before) | np.isnan(new))
            y, before, new = y[ok], before[ok], new[ok]
            if ok.sum() < 12 or y.sum() <= 0:
                continue
            a, b = np.linalg.lstsq(np.stack([before, new], axis=1), y, rcond=None)[0]
            s, n = np.clip(a, 0, 0.95), max(b, 0.0)
            if n == 0 or s != a:  # out of range: hold stay there and refit arrivals
                n = max(((y - s * before) * new).sum() / max((new**2).sum(), 1e-12), 0.0)
            stay[i, t], arrive[i, t] = s, n
    return stay, arrive


def others_rising(rising, group):
    """Share of the group's other hospitals whose patients rose."""
    return mean_of_others(pd.DataFrame(rising), group).to_numpy()


def projection_inputs(p, h):
    share = wide(p, "resp_share")
    index, weeks = share.index, share.columns
    table = lambda c: wide(p, c).to_numpy(float)
    bed = wide(p, "beds").ffill(axis=1).to_numpy(float)
    patients = table("resp_patients")
    ok = ~np.isnan(patients) & ~np.isnan(bed) & (bed > 0)
    patients = np.where(ok, patients, np.nan)
    flu = np.minimum(np.where(ok, np.clip(np.nan_to_num(table("flu")), 0, None), np.nan), patients)
    own = {"cov": patients - flu, "flu": flu}
    names, of = np.unique(states(index), return_inverse=True)

    def state_sum(a):
        out = np.zeros((len(names), len(weeks)))
        np.add.at(out, of, np.where(ok & ~np.isnan(a), a, 0.0))
        return out

    state_beds = state_sum(bed)
    per_bed = lambda a: np.where(state_beds > 0, state_sum(a) / np.maximum(state_beds, 1e-9), np.nan)
    census = {v: per_bed(own[v]) for v in own}
    admissions = {"cov": per_bed(table("covid_adm")), "flu": per_bed(table("flu_adm"))}
    growth = {v: growth_rate(census[v], 1e-3) for v in own}
    adm_growth = {v: growth_rate(admissions[v], 5e-4) for v in own}
    fit = {v: stay_and_arrive(census[v], admissions[v]) for v in own}

    daily = pd.read_parquet(PROCESSED / "state_daily.parquet").set_index(["state", "week"])
    daily = {c: daily[f"now_state_{c}"].unstack("week").reindex(index=names, columns=weeks).to_numpy(float)
             for c in ("age", "cov_gap", "flu_gap", "cov_now", "flu_now")}
    covered = np.clip(np.nan_to_num((18.0 - daily["age"]) / 7.0), 0, 3)  # weeks the daily file already shows

    # usual size of the hospital's share of the state, and of its own weekly noise
    ratio = {}
    for v in own:
        expected = np.where(ok, census[v][of] * bed, np.nan)
        ratio[v] = (last_weeks(own[v], 26, "sum", 4) + 5.0) / (last_weeks(expected, 26, "sum", 4) + 5.0)
    state_all = census["cov"] + census["flu"]
    surprise = (np.log(patients + 1) - np.log(back(patients, 1) + 1)
                - (np.log(state_all + 1e-3) - np.log(back(state_all, 1) + 1e-3))[of])
    n = last_weeks((~np.isnan(surprise)).astype(float), 26, "sum", 1)
    noise = np.nan_to_num(last_weeks(surprise, 26, "std", 6), nan=0.3)
    noise = (n * noise**2 + 6 * 0.3**2) / (n + 6)
    own_growth, state_growth = growth_rate(patients, 1), growth_rate(state_all, 1e-3)[of]
    weight = patients / (patients + 20.0)
    own_growth = np.where(np.isnan(own_growth), state_growth, weight * own_growth + (1 - weight) * state_growth)

    out = {}
    for step in STEPS:
        later, renewed, state_later = {}, {}, {}
        for v in own:
            newest = growth_rate(daily[f"{v}_now"], 1e-3, 1)
            rate = np.where(np.isnan(newest), growth[v], newest)
            moved = np.nan_to_num(daily[f"{v}_gap"])
            left = np.maximum(step - covered, 0.0)
            bridge = moved + rate * damped(left)
            c = census[v].copy()
            stay, arrive = fit[v]
            for j in range(1, step + 1):
                c = stay * c + arrive * admissions[v] * np.exp(np.nan_to_num(adm_growth[v]) * damped(j))
            renewal = np.log(np.maximum(c, 0) + 1e-3) - np.log(census[v] + 1e-3)
            out[f"st_{v}_lr_br_h{step}"] = bridge
            out[f"st_{v}_lr_bru_h{step}"] = moved + rate * left
            out[f"st_{v}_lr_ren_h{step}"] = renewal
            later[v], renewed[v] = np.exp(bridge)[of], np.exp(renewal)[of]
            state_later[v] = np.maximum((census[v] + 1e-3) * np.exp(bridge) - 1e-3, 0)[of]
        projected = {
            "br": own["cov"] * later["cov"] + own["flu"] * later["flu"],
            "ren": own["cov"] * renewed["cov"] + own["flu"] * renewed["flu"],
            "rel": bed * (ratio["cov"] * state_later["cov"] + ratio["flu"] * state_later["flu"]),
            "own": (patients + 0.5) * np.exp(own_growth * damped(step)) - 0.5,
        }
        for name, x in projected.items():
            x = np.where(ok, np.maximum(x, 0), np.nan)
            out[f"lmu_{name}_h{step}"] = np.log(x + 0.5) - np.log(patients + 0.5)
            for tag, line in (("r5", 0.05), ("r10", 0.10)):
                gap = np.log(x + 0.5) - np.log(1.1 * line * bed + 0.5)
                out[f"p_{name}_{tag}_h{step}"] = ndtr(gap / np.sqrt(noise * step + 1.0 / (x + 1.0)))
                if name == "br":
                    out[f"gap_br_{tag}_h{step}"] = gap

    before = back(patients, 2)
    rising = np.where(np.isnan(patients) | np.isnan(before), np.nan, (patients + 1) / (before + 1) > 1.2)
    h = h.set_index("hospital_pk").reindex(index)
    area = np.where(h["hsa"].notna(), h["hsa"].astype(str), "only " + index)
    total = pd.DataFrame(np.nan_to_num(patients)).groupby(area).transform("sum").to_numpy()
    compared = pd.DataFrame(~np.isnan(rising)).groupby(area).transform("sum").to_numpy()
    out["nb_rise_hsa"] = others_rising(rising, area)
    out["hsa_g2"] = np.where(compared > 1, (np.log(total + 1) - np.log(back(total, 2) + 1)) / 2, np.nan)
    out["nb_rise_st"] = others_rising(rising, h["state"].astype(str).to_numpy())
    out.update(st_cov_g=growth["cov"], st_flu_g=growth["flu"], st_covA_g=adm_growth["cov"],
               st_fluA_g=adm_growth["flu"], own_sig=np.sqrt(noise))
    full = {k: x[of] if len(x) == len(names) else x for k, x in out.items()}
    return {f"proj_{k}": pd.DataFrame(np.where(ok, x, np.nan), index=index, columns=weeks) for k, x in full.items()}


# ---- bed_history

def share_of_weeks(m, line, weeks):
    return rolling((m >= line).astype(float).where(m.notna()), weeks, "mean", 8)


def bed_inputs(m, state):
    occ, icu, bed = m["occ"], m["icu_occ"], m["beds"]
    some = bed.where(bed > 0)
    full = (occ >= 0.9).astype(float).where(occ.notna())
    out = {"occ": occ, **{f"occ_d{k}": change(occ, k) for k in (1, 2, 4, 8)}}
    out.update(occ_m4=rolling(occ, 4), occ_max8=rolling(occ, 8, "max"), occ_sd8=rolling(occ, 8, "std", 4),
               occ_m26=rolling(occ, 26, "mean", 8), p90=m["p90"],
               p50=lag(occ.T.rolling(52, min_periods=26).quantile(0.5).T, 1), occ_mp90=occ - m["p90"],
               frac90_52=share_of_weeks(occ, 0.9, 52), frac90_all=full.T.expanding(min_periods=8).mean().T,
               frac85_52=share_of_weeks(occ, 0.85, 52), ly_occ=lag(occ, 52))
    for step in STEPS:  # what happened over the same weeks one and two years ago
        out[f"ly_dH{step}"] = lag(occ, 52 - step) - lag(occ, 52)
        out[f"ly2_dH{step}"] = lag(occ, 104 - step) - lag(occ, 104)
    resp, adm, er = m["resp"] / some, m["adm"] / some, m["er"] / some
    out.update(used=m["used"], beds=bed, beds_r4=bed / lag(bed, 4), beds_r26=bed / rolling(bed, 26, "median"),
               logbeds=np.log(m["usual_beds"]), icu=icu, icu_d1=change(icu, 1), icu_d4=change(icu, 4),
               icu_frac90_52=share_of_weeks(icu, 0.9, 52), icu_beds=m["usual_icu_beds"], nonresp=m["other_occ"],
               nonresp_d4=change(m["other_occ"], 4), rs=resp, rs_d1=change(resp, 1), rs_d4=change(resp, 4),
               adm_pb=adm, adm_d2=change(adm, 2), ed_pb=er, ed_d4=change(er, 4), ad_occ=m["adult_occ"],
               covicu_pb=m["covid_icu"] / m["icu_beds"].where(m["icu_beds"] > 0))

    seen = occ.notna()
    total = lambda x: x.groupby(state).sum(min_count=1)
    icu_beds = m["icu_beds"].where(icu.notna())
    st_occ = total(m["used"].where(seen)) / total(bed.where(seen))
    st_icu = total(icu * icu_beds) / total(icu_beds)
    st_full, st_resp = full.groupby(state).mean(), total(m["resp"].where(seen)) / total(bed.where(seen))
    of_state = {"st_occ": st_occ, "st_occ_d1": change(st_occ, 1), "st_occ_d4": change(st_occ, 4),
                "st_frac90": st_full, "st_frac90_d4": change(st_full, 4), "st_icu": st_icu,
                "st_icu_d4": change(st_icu, 4), "st_rs_d4": change(st_resp, 4)}
    of_state.update({f"st_ly_dH{step}": lag(st_occ, 52 - step) - lag(st_occ, 52) for step in STEPS})
    out.update({k: spread_rows(x, state, occ.index) for k, x in of_state.items()})
    nation = m["used"].where(seen).sum(min_count=1) / bed.where(seen).sum(min_count=1)
    out["nat_occ"] = same_for_all(nation, occ)
    out["nat_occ_d4"] = change(out["nat_occ"], 4)
    out["rel_st"] = occ - out["st_occ"]
    out["woy"] = same_for_all(week_of_year(occ), occ)
    return {f"bed_{k}": x for k, x in out.items()}


def main():
    p, h = panel(), hospitals()
    m = read_weekly(p)
    state = states(m["occ"].index)
    save_inputs("own", own_inputs(m, state))
    save_inputs("trends", trend_inputs(p, m, state))
    save_inputs("projections", projection_inputs(p, h))
    save_inputs("bed_history", bed_inputs(beds(), state))


if __name__ == "__main__":
    main()
