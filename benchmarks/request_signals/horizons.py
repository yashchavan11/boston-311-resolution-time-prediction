"""The first hours, how much to pool, and "my request is still open".

Three studies on development requests. They are exploratory: the 8-hour
study that counts is the prospective one in the protocol
(docs/product/request_signals_protocol.md), on requests that did not
exist when these tables were made.

1. The first hours
   Closed within 1, 2, 4, 8, 12 and 24 elapsed hours, for every supportable
   request old enough, whatever a daily feed would have seen of it. Illegal
   Parking is shown by itself: the earlier research scored the first hours
   on requests old enough for a 30-day answer, which left the service out.
   Two side tables say what an 8-hour forecast can and cannot be in service:
   how long after filing the City's daily file first shows a request, and
   how "8 elapsed hours" differs from "by the end of the day".

2. How much to pool
   The same service curve with four strengths of pull toward the curve of
   all services: none (a curve per service and nothing else), the release's
   20 cases, 200 cases, and total (one curve for everybody). Scored for
   fast, middling and slow services apart. A specialist curve per service
   is only worth having where the first column beats the second.

3. Still open after a while
   For a request still open at a given age, the chance of being closed by a
   later time. The benchmark the brief names is 1 - S(later) / S(age), where
   S is the chance of still being open: here (closed by later - closed by
   age) / (still open at age), with hand-offs counted as no longer open.
   It is compared with the new-case forecast used as if nothing were known
   (the mistake the product must not make), with the same formula on the
   curve as recounted on the day of asking, and with that curve split by
   what is known by then: the team the City assigned, and the kind of place.
   Each cohort is every supportable request still open at that age with the
   later answer known. Nobody is dropped for how it ended.

Tables in reports/request_signals/horizons/
-------------------------------------------
first_hours.csv, first_hours_service.csv, daily_file_first_sight.csv, eight_hours_or_end_of_day.csv,
pooling.csv, still_open.csv, still_open_by_service.csv

Run:  python benchmarks/request_signals/horizons.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import daily_cutoffs
from b311.target import CLOSED, COMPETING, STILL_OPEN
from benchmarks.request_signals import common, place
from benchmarks.request_signals.baselines import current_mix_weights, supportable_status
from benchmarks.request_signals.common import REFERENCE, RELEASED, SLOT_CURVE, TREES
from benchmarks.request_signals.counting import EDGES, Level, Replay, brier_at, chance_given_still_open, labels_at, primary_loss, stack

FOLDER = common.REPORTS / "horizons"
FIRST_HOURS = (1, 2, 4, 8, 12, 24)
AGES = ((1.0, 3.0), (3.0, 7.0), (5.0, 7.0), (7.0, 14.0), (14.0, 30.0))
PUBLISHED_AT = pd.Timedelta(hours=9, minutes=48)       # the City's file of 22 December was written at 09:48 and held events up to 08:30
CUTOFF_AT = pd.Timedelta(hours=8, minutes=30)


def hours_to_first_sight(opened: pd.Series) -> np.ndarray:
    """Hours from filing until the City's daily file first shows a request.

    The file written at 09:48 holds requests opened up to 08:30 that morning. A request opened at 08:29 is in
    that day's file, 1.3 hours later. One opened at 08:31 waits for the next day's, 25.3 hours later. Measured
    on the Boston wall clock, which is how the publication runs: on the two days a year when the clocks change
    the true wait is an hour longer or shorter.
    """
    opened = pd.to_datetime(pd.Series(opened)).reset_index(drop=True)
    day = opened.dt.normalize()
    cutoff = (day + CUTOFF_AT).where(opened < day + CUTOFF_AT, day + pd.Timedelta(days=1) + CUTOFF_AT)
    return ((cutoff + (PUBLISHED_AT - CUTOFF_AT)) - opened).dt.total_seconds().to_numpy() / 3600.0


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    stored = common.stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    service = cases["service_raw"].astype("object").fillna("unknown").iloc[rows].to_numpy()
    supportable = supportable_status(prep)[rows] == "supported"
    outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)

    replay = Replay(prep, rows)
    kind, part, hood = replay.day_kind_level(), replay.part_of_day_level(), replay.column_level("neighborhood", cases["neighborhood"])
    curves = {"reference: service curve": stack(stored[REFERENCE]), "service and time slot": stack(stored[SLOT_CURVE]),
              "hour of the week": replay.nested([kind, part]), "hour of the week and neighborhood (locked for 8 hours)": replay.nested([kind, part, hood]),
              "trees": stack(stored[TREES]), "released blend": stack(stored[RELEASED])}

    # ------------------------------------------------------------------ 1. the first hours
    hour_rows, service_hours = [], []
    for hours in FIRST_HOURS:
        h = hours / 24
        base = brier_at(curves["reference: service curve"], prep, rows, h)
        known = ~np.isnan(base) & supportable
        weights, _ = current_mix_weights(service, opened, supportable, known)
        label = labels_at(prep, rows, h)
        for population, mask, w in (("supportable", known, np.ones(len(rows))), ("current mix", known & (weights > 0), weights),
                                    ("Illegal Parking", known & (service == "Illegal Parking"), np.ones(len(rows)))):
            for name, cif in curves.items():
                loss = brier_at(cif, prep, rows, h)
                row = {"hours": hours, "population": population, "model": name, "requests": int(mask.sum()),
                       "share_closed": float(np.average(label[mask], weights=w[mask])), "score": float(np.average(loss[mask], weights=w[mask]))}
                if name != "reference: service curve":
                    out = common.paired_weighted(loss[mask], base[mask], w[mask], opened[mask])
                    row.update({"vs_reference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
                hour_rows.append(row)
        if hours == 8:
            locked = brier_at(curves["hour of the week and neighborhood (locked for 8 hours)"], prep, rows, h)
            for svc, count in pd.Series(service[known]).value_counts().items():
                if count < 500:
                    continue
                m = known & (service == svc)
                row = {"service": svc, "requests": int(count), "closed_within_8_hours": float(label[m].mean()), "reference": float(base[m].mean()),
                       "locked_curve": float(locked[m].mean())}
                for name in ("trees", "released blend"):
                    out = common.paired_weighted(brier_at(curves[name], prep, rows, h)[m], locked[m], np.ones(int(m.sum())), opened[m])
                    row[f"{name}_vs_locked_pct"] = out["difference_pct"]; row[f"{name}_low_pct"] = out["ci_low_pct"]; row[f"{name}_high_pct"] = out["ci_high_pct"]
                service_hours.append(row)
    first_hours = pd.DataFrame(hour_rows)
    common.write(first_hours, FOLDER, "first_hours"); common.write(pd.DataFrame(service_hours), FOLDER, "first_hours_service")
    view = first_hours.pivot_table(index=["population", "model"], columns="hours", values="vs_reference_pct").round(1)
    print("first hours: % against the reference (negative is better)"); print(view.to_string(), flush=True)
    print(pd.DataFrame(service_hours).round(3).to_string(index=False), flush=True)

    # When does the City's daily file first show a request, and what has happened to it by then?
    day = opened.dt.normalize()
    wait_hours = hours_to_first_sight(opened)
    state = outcomes["state"].to_numpy(); lasted_hours = outcomes["time_days"].to_numpy() * 24
    ended_before = (state != STILL_OPEN) & (lasted_hours < wait_hours)
    sight_rows = []
    for name, mask in (("every supportable request", supportable), ("Illegal Parking", supportable & (service == "Illegal Parking")),
                       ("Litter & Debris", supportable & (service == "Litter & Debris")), ("Sidewalk Repair", supportable & (service == "Sidewalk Repair"))):
        sight_rows.append({"requests_group": name, "requests": int(mask.sum()), "median_hours_to_first_sight": float(np.median(wait_hours[mask])),
                           "p10_hours": float(np.percentile(wait_hours[mask], 10)), "p90_hours": float(np.percentile(wait_hours[mask], 90)),
                           "first_seen_more_than_8_hours_after_filing": float((wait_hours[mask] > 8).mean()),
                           "already_closed_or_handed_off_at_first_sight": float(ended_before[mask].mean())})
    sight = pd.DataFrame(sight_rows)
    common.write(sight.round(4), FOLDER, "daily_file_first_sight")
    print(sight.round(3).to_string(index=False), flush=True)

    end_of_day = day + pd.Timedelta(days=1)
    hours_left = (end_of_day - opened).dt.total_seconds().to_numpy() / 3600.0
    watched_to_midnight = outcomes["follow_up_days"].to_numpy() * 24 >= np.maximum(hours_left, 8.0)
    closed8 = (state == CLOSED) & (lasted_hours <= 8.0); closed_today = (state == CLOSED) & (lasted_hours <= hours_left)
    eod_rows = []
    for name, mask in (("every supportable request", supportable & watched_to_midnight), ("filed before noon", supportable & watched_to_midnight & (opened.dt.hour < 12).to_numpy()),
                       ("filed noon to 4 pm", supportable & watched_to_midnight & ((opened.dt.hour >= 12) & (opened.dt.hour < 16)).to_numpy()),
                       ("filed after 4 pm", supportable & watched_to_midnight & (opened.dt.hour >= 16).to_numpy())):
        eod_rows.append({"requests_group": name, "requests": int(mask.sum()), "closed_within_8_elapsed_hours": float(closed8[mask].mean()),
                         "closed_by_the_end_of_the_filing_day": float(closed_today[mask].mean()),
                         "the_two_answers_differ": float((closed8[mask] != closed_today[mask]).mean())})
    eod = pd.DataFrame(eod_rows)
    common.write(eod.round(4), FOLDER, "eight_hours_or_end_of_day")
    print(eod.round(3).to_string(index=False), flush=True)

    # ------------------------------------------------------------------ 2. how much to pool
    share_1d = pd.Series(labels_at(prep, rows, 1.0)).groupby(service).mean()
    share_30d = pd.Series(labels_at(prep, rows, 30.0)).groupby(service).mean()
    group_of = pd.Series("middling", index=share_1d.index)
    group_of[share_1d >= 0.8] = "fast: 80% or more closed within a day"
    group_of[share_30d.reindex(share_1d.index) < 0.6] = "slow: under 60% closed within 30 days"
    group = pd.Series(service).map(group_of).fillna("middling").to_numpy()
    pulls = {"none: a curve per service": 1e-6, "the release's 20 cases": 20.0, "200 cases": 200.0, "total: one curve for everybody": 1e12}
    pooled_curves = {name: replay.nested([], service_prior=prior) for name, prior in pulls.items()}
    pool_rows = []
    for label, horizon in (("primary", None), ("8 hours", 8 / 24), ("30 days", 30.0)):
        loss = {name: (primary_loss(cif, prep, rows) if horizon is None else brier_at(cif, prep, rows, horizon)) for name, cif in pooled_curves.items()}
        known = ~np.isnan(loss["the release's 20 cases"]) & supportable
        for g in ["every supportable request"] + sorted(set(group)):
            mask = known if g == "every supportable request" else known & (group == g)
            row = {"question": label, "services": g, "requests": int(mask.sum()), "service_count": int(pd.Series(service[mask]).nunique())}
            for name in pulls:
                row[name] = float(loss[name][mask].mean())
            out = common.paired_weighted(loss["none: a curve per service"][mask], loss["the release's 20 cases"][mask], np.ones(int(mask.sum())), opened[mask])
            row.update({"no_pull_vs_release_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
            pool_rows.append(row)
        # the same on all requests, where services with little history are: this is where pooling earns its place
        everyone = ~np.isnan(loss["the release's 20 cases"])
        row = {"question": label, "services": "all requests, including services with little history", "requests": int(everyone.sum()),
               "service_count": int(pd.Series(service[everyone]).nunique())}
        for name in pulls:
            row[name] = float(loss[name][everyone].mean())
        out = common.paired_weighted(loss["none: a curve per service"][everyone], loss["the release's 20 cases"][everyone], np.ones(int(everyone.sum())), opened[everyone])
        row.update({"no_pull_vs_release_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
        pool_rows.append(row)
    pooling = pd.DataFrame(pool_rows)
    common.write(pooling, FOLDER, "pooling")
    print(pooling.round(4).to_string(index=False), flush=True)

    # ------------------------------------------------------------------ 3. still open after a while
    labels = place.load_labels(cases["case_id"])
    has_point = labels["has_point"].fillna(False).to_numpy(dtype=bool); inside = labels["in_open_space"].fillna(False).to_numpy(dtype=bool)
    place_code = np.where(~has_point, 2, np.where(inside, 1, 0)).astype("int64")
    mornings = daily_cutoffs(make_folds()[0].train_cutoff, FINAL_HOLDOUT_START)
    time_days = outcomes["time_days"].to_numpy(); follow = outcomes["follow_up_days"].to_numpy()
    open_rows, open_service = [], []
    blend = stack(stored[RELEASED])
    for age, until in AGES:
        still_open = ((state == STILL_OPEN) & (follow >= age)) | ((state != STILL_OPEN) & (time_days > age))
        cohort = np.flatnonzero(still_open & (follow >= until) & supportable)
        y = ((state[cohort] == CLOSED) & (time_days[cohort] <= until)).astype("float64")
        asked = opened.iloc[cohort] + pd.Timedelta(days=age)
        at_filing = Replay(prep, rows[cohort], mornings)
        at_asking = Replay(prep, rows[cohort], mornings, forecast_at=asked)
        team = at_asking.column_level("team", cases["team_raw"])
        where = Level("place", place_code, 3)
        closed_f, exit_f = at_filing.nested([], with_exits=True)
        forecasts = {"new-case forecast, used as if the request had just been filed": closed_f[:, EDGES.index(until)]}
        forecasts["given still open: service curve as of filing"] = chance_given_still_open(closed_f, exit_f, age, until)
        closed_a, exit_a = at_asking.nested([], with_exits=True)
        forecasts["given still open: service curve as of the day asked"] = chance_given_still_open(closed_a, exit_a, age, until)
        closed_r, exit_r = at_asking.nested([], recent_half_life=28.0, recent_strength=200.0, with_exits=True)
        forecasts["given still open: service curve on two scales, day asked"] = chance_given_still_open(closed_r, exit_r, age, until)
        closed_p, exit_p = at_asking.nested([where], with_exits=True)
        forecasts["given still open: with the kind of place, day asked"] = chance_given_still_open(closed_p, exit_p, age, until)
        closed_t, exit_t = at_asking.nested([team], with_exits=True)
        forecasts["given still open: with the assigned team, day asked"] = chance_given_still_open(closed_t, exit_t, age, until)
        b = blend[cohort]
        with np.errstate(invalid="ignore", divide="ignore"):
            released = (b[:, EDGES.index(until)] - b[:, EDGES.index(age)]) / (1.0 - b[:, EDGES.index(age)])
        forecasts["given still open: released blend as of filing (no hand-off curve)"] = np.where(1.0 - b[:, EDGES.index(age)] >= 0.02, np.clip(released, 0, 1), np.nan)
        fallback = forecasts["given still open: service curve as of the day asked"]
        base_name = "given still open: service curve as of filing"
        base_p = np.where(np.isnan(forecasts[base_name]), y.mean(), forecasts[base_name])
        base_loss = (base_p - y) ** 2
        when = opened.iloc[cohort].reset_index(drop=True)
        for name, p in forecasts.items():
            guarded = int(np.isnan(p).sum())
            p = np.where(np.isnan(p), np.where(np.isnan(fallback), y.mean(), fallback), p)       # a tiny denominator falls back to the coarser curve
            loss = (p - y) ** 2
            row = {"still_open_after_days": age, "closed_by_day": until, "forecast": name, "requests": int(len(cohort)), "share_closed": float(y.mean()),
                   "average_forecast": float(p.mean()), "score": float(loss.mean()), "fell_back_for_a_tiny_denominator": guarded}
            if name != base_name:
                out = common.paired_weighted(loss, base_loss, np.ones(len(cohort)), when)
                row.update({"vs_service_curve_as_of_filing_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
            open_rows.append(row)
        if (age, until) == (5.0, 7.0):
            svc = service[cohort]
            team_p = np.where(np.isnan(forecasts["given still open: with the assigned team, day asked"]), fallback, forecasts["given still open: with the assigned team, day asked"])
            asked_p = np.where(np.isnan(fallback), y.mean(), fallback)
            for name, count in pd.Series(svc).value_counts().items():
                if count < 150:
                    continue
                m = svc == name
                open_service.append({"service": name, "still_open_after_5_days": int(count), "closed_by_day_7": float(y[m].mean()),
                                     "new_case_forecast_for_day_7": float(forecasts["new-case forecast, used as if the request had just been filed"][m].mean()),
                                     "given_still_open_forecast": float(asked_p[m].mean()), "score_given_still_open": float(((asked_p[m] - y[m]) ** 2).mean()),
                                     "score_with_team": float(((np.where(np.isnan(team_p[m]), asked_p[m], team_p[m]) - y[m]) ** 2).mean())})
    still_open_table = pd.DataFrame(open_rows)
    common.write(still_open_table, FOLDER, "still_open"); common.write(pd.DataFrame(open_service), FOLDER, "still_open_by_service")
    print(still_open_table.round(4).to_string(index=False), flush=True)
    print(pd.DataFrame(open_service).round(3).to_string(index=False), flush=True)

    eight = first_hours[(first_hours["hours"] == 8) & (first_hours["population"] == "current mix")].set_index("model")["vs_reference_pct"].to_dict()
    common.record_run("horizons", prep.snapshot, {"first_hours": list(FIRST_HOURS), "ages": [list(a) for a in AGES], "pulls": pulls},
                      {"eight_hours_current_mix_pct": eight}, time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
