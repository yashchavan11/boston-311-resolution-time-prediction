"""Does what the City says about its own operations show up in how cases close?

Each idea from the City's own pages is tried the cheapest possible way
first: as one more split of the counting curve, on the same development
requests, against the same curve without the split. A split that does
nothing in a counting curve is not handed to a larger model.

What is tried
-------------
place          Is the problem inside a park or other open space? From the case's point and the City's
               Open Space layer (``place.py``). A resident knows this without giving an address.
collection     How many days until the next trash collection at that point (0 = today)? From the City's
               Trash Collection Days layer. Tried on every service: it should matter for sanitation
               services and for nothing else, which is a check on the method.
team (oracle)  The team the City assigned. This is NOT available when a request is filed and is not a
               candidate input. It is here as a ceiling: the most that any question about "what and
               where" could deliver through routing.
channel        App or phone. Known at filing. The next-model research found a signal and held it back
               until the label is shown to be stable.
repeat         Did an earlier request of the same service come from about the same spot (30 metres) in
               the 24 hours before? Nearby related incidents, in the simplest form. The City's daily
               file shows a request about 18 hours after filing, so most of these earlier requests would
               not be visible in time: this split needs a live feed and a point, and is here to size
               what one could add.

Each split is added below the locked comparator of its question:

primary metric    the service curve on two scales (``service_recent``)
8 hours           the hour-of-week curve with neighborhood (``day_kind_part_neighborhood``)

so the table answers "what does this information add to the best simple model", not "is it better
than nothing". Every difference comes with an interval from resampled calendar weeks.

Tables in reports/request_signals/operations/
---------------------------------------------
splits.csv             every split, question and population
splits_by_service.csv  the same for each service with 500 or more supportable requests
place_and_team.csv     how well "inside an open space" matches the team the City assigned
graffiti_by_week.csv   Illegal Graffiti in the new system, week by week
graffiti_legacy.csv    graffiti in the legacy system by month of opening, 2016 to 2023

Run:  python benchmarks/request_signals/operations.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.target import CLOSED, COMPETING, outcome_frame
from benchmarks.request_signals import common, place
from benchmarks.request_signals.baselines import current_mix_weights, supportable_status
from benchmarks.request_signals.common import REFERENCE
from benchmarks.request_signals.counting import Level, Replay, brier_at, primary_loss

FOLDER = common.REPORTS / "operations"
QUESTIONS = (("primary", None), ("8 hours", 8 / 24), ("1 day", 1.0), ("7 days", 7.0))
WEEKDAY = {"M": 0, "T": 1, "W": 2, "TH": 3, "F": 4}


def collection_days(label) -> list:
    """Weekdays of a collection label such as 'MTH' or 'TF'. 'TH' is Thursday, a lone 'T' is Tuesday."""
    if not isinstance(label, str):
        return []
    text, days = label.strip().upper(), []
    while text:
        if text.startswith("TH"):
            days.append(3); text = text[2:]
        elif text[0] in "MTWF":
            days.append({"M": 0, "T": 1, "W": 2, "F": 4}[text[0]]); text = text[1:]
        else:
            text = text[1:]
    return sorted(set(days))


def days_until_collection(labels: pd.Series, opened: pd.Series) -> np.ndarray:
    """0 if the request is filed on a collection day, 1 the day before, and so on. -1 where the day is unknown."""
    weekday = pd.to_datetime(opened).dt.dayofweek.to_numpy()
    out = np.full(len(labels), -1, dtype="int64")
    for label in pd.unique(labels.dropna()):
        days = collection_days(label)
        if not days:
            continue
        mask = (labels == label).to_numpy()
        gaps = np.min([(d - weekday[mask]) % 7 for d in days], axis=0)
        out[mask] = gaps
    return out


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    stored = common.stored_forecasts("e4_strategies", [REFERENCE])
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    service_all = cases["service_raw"].astype("object").fillna("unknown")
    service = service_all.iloc[rows].to_numpy()
    supportable = supportable_status(prep)[rows] == "supported"
    labels = place.load_labels(cases["case_id"])

    replay = Replay(prep, rows)
    kind, part = replay.day_kind_level(), replay.part_of_day_level()
    hood = replay.column_level("neighborhood", cases["neighborhood"])
    in_space = labels["in_open_space"].fillna(False).to_numpy(dtype=bool)
    has_point = labels["has_point"].fillna(False).to_numpy(dtype=bool)
    place_level = Level("place", np.where(~has_point, 2, np.where(in_space, 1, 0)).astype("int64"), 3)
    until = days_until_collection(labels["trash_day"], cases["opened_at"])
    collection_level = Level("days until collection", np.where(until < 0, 4, np.minimum(until, 3)).astype("int64"), 5)
    team_level = replay.column_level("team", cases["team_raw"])
    channel_level = replay.column_level("channel", cases["channel_raw"])

    repeat_level = Level("repeat", labels["repeat_within_a_day"].fillna(False).to_numpy(dtype="int64"), 2)
    splits = {"place": place_level, "collection": collection_level, "channel": channel_level, "repeat (needs a live feed)": repeat_level,
              "team (oracle, not known at filing)": team_level}
    base = {"primary": replay.nested([], recent_half_life=28.0, recent_strength=200.0),
            "short": replay.nested([kind, part, hood])}
    base_no_neighborhood = {"primary": base["primary"], "short": replay.nested([kind, part])}
    with_split, base_of = {}, {}
    for name, level in splits.items():
        t = time.time()
        # The team takes dozens of values. Below it the short-horizon chain leaves the neighborhood out, on both sides of the comparison,
        # so that the table of counts stays a size that fits in memory.
        wide = level.size > 8
        with_split[name] = {"primary": replay.nested([level], recent_half_life=28.0, recent_strength=200.0),
                            "short": replay.nested([level, kind, part] if wide else [level, kind, part, hood])}
        base_of[name] = base_no_neighborhood if wide else base
        print(f"  {name:40s} replayed in {time.time() - t:5.1f} s", flush=True)
    with_split["place and collection"] = {"primary": replay.nested([place_level, collection_level], recent_half_life=28.0, recent_strength=200.0),
                                          "short": replay.nested([place_level, collection_level, kind, part])}
    base_of["place and collection"] = base_no_neighborhood

    def losses(curves: dict, horizon) -> np.ndarray:
        if horizon is None:
            return primary_loss(curves["primary"], prep, rows)
        which = "short" if horizon < 1 else "primary"
        return brier_at(curves[which], prep, rows, horizon)

    split_rows, service_rows = [], []
    for label, horizon in QUESTIONS:
        known = ~np.isnan(losses(base, horizon)) & supportable
        weights, _ = current_mix_weights(service, opened, supportable, known)
        for name, curves in with_split.items():
            la = losses(curves, horizon)
            lb = losses(base_of[name], horizon)
            for population, mask, w in (("supportable", known, np.ones(len(rows))), ("current mix", known & (weights > 0), weights)):
                out = common.paired_weighted(la[mask], lb[mask], w[mask], opened[mask])
                split_rows.append({"split": name, "question": label, "population": population, "requests": int(mask.sum()), "without": out["reference"],
                                   "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
            for svc, count in pd.Series(service[known]).value_counts().items():
                if count < 500:
                    continue
                m = known & (service == svc)
                out = common.paired_weighted(la[m], lb[m], np.ones(int(m.sum())), opened[m])
                service_rows.append({"split": name, "question": label, "service": svc, "requests": int(count), "without": out["reference"],
                                     "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
    split_table = pd.DataFrame(split_rows); service_table = pd.DataFrame(service_rows)
    common.write(split_table, FOLDER, "splits")
    common.write(service_table, FOLDER, "splits_by_service")
    print(split_table.round(3).to_string(index=False), flush=True)
    for name in ("place", "collection", "channel", "repeat (needs a live feed)", "team (oracle, not known at filing)"):
        view = service_table[service_table["split"] == name].pivot(index="service", columns="question", values="difference_pct")
        low = service_table[(service_table["split"] == name) & (service_table["question"] == "primary")].set_index("service")[["requests", "ci_low_pct", "ci_high_pct"]]
        print(f"\n{name}: % against the same curve without the split, by service")
        print(view[["8 hours", "1 day", "7 days", "primary"]].join(low).sort_values("primary").round(2).to_string(), flush=True)

    # ------------------------------------------------------------------ does "inside an open space" match the team the City assigned?
    team = cases["team_raw"].astype(str)
    parks_team = team.str.contains("Parks|BPRD", regex=True).to_numpy()
    rows_pt = []
    for svc, count in service_all.value_counts().items():
        m = (service_all == svc).to_numpy()
        if count < 1000 or in_space[m].sum() < 30:
            continue
        o = prep.outcomes[m]
        one_day = np.where(o["follow_up_days"] >= 1, ((o["state"] == CLOSED) & (o["time_days"] <= 1)).astype(float), np.nan)
        seven = np.where(o["follow_up_days"] >= 7, ((o["state"] == CLOSED) & (o["time_days"] <= 7)).astype(float), np.nan)
        inside = in_space[m]
        rows_pt.append({"service": svc, "cases": int(count), "share_inside_open_space": float(inside.mean()),
                        "parks_team_if_inside": float(parks_team[m][inside].mean()), "parks_team_if_outside": float(parks_team[m][~inside].mean()),
                        "closed_1_day_inside": float(np.nanmean(one_day[inside])), "closed_1_day_outside": float(np.nanmean(one_day[~inside])),
                        "closed_7_days_inside": float(np.nanmean(seven[inside])), "closed_7_days_outside": float(np.nanmean(seven[~inside])),
                        "cases_inside": int(inside.sum())})
    place_team = pd.DataFrame(rows_pt).sort_values("cases", ascending=False)
    common.write(common.suppress_small(place_team.round(4), "cases_inside", [c for c in place_team.columns if c.endswith("inside")], minimum=30), FOLDER, "place_and_team")
    print("\ninside an open space, against the team assigned and the closing share")
    print(place_team.round(3).to_string(index=False), flush=True)

    # ------------------------------------------------------------------ graffiti: the City says its removal team is inactive from mid-November to 1 April
    out_frame = pd.concat([cases.reset_index(drop=True), prep.outcomes.reset_index(drop=True)], axis=1)
    graffiti = out_frame[out_frame["service_raw"].astype(str) == "Illegal Graffiti"].copy()
    graffiti["week"] = graffiti["opened_at"].dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")

    def share(frame: pd.DataFrame, h: float) -> float:
        ok = frame["follow_up_days"] >= h
        return float(((frame["state"] == CLOSED) & (frame["time_days"] <= h))[ok].mean()) if int(ok.sum()) >= 20 else np.nan

    weekly = []
    for week, frame in graffiti.groupby("week"):
        closed = frame[frame["state"] == CLOSED]
        weekly.append({"opening_week": week, "requests": len(frame), "closed_within_1_day": share(frame, 1), "closed_within_7_days": share(frame, 7),
                       "closed_within_30_days": share(frame, 30),
                       "share_of_closures_noted": float((closed["closure_class"].astype(str) == "noted").mean()) if len(closed) >= 20 else np.nan,
                       "handled_by_property_management": float((frame["team_raw"].astype(str) == "Property Management").mean())})
    weekly = pd.DataFrame(weekly)
    weekly = weekly[weekly["requests"] >= 20]
    common.write(weekly.round(4), FOLDER, "graffiti_by_week")
    by_team = []
    for name, frame in graffiti.groupby(graffiti["team_raw"].astype(str)):
        if len(frame) < 50:
            continue
        by_team.append({"team": name, "requests": len(frame), "closed_within_7_days": share(frame, 7), "closed_within_30_days": share(frame, 30),
                        "share_noted_of_all": float((frame["closure_class"].astype(str) == "noted").mean()),
                        "inside_open_space": float(in_space[frame.index.to_numpy()].mean())})
    by_team = pd.DataFrame(by_team).sort_values("requests", ascending=False)
    common.write(by_team.round(4), FOLDER, "graffiti_by_team")
    print("\nIllegal Graffiti by the team assigned"); print(by_team.round(3).to_string(index=False), flush=True)

    dev = common.load_development(log=lambda _m: None)
    legacy = dev[(dev["source_system"] == "legacy") & dev["service_raw"].astype(str).isin(["Graffiti Removal", "PWD Graffiti"])
                 & (dev["opened_at"] >= "2016-01-01") & (dev["opened_at"] < "2024-01-01")].reset_index(drop=True)
    lo = outcome_frame(legacy, FINAL_HOLDOUT_START)
    legacy = pd.concat([legacy, lo], axis=1)
    monthly = legacy.groupby(legacy["opened_at"].dt.month).apply(lambda f: pd.Series({
        "requests": len(f), "closed_within_7_days": float(((f["state"] == CLOSED) & (f["time_days"] <= 7)).mean()),
        "closed_within_30_days": float(((f["state"] == CLOSED) & (f["time_days"] <= 30)).mean()),
        "closed_within_90_days": float(((f["state"] == CLOSED) & (f["time_days"] <= 90)).mean())})).reset_index().rename(columns={"opened_at": "month_opened"})
    common.write(monthly.round(4), FOLDER, "graffiti_legacy")
    print("\nlegacy graffiti, 2016 to 2023, by month opened"); print(monthly.round(3).to_string(index=False), flush=True)

    best = split_table[(split_table["question"] == "primary") & (split_table["population"] == "current mix")].set_index("split")["difference_pct"].to_dict()
    common.record_run("operations", prep.snapshot, {"splits": list(with_split), "base_primary": "service_recent", "base_short": "day_kind_part_neighborhood"},
                      {"primary_current_mix_pct": best}, time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
