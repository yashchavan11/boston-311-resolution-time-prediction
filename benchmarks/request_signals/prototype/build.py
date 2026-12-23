"""Build the prototype's artifact: one JSON file of numbers, from development data only.

    python benchmarks/request_signals/prototype/build.py

Everything is counted as it stood on the last development morning,
22 November 2026 at 08:30, by the same replay the experiments use. The
file goes to outputs/request_signals/prototype/artifact.json (ignored by
Git). It holds chances and counts per issue type and answer, nothing
about any single request.

Which issue types get the "Where is it?" question is not decided here by
looking at the numbers. It is the list of services for which the place
split improved the locked forecast on development folds with an interval
that excludes zero (reports/request_signals/operations/splits_by_service.csv).

The "What is the vehicle blocking?" question came from the 14-day
description sample (``text_pilot.py``). It is not built while work on what
residents wrote is paused (``pause.py``): a question whose numbers come
from descriptions is a choice made from the pilot, and the pilot is used
for no choice until permission is clarified. With the pause lifted, a
choice is offered only if at least 30 sampled descriptions matched its
rule, and the file says that it is a pilot.

A request that is already open
------------------------------
The file also holds what is needed to answer "mine is still open, what
now?" (``still_open.py``): for every issue type with a forecast, the
closing curve and the hand-off curve by weekday of filing, and the same by
weekday and neighborhood for cells with at least 50 requests on record.
The chance of closing within the next 1, 3 and 7 days is read off those
curves and multiplied by what happened over what the same curves said in
the eight weeks before the build morning, as the study's comparator does.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.features import daily_cutoffs, support_status, support_table
from benchmarks.request_signals import common, field_audit, pause, place, still_open, text_pilot
from benchmarks.request_signals.baselines import supportable_status
from benchmarks.request_signals.counting import EDGES, Level, Replay, codes_of, labels_at

OUT = common.OUTPUTS / "prototype" / "artifact.json"
MORNING = pd.Timestamp("2026-11-22 08:30")
PLACE_SERVICES = ("Dead Animal General", "Overflowing Trash", "Litter & Debris")
HELD_BACK = {"Illegal Graffiti": "No forecast is shown for this issue type, because its forecasts missed the last accuracy check."}
MIN_PILOT_REQUESTS = 30
NOON = MORNING.normalize() + pd.Timedelta(hours=12)          # a moment whose information cutoff is the build morning
OPEN_MIN_CASES = 50                                           # a neighborhood cell with fewer requests on record is left out: the weekday curve answers
TWO_SCALES = dict(recent_half_life=28.0, recent_strength=200.0, with_exits=True)       # how the study counts its curves
BLOCKED_CHOICES = {
    "bike_lane": ("A bike lane", ["bike lane"]),
    "hydrant": ("A fire hydrant", ["hydrant"]),
    "driveway": ("A driveway", ["driveway"]),
    "crosswalk_or_ramp": ("A crosswalk or curb ramp", ["crosswalk", "ramp or accessible space"]),
    "sidewalk": ("A sidewalk", ["sidewalk"]),
    "bus": ("A bus stop or bus lane", ["bus stop or lane"]),
    "resident_permit": ("A resident-permit space", ["resident permit"]),
}
H = {"8 hours": EDGES.index(8 / 24), "1 day": EDGES.index(1.0), "3 days": EDGES.index(3.0), "7 days": EDGES.index(7.0)}


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def pilot_question_allowed() -> bool:
    """The question built from what residents wrote is offered only if it has been reinstated by its own decision and that work is not paused."""
    return not pause.pilot_question_withdrawn() and not pause.paused()


def blocked_adjustments(prep) -> dict:
    """Pilot: for sampled app-filed parking requests, the log-odds of closing within 8 hours by what the description says is blocked."""
    if pause.pilot_question_withdrawn():
        raise pause.Paused("The question built from the description pilot is withdrawn. Bringing it back is a separate research decision "
                           "(PILOT_QUESTION_WITHDRAWN in benchmarks/request_signals/pause.py), whatever the state of the pause.")
    pause.require_not_paused("Building a question from what residents wrote")
    sample = field_audit.load_sample(with_text=True)
    sample = sample[sample["id_format_ok"]].drop_duplicates("case_id").set_index("case_id")
    cases = prep.cases
    mine = np.flatnonzero((cases["service_raw"].astype(str) == "Illegal Parking").to_numpy() & cases["case_id"].astype(str).isin(sample.index).to_numpy())
    info = sample.reindex(cases["case_id"].astype(str).iloc[mine].to_numpy())
    described = info["has_description"].fillna(False).to_numpy(dtype=bool)
    y = labels_at(prep, mine, 8 / 24)
    flags = text_pilot.keyword_flags(pd.Series(info["description_redacted"].fillna("").to_numpy()), text_pilot.RULES["Illegal Parking"])
    ok = described & ~np.isnan(y)
    overall = float(y[ok].mean())
    choices, any_listed = {}, np.zeros(len(mine), dtype=bool)
    for key, (label, rules) in BLOCKED_CHOICES.items():
        fired = flags[rules].any(axis=1).to_numpy() & ok
        any_listed |= fired
        if int(fired.sum()) >= MIN_PILOT_REQUESTS:
            choices[key] = {"label": label, "requests": int(fired.sum()), "closed_within_8_hours": round(float(y[fired].mean()), 4),
                            "log_odds_8h": round(_logit(float(y[fired].mean())) - _logit(overall), 4)}
    other = ok & ~any_listed
    if int(other.sum()) >= MIN_PILOT_REQUESTS:
        choices["other"] = {"label": "Something else", "requests": int(other.sum()), "closed_within_8_hours": round(float(y[other].mean()), 4),
                            "log_odds_8h": round(_logit(float(y[other].mean())) - _logit(overall), 4)}
    return {"id": "blocked", "text": "What is the vehicle blocking?", "pilot": True,
            "basis": f"{int(ok.sum())} app-filed Illegal Parking requests on 14 sampled days; {overall:.0%} of them closed within 8 hours",
            "choices": choices}


def _levels(cases: pd.DataFrame) -> Tuple[Level, Level, List[str]]:
    opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    hood_code, hood_names = codes_of(cases["neighborhood"])
    return Level("weekday of filing", opened.dt.dayofweek.to_numpy(dtype="int64"), 7), Level("neighborhood", hood_code, len(hood_names)), hood_names


def open_curves(prep, supported: List[str]) -> Tuple[Dict[str, dict], List[str]]:
    """For every supported issue type: the closing and hand-off curves by weekday of filing, and by weekday and neighborhood.

    Counted by the study's own replay as of the build morning. A cell is asked for through one request that sits in
    it, with the forecast moment set to noon of the build day. Cells no request had reached by then have no curve.
    """
    cases = prep.cases
    opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    weekday, hood, hood_names = _levels(cases)
    service_code, service_names = codes_of(cases["service_raw"])
    wanted = [service_names.index(name) for name in supported]
    frame = pd.DataFrame({"service": service_code, "weekday": weekday.code, "hood": hood.code, "row": np.arange(len(cases))})
    frame = frame[(opened < MORNING).to_numpy() & frame["service"].isin(wanted).to_numpy()]
    by_weekday = frame.groupby(["service", "weekday"])["row"].agg(["first", "size"]).reset_index()
    by_hood = frame.groupby(["service", "weekday", "hood"])["row"].agg(["first", "size"]).reset_index()
    by_hood = by_hood[(by_hood["size"] >= OPEN_MIN_CASES) & (by_hood["hood"].map(lambda code: hood_names[code]) != "unknown")].reset_index(drop=True)

    def replayed(cells: pd.DataFrame, levels: List[Level]) -> Tuple[np.ndarray, np.ndarray]:
        rows = cells["first"].to_numpy()
        replay = Replay(prep, rows, pd.DatetimeIndex([MORNING]), forecast_at=pd.Series([NOON] * len(rows)))
        return replay.nested(levels, **TWO_SCALES)

    def cell(closed: np.ndarray, exits: np.ndarray, count: int) -> dict:
        return {"cases": int(count), "closed": [round(float(v), 5) for v in closed], "exits": [round(float(v), 5) for v in exits]}

    out: Dict[str, dict] = {name: {"weekday": {}, "neighborhood": {}} for name in supported}
    closed, exits = replayed(by_weekday, [weekday])
    for i, row in enumerate(by_weekday.itertuples(index=False)):
        out[service_names[row.service]]["weekday"][str(int(row.weekday))] = cell(closed[i], exits[i], row.size)
    offered = set()
    if len(by_hood):
        closed, exits = replayed(by_hood, [weekday, hood])
        for i, row in enumerate(by_hood.itertuples(index=False)):
            name = hood_names[row.hood]
            offered.add(name)
            out[service_names[row.service]]["neighborhood"].setdefault(name, {})[str(int(row.weekday))] = cell(closed[i], exits[i], row.size)
    return out, sorted(offered)


def open_ratios(prep) -> Tuple[Dict[str, Dict[str, float]], int]:
    """What happened over what the counting forecasts said, in the eight weeks whose answers were on record a day before the build morning.

    The same rows and the same arithmetic as the study's rescaled comparator, with the build morning in the place of
    the start of a fold: still-open requests of supportable services at the study's nine ages, each forecast counted
    as of its own asking morning.
    """
    cases, outcomes = prep.cases, prep.outcomes
    time_days = outcomes["time_days"].to_numpy(); state = outcomes["state"].to_numpy(); follow = outcomes["follow_up_days"].to_numpy()
    opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    supportable = np.asarray(supportable_status(prep) == "supported")
    table = still_open.landmark_rows(time_days, state, follow)
    table["asked"] = (opened.iloc[table["row"].to_numpy()] + pd.to_timedelta(table["age"].to_numpy(), unit="D")).to_numpy()
    horizons = still_open.HORIZONS
    newest = MORNING - pd.Timedelta(days=1 + min(horizons))
    oldest = MORNING - pd.Timedelta(days=1 + max(horizons) + still_open.RESCALE_DAYS)
    table = table[(table["asked"] <= newest) & (table["asked"] > oldest) & supportable[table["row"].to_numpy()]].reset_index(drop=True)
    table = pd.concat([table, still_open.answers(table, time_days, state, follow)], axis=1)
    row, age, asked = table["row"].to_numpy(), table["age"].to_numpy(), pd.to_datetime(table["asked"])
    mornings = daily_cutoffs(opened.min(), FINAL_HOLDOUT_START)
    weekday, hood, _ = _levels(cases)
    replay = Replay(prep, row, mornings, forecast_at=asked)
    everything = copy.copy(prep)
    everything.cases = cases.assign(service_raw="every service")
    coarser = Replay(everything, row, mornings, forecast_at=asked).nested([], **TWO_SCALES)
    ratios: Dict[str, Dict[str, float]] = {}
    for key, levels in (("weekday", [weekday]), ("weekday_and_neighborhood", [weekday, hood])):
        closed, exits = replay.nested(levels, mornings_per_pass=8, **TWO_SCALES)
        forecast = still_open.monotone([still_open.given_still_open(closed, exits, age, h, *coarser)[0] for h in horizons])
        ratios[key] = {}
        for i, h in enumerate(horizons):
            known_by = MORNING - pd.Timedelta(days=1 + h)
            recent = ((asked <= known_by) & (asked > known_by - pd.Timedelta(days=still_open.RESCALE_DAYS))).to_numpy()
            ratios[key][str(int(h))] = round(still_open.recent_ratio(forecast[i][recent], table[f"y{int(h)}"].to_numpy()[recent]), 4)
    return ratios, len(table)


def what_the_neighborhood_is_worth() -> dict:
    """How much better the study's forecast was with the neighborhood as one more split, read from the study's own table. Empty if the table is not there."""
    path = common.REPORTS / "still_open" / "scores.csv"
    if not path.exists():
        return {}
    scores = pd.read_csv(path)
    row = scores[(scores["still_open_after"] == "all nine ages") & (scores["forecast"] == "counting: service, weekday and neighborhood, rescaled to the last eight weeks")]
    if len(row) != 1 or row[["vs_comparator_pct", "ci_low_pct", "ci_high_pct"]].isna().any(axis=None):
        return {}
    one = row.iloc[0]
    return {"better_by_pct": round(-float(one["vs_comparator_pct"]), 2), "interval_pct": [round(-float(one["ci_high_pct"]), 2), round(-float(one["ci_low_pct"]), 2)],
            "requests_moments_scored": int(one["rows"])}


def build(log=print) -> dict:
    prep = common.load_new_system(log=lambda m: None)
    cases = prep.cases
    replay = Replay(prep, np.array([], dtype="int64"), pd.DatetimeIndex([MORNING]))
    kind, part = replay.day_kind_level(), replay.part_of_day_level()
    labels = place.load_labels(cases["case_id"])
    has_point = labels["has_point"].fillna(False).to_numpy(dtype=bool); inside = labels["in_open_space"].fillna(False).to_numpy(dtype=bool)
    where = Level("place", np.where(~has_point, 2, np.where(inside, 1, 0)).astype("int64"), 3)

    long_run, seen = replay.cell_table([], MORNING, recent_half_life=28.0)
    plain, _ = replay.cell_table([], MORNING)
    hourly, _ = replay.cell_table([kind, part], MORNING)
    by_place, seen_place = replay.cell_table([where], MORNING, recent_half_life=28.0)
    by_place_plain, _ = replay.cell_table([where], MORNING)
    by_place_hourly, _ = replay.cell_table([where, kind, part], MORNING)

    service_names = cases["service_raw"].astype("object").fillna("unknown")
    support = support_table(cases.assign(service_raw=service_names), [MORNING])
    status = support_status(support, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES)
    status.index = support.index.get_level_values("key")

    def block(curve_long, curve_plain, curve_hourly, n) -> dict:
        return {"cases": int(n), "1 day": round(float(curve_long[H["1 day"]]), 4), "3 days": round(float(curve_long[H["3 days"]]), 4),
                "7 days": round(float(curve_long[H["7 days"]]), 4), "hours8_any": round(float(curve_plain[H["8 hours"]]), 4),
                "hours8": {f"{k}|{p}": round(float(curve_hourly[k, p, H["8 hours"]]), 4) for k in range(4) for p in range(6)}}

    blocked = blocked_adjustments(prep) if pilot_question_allowed() else None
    services = {}
    for code, name in enumerate(replay.services):
        state = HELD_BACK and name in HELD_BACK and "limited" or str(status.get(name, "unsupported"))
        entry = {"status": state}
        if name in HELD_BACK:
            entry["message"] = HELD_BACK[name]
        if state == "supported":
            entry["base"] = block(long_run[code], plain[code], hourly[code], seen[code])
            entry["question"] = None
            if name in PLACE_SERVICES and min(seen_place[code, 0], seen_place[code, 1]) >= 150:
                entry["question"] = {"id": "place", "text": "Where is it?", "pilot": False,
                                     "choices": {"street": {"label": "On a street or sidewalk"}, "park": {"label": "In a park or other open space"}}}
                entry["place"] = {"street": block(by_place[code, 0], by_place_plain[code, 0], by_place_hourly[code, 0], seen_place[code, 0]),
                                  "park": block(by_place[code, 1], by_place_plain[code, 1], by_place_hourly[code, 1], seen_place[code, 1])}
            elif name == "Illegal Parking" and blocked is not None and len(blocked["choices"]) >= 3:
                entry["question"] = blocked
        services[name] = entry
    supported_names = [n for n, e in services.items() if e["status"] == "supported"]
    curves_by_service, neighborhoods = open_curves(prep, supported_names)
    for name in supported_names:
        services[name]["open"] = curves_by_service[name]
    ratios, ratio_rows = open_ratios(prep)
    open_question = {"edges_days": [float(e) for e in EDGES], "horizons_days": [int(h) for h in still_open.HORIZONS], "rescale": ratios,
                     "neighborhoods": neighborhoods, "minimum_requests_for_a_neighborhood": OPEN_MIN_CASES,
                     "checked_for_days_open": [min(still_open.AGES), max(still_open.AGES)],
                     "what_the_neighborhood_is_worth": what_the_neighborhood_is_worth(),
                     "basis": "Counting forecasts given still open, by weekday of filing, rescaled to the eight weeks before the build morning "
                              "(benchmarks/request_signals/still_open.py). Checked on development requests only."}
    artifact = {"label": "Research prototype on development data. Not the released service.", "data_as_of": f"{MORNING:%d %B %Y, %H:%M}",
                "snapshot": prep.snapshot, "built_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "services": services,
                "open_question": open_question}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(artifact, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    supported = [n for n, e in services.items() if e["status"] == "supported"]
    asked = {n: e["question"]["id"] for n, e in services.items() if e.get("question")}
    log(f"{len(services)} issue types, {len(supported)} with a forecast, questions: {asked}; file {OUT.stat().st_size / 1024:.0f} KB")
    cells = sum(len(by_day) for e in services.values() for by_day in e.get("open", {}).get("neighborhood", {}).values())
    log(f"already open: {len(neighborhoods)} neighborhoods offered, {cells:,} cells of issue type, weekday and neighborhood with at least {OPEN_MIN_CASES} requests; "
        f"ratios from {ratio_rows:,} still-open moments: {ratios}")          # safe: counts of cells and of thousands of rows, and ratios of sums over them
    for name in asked:
        e = services[name]
        if e["question"]["id"] == "place":
            log(f"  {name}: closed within a day {e['base']['1 day']:.0%} overall, {e['place']['street']['1 day']:.0%} on a street ({e['place']['street']['cases']:,} cases), "
                f"{e['place']['park']['1 day']:.0%} in a park ({e['place']['park']['cases']:,} cases)")
        else:
            log("  " + name + ": " + "; ".join(f"{c['label']} {c['closed_within_8_hours']:.0%} of {c['requests']}" for c in e["question"]["choices"].values()))
    return artifact


if __name__ == "__main__":
    build()
