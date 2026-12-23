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
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.features import support_status, support_table
from benchmarks.request_signals import common, field_audit, pause, place, text_pilot
from benchmarks.request_signals.counting import EDGES, Level, Replay, labels_at

OUT = common.OUTPUTS / "prototype" / "artifact.json"
MORNING = pd.Timestamp("2026-11-22 08:30")
PLACE_SERVICES = ("Dead Animal General", "Overflowing Trash", "Litter & Debris")
HELD_BACK = {"Illegal Graffiti": "No forecast is shown for this issue type, because its forecasts missed the last accuracy check."}
MIN_PILOT_REQUESTS = 30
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
    artifact = {"label": "Research prototype on development data. Not the released service.", "data_as_of": f"{MORNING:%d %B %Y, %H:%M}",
                "snapshot": prep.snapshot, "built_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "services": services}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(artifact, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    supported = [n for n, e in services.items() if e["status"] == "supported"]
    asked = {n: e["question"]["id"] for n, e in services.items() if e.get("question")}
    log(f"{len(services)} issue types, {len(supported)} with a forecast, questions: {asked}; file {OUT.stat().st_size / 1024:.0f} KB")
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
