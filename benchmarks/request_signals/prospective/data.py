"""From a folder of daily copies of the City's file to the tables the evaluation reads.

The folder is the layout that ``daily_collection/collect.py`` writes and that the private study repository
restores on a fresh machine: ``manifest.jsonl`` (one line per copy kept), ``runs.jsonl`` (one line per check)
and ``snapshots/*.csv.gz`` (the reduced copies, 22 columns each).

Everything here reads. Nothing is fetched and nothing is scored.

What a copy is taken to mean
----------------------------
A copy published on day D holds the City's events up to about 08:30 of day D. The product relies on it from
noon of day D. The evaluation's table ends at 08:30 of the day its final copy was published, or at the last
event in that copy if that is earlier.

A day the City did not publish
------------------------------
The manifest has a copy for every day a new file was seen, and the run log has a line for every check that
got through. A day with checks and no new file is a day the City did not publish. A request that would have
used that day's file used the last one published instead, as the service would have, and its inputs are the
ones of that earlier morning. When the last file is more than 96 hours old at filing, the service gives no
forecast, and the request is counted as not answered. A day with no check at all is not known either way: it
is listed, and the replay treats it as published.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from b311 import holdout
from b311.adapters import adapt_legacy, adapt_new_system
from b311.asof import as_of
from b311.dataset import _CATEGORY_COLUMNS, _COMPACT_STRINGS, records_hash
from b311.experiments import Prepared
from b311.features import StateTable, build_features, build_state, daily_cutoffs, information_cutoff
from b311.schema import NEW_SYSTEM, validate
from b311.serving.predictor import EXPIRED_AFTER_HOURS
from b311.target import horizon_labels, outcome_frame
from benchmarks.request_signals import place, report_fields
from benchmarks.request_signals.daily_collection import collect

GOOD_CHECKS = ("kept", "unchanged, by the catalog", "unchanged, checked by hash")
CUTOFF = pd.Timedelta(hours=8, minutes=30)
LEGACY_YEARS = tuple(range(2021, 2027))          # 2021 to 2023 set the baseline of the reliability rule, and rows from 2023 on are trained on (b311.pooled)
OPEN_SPACE_SHA256 = "a55f72b187bafe57828624dc437b6fce15d78e0d91c4aeed6283bafe2ee1947d"       # the copy retrieved on 23 December 2026, byte for byte
OPEN_SPACE_BYTES = 3352378
OPEN_SPACE_POLYGONS = "375d3d4040d1c8e3d8d54820cd181fbeb6443500714cef0c32519c02bd0d6e4f"    # its 560 features' rings alone (geometry_hash below)


class StoreProblem(RuntimeError):
    """The folder of copies cannot carry the evaluation. The message says what is missing."""


@dataclass
class Copies:
    root: Path
    manifest: List[Dict[str, Any]]
    runs: List[Dict[str, Any]]
    set_aside: List[str] = field(default_factory=list)         # copies listed with validation problems: never read

    def path(self, entry: Dict[str, Any]) -> Path:
        return self.root / "snapshots" / entry["copy"]["file"]


def published_day(entry: Dict[str, Any]) -> date:
    return date.fromisoformat(entry["published_boston_date"])


def retrieved_day(entry: Dict[str, Any]) -> date:
    return collect.boston(datetime.fromisoformat(entry["retrieved_at_utc"].replace("Z", "+00:00"))).date()


def schema_status(entry: Dict[str, Any]) -> str:
    """"as expected", or "additional columns ignored" for a good copy made from a file with columns the City added."""
    return str((entry.get("schema") or {}).get("status", "as expected"))


def open_store(root: Path) -> Copies:
    """Read the logs and check every copy that the manifest lists: present, with the hash recorded for it, and holding the 22 columns and no other."""
    root = Path(root)
    manifest, runs = collect.read_lines(root / "manifest.jsonl"), collect.read_lines(root / "runs.jsonl")
    if not manifest:
        raise StoreProblem("the folder holds no copy of the City's file")
    wrong = collect.verify(root)
    if wrong:
        raise StoreProblem("copies are missing or changed: " + "; ".join(wrong[:5]))
    good, set_aside = [], []
    for entry in manifest:
        if not entry.get("published_boston_date") or entry["validation"]["problems"]:
            set_aside.append(entry["copy"]["file"])
            continue
        if entry["copy"]["columns_kept"] != collect.KEPT_COLUMNS:
            raise StoreProblem(f"{entry['copy']['file']} does not hold the 22 expected columns")
        with gzip.open(root / "snapshots" / entry["copy"]["file"], "rt", encoding="utf-8", newline="") as handle:
            if handle.readline().rstrip("\r\n").split(",") != collect.KEPT_COLUMNS:
                raise StoreProblem(f"{entry['copy']['file']} has an unexpected first line")
        good.append(entry)
    if not good:
        raise StoreProblem("no copy in the folder passed its checks")
    good.sort(key=lambda e: (e["published_boston_date"], e["retrieved_at_utc"]))
    return Copies(root, good, runs, set_aside)


def final_copy(copies: Copies, not_before: date) -> Dict[str, Any]:
    """The latest copy published on or after ``not_before``. The evaluation is run on it."""
    late = [entry for entry in copies.manifest if published_day(entry) >= not_before]
    if not late:
        raise StoreProblem(f"no copy published on or after {not_before:%d %B %Y} is in the folder yet. The latest is of {published_day(copies.manifest[-1]):%d %B %Y}")
    return late[-1]


def table_end(entry: Dict[str, Any]) -> pd.Timestamp:
    """The moment the table of a copy describes: 08:30 on the day it was published, or its last event if that is earlier."""
    scheduled = pd.Timestamp(published_day(entry)) + CUTOFF
    last_event = pd.Timestamp(entry["coverage"]["last_event"]) if entry.get("coverage", {}).get("last_event") else scheduled
    return min(scheduled, last_event)


def new_system_cases(copies: Copies, entry: Dict[str, Any], scratch: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """One copy through the product's own adapter, with its clock checks on. If they fail this raises, and the evaluation stops."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    full_layout = scratch / (entry["copy"]["file"] + ".csv")
    try:
        collect.materialize(copies.path(entry), full_layout)
        return adapt_new_system(full_layout, "new_system", enforce_clock_checks=True)
    finally:
        full_layout.unlink(missing_ok=True)


def legacy_cases(folder: Path, years: Sequence[int] = LEGACY_YEARS, log=lambda message: None) -> pd.DataFrame:
    """The City's legacy yearly files, each through the product's adapter with its clock checks on."""
    frames = []
    for year in years:
        path = Path(folder) / f"legacy_{year}.csv"
        if not path.exists():
            raise StoreProblem(f"the legacy file of {year} is not in {Path(folder).name}")
        cases, report = adapt_legacy(path, f"legacy_{year}", enforce_clock_checks=True)
        log(f"  legacy {year}: {report['rows_out']:,} rows")                                             # safe: a row count of a whole yearly file
        frames.append(cases)
    return pd.concat(frames, ignore_index=True)


def combine(*frames: pd.DataFrame) -> pd.DataFrame:
    """One table from several sources, ordered and typed as ``b311.dataset.build_cases`` leaves it."""
    table = pd.concat(list(frames), ignore_index=True)
    table = table.sort_values(["source_system", "opened_at", "case_id"], kind="mergesort").reset_index(drop=True)
    for column in _CATEGORY_COLUMNS + _COMPACT_STRINGS:
        table[column] = table[column].astype("category")
    validate(table)
    return table


def prepare_open(cases: pd.DataFrame, end: pd.Timestamp, system: str = NEW_SYSTEM) -> Tuple[Prepared, StateTable]:
    """``b311.experiments.prepare`` for a table that reaches past the reserved period: the same lines without its refusal.

    The refusal exists so that no development experiment can read a reserved case. Here the reserved cases are
    history, as they would be in service, and what may be scored is decided by ``evaluate.guard``. The product's own
    lock still applies: nothing past the reserved start is read unless the reserved period's one evaluation is complete.
    """
    end = pd.Timestamp(end)
    holdout.require_unlocked(end, "the prospective evaluation")
    view = as_of(cases[cases["source_system"] == system], end).reset_index(drop=True)
    state = build_state(view, daily_cutoffs(view["opened_at"].min(), end), valid_until=end)
    requests = pd.DataFrame({"service": view["service_raw"].astype("object"), "neighborhood": view["neighborhood"].astype("object"), "opened_at": view["opened_at"]})
    outcomes = outcome_frame(view, end)
    return Prepared(view, build_features(requests, state), outcomes, horizon_labels(outcomes), end), state


# ---------------------------------------------------------------------------
# The calendar of publications, and what a request could have used
# ---------------------------------------------------------------------------

def calendar(copies: Copies, first: date, last: date) -> pd.DataFrame:
    """One row per day: did the City publish, was a copy made the same day, and what the columns were."""
    by_day: Dict[date, Dict[str, Any]] = {}
    for entry in copies.manifest:
        by_day[published_day(entry)] = entry                    # the last copy of a day stands for it
    checks: Dict[date, int] = {}
    for run in copies.runs:
        if run.get("outcome") in GOOD_CHECKS:
            day = date.fromisoformat(run["boston_date"])
            checks[day] = checks.get(day, 0) + 1
    rows, day = [], first
    while day <= last:
        entry = by_day.get(day)
        if entry is not None:
            row = {"city_published": "yes", "same_day_copy": "yes" if retrieved_day(entry) == day else "no", "schema": schema_status(entry)}
        else:
            row = {"city_published": "no" if checks.get(day, 0) else "not known: no check got through that day", "same_day_copy": "no", "schema": "no copy"}
        rows.append({"day": day.isoformat(), **row, "checks_that_day": int(checks.get(day, 0))})
        day += timedelta(days=1)
    return pd.DataFrame(rows)


def cutoff_used(opened: pd.Series, days: pd.DataFrame) -> pd.Series:
    """The 08:30 cutoff each request could really have used: the scheduled one, or the last one before it that the City published."""
    scheduled = information_cutoff(pd.to_datetime(opened)).reset_index(drop=True)
    missing = {pd.Timestamp(day) + CUTOFF for day, state in zip(days["day"], days["city_published"]) if state == "no"}
    if not missing:
        return scheduled
    used = scheduled.copy()
    for cutoff in sorted(set(scheduled[scheduled.isin(missing)])):
        earlier = cutoff
        while earlier in missing:
            earlier -= pd.Timedelta(days=1)
        used[scheduled == cutoff] = earlier
    return used


def inputs_at(prep: Prepared, state: StateTable, rows: np.ndarray, used: pd.Series) -> Tuple[pd.DataFrame, np.ndarray]:
    """The model inputs of the requests at ``rows`` when each uses the cutoff in ``used``, and which of them get no forecast.

    For a request on its scheduled cutoff these are the table's own inputs. For one on an older cutoff the state
    numbers are those of the older morning and ``state_age_hours`` is larger, exactly as a service holding only
    that older file would compute them (``build_features`` with a state that ends there).
    """
    rows = np.asarray(rows)
    cases = prep.cases.iloc[rows]
    opened = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    scheduled = information_cutoff(opened)
    features = prep.features.iloc[rows].reset_index(drop=True).copy()
    used = pd.Series(pd.to_datetime(used)).reset_index(drop=True)
    for cutoff in sorted(set(used[used != scheduled])):
        here = np.flatnonzero((used == cutoff).to_numpy() & (used != scheduled).to_numpy())
        older = StateTable(cutoffs=state.cutoffs, service=state.service, neighborhood=state.neighborhood, overall=state.overall, valid_until=pd.Timestamp(cutoff), horizons=state.horizons)
        requests = pd.DataFrame({"service": cases["service_raw"].astype("object").to_numpy()[here], "neighborhood": cases["neighborhood"].astype("object").to_numpy()[here],
                                 "opened_at": opened.to_numpy()[here]})
        replacement = build_features(requests, older)
        for position, column in enumerate(features.columns):                    # column by column, so that every column keeps its type
            features.iloc[here, position] = replacement[column].to_numpy()
    age = (opened - used).dt.total_seconds().to_numpy() / 3600.0
    return features, age > EXPIRED_AFTER_HOURS


def counted_at(opened: pd.Series, used: pd.Series) -> pd.Series:
    """For the counting replay: a moment whose morning is the cutoff a request used. The moment of filing wherever that is the scheduled one."""
    opened = pd.to_datetime(pd.Series(opened)).reset_index(drop=True)
    used = pd.Series(pd.to_datetime(used)).reset_index(drop=True)
    return opened.where(information_cutoff(opened) == used, used + pd.Timedelta(hours=4))          # 12:30 on the day of the older file


# ---------------------------------------------------------------------------
# What the daily copies say about the file
# ---------------------------------------------------------------------------

def same_day_copies(copies: Copies, first: date, last: date) -> int:
    """Days of the window whose publication was copied on the day itself, by the Boston calendar."""
    return len({published_day(e) for e in copies.manifest if first <= published_day(e) <= last and retrieved_day(e) == published_day(e)})


def _read(copies: Copies, entry: Dict[str, Any], columns: Sequence[str]) -> pd.DataFrame:
    return pd.read_csv(copies.path(entry), dtype=str, keep_default_na=False, usecols=list(columns), encoding="utf-8")


def channel_changes(copies: Copies, first: date, last: date, limit: float) -> Dict[str, Any]:
    """Between each two consecutive copies: of the cases open in the earlier one, the share whose reporting channel differs in the later one.

    The protocol's condition is that this stays at or under ``limit`` for every pair. Only that yes or no is always
    returned. The largest share itself is returned only when the small-group rule lets it be written.
    """
    entries = [e for e in copies.manifest if first - timedelta(days=1) <= published_day(e) <= last + timedelta(days=1)]
    worst, worst_pair, pairs = 0.0, (0, 0), 0
    earlier = None
    for entry in entries:
        frame = _read(copies, entry, ["case_id", "case_status", "report_source"]).drop_duplicates("case_id").set_index("case_id")
        if earlier is not None:
            was_open = earlier[earlier["case_status"] != "Closed"]
            both = was_open.join(frame["report_source"], how="inner", rsuffix="_later")
            changed, of = int((both["report_source"] != both["report_source_later"]).sum()), int(len(was_open))
            pairs += 1
            if of and changed / of > worst:
                worst, worst_pair = changed / of, (changed, of)
        earlier = frame
    if not pairs:
        return {"pairs_of_daily_copies_compared": 0, "channel_change_within_the_limit": "not checked", "largest_share_of_open_cases_whose_channel_changed": "not checked"}
    writable = report_fields.share_is_safe(*worst_pair) if worst_pair[1] else True
    return {"pairs_of_daily_copies_compared": pairs, "channel_change_within_the_limit": bool(worst <= limit),
            "largest_share_of_open_cases_whose_channel_changed": (round(worst, 6) if writable else "held back by the small-group rule")}


def first_copy_against_final(copies: Copies, final: Dict[str, Any], first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """For requests of the window: how many have a field whose value in the first copy that shows them differs from the final file."""
    fields = list(collect.COMPARED_FIELDS)
    seen: Optional[pd.DataFrame] = None
    for entry in copies.manifest:
        if entry is final or published_day(entry) > published_day(final):
            continue
        frame = _read(copies, entry, ["case_id"] + fields).drop_duplicates("case_id")
        opened = pd.to_datetime(frame["open_date"].str.slice(0, 19), errors="coerce")
        frame = frame[((opened >= first) & (opened <= last)).to_numpy()].set_index("case_id")
        seen = frame if seen is None else pd.concat([seen, frame[~frame.index.isin(seen.index)]])
    at_end = _read(copies, final, ["case_id"] + fields).drop_duplicates("case_id").set_index("case_id")
    if seen is None or not len(seen):
        return pd.DataFrame({"field": fields, "cases_compared": 0, "cases_that_differ": 0})
    both = seen.join(at_end, how="inner", rsuffix="_final")
    return pd.DataFrame([{"field": name, "cases_compared": int(len(both)), "cases_that_differ": int((both[name] != both[f"{name}_final"]).sum())} for name in fields])


# ---------------------------------------------------------------------------
# Street or open space
# ---------------------------------------------------------------------------

def geometry_hash(features: Sequence[Dict[str, Any]]) -> str:
    """A fingerprint of the polygons alone: every ring's coordinates rounded to seven places, rings and polygons in a fixed order.
    Two files with the same shapes give the same value whatever else differs between them."""
    parts = []
    for feature in features:
        for outer, holes in place.polygons_of(feature):
            parts.append(hashlib.sha256(b"|".join(np.round(ring, 7).astype("float64").tobytes() for ring in [outer] + list(holes))).hexdigest())
    return hashlib.sha256("".join(sorted(parts)).encode("ascii")).hexdigest()


def read_layer(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    body = Path(path).read_bytes()
    features = json.loads(body.decode("utf-8"))["features"]
    return features, {"sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body), "polygons_hash": geometry_hash(features), "features": len(features)}


def frozen_layer(path: Path) -> List[Dict[str, Any]]:
    """The Open Space layer of 23 December 2026, and nothing else: the file must be that copy byte for byte."""
    features, facts = read_layer(path)
    if facts["sha256"] != OPEN_SPACE_SHA256:
        raise StoreProblem("the Open Space file is not the copy of 23 December 2026 that the protocol names")
    return features


def is_the_frozen_layer(path: Path) -> Dict[str, Any]:
    """Whether a file is the copy of 23 December, and if not, whether it at least holds the very same polygons."""
    _features, facts = read_layer(path)
    return {**facts, "same_bytes": facts["sha256"] == OPEN_SPACE_SHA256, "same_polygons": facts["polygons_hash"] == OPEN_SPACE_POLYGONS}


def place_codes(copies: Copies, entry: Dict[str, Any], case_ids: pd.Series, features: Sequence[Dict[str, Any]]) -> np.ndarray:
    """0 on a street or sidewalk, 1 in an open space, 2 with no point, for the given cases in their order. Coordinates are read, used and dropped."""
    from benchmarks.request_signals.prospective.recipes import place_code
    points = _read(copies, entry, ["case_id", "longitude", "latitude"]).drop_duplicates("case_id").set_index("case_id").reindex(case_ids.astype(str).to_numpy())
    lon, lat = pd.to_numeric(points["longitude"], errors="coerce").to_numpy(), pd.to_numeric(points["latitude"], errors="coerce").to_numpy()
    inside = pd.notna(pd.Series(place.locate(lon, lat, features, lambda feature: "open space"))).to_numpy()
    return place_code(~(np.isnan(lon) | np.isnan(lat)), inside)


def table_fingerprint(cases: pd.DataFrame) -> str:
    return records_hash(cases)
