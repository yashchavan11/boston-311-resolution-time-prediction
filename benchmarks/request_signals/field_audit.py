"""What does the original request hold, and for which requests can it be had?

The City's daily file has no description and no usable photo field. Its
documented Open311 interface returns both for single requests. This script
measures how much, on a sample that is drawn without looking at any
outcome, and joins it to the City's file by case number.

    python benchmarks/request_signals/field_audit.py plan      # the sample and the call budget, no network
    python benchmarks/request_signals/field_audit.py collect   # read the sampled days through Open311
    python benchmarks/request_signals/field_audit.py report    # aggregate tables in reports/request_signals/field_audit/

The sample
----------
Opening days from 24 June 2026, when the large public-works services
joined the new system, to 22 November 2026, the last day of development.
Two periods, because Illegal Parking exists only in the second:

    before parking   24 June to 13 October    112 days
    with parking     14 October to 22 November  40 days

In each period five weekdays and two weekend days are drawn at random
with a fixed seed: 14 days, every request opened on them, whatever its
service, channel or outcome. A day of the second period stands for 40/7
days and a day of the first for 112/7, and the tables weight accordingly
where they speak about the whole period.

The budget
----------
This is a feasibility sample, not a harvest. It may make at most
``CALL_BUDGET`` calls. A day takes two to four calls of up to 300
requests each.

What is kept, and what never is
-------------------------------
Kept, in ``outputs/request_signals/private`` (ignored by Git): the case
number (needed for the join), the service as Open311 shows it, the times,
the description after redaction (``redact.py``) with its sizes and a
language guess, and for each photo only the number of seconds between
the request and the photo's own timestamp.

Never written anywhere: the description as typed, the address, the
coordinates, any photo or photo address, the status note (staff text
written after the fact), and the request's token.

Fields that are true only after filing (the status, the update time,
whether a status note exists, photos added later) are kept for the audit
under names that start with ``post_``. No feature may be built from them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.request_signals import common, pause
from benchmarks.request_signals.open311 import MAX_PER_PAGE, Open311Client, ServerError
from benchmarks.request_signals.redact import language_guess, redact, text_stats

BOSTON = ZoneInfo("America/New_York")
SEED = 20261223
FRAME_START = "2026-06-24"
PARKING_START = "2026-10-14"
FRAME_END = "2026-11-22"                    # last opening day of development, inclusive
WEEKDAYS_PER_PERIOD = 5
WEEKEND_DAYS_PER_PERIOD = 2
CALL_BUDGET = 60

# A photo stamped within this many seconds of the request is "at filing" for the audit's tables.
# The threshold is described, not assumed: the report shows the whole distribution.
AT_FILING_SECONDS = 600.0

FOLDER = common.PRIVATE / "field_audit"
REPORT = common.REPORTS / "field_audit"

CASE_ID = re.compile(r"^BCS-\d{6,10}$")

# Everything a feature for a filing-time forecast may be built from. Anything else in the table is audit material.
FILING_TIME_COLUMNS = (
    "case_id", "service_name", "service_code", "requested_utc", "has_description", "description_redacted", "n_chars", "n_words", "n_digits",
    "share_upper", "n_exclaim", "n_lines", "language", "redactions", "n_photos_at_filing",
)


def sample_days(seed: int = SEED) -> pd.DataFrame:
    """The 14 sampled opening days. Depends on the calendar and the seed, on nothing else."""
    rng = np.random.default_rng(seed)
    rows = []
    for period, start, end in (("before_parking", FRAME_START, pd.Timestamp(PARKING_START) - pd.Timedelta(days=1)),
                               ("with_parking", PARKING_START, FRAME_END)):
        days = pd.date_range(start, end, freq="D")
        for kind, mask, n in (("weekday", days.dayofweek < 5, WEEKDAYS_PER_PERIOD), ("weekend", days.dayofweek >= 5, WEEKEND_DAYS_PER_PERIOD)):
            pool = days[mask]
            picked = sorted(rng.choice(len(pool), size=n, replace=False))
            for i in picked:
                rows.append({"period": period, "kind": kind, "day": pool[i].strftime("%Y-%m-%d"), "days_in_stratum": int(len(pool)),
                             "weight": len(pool) / n})
    return pd.DataFrame(rows).sort_values("day").reset_index(drop=True)


def day_window_utc(day: str) -> Tuple[str, str]:
    """The UTC instants at which a Boston calendar day starts and ends. A day is 23 or 25 hours long when the clocks change."""
    start = datetime.fromisoformat(day).replace(tzinfo=BOSTON)
    end = (datetime.fromisoformat(day) + timedelta(days=1)).replace(tzinfo=BOSTON)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return start.astimezone(timezone.utc).strftime(fmt), end.astimezone(timezone.utc).strftime(fmt)


def _utc(text: Any) -> Optional[pd.Timestamp]:
    if text is None or str(text).strip() == "":
        return None
    try:
        stamp = pd.Timestamp(str(text))
    except (ValueError, TypeError):
        return None
    if stamp.tzinfo is None:
        return stamp
    return stamp.tz_convert("UTC").tz_localize(None)


def reduce_request(row: Dict[str, Any], fetched_at_utc: pd.Timestamp) -> Dict[str, Any]:
    """Turn one Open311 request into the fields this study keeps. Nothing else of the response survives this function."""
    case_id = str(row.get("service_request_id") or "")
    requested = _utc(row.get("requested_datetime"))
    description = row.get("description")
    has_description = isinstance(description, str) and description.strip() != ""
    stats = text_stats(description if has_description else "")
    redacted, counts = redact(description) if has_description else ("", {})

    photos = ((row.get("extended_attributes") or {}).get("photos") or []) if isinstance(row.get("extended_attributes"), dict) else []
    offsets: List[float] = []
    titles: List[str] = []
    untimed = 0
    for photo in photos:
        if not isinstance(photo, dict):
            continue
        made = _utc(photo.get("created_at"))
        if made is None or requested is None:
            untimed += 1
            continue
        offsets.append(float((made - requested).total_seconds()))
        titles.append(str(photo.get("title") or ""))
    offsets_sorted = sorted(offsets)
    at_filing = [o for o in offsets_sorted if o <= AT_FILING_SECONDS]
    out: Dict[str, Any] = {
        "case_id": case_id,
        "id_format_ok": bool(CASE_ID.match(case_id)),
        "service_name": None if row.get("service_name") is None else str(row.get("service_name")),
        "service_code": None if row.get("service_code") is None else str(row.get("service_code")),
        "requested_utc": requested,
        "has_description": bool(has_description),
        "description_redacted": redacted,
        "language": language_guess(redacted) if has_description else "empty",
        "redactions": json.dumps(counts, sort_keys=True),
        "n_photos_at_filing": int(len(at_filing)),
        # --- audit only: true after filing, never an input ---
        "post_n_photos_total": int(len(offsets_sorted) + untimed),
        "post_photo_offsets_seconds": offsets_sorted,
        "post_photo_titles": sorted(set(titles)),
        "post_has_media_url": bool(row.get("media_url")),
        "post_status": None if row.get("status") is None else str(row.get("status")),
        "post_updated_utc": _utc(row.get("updated_datetime")),
        "post_has_status_notes": bool(row.get("status_notes")) or bool(row.get("notes")),
        "post_other_keys": sorted(set(row) - _KNOWN_KEYS),
        "post_has_attributes": bool(row.get("attributes")) or bool(row.get("details")),
        "fetched_at_utc": fetched_at_utc,
    }
    out.update(stats)
    return out


_KNOWN_KEYS = {"service_request_id", "status", "status_notes", "service_name", "service_code", "description", "requested_datetime",
               "updated_datetime", "address", "lat", "long", "zipcode", "media_url", "token", "extended_attributes", "details", "attributes",
               "notes", "agency_responsible", "service_notice", "expected_datetime", "address_id", "blocked"}


def collect_day(client: Open311Client, day: str, budget_left: int, log=print) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Every request opened on one Boston calendar day, page by page. Returns reduced rows and a record of the paging."""
    start, end = day_window_utc(day)
    rows: Dict[str, Dict[str, Any]] = {}
    record = {"day": day, "window_start_utc": start, "window_end_utc": end, "calls": 0, "rows_returned": 0, "duplicates_across_pages": 0,
              "ended_by": None, "outside_window": 0}
    page = 1
    while True:
        if record["calls"] >= budget_left:
            record["ended_by"] = "budget"
            break
        try:
            got = client.requests(start_date=start, end_date=end, per_page=MAX_PER_PAGE, page=page)
        except ServerError as error:
            # The server answers 500 for a page far beyond the data. Reached only when the last real page was exactly full.
            record["calls"] += 1
            record["ended_by"] = f"http_{error.status}_on_page_{page}"
            break
        record["calls"] += 1
        fetched = pd.Timestamp.now(tz="UTC").tz_localize(None)
        got = got or []
        record["rows_returned"] += len(got)
        for raw in got:
            reduced = reduce_request(raw, fetched)
            if reduced["requested_utc"] is None or not (pd.Timestamp(start[:-1]) <= reduced["requested_utc"] < pd.Timestamp(end[:-1])):
                record["outside_window"] += 1
            if reduced["case_id"] in rows:
                record["duplicates_across_pages"] += 1
            rows[reduced["case_id"]] = reduced
        del got
        if record["rows_returned"] < page * MAX_PER_PAGE:
            record["ended_by"] = "short_page"
            break
        page += 1
    record["unique_requests"] = len(rows)
    log(f"  {day}: {record['unique_requests']:,} requests in {record['calls']} calls ({record['ended_by']})")
    return list(rows.values()), record


def collect(log=print) -> None:
    pause.require_not_paused("Collecting requests through Open311")
    FOLDER.mkdir(parents=True, exist_ok=True)
    days = sample_days()
    client = Open311Client(common.OPEN311_STATE)
    done_path = FOLDER / "collection.json"
    done: Dict[str, Any] = json.loads(done_path.read_text()) if done_path.exists() else {"days": {}}
    spent = sum(d["calls"] for d in done["days"].values())
    def finished(record: Dict[str, Any]) -> bool:
        return record["ended_by"] == "short_page" or str(record["ended_by"]).startswith("http_")

    for day in days["day"]:
        if day in done["days"] and finished(done["days"][day]):
            continue
        left = CALL_BUDGET - spent
        if left <= 0:
            log(f"call budget of {CALL_BUDGET} is spent; stopping before {day}")
            break
        rows, record = collect_day(client, day, left, log)
        spent += record["calls"]
        if record["ended_by"] == "budget":
            log(f"call budget ran out inside {day}; its partial rows are not kept")
            break
        table = pd.DataFrame(rows)
        table.to_parquet(FOLDER / f"requests_{day}.parquet", index=False)
        done["days"][day] = record
        done_path.write_text(json.dumps(done, indent=1))
    log(f"calls used by this collection: {spent} of {CALL_BUDGET}")


# Columns of the sample that hold, or were computed from, what a resident wrote. The presence flags are not among them:
# whether a request has a description or a photo says nothing about what is in it.
TEXT_COLUMNS = ("description_redacted", "language", "redactions", "n_chars", "n_words", "n_digits", "share_upper", "n_exclaim", "n_lines")


def load_sample(with_text: bool = False) -> pd.DataFrame:
    """Every reduced request collected so far, with its sampled day and weight.

    Without ``with_text`` the columns that hold or describe what a resident wrote are not returned at all, so a study of
    which requests exist where cannot touch them even by accident. Asking for them is refused while the pause is on.
    """
    if with_text:
        pause.require_not_paused("Loading what residents wrote")
    days = sample_days().set_index("day")
    parts = []
    for path in sorted(FOLDER.glob("requests_*.parquet")):
        day = path.stem.split("_", 1)[1]
        part = pd.read_parquet(path)
        if not with_text:
            part = part.drop(columns=[c for c in TEXT_COLUMNS if c in part.columns])
        part["sample_day"] = day
        part["period"] = days.loc[day, "period"]
        part["weight"] = float(days.loc[day, "weight"])
        parts.append(part)
    if not parts:
        raise FileNotFoundError("nothing collected yet: run `field_audit.py collect` first")
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Report: aggregates only
# ---------------------------------------------------------------------------

def _naive_utc(times: pd.Series) -> pd.Series:
    """UTC instants without the zone label, so that they subtract from Open311's."""
    return times.dt.tz_convert("UTC").dt.tz_localize(None) if getattr(times.dt, "tz", None) is not None else times


def _share(mask: pd.Series, weight: pd.Series) -> float:
    total = float(weight.sum())
    return float((mask.astype("float64") * weight).sum() / total) if total > 0 else float("nan")


def city_cases_for_days(days: Iterable[str]) -> pd.DataFrame:
    """New-system development cases opened on the sampled days, from the City's file as it stood at the end of development."""
    dev = common.load_development(log=lambda _m: None)
    new = dev[dev["source_system"] == "new_system"]
    day = new["opened_at"].dt.strftime("%Y-%m-%d")
    wanted = new[day.isin(list(days))].copy()
    wanted["sample_day"] = day[day.isin(list(days))]
    return wanted


def report(log=print) -> None:
    sample = load_sample(with_text=True)          # the audit counts lengths, languages and removed identifiers: refused while the pause is on
    collection = json.loads((FOLDER / "collection.json").read_text())
    days = sample_days()
    collected_days = sorted(sample["sample_day"].unique())
    city = city_cases_for_days(collected_days)
    weights = days.set_index("day")["weight"]
    period_of = days.set_index("day")["period"]
    city["weight"] = city["sample_day"].map(weights).astype("float64")
    city["period"] = city["sample_day"].map(period_of)
    REPORT.mkdir(parents=True, exist_ok=True)

    # -- 1. the collection itself ------------------------------------------------------
    rows = []
    for day in collected_days:
        rec = collection["days"][day]
        in_city = int((city["sample_day"] == day).sum())
        rows.append({"day": day, "period": period_of[day], "weekday": pd.Timestamp(day).day_name(),
                     "calls": rec["calls"], "open311_requests": rec["unique_requests"], "city_file_cases": in_city,
                     "duplicates_across_pages": rec["duplicates_across_pages"], "outside_window": rec["outside_window"], "ended_by": rec["ended_by"]})
    common.write(pd.DataFrame(rows), REPORT, "collection")

    # -- 2. the join, both ways --------------------------------------------------------
    o311 = sample.drop_duplicates("case_id").set_index("case_id")
    joined = city.join(o311, on="case_id", how="left", rsuffix="_o311")
    joined["found"] = joined["requested_utc"].notna()
    only_open311 = sample[~sample["case_id"].isin(set(city["case_id"]))]
    summary = {
        "sampled_days": len(collected_days),
        "city_file_cases_on_sampled_days": int(len(city)),
        "open311_requests_on_sampled_days": int(sample["case_id"].nunique()),
        "city_cases_found_in_open311": int(joined["found"].sum()),
        "join_rate_unweighted": float(joined["found"].mean()),
        "join_rate_weighted": _share(joined["found"], joined["weight"]),
        "open311_requests_not_in_city_file": int(only_open311["case_id"].nunique()),
        "open311_ids_with_unexpected_format": int((~sample["id_format_ok"]).sum()),
        "calls_used": int(sum(collection["days"][d]["calls"] for d in collected_days)),
    }

    OVER_FOUND = ["with_description", "with_photo_at_filing", "with_description_or_photo", "with_any_photo_now"]

    def by(group_columns: Sequence[str], name: str, totals_published: Optional[Sequence] = None) -> pd.DataFrame:
        """One row per group. Each value is blanked by the number of requests IT was computed from, which is not always the row's count.

        The shares "with a description" and "with a photo" are over the requests found in Open311. The median length and the
        English share are over the described ones. A cell of 12 cases can hold 3 described requests.
        """
        out = []
        for key, part in joined.groupby(list(group_columns), dropna=False, observed=True):
            key = key if isinstance(key, tuple) else (key,)
            found = part[part["found"]]
            w, wf = part["weight"], found["weight"]
            at_filing = found["n_photos_at_filing"] > 0
            row = dict(zip(group_columns, key))
            row.update({
                "city_file_cases": int(len(part)),
                "_found": int(len(found)), "_described": int(found["has_description"].astype(bool).sum()),
                "found_in_open311": _share(part["found"], w),
                "with_description": _share(found["has_description"].astype(bool), wf) if len(found) else np.nan,
                "median_words": float(found.loc[found["has_description"].astype(bool), "n_words"].median()) if found["has_description"].any() else np.nan,
                "with_photo_at_filing": _share(at_filing, wf) if len(found) else np.nan,
                "with_description_or_photo": _share(found["has_description"].astype(bool) | at_filing, wf) if len(found) else np.nan,
                "with_any_photo_now": _share(found["post_n_photos_total"] > 0, wf) if len(found) else np.nan,
                "likely_english_of_described": _share(found.loc[found["has_description"].astype(bool), "language"] == "en",
                                                      found.loc[found["has_description"].astype(bool), "weight"]) if found["has_description"].any() else np.nan,
            })
            out.append(row)
        table = pd.DataFrame(out).sort_values("city_file_cases", ascending=False)
        values = [c for c in table.columns if c not in group_columns and c not in ("city_file_cases", "_found", "_described")]
        table[values] = table[values].astype("float64").round(4)
        table = common.blank_where_fewer(table, {"_found": OVER_FOUND, "_described": ["likely_english_of_described"]})
        table = common.blank_unsafe_quantiles(table, "_described", {"median_words": 0.5})
        table = common.suppress_small(table.drop(columns=["_found", "_described"]), "city_file_cases", values)
        if totals_published is not None:
            table = common.suppress_complement(table, group_columns[0], "city_file_cases", values, totals_published)
        common.write(table, REPORT, name, counts=["city_file_cases"])
        return table

    joined["channel_raw"] = joined["channel_raw"].astype("object").fillna("unknown")
    joined["service_raw"] = joined["service_raw"].astype("object").fillna("unknown")
    services = by(["service_raw"], "by_service")
    by(["channel_raw"], "by_channel")
    # A service's total beside its split by channel: where one channel is masked, the other is held back too.
    shown = services.loc[~services["city_file_cases"].astype(str).str.startswith("under "), "service_raw"]
    by(["service_raw", "channel_raw"], "by_service_and_channel", totals_published=list(shown))
    by(["period", "channel_raw"], "by_period_and_channel")
    joined["month"] = joined["opened_at"].dt.strftime("%Y-%m")
    by(["month"], "by_month")
    joined["outcome_seen_by_end_of_development"] = np.where(joined["is_closed"].astype(bool), "closed", "not closed")
    by(["outcome_seen_by_end_of_development"], "by_outcome")

    # -- 3. do the two sources agree on what they both hold? ------------------------------
    both = joined[joined["found"]].copy()
    same_service = both["service_raw"].astype(str) == both["service_name"].astype(str)
    summary["service_label_agreement"] = float(same_service.mean()) if len(both) else float("nan")
    changed = both.loc[~same_service].groupby(["service_raw", "service_name"], observed=True).size().reset_index(name="requests")
    changed = changed.rename(columns={"service_raw": "city_file_service_22_december", "service_name": "open311_service_when_read"})
    common.write(common.suppress_small(changed.sort_values("requests", ascending=False), "requests", []), REPORT, "service_label_differences", counts=["requests"])

    # The clock: Open311 gives a true UTC instant. The City's file gives digits this project reads as Boston wall-clock time.
    gap_seconds = (_naive_utc(both["opened_at_utc"]) - both["requested_utc"]).dt.total_seconds()
    raw_as_utc_gap = (both["opened_at"] - both["requested_utc"]).dt.total_seconds()          # what the gap would be if the digits were UTC
    clock = pd.DataFrame({
        "reading": ["digits are Boston wall-clock time (this project)", "digits are UTC (the file's own +00 label)"],
        "requests": [int(len(both))] * 2,
        "within_1_second": [float((gap_seconds.abs() <= 1).mean()), float((raw_as_utc_gap.abs() <= 1).mean())],
        "within_1_minute": [float((gap_seconds.abs() <= 60).mean()), float((raw_as_utc_gap.abs() <= 60).mean())],
        "median_gap_seconds": [float(gap_seconds.median()), float(raw_as_utc_gap.median())],
    })                                           # no largest gap: a maximum is one request's own number
    clock[["within_1_second", "within_1_minute"]] = clock[["within_1_second", "within_1_minute"]].round(5)
    common.write(clock, REPORT, "clock_check")
    summary["clock_wall_reading_within_1s"] = float((gap_seconds.abs() <= 1).mean()) if len(both) else float("nan")
    summary["clock_utc_reading_within_1s"] = float((raw_as_utc_gap.abs() <= 1).mean()) if len(both) else float("nan")

    # -- 4. photos: when are they stamped, relative to the request and to the closure? ---
    photo_rows = []
    close_after = (_naive_utc(both["closed_at_utc"]) - both["requested_utc"]).dt.total_seconds()
    for offsets, to_close, channel, service in zip(both["post_photo_offsets_seconds"], close_after, both["channel_raw"], both["service_raw"]):
        for rank, offset in enumerate(list(offsets)):
            photo_rows.append({"channel": channel, "service": service, "rank": rank, "offset": float(offset),
                               "seconds_from_closure": float(offset - to_close) if pd.notna(to_close) else np.nan})
    photos = pd.DataFrame(photo_rows)
    summary["photos_seen"] = int(len(photos))
    if len(photos):
        edges = [-np.inf, 0, 30, 60, 90, 120, 300, 600, 3600, 86400, np.inf]
        labels = ["before the request", "0 to 30 s", "30 to 60 s", "60 to 90 s", "90 to 120 s", "2 to 5 min", "5 to 10 min", "10 min to 1 h", "1 h to 1 day",
                  "over 1 day"]
        photos["bucket"] = pd.cut(photos["offset"], edges, labels=labels, right=False)
        timing = photos.groupby(["channel", "bucket"], observed=False).size().reset_index(name="photos")
        timing["share_of_channel"] = (timing["photos"] / timing.groupby("channel")["photos"].transform("sum")).round(4)
        timing = common.suppress_partition(common.suppress_small(timing, "photos", ["share_of_channel"]), "photos", ["share_of_channel"], within=["channel"])
        common.write(timing, REPORT, "photo_timing", counts=["photos"])
        first = photos[photos["rank"] == 0]
        quant = first.groupby("channel")["offset"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).unstack().round(1).reset_index()
        quant.insert(1, "requests_with_a_photo", first.groupby("channel").size().reindex(quant["channel"]).to_numpy())
        levels = [c for c in quant.columns if c not in ("channel", "requests_with_a_photo")]
        for level in levels:
            quant[level] = common.round_seconds(quant[level])
        quant = common.blank_unsafe_quantiles(quant, "requests_with_a_photo", {c: float(c) for c in levels})      # no percentile that sits among a handful of requests
        common.write(common.suppress_small(quant, "requests_with_a_photo", levels), REPORT, "first_photo_seconds_after_request", counts=["requests_with_a_photo"])
        late = photos[photos["offset"] > AT_FILING_SECONDS]
        near_close = late["seconds_from_closure"].abs() <= 300
        summary["photos_after_filing"] = int(len(late))
        summary["photos_after_filing_within_5_min_of_closure"] = float(near_close.mean()) if len(late) else float("nan")
        summary["photos_at_filing_share"] = float((photos["offset"] <= AT_FILING_SECONDS).mean())
        summary["photo_titles_seen"] = sorted({t for titles in both["post_photo_titles"] for t in list(titles)})[:10]

    # -- 5. what the text holds, in counts only ---------------------------------------------
    described = both[both["has_description"].astype(bool)]
    summary["described_requests"] = int(len(described))
    if len(described):
        red = described["redactions"].map(json.loads)
        kinds = sorted({k for d in red for k in d})
        table = pd.DataFrame([{"identifier": k, "descriptions_with_one": int(sum(1 for d in red if d.get(k))),
                               "share_of_descriptions": round(float(np.mean([bool(d.get(k)) for d in red])), 4)} for k in kinds])
        common.write(common.suppress_small(table, "descriptions_with_one", ["share_of_descriptions"]), REPORT, "identifiers_redacted", counts=["descriptions_with_one"])
        lang = described.groupby("language", observed=True).size().reset_index(name="descriptions").sort_values("descriptions", ascending=False)
        lang["share"] = (lang["descriptions"] / lang["descriptions"].sum()).round(4)
        lang = common.suppress_partition(common.suppress_small(lang, "descriptions", ["share"]), "descriptions", ["share"])
        common.write(lang, REPORT, "language", counts=["descriptions"])
        text = described["description_redacted"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        repeats = text.map(text.value_counts())
        summary["descriptions_shared_by_5_or_more_requests"] = float((repeats >= 5).mean())
        summary["descriptions_unique"] = float((repeats == 1).mean())
        words = described.groupby("service_raw", observed=True)["n_words"].describe(percentiles=[0.1, 0.5, 0.9]).reset_index()
        words = words.rename(columns={"count": "descriptions"})[["service_raw", "descriptions", "10%", "50%", "90%"]].sort_values("descriptions", ascending=False)
        words = common.blank_unsafe_quantiles(words, "descriptions", {"10%": 0.1, "50%": 0.5, "90%": 0.9})
        common.write(common.suppress_small(words, "descriptions", ["10%", "50%", "90%"]), REPORT, "description_words_by_service", counts=["descriptions"])
    summary["responses_with_structured_answers"] = int(sample["post_has_attributes"].sum())
    summary["responses_with_a_status_note"] = float(sample["post_has_status_notes"].mean())
    summary["unexpected_response_keys"] = sorted({k for keys in sample["post_other_keys"] for k in list(keys)})
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    log(json.dumps(summary, indent=1, sort_keys=True))
    dev = common.load_development(log=lambda _m: None)
    common.record_run("field_audit", common.snapshot_of(dev),
                      {"seed": SEED, "sampled_days": collected_days, "call_budget": CALL_BUDGET, "at_filing_seconds": AT_FILING_SECONDS,
                       "read_on_utc": str(sample["fetched_at_utc"].min())[:10]},
                      {k: summary[k] for k in ("city_file_cases_on_sampled_days", "open311_requests_on_sampled_days", "join_rate_weighted", "calls_used",
                                               "clock_wall_reading_within_1s", "open311_requests_not_in_city_file")}, 0.0)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["plan", "collect", "report"])
    args = parser.parse_args(argv)
    if args.command == "plan":
        days = sample_days()
        common.show(days)
        print(f"call budget: {CALL_BUDGET}; spacing between calls: 7.5 s")
    elif args.command == "collect":
        started = time.time()
        collect()
        print(f"done in {time.time() - started:.0f} s")
    else:
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
