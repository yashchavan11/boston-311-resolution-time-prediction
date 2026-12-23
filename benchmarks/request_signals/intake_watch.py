"""Watch new requests as they arrive: what is visible when, and what changes afterwards.

The City's daily file shows a case as it is today. It cannot show which
issue type a request was filed under, when its photo or its description
became visible, or how soon after filing anyone outside the City could
see it. Those facts decide what a forecast made "at filing" or "after
filing" may use, and none of them can be reconstructed later. So they
are recorded as they happen, for a bounded time, through the documented
Open311 request list.

    python benchmarks/request_signals/intake_watch.py watch --hours 24 --every 300
    python benchmarks/request_signals/intake_watch.py report

Each poll asks for the requests updated since the last poll (two minutes
of overlap). For every request the watch keeps a line only when
something it tracks has changed since the line before:

    the issue type shown, the status, whether a description is present,
    a salted fingerprint and the length of the description (to notice
    an edit without keeping the words), the photo timestamps as seconds
    after the request, and whether a status note exists.

It keeps no description, no address, no coordinates, no photo and no
photo address. The salt is made at first start and stays in the private
folder, so the fingerprints mean nothing anywhere else.

Budget: at most ``--max-calls`` calls (default 320), one every ``--every``
seconds. That is under 3% of what the documented default limit allows in
a day.

The requests seen here were opened after the final evaluation's data end.
Their outcomes are fresh data. This script records them and scores
nothing: no model is compared on them before the evaluation protocol for
fresh data has been committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.request_signals import common, pause, report_fields
from benchmarks.request_signals.field_audit import CASE_ID, _utc
from benchmarks.request_signals.open311 import MAX_PER_PAGE, AccessDenied, Open311Client, RateLimited, ServerError
from benchmarks.request_signals.redact import text_stats

FOLDER = common.PRIVATE / "intake_watch"
REPORT = common.REPORTS / "intake_watch"
OVERLAP_SECONDS = 120
FMT = "%Y-%m-%dT%H:%M:%SZ"
TRACKED = ("service_name", "service_code", "status", "has_description", "description_fingerprint", "n_words", "photo_offsets_seconds",
           "has_status_notes")


def _salt() -> bytes:
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "salt"
    if not path.exists():
        path.write_bytes(os.urandom(32))
    return path.read_bytes()


def observe(row: Dict[str, Any], observed_at: pd.Timestamp, salt: bytes) -> Dict[str, Any]:
    """What the watch keeps of one request at one moment. No words, no place, no picture."""
    requested = _utc(row.get("requested_datetime"))
    description = row.get("description")
    has_description = isinstance(description, str) and description.strip() != ""
    photos = ((row.get("extended_attributes") or {}).get("photos") or []) if isinstance(row.get("extended_attributes"), dict) else []
    offsets = []
    for photo in photos:
        made = _utc(photo.get("created_at")) if isinstance(photo, dict) else None
        if made is not None and requested is not None:
            offsets.append(round(float((made - requested).total_seconds()), 3))
    return {
        "case_id": str(row.get("service_request_id") or ""),
        "observed_at_utc": observed_at.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "requested_utc": None if requested is None else requested.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "updated_utc": None if _utc(row.get("updated_datetime")) is None else _utc(row.get("updated_datetime")).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "service_name": row.get("service_name"),
        "service_code": row.get("service_code"),
        "status": row.get("status"),
        "has_description": bool(has_description),
        "description_fingerprint": hashlib.sha256(salt + description.strip().encode("utf-8")).hexdigest()[:16] if has_description else "",
        "n_words": int(text_stats(description)["n_words"]) if has_description else 0,
        "photo_offsets_seconds": sorted(offsets),
        "has_status_notes": bool(row.get("status_notes")) or bool(row.get("notes")),
    }


def changed(before: Optional[Dict[str, Any]], now: Dict[str, Any]) -> bool:
    return before is None or any(before.get(key) != now.get(key) for key in TRACKED)


def poll_once(client, since: datetime, until: datetime, salt: bytes, last_seen: Dict[str, Dict[str, Any]], out, max_pages: int = 4) -> Dict[str, Any]:
    """One poll: every request updated in the window, page by page. Returns a record of the poll."""
    record = {"polled_at_utc": until.strftime(FMT), "window_start_utc": since.strftime(FMT), "calls": 0, "rows": 0, "new_requests": 0,
              "changed_requests": 0, "ended_by": "short_page"}
    for page in range(1, max_pages + 1):
        try:
            got = client.requests(updated_after=since.strftime(FMT), updated_before=(until + timedelta(minutes=1)).strftime(FMT), per_page=MAX_PER_PAGE, page=page)
        except ServerError as error:
            record["calls"] += 1
            record["ended_by"] = f"http_{error.status}"
            break
        record["calls"] += 1
        observed_at = pd.Timestamp.now(tz="UTC").tz_localize(None)
        got = got or []
        record["rows"] += len(got)
        for raw in got:
            line = observe(raw, observed_at, salt)
            if not line["case_id"]:
                continue
            before = last_seen.get(line["case_id"])
            if changed(before, line):
                record["new_requests" if before is None else "changed_requests"] += 1
                line["first_sight"] = before is None
                out.write(json.dumps(line) + "\n")
                last_seen[line["case_id"]] = line
        del got
        if record["rows"] < page * MAX_PER_PAGE:
            break
    else:
        record["ended_by"] = "page_limit"
    out.flush()
    return record


def load_last_seen() -> Dict[str, Dict[str, Any]]:
    path = FOLDER / "observations.jsonl"
    last: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            for text in handle:
                line = json.loads(text)
                last[line["case_id"]] = line
    return last


def watch(hours: float, every: float, max_calls: int, log=print) -> None:
    pause.require_not_paused("The intake watch")
    salt = _salt()
    client = Open311Client(common.OPEN311_STATE)
    last_seen = load_last_seen()
    polls_path = FOLDER / "polls.jsonl"
    spent = 0
    if polls_path.exists():
        with open(polls_path, encoding="utf-8") as handle:
            polls = [json.loads(t) for t in handle]
        spent = sum(p["calls"] for p in polls)
        since = datetime.strptime(polls[-1]["polled_at_utc"], FMT).replace(tzinfo=timezone.utc) - timedelta(seconds=OVERLAP_SECONDS) if polls else None
    else:
        since = None
    stop_at = datetime.now(timezone.utc) + timedelta(hours=hours)
    if since is None or datetime.now(timezone.utc) - since > timedelta(hours=2):
        since = datetime.now(timezone.utc) - timedelta(seconds=every + OVERLAP_SECONDS)       # a restart after a long gap does not try to catch up
    with open(FOLDER / "observations.jsonl", "a", encoding="utf-8") as out, open(polls_path, "a", encoding="utf-8") as polls_out:
        while datetime.now(timezone.utc) < stop_at and spent < max_calls:
            started = time.time()
            until = datetime.now(timezone.utc)
            try:
                record = poll_once(client, since, until, salt, last_seen, out)
            except AccessDenied as error:
                log(f"stopping: {error}")
                return
            except (RateLimited, OSError, ValueError) as error:          # a network fault or a bad answer: note it and try again at the next turn
                record = {"polled_at_utc": until.strftime(FMT), "window_start_utc": since.strftime(FMT), "calls": 1, "rows": 0, "new_requests": 0,
                          "changed_requests": 0, "ended_by": f"error:{type(error).__name__}"}
            else:
                since = until - timedelta(seconds=OVERLAP_SECONDS)
            spent += record["calls"]
            polls_out.write(json.dumps(record) + "\n"); polls_out.flush()
            time.sleep(max(0.0, every - (time.time() - started)))
    log(f"watch ended: {spent} calls used of {max_calls}")


# ---------------------------------------------------------------------------
# Report: counts and shares only
# ---------------------------------------------------------------------------

def load_observations() -> pd.DataFrame:
    path = FOLDER / "observations.jsonl"
    with open(path, encoding="utf-8") as handle:
        table = pd.DataFrame([json.loads(t) for t in handle])
    for column in ("observed_at_utc", "requested_utc", "updated_utc"):
        table[column] = pd.to_datetime(table[column], utc=True).dt.tz_localize(None)
    return table


def summarise(obs: pd.DataFrame, polls: pd.DataFrame, at_filing_seconds: float = 600.0) -> Dict[str, Any]:
    """Aggregate facts about what was visible when. ``obs`` is one row per case and change, in the order seen."""
    obs = obs.sort_values(["case_id", "observed_at_utc"]).reset_index(drop=True)
    first = obs.groupby("case_id", sort=False).head(1).set_index("case_id")
    last = obs.groupby("case_id", sort=False).tail(1).set_index("case_id")
    watch_start = polls["window_start"].min()
    # A request counts as "new" if it was opened after the watch began, so that its first sight is its real first appearance.
    fresh = first[first["requested_utc"] >= watch_start]
    lag = (fresh["observed_at_utc"] - fresh["requested_utc"]).dt.total_seconds()
    out: Dict[str, Any] = {
        "polls": int(len(polls)), "calls": int(polls["calls"].sum()), "watch_start_utc": str(watch_start), "watch_end_utc": str(polls["polled_at"].max()),
        "median_seconds_between_polls": float(polls["polled_at"].diff().dt.total_seconds().median()) if len(polls) > 1 else float("nan"),
        "requests_seen": int(obs["case_id"].nunique()), "requests_opened_during_the_watch": int(len(fresh)),
        "unexpected_id_format": int((~first.index.to_series().str.match(CASE_ID.pattern)).sum()),
    }
    if len(fresh) == 0:
        return out
    out["first_sight_seconds_after_request"] = {q: float(lag.quantile(v)) for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9), ("max", 1.0))}
    out["at_first_sight"] = {
        "status_open": float((fresh["status"] == "open").mean()),
        "has_description": float(fresh["has_description"].mean()),
        "has_a_photo": float(fresh["photo_offsets_seconds"].map(len).gt(0).mean()),
        "has_status_note": float(fresh["has_status_notes"].mean()),
    }
    later = last.loc[fresh.index]
    followed = (later["observed_at_utc"] - fresh["requested_utc"]).dt.total_seconds()
    out["changes_after_first_sight"] = {
        "requests": int(len(fresh)),
        "median_hours_followed": float(followed.median() / 3600.0),
        "issue_type_changed": float((later["service_name"] != fresh["service_name"]).mean()),
        "description_appeared": float((~fresh["has_description"] & later["has_description"]).mean()),
        "description_edited": float((fresh["has_description"] & later["has_description"] & (later["description_fingerprint"] != fresh["description_fingerprint"])).mean()),
        "photo_added_within_10_minutes_of_request": float((later["photo_offsets_seconds"].map(lambda o: sum(1 for x in o if x <= at_filing_seconds))
                                                          > fresh["photo_offsets_seconds"].map(lambda o: sum(1 for x in o if x <= at_filing_seconds))).mean()),
        "closed_by_last_sight": float((later["status"] == "closed").mean()),
    }
    return out


def publishable_summary(summary: Dict[str, Any], minimum: int = common.SMALL_GROUP) -> Dict[str, Any]:
    """The summary with nothing that describes fewer than ``minimum`` requests.

    A share is replaced by a note when its numerator is from 1 to ``minimum`` - 1 requests, and equally when the
    requests it leaves out are that few: 65 of 66 says as much about the one as 1 of 66 does. A share of exactly
    zero or of everybody stays. The largest first-sight delay is dropped, because a maximum is one request's own
    number, and a percentile is kept only with ``minimum`` requests on each side of it, in whole seconds.
    """
    out = {k: v for k, v in summary.items() if not isinstance(v, dict)}
    n = int(summary.get("requests_opened_during_the_watch", 0))
    if n < minimum:
        out["note"] = f"fewer than {minimum} requests were opened during the watch: nothing about them is reported"
        for key in ("requests_seen", "requests_opened_during_the_watch", "unexpected_id_format"):
            if key in out and 1 <= int(out[key]) < minimum:
                out[key] = f"under {minimum}"
        return out

    def share(value: float):
        numerator = round(float(value) * n)
        return float(round(value, 4)) if report_fields.share_is_safe(numerator, n, minimum) else f"under {minimum} requests"

    if "first_sight_seconds_after_request" in summary:
        levels = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
        delays = summary["first_sight_seconds_after_request"]
        out["first_sight_seconds_after_request"] = {k: float(common.round_seconds([delays[k]])[0]) for k, q in levels.items()
                                                    if k in delays and common.quantile_is_safe(n, q, minimum)}
    for block in ("at_first_sight", "changes_after_first_sight"):
        if block in summary:
            out[block] = {k: (share(v) if k not in ("requests", "median_hours_followed") else v) for k, v in summary[block].items()}
    for key in ("unexpected_id_format",):
        if key in out and 1 <= int(out[key]) < minimum:
            out[key] = f"under {minimum}"
    return out


def report(log=print) -> None:
    obs = load_observations()
    with open(FOLDER / "polls.jsonl", encoding="utf-8") as handle:
        polls = pd.DataFrame([json.loads(t) for t in handle])
    polls["polled_at"] = pd.to_datetime(polls["polled_at_utc"], utc=True).dt.tz_localize(None)
    polls["window_start"] = pd.to_datetime(polls["window_start_utc"], utc=True).dt.tz_localize(None)
    summary = publishable_summary(summarise(obs, polls))
    first = obs.sort_values(["case_id", "observed_at_utc"]).groupby("case_id", sort=False).head(1).set_index("case_id")
    last = obs.sort_values(["case_id", "observed_at_utc"]).groupby("case_id", sort=False).tail(1).set_index("case_id")
    fresh = first[first["requested_utc"] >= polls["window_start"].min()]
    moved = pd.DataFrame({"first_seen_as": fresh["service_name"], "last_seen_as": last.loc[fresh.index, "service_name"]})
    moved = moved[moved["first_seen_as"] != moved["last_seen_as"]].groupby(["first_seen_as", "last_seen_as"]).size().reset_index(name="requests")
    REPORT.mkdir(parents=True, exist_ok=True)
    common.write(common.suppress_small(moved.sort_values("requests", ascending=False), "requests", []), REPORT, "issue_type_changes", counts=["requests"])
    by_type = fresh.groupby("service_name").agg(requests=("status", "size"), described=("has_description", "mean"),
                                                 photo_at_first_sight=("photo_offsets_seconds", lambda s: float(np.mean([len(o) > 0 for o in s])))).reset_index()
    by_type[["described", "photo_at_first_sight"]] = by_type[["described", "photo_at_first_sight"]].round(4)
    common.write(common.suppress_small(by_type.sort_values("requests", ascending=False), "requests", ["described", "photo_at_first_sight"]), REPORT, "first_sight_by_issue_type")
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    log(json.dumps(summary, indent=1, sort_keys=True))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["watch", "report"])
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--every", type=float, default=300.0, help="seconds between polls")
    parser.add_argument("--max-calls", type=int, default=320)
    args = parser.parse_args(argv)
    if args.command == "watch":
        watch(args.hours, args.every, args.max_calls)
    else:
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
