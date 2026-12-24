"""Keep a private copy of the City's published 311 file for each day. Standard library only.

Why this exists
---------------
The City replaces its new-system file every day, and the file shows only today's value of every field. What a
request looked like on an earlier day can be known only from a copy made that day. The prospective comparison
(docs/product/request_signals_protocol.md, 28 December 2026 to 21 February 2027) needs those copies, and a day
that was not copied cannot be copied later.

What one run does
-----------------
1. Reads the City's catalog entry for the dataset (one small request) and finds the new-system file.
2. If the catalog shows the same publication as the last copy kept, records "unchanged" and stops. Once a day,
   in the evening, it downloads the file anyway and compares hashes, in case the catalog was not updated.
3. Otherwise downloads the file (the City's address redirects to its file storage, and only that redirect is
   followed), hashing it as it arrives, and checks it: every column it keeps present, no column name twice, a
   plausible number of rows, case numbers unique, dates readable, the last event recent.
4. Writes a reduced copy: the columns the research uses, and none of the address text, the free-text closure
   comments or the photograph links. The full download is then deleted.
5. Compares the copy with the previous one and with the first one (the reference): cases added, cases gone,
   cases closed, cases reopened, and how many cases changed each field. Counts only.
6. Appends one line to the manifest (what was kept) and one to the run log (what happened), and rewrites the
   status file. If something needs a person, it writes ATTENTION.txt beside them.

Nothing here scores a forecast, and nothing is counted by service: the comparison is about the file.

What it never does
------------------
It reads only the published dataset on data.boston.gov. It does not read Open311, ticket pages or photographs.
It sends nothing but two plain requests. It retries a failed request a bounded number of times, waits when the
server asks it to, and stops at once if access is refused.

    python collect.py run --store <folder>        one collection (this is what the scheduled task runs)
    python collect.py status --store <folder>     coverage and health, from the logs alone
    python collect.py verify --store <folder>     recompute the hash of every copy kept
    python collect.py import-file --store <folder> --path <csv> --published <time> --reference
    python collect.py materialize --store <folder> --snapshot <file> --out <csv>

When the City changes the file's columns
----------------------------------------
Only the 22 columns in KEPT_COLUMNS are required. They are found by name, so their order does not matter.

A column the City adds is ignored completely: no value of it is read into the copy, and its name is not written
anywhere. Only how many such columns there were is recorded.

A column the City removes that was never stored (one of the six in DROPPED_COLUMNS) does not stop the copy
either: the copy never held it. Which of the six were missing is recorded, by the names in this file's own list.

In both cases the copy is still the 22 listed columns and is kept, and the status asks for a look. Everything
else fails with nothing kept: a kept column that is missing or renamed, a column name that appears twice, a row
with the wrong number of fields, a quotation mark out of place, a kept field that runs over a line or is far
longer than any value of its column, a file that is not UTF-8 comma-separated text. No raw file is ever set aside.

The private repository that collects for the prospective study runs this same code with these same rules.

The store is a private folder outside version control. Its layout:
    snapshots/   the reduced copies, gzip CSV, one per distinct publication
    manifest.jsonl   one line per copy kept
    runs.jsonl       one line per run, whatever its outcome
    status.json      rewritten by every run
    ATTENTION.txt    present only while something needs a person
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

VERSION = 4                            # 2: columns are found by name, and columns the City adds are ignored and counted
#                                        3: only the 22 kept columns are required; a column that is never stored may be missing, and that is recorded
#                                        4: the file is read under strict CSV rules, so a quotation mark out of place refuses it
CATALOG_URL = "https://data.boston.gov/api/3/action/package_show?id=311-service-requests"
ALLOWED_HOSTS = ("data.boston.gov",)
# The City's download address answers with a redirect to a signed address on its file storage. Only these hosts are followed to.
STORAGE_HOSTS = ("s3.amazonaws.com", ".amazonaws.com")
# The name this client gives itself. It says what it is. The City's server answers "502" to any client whose name
# contains the word "collector", whatever it asks for (found on 23 December 2026), so the name does not contain it.
USER_AGENT = "boston311-research-snapshots/1 (open data research client)"
NEW_SYSTEM_NAME = re.compile(r"new\s+system", re.IGNORECASE)
CASE_ID = re.compile(r"^BCS-\d{6,}$")

EXPECTED_COLUMNS = [
    "case_id", "open_date", "case_topic", "service_name", "assigned_department", "assigned_team", "case_status", "closure_reason", "closure_comments",
    "close_date", "target_close_date", "on_time", "report_source", "full_address", "street_number", "street_name", "zip_code", "neighborhood",
    "public_works_district", "city_council_district", "fire_district", "police_district", "ward", "precinct", "submitted_photo", "closed_photo",
    "longitude", "latitude",
]
# Not kept, and why. Everything else is kept because the research reads it: the case number links one day's copy to the
# next, and the coordinates are what the park-or-street label of the protocol is computed from.
DROPPED_COLUMNS = {
    "closure_comments": "free text written at closure",
    "full_address": "street address",
    "street_number": "street address",
    "street_name": "street address",
    "submitted_photo": "link to a photograph",
    "closed_photo": "link to a photograph",
}
KEPT_COLUMNS = [c for c in EXPECTED_COLUMNS if c not in DROPPED_COLUMNS]
# How many columns beyond the expected ones a person has looked at and accepted as none of the study's business.
# A file with any other number of added columns is still copied (its 22 listed columns only), and the status then
# asks for attention until this number is brought up to date.
ACKNOWLEDGED_ADDITIONAL_COLUMNS = 0
# Which of the six columns that are never stored a person has accepted as gone from the City's file. A file that
# lacks any other set of them is still copied (its 22 listed columns, complete), and the status then asks for
# attention until this list is brought up to date. Names from DROPPED_COLUMNS only.
ACKNOWLEDGED_DISCARDED_COLUMNS_MISSING: List[str] = []
COMPARED_FIELDS = ["service_name", "case_topic", "assigned_department", "assigned_team", "report_source", "neighborhood", "open_date", "target_close_date"]
KNOWN_STATUSES = {"Closed", "In progress", "Needs Reallocation", "Create", "Submit", "Error"}

WINDOW_FIRST, WINDOW_LAST = date(2026, 12, 28), date(2027, 2, 21)      # the 56 days of the prospective comparison
MIN_ROWS = 1_000
# No value of a kept column is anywhere near this long: on 23 December 2026 the longest was under 70 characters,
# and none held a line break. A kept field that is longer, or that runs over a line, is not a value of that
# column: it is a row that was read wrongly, or text the copy was never meant to hold. The file is refused.
MAX_KEPT_FIELD = 500
MAX_ROW_DROP = 0.02                    # a file more than 2% shorter than the last one is kept, and flagged
STALE_AFTER_HOURS = 48                 # the file's last event should be this recent
ATTEMPTS = 4
WAITS = (20, 60, 180)                  # seconds between attempts
LONGEST_WAIT = 600                     # the most a Retry-After header is obeyed for
TIMEOUT = 90
LOCK_STALE_SECONDS = 2 * 3600
VERIFY_BY_HASH_FROM_HOUR = 18          # Boston time: from this hour, one run a day downloads even if the catalog looks unchanged
LATE_FROM_HOUR = 14                    # Boston time: no new publication by this hour is recorded as late


class AccessDenied(RuntimeError):
    """The server refused access. The collector stops and does not try again in this run."""


class CollectionFailed(RuntimeError):
    """A run could not produce a copy. The reason is the message."""


# ---------------------------------------------------------------------------
# Time. The research counts days on the Boston wall clock.
# ---------------------------------------------------------------------------

def _nth_sunday(year: int, month: int, n: int) -> int:
    first = date(year, month, 1)
    return 1 + (6 - first.weekday()) % 7 + 7 * (n - 1)


def boston(moment: datetime) -> datetime:
    """A moment as the Boston wall clock shows it (naive). Daylight time runs from the second Sunday of March to the first Sunday of November."""
    utc = moment.astimezone(timezone.utc)
    start = datetime(utc.year, 3, _nth_sunday(utc.year, 3, 2), 7, tzinfo=timezone.utc)       # 02:00 standard time
    end = datetime(utc.year, 11, _nth_sunday(utc.year, 11, 1), 6, tzinfo=timezone.utc)       # 02:00 daylight time
    hours = -4 if start <= utc < end else -5
    return (utc + timedelta(hours=hours)).replace(tzinfo=None)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_catalog_time(text: Optional[str]) -> Optional[datetime]:
    """The catalog's times are UTC without a label, such as 2026-12-23T15:47:48.815130."""
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "")).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def parse_file_time(text: str) -> Optional[datetime]:
    """A time as the file writes it, such as '2026-12-22 08:14:07.356+00'. The digits are Boston wall clock, and the label is ignored."""
    try:
        return datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# The network: two kinds of request, both plain GETs
# ---------------------------------------------------------------------------

def check_url(url: str, allowed_hosts: Iterable[str]) -> None:
    """An address is read only if it is https and on a listed host. A listed name that starts with a dot matches any host ending in it."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    local = host in ("127.0.0.1", "localhost")
    if not any(host == name or (name.startswith(".") and host.endswith(name)) for name in tuple(allowed_hosts)):
        raise CollectionFailed(f"the address is on {host!r}, which is not a host this collector reads")
    if parts.scheme != "https" and not (local and parts.scheme == "http"):
        raise CollectionFailed("the address is not https")


def drop_default_port(url: str) -> str:
    """The same address without a port that is the default for its scheme.

    The City's storage signs its download addresses for the host name alone. An address written as host:443 makes
    the standard library send "host:443" as the host, and the storage then answers that the signature does not match.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.port is not None and parts.port == {"https": 443, "http": 80}.get(parts.scheme):
        host = parts.hostname or ""
        if parts.username:
            return url
        return urllib.parse.urlunsplit((parts.scheme, f"[{host}]" if ":" in host else host, parts.path, parts.query, parts.fragment))
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Redirects are followed by hand, so that each address can be checked before it is read."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _open(url: str, allowed_hosts: Iterable[str], timeout: float, redirect_hosts: Iterable[str] = ()):
    check_url(url, allowed_hosts)
    for _ in range(4):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
        try:
            return _OPENER.open(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            target = error.headers.get("Location") if error.headers else None
            if error.code not in (301, 302, 303, 307, 308) or not target:
                raise
            url = drop_default_port(urllib.parse.urljoin(url, target))
            check_url(url, tuple(allowed_hosts) + tuple(redirect_hosts))
    raise CollectionFailed("the address redirected more than three times")


def attempt(action: Callable[[], Any], what: str, sleep: Callable[[float], None], log: List[Dict[str, Any]], waits: Tuple[float, ...] = WAITS) -> Any:
    """Run a network action up to ATTEMPTS times. Access denial ends it at once. Every failure is recorded."""
    last = "no attempt was made"
    for number in range(1, ATTEMPTS + 1):
        try:
            return action()
        except urllib.error.HTTPError as error:
            last = f"HTTP {error.code}"
            log.append({"what": what, "attempt": number, "error": last})
            if error.code in (401, 403):
                raise AccessDenied(f"{what}: the server refused access (HTTP {error.code}{_reason_given(error)})") from None
            if error.code not in (404, 408, 425, 429) and error.code < 500:
                raise CollectionFailed(f"{what}: {last}") from None
            wait = waits[min(number - 1, len(waits) - 1)] if number < ATTEMPTS else 0
            asked = error.headers.get("Retry-After") if error.headers else None
            if asked and asked.strip().isdigit():
                wait = min(max(wait, int(asked.strip())), LONGEST_WAIT)
        except AccessDenied:
            raise
        except CollectionFailed as error:
            if not getattr(error, "retry", False):
                raise
            last = str(error)
            log.append({"what": what, "attempt": number, "error": last})
            wait = waits[min(number - 1, len(waits) - 1)] if number < ATTEMPTS else 0
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            last = f"{type(error).__name__}: {getattr(error, 'reason', error)}"[:200]
            log.append({"what": what, "attempt": number, "error": last})
            wait = waits[min(number - 1, len(waits) - 1)] if number < ATTEMPTS else 0
        if number < ATTEMPTS:
            sleep(wait)
    raise CollectionFailed(f"{what}: failed {ATTEMPTS} times, last with {last}")


def _reason_given(error: urllib.error.HTTPError) -> str:
    """The short code a storage host puts in the body of a refusal, such as SignatureDoesNotMatch, if there is one."""
    try:
        found = re.search(r"<Code>([A-Za-z]{3,60})</Code>", error.read(600).decode("utf-8", "replace"))
    except Exception:
        return ""
    return f", {found.group(1)}" if found else ""


def incomplete(message: str) -> CollectionFailed:
    error = CollectionFailed(message)
    error.retry = True
    return error


def read_catalog(catalog_url: str, allowed_hosts: Iterable[str], timeout: float = TIMEOUT) -> Dict[str, Any]:
    """The catalog's entry for the new-system file: where it is and when the City last replaced it."""
    with _open(catalog_url, allowed_hosts, timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not payload.get("success"):
        raise incomplete("the catalog reported a failure")
    result = payload["result"]
    files = [r for r in result.get("resources", []) if (r.get("format") or "").strip().upper() == "CSV" and NEW_SYSTEM_NAME.search(r.get("name") or "")]
    if len(files) != 1:
        raise CollectionFailed(f"the catalog lists {len(files)} new-system files where exactly one is expected")
    entry = files[0]
    return {"dataset": result.get("name"), "license": result.get("license_title"), "update_frequency": result.get("accrual_periodicity"),
            "resource_id": entry.get("id"), "resource_name": (entry.get("name") or "").strip(), "url": str(entry.get("url") or ""),
            "last_modified": entry.get("last_modified"), "metadata_modified": result.get("metadata_modified")}


def download(url: str, destination: Path, allowed_hosts: Iterable[str], timeout: float = TIMEOUT, storage_hosts: Iterable[str] = STORAGE_HOSTS) -> Dict[str, Any]:
    """Stream a file to disk, hashing it as it arrives. A body shorter than the server announced is an incomplete download."""
    digest, size = hashlib.sha256(), 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _open(url, allowed_hosts, timeout, redirect_hosts=storage_hosts) as response, open(destination, "wb") as out:
        announced = response.headers.get("Content-Length")
        headers = {"last_modified": response.headers.get("Last-Modified"), "etag": response.headers.get("ETag")}
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            digest.update(block); out.write(block); size += len(block)
        out.flush(); os.fsync(out.fileno())
    if announced and announced.isdigit() and int(announced) != size:
        raise incomplete(f"the download stopped at {size} of {announced} bytes")
    return {"sha256": digest.hexdigest(), "size_bytes": size, **headers}


# ---------------------------------------------------------------------------
# The file: check it, reduce it, compare it
# ---------------------------------------------------------------------------

def normalise_header(header: List[str]) -> List[str]:
    return [h.strip().lstrip("\ufeff").lower() for h in header]


def schema_failure(what: str) -> CollectionFailed:
    """A change of the City's columns that the copy cannot survive. The message never repeats anything read from the file."""
    return CollectionFailed(f"Unexpected City schema: {what}. Nothing was kept and no raw file was set aside.")


def read_header(cells: List[str]) -> Dict[str, Any]:
    """Decide what to do with a file from its first line alone, before any of it is copied.

    Accepted: every kept column present, no column name twice, in any order, with or without columns the City
    added, and with or without the six columns that are never stored.
    Refused: a missing or renamed kept column, or any column name that appears twice. A name that is not on
    the expected list is never returned, logged or stored. Only how many there were is. The columns reported
    as missing are named from the lists in this file, never from the file that was read.
    """
    header = normalise_header(cells)
    if len(set(header)) != len(header):
        raise schema_failure("a column name appears more than once")
    present = set(header)
    missing = [name for name in KEPT_COLUMNS if name not in present]                 # names from the list above, never from the file
    if missing:
        raise schema_failure("columns missing or renamed: " + ", ".join(missing))
    known = set(EXPECTED_COLUMNS)
    found = [name for name in header if name in known]
    return {"place": {name: header.index(name) for name in KEPT_COLUMNS}, "width": len(header), "columns": found,
            "additional_columns": sum(1 for name in header if name not in known and name != "_id"),
            "discarded_columns_missing": [name for name in EXPECTED_COLUMNS if name in DROPPED_COLUMNS and name not in present],
            "reordered": found != [name for name in EXPECTED_COLUMNS if name in present]}


def reduce_file(raw: Path, reduced: Path) -> Dict[str, Any]:
    """Write the reduced copy and describe the full file. One pass, and the reduced copy is written beside its final place and moved there whole."""
    csv.field_size_limit(1 << 30)
    facts: Dict[str, Any] = {"rows": 0}
    seen: set = set()
    statuses: Dict[str, int] = {}
    temporary = reduced.with_name(reduced.name + ".part")
    try:
        with open(raw, encoding="utf-8-sig", newline="") as source:
            # Strict: a quotation mark that is not followed by a comma, a line end or a second quotation mark stops the
            # reading. Read loosely, such a mark can join fields or whole rows into one while the number of fields
            # stays right, and text of a never-stored column can then stand in a kept one. The City's file of
            # 22 December 2026 reads the same either way: every kept field of every row.
            reader = csv.reader(source, strict=True)
            try:
                first_line = next(reader)
            except StopIteration:
                raise incomplete("the file is empty") from None
            layout = read_header(first_line)                                         # refuses here, before anything is written
            facts.update({key: layout[key] for key in ("columns", "additional_columns", "discarded_columns_missing", "reordered")})
            try:
                _write_reduced(reader, temporary, layout["place"], layout["width"], facts, seen, statuses)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
    except UnicodeDecodeError:
        raise schema_failure("the file is not UTF-8 text") from None                 # the error's own words are not repeated
    except csv.Error:
        raise schema_failure("the file could not be read as comma-separated text") from None
    os.replace(temporary, reduced)
    return _describe(facts, statuses)


def _write_reduced(reader, temporary: Path, place: Dict[str, int], width: int, facts: Dict[str, Any], seen: set, statuses: Dict[str, int]) -> None:
    duplicates = bad_ids = unread_open = 0
    first_open = last_open = last_close = None
    with open(temporary, "wb") as handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0, compresslevel=6) as packed:      # no timestamp inside: the same file gives the same copy
            text = io.TextIOWrapper(packed, encoding="utf-8", newline="")
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(KEPT_COLUMNS)
            for record in reader:
                if len(record) != width:
                    raise incomplete(f"a row has {len(record)} fields where the header has {width}")
                facts["rows"] += 1
                case = record[place["case_id"]]
                if case in seen:
                    duplicates += 1
                seen.add(case)
                if not CASE_ID.match(case):
                    bad_ids += 1
                status = record[place["case_status"]]
                statuses[status] = statuses.get(status, 0) + 1
                opened = parse_file_time(record[place["open_date"]])
                if opened is None:
                    unread_open += 1
                else:
                    first_open = opened if first_open is None or opened < first_open else first_open
                    last_open = opened if last_open is None or opened > last_open else last_open
                closed = parse_file_time(record[place["close_date"]])
                if closed is not None and (last_close is None or closed > last_close):
                    last_close = closed
                kept = [record[place[name]] for name in KEPT_COLUMNS]
                for name, value in zip(KEPT_COLUMNS, kept):
                    if len(value) > MAX_KEPT_FIELD or "\n" in value or "\r" in value:
                        # Says which column, by its name in the list above, and nothing of what the field held.
                        raise schema_failure(f"a value of {name} runs over a line or is longer than {MAX_KEPT_FIELD} characters")
                writer.writerow(kept)
            text.flush(); text.detach()
        handle.flush(); os.fsync(handle.fileno())
    last_event = max([m for m in (last_open, last_close) if m is not None], default=None)
    facts.update({"duplicate_case_numbers": duplicates, "case_numbers_of_another_form": bad_ids, "open_dates_not_readable": unread_open,
                  "first_opening": None if first_open is None else first_open.isoformat(sep=" "),
                  "last_opening": None if last_open is None else last_open.isoformat(sep=" "),
                  "last_event": None if last_event is None else last_event.isoformat(sep=" ")})


def _describe(facts: Dict[str, Any], statuses: Dict[str, int]) -> Dict[str, Any]:
    facts.update({"statuses_not_seen_before": sorted(s for s in statuses if s not in KNOWN_STATUSES), "closed_cases": statuses.get("Closed", 0)})
    return facts


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_reduced(path: Path) -> Iterable[Dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def load_cases(path: Path) -> Dict[str, Tuple[str, ...]]:
    """Case number -> (status, then the compared fields), for one reduced copy."""
    intern = sys.intern
    return {row["case_id"]: (intern(row["case_status"]),) + tuple(intern(row[name]) if name not in ("open_date", "target_close_date") else row[name] for name in COMPARED_FIELDS)
            for row in read_reduced(path)}


def compare(earlier: Dict[str, Tuple[str, ...]], later: Dict[str, Tuple[str, ...]], earlier_last_event: Optional[str]) -> Dict[str, Any]:
    """What changed between two copies. Counts only."""
    end = parse_file_time(earlier_last_event) if earlier_last_event else None
    opened_at = 1 + COMPARED_FIELDS.index("open_date")
    added = [case for case in later if case not in earlier]
    late = 0
    if end is not None:
        for case in added:
            moment = parse_file_time(later[case][opened_at])
            if moment is not None and moment <= end:
                late += 1
    out = {"cases_added": len(added), "added_but_opened_before_the_earlier_copy_ended": late, "cases_gone": sum(1 for case in earlier if case not in later),
           "cases_in_both": 0, "open_then_closed": 0, "closed_then_open": 0, "cases_with_a_changed_field": {name: 0 for name in COMPARED_FIELDS}}
    for case, before in earlier.items():
        after = later.get(case)
        if after is None:
            continue
        out["cases_in_both"] += 1
        was_closed, is_closed = before[0] == "Closed", after[0] == "Closed"
        if not was_closed and is_closed:
            out["open_then_closed"] += 1
        elif was_closed and not is_closed:
            out["closed_then_open"] += 1
        if before[1:] != after[1:]:
            for k, name in enumerate(COMPARED_FIELDS, start=1):
                if before[k] != after[k]:
                    out["cases_with_a_changed_field"][name] += 1
    return out


def validate(facts: Dict[str, Any], previous: Optional[Dict[str, Any]], retrieved: datetime) -> Tuple[List[str], List[str]]:
    """(problems that stop the copy from being trusted, things worth a look). The copy is kept either way unless a column is missing."""
    problems, notes = [], []
    if facts["additional_columns"]:
        notes.append(f"{facts['additional_columns']} column(s) the City added were ignored: none of their content is in the copy")
    if facts["discarded_columns_missing"]:
        notes.append("the City's file no longer has column(s) that are never stored: " + ", ".join(facts["discarded_columns_missing"])
                     + ". The copy holds all 22 kept columns")
    if facts["reordered"]:
        notes.append("the City's columns are in a different order than before. They were found by name")
    if facts["rows"] < MIN_ROWS:
        problems.append(f"only {facts['rows']} rows")
    if previous and facts["rows"] < previous["rows"] * (1 - MAX_ROW_DROP):
        notes.append(f"{facts['rows']} rows, down from {previous['rows']}")
    if facts["duplicate_case_numbers"]:
        notes.append(f"{facts['duplicate_case_numbers']} repeated case numbers")
    if facts["case_numbers_of_another_form"]:
        notes.append(f"{facts['case_numbers_of_another_form']} case numbers not of the form BCS-digits")
    if facts["open_dates_not_readable"] > 0.001 * max(facts["rows"], 1):
        problems.append(f"{facts['open_dates_not_readable']} opening dates could not be read")
    if facts["statuses_not_seen_before"]:
        notes.append("statuses not seen before: " + ", ".join(facts["statuses_not_seen_before"]))
    last = parse_file_time(facts["last_event"]) if facts.get("last_event") else None
    if last is None:
        problems.append("no readable date in the file")
    elif boston(retrieved) - last > timedelta(hours=STALE_AFTER_HOURS):
        notes.append(f"the last event in the file is {facts['last_event']}, more than {STALE_AFTER_HOURS} hours before it was fetched")
    return problems, notes


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

def read_lines(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_line(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush(); os.fsync(handle.fileno())


def write_whole(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


class Lock:
    """One run at a time. A lock left by a run that died is taken over after two hours."""

    def __init__(self, store: Path, now: Callable[[], datetime] = utc_now):
        self.path, self.now, self.held = store / "lock", now, False

    def __enter__(self) -> "Lock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                age = self.now().timestamp() - json.loads(self.path.read_text(encoding="utf-8"))["at"]
            except Exception:
                age = LOCK_STALE_SECONDS + 1
            if age < LOCK_STALE_SECONDS:
                raise CollectionFailed("another run is in progress")
            self.path.unlink()
        handle = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        os.write(handle, json.dumps({"pid": os.getpid(), "at": self.now().timestamp()}).encode("utf-8")); os.close(handle)
        self.held = True
        return self

    def __exit__(self, *exc) -> None:
        if self.held:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass


def keep_copy(store: Path, raw: Path, got: Dict[str, Any], catalog: Dict[str, Any], retrieved: datetime, how: str, reference: bool = False,
              note: Optional[str] = None) -> Dict[str, Any]:
    """Check a downloaded file, write its reduced copy, compare it with the copies before it, and add it to the manifest."""
    manifest = read_lines(store / "manifest.jsonl")
    previous = manifest[-1] if manifest else None
    first = next((m for m in manifest if m.get("reference")), manifest[0] if manifest else None)
    published = parse_catalog_time(catalog.get("last_modified"))
    label = (published or retrieved).strftime("%Y%m%dT%H%M%SZ")
    reduced = store / "snapshots" / f"new_system_{label}_{got['sha256'][:12]}.csv.gz"
    reduced.parent.mkdir(parents=True, exist_ok=True)
    facts = reduce_file(raw, reduced)                      # raises, with nothing written, unless every expected column is there exactly once
    problems, notes = validate(facts, previous, retrieved)
    additional, gone = int(facts["additional_columns"]), list(facts["discarded_columns_missing"])
    # One of three words, and the first two are what the evaluation code counts days by. A file with both kinds of
    # change is "additional columns ignored", and the two lists below say the rest.
    status = "additional columns ignored" if additional else "discarded columns missing" if gone else "as expected"
    record = {"collector_version": VERSION, "retrieved_at_utc": stamp(retrieved), "how": how, "reference": bool(reference), "note": note,
              "source": {"dataset": catalog.get("dataset"), "license": catalog.get("license"), "resource_id": catalog.get("resource_id"),
                         "resource_name": catalog.get("resource_name"), "published_at_utc": None if published is None else stamp(published),
                         "catalog_last_modified": catalog.get("last_modified"), "http_last_modified": got.get("last_modified"), "http_etag": got.get("etag")},
              "published_boston_date": None if published is None else boston(published).date().isoformat(),
              "full_file": {"sha256": got["sha256"], "size_bytes": got["size_bytes"], "rows": facts["rows"], "columns": facts["columns"]},
              "copy": {"file": reduced.name, "sha256": file_sha256(reduced), "size_bytes": reduced.stat().st_size, "columns_kept": KEPT_COLUMNS,
                       "columns_dropped": DROPPED_COLUMNS},
              "rows": facts["rows"], "coverage": {"first_opening": facts["first_opening"], "last_opening": facts["last_opening"], "last_event": facts["last_event"],
                                                  "closed_cases": facts["closed_cases"]},
              "schema": {"status": status, "additional_columns": additional, "acknowledged_additional_columns": ACKNOWLEDGED_ADDITIONAL_COLUMNS,
                         "discarded_columns_missing": gone, "acknowledged_discarded_columns_missing": sorted(ACKNOWLEDGED_DISCARDED_COLUMNS_MISSING),
                         "reordered": bool(facts["reordered"])},
              "validation": {"problems": problems, "notes": notes, "duplicate_case_numbers": facts["duplicate_case_numbers"],
                             "open_dates_not_readable": facts["open_dates_not_readable"]}}
    if previous is not None:
        now_cases = load_cases(reduced)
        record["compared_with_previous"] = {"previous_copy": previous["copy"]["file"],
                                            **compare(load_cases(store / "snapshots" / previous["copy"]["file"]), now_cases, previous["coverage"]["last_event"])}
        if first is not None and first["copy"]["file"] != previous["copy"]["file"]:
            record["compared_with_reference"] = {"reference_copy": first["copy"]["file"],
                                                 **compare(load_cases(store / "snapshots" / first["copy"]["file"]), now_cases, first["coverage"]["last_event"])}
    append_line(store / "manifest.jsonl", record)
    return record


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def run(store: Path, catalog_url: str = CATALOG_URL, allowed_hosts: Iterable[str] = ALLOWED_HOSTS, now: Callable[[], datetime] = utc_now,
        sleep: Callable[[float], None] = time.sleep, force_download: bool = False, storage_hosts: Iterable[str] = STORAGE_HOSTS) -> Dict[str, Any]:
    """One collection. Returns the line written to the run log. Never raises for a failed collection: the failure is the outcome.

    No full download is ever set aside, whatever the City's columns look like. See "When the City changes the file's columns" above.
    """
    store = Path(store)
    started = now()
    entry: Dict[str, Any] = {"started_at_utc": stamp(started), "boston_date": boston(started).date().isoformat(), "collector_version": VERSION, "network_errors": []}
    try:
        with Lock(store, now):
          try:
            manifest = read_lines(store / "manifest.jsonl")
            last = manifest[-1] if manifest else None
            catalog = attempt(lambda: read_catalog(catalog_url, allowed_hosts), "reading the catalog", sleep, entry["network_errors"])
            entry["catalog_last_modified"] = catalog["last_modified"]
            same_publication = last is not None and catalog["last_modified"] == last["source"]["catalog_last_modified"]
            today = boston(started).date().isoformat()
            checked_today = any(r.get("boston_date") == today and r.get("outcome") in ("kept", "unchanged, checked by hash") for r in read_lines(store / "runs.jsonl"))
            if same_publication and not force_download and not (boston(started).hour >= VERIFY_BY_HASH_FROM_HOUR and not checked_today):
                entry["outcome"] = "unchanged, by the catalog"
            else:
                raw = store / "tmp" / "download.csv"

                def fetch() -> Dict[str, Any]:
                    fresh = read_catalog(catalog_url, allowed_hosts) if entry["network_errors"] else catalog      # the file's address changes when the City replaces it
                    return {**download(fresh["url"], raw, allowed_hosts, storage_hosts=storage_hosts), "catalog": fresh}

                got = attempt(fetch, "downloading the file", sleep, entry["network_errors"])
                catalog = got.pop("catalog")
                entry["full_file_sha256"] = got["sha256"]
                if last is not None and got["sha256"] == last["full_file"]["sha256"]:
                    entry["outcome"] = "unchanged, checked by hash"
                else:
                    record = keep_copy(store, raw, got, catalog, now(), "collected")
                    entry["outcome"] = "kept"
                    entry["copy"] = record["copy"]["file"]
                    entry["validation"] = record["validation"]
                raw.unlink(missing_ok=True)
          finally:
            shutil.rmtree(store / "tmp", ignore_errors=True)
    except AccessDenied as error:
        entry["outcome"], entry["reason"] = "stopped: access refused", str(error)
    except CollectionFailed as error:
        entry["outcome"], entry["reason"] = ("skipped: another run is in progress" if "another run" in str(error) else "failed"), str(error)
    except Exception as error:                                             # anything unforeseen is a failed run with its reason, not a crash without a trace
        entry["outcome"], entry["reason"] = "failed", f"{type(error).__name__}: {error}"[:300]
    entry["finished_at_utc"] = stamp(now())
    append_line(store / "runs.jsonl", entry)
    write_status(store, now())
    return entry


# ---------------------------------------------------------------------------
# Status: coverage and health, from the two logs alone
# ---------------------------------------------------------------------------

def day_by_day(manifest: List[Dict[str, Any]], runs: List[Dict[str, Any]], today: date) -> List[Dict[str, Any]]:
    """Each Boston day from the first run to today: was a new publication kept, and if not, why not."""
    if not runs and not manifest:
        return []
    kept = {}
    for m in manifest:
        if m.get("published_boston_date"):
            kept.setdefault(m["published_boston_date"], []).append(m["copy"]["file"])
    by_day: Dict[str, List[Dict[str, Any]]] = {}
    for r in runs:
        by_day.setdefault(r["boston_date"], []).append(r)
    first = min([date.fromisoformat(d) for d in by_day] + [date.fromisoformat(d) for d in kept] + [today])
    out, day = [], first
    while day <= today:
        key = day.isoformat()
        todays = by_day.get(key, [])
        outcomes = [r.get("outcome", "") for r in todays]
        if key in kept:
            state = "kept"
        elif not todays:
            state = "no run" if day < today else "no run yet"
        elif any(o.startswith("unchanged") for o in outcomes):
            state = "no new publication seen" if day < today else "no new publication yet"
        elif any(o.startswith("stopped") for o in outcomes):
            state = "access refused"
        else:
            state = "every run failed"
        out.append({"boston_date": key, "state": state, "runs": len(todays), "copies": kept.get(key, []), "in_the_window": WINDOW_FIRST <= day <= WINDOW_LAST})
        day += timedelta(days=1)
    return out


def write_status(store: Path, moment: datetime) -> Dict[str, Any]:
    manifest, runs = read_lines(store / "manifest.jsonl"), read_lines(store / "runs.jsonl")
    today = boston(moment).date()
    days = day_by_day(manifest, runs, today)
    window_days = [d for d in days if d["in_the_window"] and date.fromisoformat(d["boston_date"]) < today]
    recent_failures = 0
    for r in reversed(runs):
        if r.get("outcome") in ("failed", "stopped: access refused"):
            recent_failures += 1
        else:
            break
    size = sum(int(m["copy"]["size_bytes"]) for m in manifest)                   # from the manifest: a store need not hold every copy on this machine
    typical = (sum(m["copy"]["size_bytes"] for m in manifest[-7:]) / len(manifest[-7:])) if manifest else 0
    attention = []
    last_run = runs[-1] if runs else None
    if last_run and last_run.get("outcome") == "stopped: access refused":
        attention.append("The City's server refused access. The collector will not get through until this is looked at: " + last_run.get("reason", ""))
    if recent_failures >= 3:
        attention.append(f"The last {recent_failures} runs failed. Last reason: {runs[-1].get('reason', '')}")
    for d in days:
        if date.fromisoformat(d["boston_date"]) < today and d["state"] in ("no run", "every run failed", "access refused") and (d["in_the_window"] or date.fromisoformat(d["boston_date"]) >= today - timedelta(days=3)):
            attention.append(f"{d['boston_date']}: {d['state']}. That day's file can no longer be copied.")
    if manifest and (manifest[-1]["validation"]["problems"] or schema_needs_review(manifest[-1])):
        attention.append("The last copy needs a look: " + "; ".join(manifest[-1]["validation"]["problems"] + manifest[-1]["validation"]["notes"]))
    if last_run and last_run.get("outcome") == "failed" and "schema" in last_run.get("reason", ""):
        attention.append(last_run["reason"])
    late = bool(runs) and not any(d["boston_date"] == today.isoformat() and d["state"] == "kept" for d in days) and boston(moment).hour >= LATE_FROM_HOUR
    status = {"written_at_utc": stamp(moment), "collector_version": VERSION, "copies_kept": len(manifest),
              "last_copy": None if not manifest else {"file": manifest[-1]["copy"]["file"], "published_at_utc": manifest[-1]["source"]["published_at_utc"],
                                                      "rows": manifest[-1]["rows"], "last_event": manifest[-1]["coverage"]["last_event"]},
              "last_run": None if not last_run else {"started_at_utc": last_run["started_at_utc"], "outcome": last_run.get("outcome"), "reason": last_run.get("reason")},
              "runs_failed_in_a_row": recent_failures, "todays_publication_is_late": late,
              "window": {"first": WINDOW_FIRST.isoformat(), "last": WINDOW_LAST.isoformat(), "days_so_far": len(window_days),
                         "days_with_a_copy": sum(1 for d in window_days if d["state"] == "kept"),
                         "days_the_city_did_not_publish": sum(1 for d in window_days if d["state"] == "no new publication seen"),
                         "days_lost": sum(1 for d in window_days if d["state"] in ("no run", "every run failed", "access refused"))},
              "disk": {"bytes_used": size, "typical_copy_bytes": int(typical), "estimate_for_the_56_days_bytes": int(typical * 56)},
              "needs_attention": attention, "days": days[-70:]}
    write_whole(store / "status.json", json.dumps(status, indent=1) + "\n")
    flag = store / "ATTENTION.txt"
    if attention:
        write_whole(flag, "The daily copy of the City's 311 file needs a look.\n\n" + "\n".join("- " + a for a in attention) + f"\n\nWritten {stamp(moment)}. See status.json and runs.jsonl in this folder.\n")
    elif flag.exists():
        flag.unlink()
    return status


def additional_columns(record: Dict[str, Any]) -> int:
    """How many columns beyond the expected ones the City's file had when this copy was made. A copy from before this was recorded had none."""
    return int((record.get("schema") or {}).get("additional_columns", 0))


def discarded_columns_missing(record: Dict[str, Any]) -> List[str]:
    """Which of the columns that are never stored the City's file lacked when this copy was made, in a fixed order.

    A copy from before this was recorded lacked none. Only names from DROPPED_COLUMNS are ever returned, so what
    this gives can be printed.
    """
    return sorted(name for name in (record.get("schema") or {}).get("discarded_columns_missing", []) if name in DROPPED_COLUMNS)


def schema_needs_review(record: Dict[str, Any]) -> bool:
    """The copy is good, and the file it came from differed from what a person has accepted: in how many columns it added, or in which never-stored columns it lacked."""
    return (additional_columns(record) != ACKNOWLEDGED_ADDITIONAL_COLUMNS
            or discarded_columns_missing(record) != sorted(ACKNOWLEDGED_DISCARDED_COLUMNS_MISSING))


def verify(store: Path) -> List[str]:
    """Every copy in the manifest is on disk with the hash recorded for it. Returns what is wrong."""
    wrong = []
    for m in read_lines(store / "manifest.jsonl"):
        path = store / "snapshots" / m["copy"]["file"]
        if not path.exists():
            wrong.append(f"{m['copy']['file']}: missing")
        elif file_sha256(path) != m["copy"]["sha256"]:
            wrong.append(f"{m['copy']['file']}: the hash differs from the manifest")
    return wrong


def materialize(snapshot: Path, out: Path) -> int:
    """Write a reduced copy back out with the City's full list of columns, the dropped ones empty, for code that reads the City's layout."""
    rows = 0
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(EXPECTED_COLUMNS)
        for row in read_reduced(snapshot):
            writer.writerow([row.get(name, "") for name in EXPECTED_COLUMNS])
            rows += 1
    return rows


def import_file(store: Path, path: Path, published: str, reference: bool, note: str, now: Callable[[], datetime] = utc_now) -> Dict[str, Any]:
    """Take a full file already on this computer into the store, as if it had been collected, with where it came from in the note."""
    store = Path(store)
    with Lock(store, now):
        got = {"sha256": file_sha256(path), "size_bytes": path.stat().st_size, "last_modified": None, "etag": None}
        if any(m["full_file"]["sha256"] == got["sha256"] for m in read_lines(store / "manifest.jsonl")):
            raise CollectionFailed("this file is already in the store")
        catalog = {"dataset": "311-service-requests", "license": None, "resource_id": None, "resource_name": None, "last_modified": published}
        record = keep_copy(store, path, got, catalog, now(), "imported from a file on this computer", reference=reference, note=note)
    write_status(store, now())
    return record


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Keep a private copy of the City's published 311 file for each day.")
    parser.add_argument("command", choices=["run", "status", "verify", "import-file", "materialize"])
    parser.add_argument("--store", required=True)
    parser.add_argument("--force-download", action="store_true", help="download even if the catalog shows the publication already kept")
    parser.add_argument("--path"); parser.add_argument("--published"); parser.add_argument("--note", default=""); parser.add_argument("--reference", action="store_true")
    parser.add_argument("--snapshot"); parser.add_argument("--out")
    args = parser.parse_args(argv)
    store = Path(args.store)
    if args.command == "run":
        entry = run(store, force_download=args.force_download)
        print(json.dumps({k: entry.get(k) for k in ("started_at_utc", "outcome", "reason", "copy", "catalog_last_modified")}))
        return 0 if entry["outcome"] in ("kept", "unchanged, by the catalog", "unchanged, checked by hash", "skipped: another run is in progress") else 2
    if args.command == "status":
        status = write_status(store, utc_now())
        print(json.dumps({k: v for k, v in status.items() if k != "days"}, indent=1))
        for d in status["days"][-14:]:
            print(f"  {d['boston_date']}  {d['state']:26s} runs {d['runs']}")
        return 1 if status["needs_attention"] else 0
    if args.command == "verify":
        wrong = verify(store)
        print("every copy matches its hash" if not wrong else "\n".join(wrong))
        return 1 if wrong else 0
    if args.command == "import-file":
        record = import_file(store, Path(args.path), args.published, args.reference, args.note)
        print(json.dumps({"copy": record["copy"]["file"], "rows": record["rows"], "validation": record["validation"]}))
        return 0
    rows = materialize(store / "snapshots" / args.snapshot, Path(args.out))
    print(f"{rows} rows written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
