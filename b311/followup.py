"""One owner-approved check of the stored 30-day forecast.

The lock, authorization and input manifests are checked before reading any
forecast or matching key. All matching is in memory on the evaluation PC.
Only originally supported requests in the registered opening window get a
label. There is no downloader, fitter, backfill or rerun operation here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import mean as arithmetic_mean

import pandas as pd

from b311 import holdout
from b311.clock import BOSTON_TZ, WALL_CLOCK, local_to_utc, utc_to_local
from b311.closure import NOT_CLOSED
from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.ops.registry import match_keys
from b311.schema import NEW_SYSTEM, SCHEMA_VERSION
from b311.snapshot import content_hash
from b311.target import COMPETING_CLASSES, EVENT_CLASSES, horizon_labels, outcome_frame

DUE = pd.Timestamp("2027-01-20")
STOP = pd.Timestamp("2026-12-21")  # Exclusive. The last eligible Boston day is December 20.
LIMIT = 0.05
RECIPE = "blend_slot_curve_joint_gbm"
PROBABILITY = f"{RECIPE}__closed_within_30d"
FORECAST = "reports/final_evaluation/stored_forecasts.parquet"
FILES = {FORECAST, *(f"reports/final_evaluation/{name}" for name in ("summary.json", "by_horizon.csv", "by_service.csv"))}
# Same immutable source as tests/test_final_evaluation_is_frozen.py. The
# original log already binds the four original result-file hashes.
FROZEN_LOG_SHA256 = "d1c7f3e2228260aa0722a772d56eeb043e12e993ef16ffe2b16f38569aad4f48"
PURPOSE = "stored-30-day-check-2027-01-20-v1"
# Set only as part of the owner's subsequent review of a completed aggregate
# receipt and its release-floor change. A JSON file alone cannot alter policy.
REVIEWED_RECEIPT_SHA256: str | None = None


class Refused(RuntimeError):
    """Only static, non-sensitive messages may reach the operator."""


def _require(ok, message):
    if not ok:
        raise Refused(message)


def _now():
    return pd.Timestamp.now(tz="UTC").floor("s")


def _utc(value):
    _require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value),
             "Expected a UTC timestamp.")
    return pd.Timestamp(value)


def _iso(value):
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _json(data):
    def checked(pairs):
        _require(len(dict(pairs)) == len(pairs), "Duplicate field in a required document.")
        return dict(pairs)
    return json.loads(data, object_pairs_hook=checked)


def _text_digest(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _metadata(log):
    """Inspect only the completed run log. No snapshot, forecast, output table or key is opened."""
    _require(log.is_file() and not log.is_symlink(), "The original evaluation record is unavailable.")
    raw = log.read_bytes()
    _require(_text_digest(raw) == FROZEN_LOG_SHA256, "The original evaluation record is not the frozen one.")
    lines = [_json(line) for line in raw.splitlines() if line.strip()]
    _require(len(lines) == 2, "The final evaluation must have exactly one start and completion.")
    start, done = lines
    _require(start["event"] == "started" and done["event"] == "completed"
             and all(type(r["run_number"]) is int and r["run_number"] == 1 for r in lines)
             and start["mode"] == "final evaluation" and start["rerun_reason"] is None
             and start["candidate"] == RECIPE and start["reserved_start"] == str(FINAL_HOLDOUT_START)
             and start["snapshot_id"] == DEVELOPMENT_SNAPSHOT
             and pd.Timestamp(start["data_end"]).normalize() == pd.Timestamp("2026-12-22")
             and all(_digest(start[k]) for k in ("snapshot_content_hash", "records_hash"))
             and set(done["files"]) == FILES and all(map(_digest, done["files"].values()))
             and done["decision"]["release"] == RECIPE and done["decision"]["show_14_and_30_day_figures"] is True
             and done["decision"]["services_released_as_limited"] == ["Illegal Graffiti"],
             "This record cannot authorize the registered follow-up.")
    return start, done


def _private_folder():
    # A fixed location shared by all worktrees on the original PC. Never
    # create it automatically or look for another copy on failure.
    return Path.home() / ".b311" / "followup-2027-01-20"


def status():
    """The safe first command. Never inspect approval contents or any case file."""
    _metadata(holdout.UNLOCK_LOG)
    home = _private_folder()
    published = holdout.UNLOCK_LOG.parent / holdout.THIRTY_DAY_RESULT
    occupied = any(os.path.lexists(p) for p in (published, home / "started.json", home / "terminal.json"))
    return {"previous_attempt_or_result": occupied, "due_in_boston": utc_to_local(_now()) >= DUE}


def _checked_path(folder, relative):
    path = folder / relative
    _require(path.is_file() and not path.is_symlink() and path.resolve(strict=True) == path.absolute(),
             "An approved local input is missing or redirected.")
    return path


def _document(path, expected):
    raw = path.read_bytes()
    _require(_digest(expected) and hashlib.sha256(raw).hexdigest() == expected,
             "An approval or input manifest differs from the reviewed version.")
    return _json(raw)


@dataclass(frozen=True)
class _Input:
    path: Path
    sha256: str
    snapshot: str
    end: pd.Timestamp
    retrieved: pd.Timestamp


def _source(spec, frozen=None):
    """Check existing build metadata, with no raw export or normalized case read."""
    root = holdout.PROJECT_ROOT
    _require(set(spec) == {"snapshot", "manifest_sha256", "build", "report_sha256", "parquet_sha256"}
             and _digest(spec["parquet_sha256"]) and re.fullmatch(r"\d{8}T\d{6}Z", spec["snapshot"])
             and re.fullmatch(r"[a-f0-9]{16}-s\d+\.\d+\.\d+-m[a-f0-9]{8}-(?:all|[a-f0-9]{6})", spec["build"]),
             "An approved source reference is invalid.")
    manifest = _document(_checked_path(root / "data/snapshots/runs", spec["snapshot"] + "/manifest.json"), spec["manifest_sha256"])
    folder = root / "data/normalized" / spec["build"]
    report = _document(_checked_path(folder, "build_report.json"), spec["report_sha256"])
    _require(manifest["status"] == "complete" and manifest["snapshot_id"] == report["snapshot_id"] == spec["snapshot"]
             and manifest["content_hash"] == content_hash(manifest["resources"]) == report["snapshot_content_hash"]
             and report["build_id"] == spec["build"] and report["schema_version"] == SCHEMA_VERSION
             and report["clock_checks_enforced"] is True and report["new_system_clock"] == WALL_CLOCK,
             "A snapshot, build or clock verification is incomplete.")
    source, = [r for r in manifest["resources"] if r["source_key"] == NEW_SYSTEM]
    built, = [r for r in report["sources"] if r["source_file"] == NEW_SYSTEM]
    _require(source["family"] == NEW_SYSTEM and _digest(source["sha256"]) and source["sha256"] == built["sha256"]
             and source["row_count"] == built["rows_out"] and built["clock_profile"]["checked"] is True
             and built["clock_reading"] == WALL_CLOCK, "Unverified new-system provenance.")
    retrieved = _utc(source["retrieved_at_utc"])
    started = pd.to_datetime(spec["snapshot"], format="%Y%m%dT%H%M%SZ", utc=True)
    last = pd.Timestamp(built["file_last_event_at"])
    end = last.floor("min") + pd.Timedelta(minutes=1)
    _require(last.tzinfo is None and end <= utc_to_local(retrieved) and started <= retrieved <= _now(),
             "Uncertain observation cutoff.")
    if frozen is not None:
        _require(spec["snapshot"] == DEVELOPMENT_SNAPSHOT and report["snapshot_content_hash"] == frozen["snapshot_content_hash"]
                 and report["records_hash"] == frozen["records_hash"] and end == pd.Timestamp(frozen["data_end"]),
                 "The opening-only build does not match the frozen evaluation.")
    else:
        published = pd.Timestamp(source["catalog_last_modified"])
        published = published.tz_localize("UTC") if published.tzinfo is None else published.tz_convert("UTC")
        _require(not source.get("carried_over_from") and utc_to_local(started) >= DUE and utc_to_local(published) >= DUE
                 and published <= retrieved and end <= utc_to_local(published),
                 "The later publication is immature or unverified.")
    return _Input(_checked_path(folder, "cases.parquet"), spec["parquet_sha256"], spec["snapshot"], end, retrieved)


def _authorize(approved_sha256):
    # Always check the pinned completion and single-attempt state first.
    facts = status()
    _require(not facts["previous_attempt_or_result"], "A follow-up attempt or result already exists. Preserve it.")
    _require(facts["due_in_boston"], "The follow-up is not due in Boston.")
    _require(_digest(approved_sha256), "The owner's exact approval digest is required.")
    folder = _private_folder()
    _require(folder.is_dir() and folder.absolute() == folder.resolve()
             and not any((p / ".git").exists() for p in (folder, *folder.parents))
             and (os.name == "nt" or not folder.stat().st_mode & 0o077),
             "The dedicated private approval directory is unavailable.")
    plan = _document(_checked_path(folder, "approval.json"), approved_sha256)
    _require(set(plan) == {"purpose", "approved_by", "approved_at_utc", "frozen_log_sha256", "original", "later"}
             and plan["purpose"] == PURPOSE and plan["approved_by"] == "Yash" and plan["frozen_log_sha256"] == FROZEN_LOG_SHA256,
             "No owner approval for this specific frozen evaluation.")
    approved = _utc(plan["approved_at_utc"])
    _require(DUE <= utc_to_local(approved) and approved <= _now(), "Approval must be current and after the Boston due date.")
    first, completed = _metadata(holdout.UNLOCK_LOG)
    original, later = _source(plan["original"], first), _source(plan["later"])
    data_end = later.end
    if data_end < DUE:
        raise Refused("The approved publication does not cover the due date.")
    _require(later.retrieved <= approved and later.sha256 != original.sha256,
             "The later build is immature, unchanged or outside the approved scope.")
    return folder, completed, original, later


def _matching_key():
    """Use the original key on this machine. There is no create or rotate path."""
    path = _checked_path(holdout.PROJECT_ROOT, "data/ops/match_salt")
    key = path.read_bytes().strip()
    _require(len(key) >= 32, "The original matching key is unavailable.")
    return key


def _project(path, expected, columns, filters=None):
    """Check the exact file in bounded chunks, then decode only the approved projection."""
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        _require(digest.hexdigest() == expected, "A required input changed after review.")
        stream.seek(0)
        result = pd.read_parquet(stream, engine="pyarrow", columns=columns, filters=filters)
    _require(list(result.columns) == columns, "Unexpected projected schema.")
    return result


def _align(frame, key, expected):
    _require(frame[key].notna().all() and frame[key].is_unique and len(frame) == len(expected)
             and frame[key].isin(expected).all(), "Missing, duplicate or unexpected identities. No result is valid.")
    return frame.set_index(key).reindex(expected)


def _opening_cohort(original, forecast, forecast_hash, key):
    filters = [("source_system", "==", NEW_SYSTEM), ("opened_at", ">=", FINAL_HOLDOUT_START), ("opened_at", "<", original.end)]
    openings = _project(original.path, original.sha256, ["case_key", "opened_at"], filters)
    _require(openings["case_key"].is_unique and openings["case_key"].notna().all()
             and openings["opened_at"].between(FINAL_HOLDOUT_START, original.end, inclusive="left").all()
             and openings["opened_at"].notna().all(),
             "The frozen opening index is incomplete.")
    openings["match_key"] = match_keys(openings["case_key"], key)
    _require(openings["match_key"].is_unique and len(openings) > 0, "The frozen key index is ambiguous.")
    # Reconcile every original stored key before narrowing the cohort.
    _align(_project(forecast, forecast_hash, ["match_key"]), "match_key", openings["match_key"])
    eligible = openings.loc[openings.opened_at.between(FINAL_HOLDOUT_START, STOP, inclusive="left")].copy()
    status = _project(forecast, forecast_hash, ["match_key", "status"], [("match_key", "in", eligible.match_key.tolist())])
    status = _align(status, "match_key", eligible.match_key)["status"]
    _require(status.isin(["supported", "limited", "unsupported"]).all(), "Unknown frozen support status.")
    eligible["answered"] = (status == "supported").to_numpy()
    n = int(eligible["answered"].sum())
    _require(n >= 11 and all(value == 0 or value >= 11 for value in (len(openings) - len(eligible), len(eligible) - n)),
             "The cohort is not safe to report.")
    return eligible


def _later_rows(source, cohort, columns):
    # Check dates by the original keys first. An extra copy of a key with an
    # out-of-window opening must be detected before adding date filters.
    filters = [("source_system", "==", NEW_SYSTEM), ("case_key", "in", cohort.case_key.tolist())]
    if columns:
        filters += [("opened_at", ">=", FINAL_HOLDOUT_START), ("opened_at", "<", STOP)]
    frame = _project(source.path, source.sha256, ["case_key", "opened_at", *columns], filters)
    aligned = _align(frame, "case_key", cohort.case_key)
    _require((aligned.opened_at.to_numpy() == cohort.opened_at.to_numpy()).all(),
             "An original opening changed. The registered cohort cannot be silently redefined.")
    return aligned.reset_index(drop=True)


def _score(original, later, completed):
    forecast = _checked_path(holdout.PROJECT_ROOT, FORECAST)
    forecast_hash = completed["files"][FORECAST]
    cohort = _opening_cohort(original, forecast, forecast_hash, _matching_key())
    _later_rows(later, cohort, [])  # Catch attrition and revised openings before reading any closure.
    answered = cohort.loc[cohort.answered].reset_index(drop=True)
    saved = _project(forecast, forecast_hash, ["match_key", PROBABILITY], [("match_key", "in", answered.match_key.tolist())])
    probabilities = _align(saved, "match_key", answered.match_key)[PROBABILITY]
    _require(pd.api.types.is_float_dtype(probabilities) and probabilities.between(0, 1).all() and probabilities.notna().all(),
             "Missing or invalid stored probabilities.")
    view = _later_rows(later, answered, ["closed_at_utc", "is_closed", "closure_class", "date_problem"])
    view["opened_at_utc"] = local_to_utc(answered.opened_at)
    closed = view["is_closed"]
    _require(pd.api.types.is_bool_dtype(closed) and closed.notna().all() and (view.date_problem == "none").all()
             and view.date_problem.notna().all() and (closed == view.closed_at_utc.notna()).all()
             and view.loc[closed, "closure_class"].isin(EVENT_CLASSES | COMPETING_CLASSES).all()
             and view.loc[~closed, "closure_class"].isin([NOT_CLOSED]).all()
             and (view.loc[closed, "closed_at_utc"] >= view.loc[closed, "opened_at_utc"]).all()
             and (view.loc[closed, "closed_at_utc"] < later.end.tz_localize(BOSTON_TZ)).all(),
             "An observation is inconsistent. The follow-up requires review.")
    # No matching key or resident identifier is passed to the label code.
    fields = ["opened_at_utc", "closed_at_utc", "is_closed", "closure_class"]
    y = horizon_labels(outcome_frame(view[fields], later.end), horizons=(30,))["closed_within_30d"]
    _require(len(y) == len(answered) and y.notna().all(), "An original request is missing or immature.")
    n, k = len(y), int(y.sum())
    _require(min(k, n - k) >= 11, "The follow-up is not safe to report.")
    # Round only once. Dividing a rounded sum can place 0.45 just below
    # the inclusive boundary against a 0.50 observed share.
    mean = float(arithmetic_mean(probabilities.tolist()))
    return {"scored": n, "closed": k, "average_forecast": mean, "passed": _passes(mean, k, n)}


def _passes(mean, closed, scored):
    return abs(Fraction(str(mean)) - Fraction(closed, scored)) <= Fraction(str(LIMIT))


def _write_once(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, sort_keys=True, allow_nan=False, indent=1)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def execute(approved_sha256):
    """One exclusive start, followed by at most one terminal record. Never overwrite either."""
    folder, completed, original, later = _authorize(approved_sha256)
    _require(holdout.verify_completion() == completed, "The original evaluation no longer verifies.")
    common = {"purpose": PURPOSE, "approval_sha256": approved_sha256, "started_at_utc": _iso(_now()),
              "frozen_log_sha256": FROZEN_LOG_SHA256, "stored_forecasts_sha256": completed["files"][FORECAST],
              "released_model": RECIPE, "snapshot_id": later.snapshot, "retrieved_at_utc": _iso(later.retrieved),
              "data_end_boston": str(later.end), "opened_from_boston": str(FINAL_HOLDOUT_START),
              "opened_before_boston": str(STOP), "horizon_days": 30, "limit": LIMIT}
    try:
        _write_once(folder / "started.json", {**common, "event": "started"})
    except FileExistsError:
        raise Refused("A follow-up attempt already exists. Preserve it.") from None
    try:
        score = _score(original, later, completed)
        receipt = {**common, **score, "event": "completed", "run_at_utc": _iso(_now())}
        _validate(receipt, completed)
    except BaseException:
        _write_once(folder / "terminal.json", {**common, "event": "failed", "run_at_utc": _iso(_now())})
        raise Refused("The attempt stopped. Preserve both private records for owner review.") from None
    _write_once(folder / "terminal.json", receipt)
    _require(_json((folder / "terminal.json").read_bytes()) == receipt, "The terminal record could not be verified.")


def _validate(receipt, completed):
    fields = {"purpose", "approval_sha256", "started_at_utc", "frozen_log_sha256", "stored_forecasts_sha256", "released_model",
              "snapshot_id", "retrieved_at_utc", "data_end_boston", "opened_from_boston", "opened_before_boston",
              "horizon_days", "limit", "scored", "closed", "average_forecast", "passed", "event", "run_at_utc"}
    _require(set(receipt) == fields and receipt["event"] == "completed" and receipt["purpose"] == PURPOSE
             and _digest(receipt["approval_sha256"]) and receipt["frozen_log_sha256"] == FROZEN_LOG_SHA256
             and receipt["stored_forecasts_sha256"] == completed["files"][FORECAST]
             and receipt["released_model"] == completed["decision"]["release"] == RECIPE
             and re.fullmatch(r"\d{8}T\d{6}Z", receipt["snapshot_id"])
             and receipt["opened_from_boston"] == str(FINAL_HOLDOUT_START) and receipt["opened_before_boston"] == str(STOP)
             and type(receipt["horizon_days"]) is int and receipt["horizon_days"] == 30 and receipt["limit"] == LIMIT,
             "The follow-up does not match the registration.")
    retrieved = _utc(receipt["retrieved_at_utc"])
    snapshot = pd.to_datetime(receipt["snapshot_id"], format="%Y%m%dT%H%M%SZ", utc=True)
    end = pd.Timestamp(receipt["data_end_boston"])
    _require(end.tzinfo is None and DUE <= end <= utc_to_local(retrieved) and DUE <= utc_to_local(snapshot)
             and snapshot <= retrieved
             and retrieved <= _utc(receipt["started_at_utc"]) <= _utc(receipt["run_at_utc"]) <= _now(),
             "The follow-up dates are inconsistent.")
    n, k, mean = receipt["scored"], receipt["closed"], receipt["average_forecast"]
    _require(type(n) is int and type(k) is int and min(k, n - k) >= 11 and type(mean) is float and 0 <= mean <= 1
             and receipt["passed"] is _passes(mean, k, n), "The follow-up decision does not verify.")


def reviewed_result(log, completed):
    """Honor only the exact aggregate approved in a later release review."""
    if not _digest(REVIEWED_RECEIPT_SHA256):
        return None
    try:
        _require(_metadata(log)[1] == completed, "The release decision changed.")
        raw = _checked_path(log.parent, holdout.THIRTY_DAY_RESULT).read_bytes()
        _require(_text_digest(raw) == REVIEWED_RECEIPT_SHA256, "Unreviewed receipt.")
        result = _json(raw)
        _validate(result, completed)
        return result
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RuntimeError, RecursionError):
        return None
