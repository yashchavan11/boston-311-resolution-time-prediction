"""Offline decision checks for one interrupted *private staging* writer.

No IO, actions, authentication or implicit clock. Inputs are verified records
from distinct roles, never form fields. See docs/product/staging_recovery.md.
An ordinary daily exit 2 remains an incident at every stage.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import wraps
import math
import re

from b311.adapters.projected_snapshot import PROJECTION_VERSION
from b311.ops import job_checks, quality, source_evidence
from b311.raw_schema import NEW_SYSTEM_ARCHIVE_COLUMNS


_OWNER = "yashchavan11"
_RECIPE = "blend_slot_curve_joint_gbm"
_CAUSE = {"suspended": "service_unreachable", "stale": "service_behind"}
_SCOPE = ("run_id", "product_sha", "writer_sha", "serving_sha256", "host_pair_sha256", "prior_manifest_sha256",
          "prior_pointer_sha256", "prior_state_sha256", "model_sha256", "host_state", "holds")
_PREFLIGHT = ("authenticated_owner", "unused_grant", "private_repository", "private_product_source", "single_writer",
              "automatic_changes_disabled", "within_free_allowance", "independent_reader",
              "restored_predecessor", "verified_predecessor_archive", "verified_host_state", "rollback_available")
_PREPARED = ("verified_snapshot", "unique_current_resource", "verified_private_build",
             "checked_release_floor", "checked_return_scope", "verified_signing_receipt",
             "unchanged_predecessor", "verified_recovery_copy")
_POST = ("independent_active_readback", "stable_city_resource", "matched_static_build",
         "resident_smoke_passed", "operator_scope_unchanged")


def _decision(fn):
    @wraps(fn)
    def safe(*args, **kwargs):
        try:
            return fn(*args, **kwargs) is True
        except (job_checks.Refused, AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
            return False
    return safe


def _require(ok):
    if ok is not True:
        raise ValueError


def _checks(record, fields):
    _require(all(record[k] is True for k in fields))


def _hash(value, width=64):
    _require(isinstance(value, str) and bool(re.fullmatch(r"[a-f0-9]{%d}" % width, value)))
    return value


def _instant(value, *, naive_utc=False):
    if isinstance(value, str):
        _require(bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)?", value)))
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    _require(type(value) is datetime)
    if value.tzinfo is None and naive_utc:
        value = value.replace(tzinfo=timezone.utc)
    _require(value.utcoffset() == timezone.utc.utcoffset(value))
    return value


def _day(value):
    return value.astimezone(job_checks.BOSTON).date()


def _holds(names):
    _require(type(names) is list and all(isinstance(n, str) and n and n == n.strip() for n in names))
    _require(names == sorted(set(names)))
    return set(names)


def _bundle(row):
    cutoff = job_checks._stamp(row["data_cutoff"])
    version = row["model_version"]
    _require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version)))
    _require(row["bundle_id"] == f"{version}+{cutoff:%Y%m%dT%H%M}+{_hash(row['manifest_sha256'])[:8]}")
    return cutoff


@_decision
def can_prepare(approval, preflight, *, now_utc):
    """Check an independently authenticated grant and read-only restore evidence."""
    now = _instant(now_utc)
    grant = approval["scope"]
    _require(set(grant) == set(_SCOPE) and all(grant[k] == preflight[k] for k in _SCOPE))
    _require(approval["action"] == "recover-private-staging-once")
    _require(approval["owner"] == preflight["actor"] == preflight["triggering_actor"] == _OWNER)
    _require(preflight["event"] == "workflow_dispatch" and preflight["ref"] == "refs/heads/main")
    _require(preflight["repository"] == _OWNER + "/boston-311-state" and preflight["repository_id"] == "1509376982")
    _require(preflight["product_repository"] == _OWNER + "/boston-311-resolution-time-prediction")
    _require(preflight["state_release"] == "staging-state" and preflight["model_release"] == "staging-data")
    _require(preflight["run_attempt"] == "1" and bool(re.fullmatch(r"[1-9][0-9]*", grant["run_id"])))
    _require(preflight["paused"] is False and grant["host_state"] in _CAUSE)
    _require(preflight["prior_critical"] in ([], [_CAUSE[grant["host_state"]]]))
    _checks(preflight, _PREFLIGHT)
    for field in ("product_sha", "writer_sha"):
        _hash(grant[field], 40)
    for field in ("serving_sha256", "host_pair_sha256", "prior_manifest_sha256", "prior_pointer_sha256", "prior_state_sha256", "model_sha256"):
        _hash(grant[field])
    held = _holds(grant["holds"])
    _require("Illegal Graffiti" in held and _holds(preflight["pending_holds"]) <= held)
    issued, expires = _instant(approval["approved_at_utc"]), _instant(approval["expires_at_utc"])
    _require(issued <= _instant(preflight["checked_at_utc"]) <= now < expires)
    _require(_day(issued) == _day(now) == _day(expires))
    return True


def _incident(run, monitoring, scope, prior):
    """Use the successful job result AND the projected monitoring record."""
    result = run["result"]
    _require(run["job"] == "daily_refresh" and run["status"] == "succeeded" and "error" not in run)
    _require(run["trigger"] == monitoring["trigger"] == "manual" and monitoring["paused"] is False)
    _require(run["run_id"] == monitoring["run_id"] and bool(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}", run["run_id"])))
    _require(run["run_id"][:16] == _instant(run["started_at_utc"]).strftime("%Y%m%dT%H%M%SZ"))
    _require(result["new_data"] is True and result["what_may_be_shown_changed"] is False)
    # release_check_failed can mean either a local build failure or degraded
    # service. An old-host exception must never admit that ambiguous signal.
    expected = _CAUSE[scope["host_state"]]
    _require(result["critical_alerts"] == [expected])
    alarms = monitoring["alerts"]["open"]
    ids = [row["id"] for row in alarms]
    _require(ids == result["alerts_open"] and len(ids) == len(set(ids)))
    _require([code for code in ids if quality.RULES[code]["severity"] == quality.CRITICAL] == [expected])
    for row in alarms:
        _require(row["severity"] == quality.RULES[row["id"]]["severity"])
        if row["id"] == expected:
            _require(row["run_id"] == run["run_id"])
    probe = monitoring["service_probe"]
    if expected == "service_unreachable":
        _require(probe["reachable"] is False and probe["active_publication"] is False)
        _require(not {"bundle_id", "data_age_hours", "degraded"}.intersection(probe))
    else:
        _require(probe["reachable"] is True and probe["active_publication"] is True and probe["degraded"] is False)
        age = probe["data_age_hours"]
        _require(type(age) in (int, float) and math.isfinite(age) and age > quality.RULES[expected]["threshold"])
        _require(probe["bundle_id"] == prior["bundle_id"])


def _source(preflight, draft, now):
    resource, applied, monitor = draft["resource"], draft["applied"], draft["monitoring"]
    _require(resource["family"] == "new_system" and "carried_over_from" not in resource)
    _require(type(resource["projection_version"]) is int and resource["projection_version"] == PROJECTION_VERSION)
    _require(tuple(resource["columns"]) == tuple(NEW_SYSTEM_ARCHIVE_COLUMNS) and resource["schema"]["needs_review"] is False)
    _require(resource["resource_id"] == draft["catalog_resource_id"] and bool(resource["resource_id"]))
    _hash(resource["source_sha256"])
    _hash(resource["sha256"])
    _require(applied["activation_pending"] is False)
    provenance = draft["manifest"]["provenance"]
    proof = source_evidence.from_manifest(draft["manifest"], draft["signed_choice"]["manifest_sha256"], now_utc=now)
    receipt = provenance[source_evidence.FIELD]
    source_evidence.require_resource(receipt, resource)
    _require(receipt["transfer_started_utc"] == resource["transfer_started_utc"])
    _require(_hash(applied["content_hash"]) == provenance["snapshot_content_hash"] == draft["checked_content_hash"])
    _require(provenance.get("example_history", False) is False and provenance.get("invented_resident_preview", False) is False)
    source = monitor["source"]
    _require(source["snapshot_id"] == applied["snapshot_id"] == provenance["snapshot_id"])
    start = datetime.strptime(source["snapshot_id"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    _require(start.strftime("%Y%m%dT%H%M%SZ") == source["snapshot_id"])
    published = source_evidence.utc(resource["catalog_last_modified"], catalog=True)
    received = _instant(resource["retrieved_at_utc"])
    _require((published, received) == (proof.published_utc, proof.retrieved_utc))
    _require(received == _instant(source["retrieved_at_utc"], naive_utc=True) == _instant(applied["retrieved_at_utc"], naive_utc=True))
    built = _instant(monitor["generated_at_utc"])
    _require(published == _instant(draft["catalog_published_utc"]) and _day(published) == _day(now))
    _require(_instant(preflight["checked_at_utc"]) <= start <= received <= built == proof.created_utc)
    _require(built == _instant(applied["applied_at_utc"]) == _instant(draft["active"]["current"]["activated_at_utc"]))
    _require(built <= _instant(draft["run"]["started_at_utc"]) <= _instant(draft["run"]["finished_at_utc"]) <= now)
    cutoff = job_checks._stamp(draft["active"]["current"]["data_cutoff"])
    _require(source["newest_event_boston_time"] == receipt["newest_event_boston_time"])
    event = datetime.fromisoformat(source["newest_event_boston_time"])
    _require(event.date() == cutoff.date() == _day(now) and event < cutoff == proof.cutoff)
    _require(cutoff == event.replace(second=0, microsecond=0) + timedelta(minutes=1))
    age = (built - source_evidence.cutoff_to_utc(event)).total_seconds() / 3600
    _require(type(source["age_hours"]) in (int, float) and 0 <= age <= quality.RULES["source_stale"]["threshold"]
             and 0 <= source["age_hours"] and abs(age - source["age_hours"]) <= .1)


def _saved_at(draft):
    saved = draft["saved"]
    _require(saved["restore_verified"] is True and saved["monitoring_summary_stored"] is True)
    match = re.fullmatch(r"state-([0-9]{8}T[0-9]{6}Z)-r([1-9][0-9]*)-1\.tar\.gz\.gpg", saved["state"])
    _require(match is not None and match[2] == draft["run_id"])
    return datetime.strptime(match[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


@_decision
def can_recover(approval, preflight, draft, *, now_utc):
    """Is this exact private recovery draft ready for independent release review?"""
    now = _instant(now_utc)
    _require(can_prepare(approval, preflight, now_utc=now))
    _checks(draft, _PREPARED)
    scope, run = approval["scope"], draft["run"]
    _require(draft["run_id"] == scope["run_id"] and draft["command"] == "daily" and draft["exit_code"] == "2")
    _require(job_checks.disposition("daily", draft["exit_code"]) == "incident")
    _require(_instant(run["finished_at_utc"]) <= _saved_at(draft) <= now)
    _require(draft["prior_pointer_sha256"] == scope["prior_pointer_sha256"] and draft["prior_state_sha256"] == scope["prior_state_sha256"])
    _require(_hash(draft["signed_pointer_sha256"]) == draft["reviewed_pointer_sha256"] != scope["prior_pointer_sha256"])
    current, prior = draft["active"]["current"], draft["active"]["previous"]
    _require(prior["manifest_sha256"] == scope["prior_manifest_sha256"] != _hash(current["manifest_sha256"]))
    _incident(run, draft["monitoring"], scope, prior)
    _source(preflight, draft, now)
    steps = run["steps"]
    _require([s["step"] for s in steps] == ["registry", "forecasts", "activate"] and all("failed" not in s for s in steps))
    _require(steps[-1] == {"step": "activate", **current})
    _require(current["reason"] == "daily state refresh" and current["model_version"] == prior["model_version"])
    _require(current["recipe"] == prior["recipe"] == _RECIPE)
    _require(_bundle(prior) < _bundle(current))
    for key in ("bundle_id", "recipe", "model_version", "data_cutoff"):
        _require(current[key] == draft["monitoring"]["in_service"][key] == draft["signed_choice"][key])
    _require(current["manifest_sha256"] == draft["signed_choice"]["manifest_sha256"])
    _require(draft["monitoring"]["previous_bundle"]["bundle_id"] == prior["bundle_id"])
    manifest = draft["manifest"]
    _require(all(manifest[key] == current[key] for key in ("recipe", "model_version", "data_cutoff")))
    _require(_hash(manifest["files"]["model.txt"]["sha256"]) == preflight["model_sha256"])
    _require("open_requests.json" not in manifest["files"] and "remaining.json" not in manifest["files"])
    _require(job_checks._floor_ok(draft["floor"], draft["policy"], _RECIPE))
    _require(set(draft["policy"]["limited_services"]) == set(preflight["holds"]) == _holds(draft["rollback_holds"]))
    return True


@_decision
def confirmed(approval, preflight, draft, observed, *, now_utc):
    """Post-activation evidence only. Never a signal or permission to clear the incident."""
    now = _instant(now_utc)
    _require(can_recover(approval, preflight, draft, now_utc=now))
    _checks(observed, _POST)
    scope = approval["scope"]
    _require(observed["run_id"] == scope["run_id"] and observed["deployed_sha"] == scope["product_sha"] == observed["page_sha"])
    _require(observed["host_pair_sha256"] == scope["host_pair_sha256"])
    _require(observed["active_pointer_sha256"] == draft["signed_pointer_sha256"] == observed["final_pointer_sha256"])
    _require(_instant(observed["catalog_published_utc"]) == _instant(draft["catalog_published_utc"]))
    verified = _instant(observed["verified_at_utc"])
    _require(_saved_at(draft) <= verified <= now and verified.astimezone(job_checks.BOSTON).hour >= 12)
    _require(observed["activation_day"] == _day(now).isoformat())
    cutoff = _bundle(draft["signed_choice"])
    elapsed = (now - cutoff.replace(tzinfo=job_checks.BOSTON)).total_seconds() / 3600
    # Independent activation evidence comes from job_checks.wait_for_activation.
    # Require the actual two ready responses, even when the bundle ID matches.
    for reply in (observed["ready_before"], observed["model"], observed["ready_after"]):
        _require(reply["data_origin"] == "city" and reply["resident_interface"] == job_checks.INTERFACE)
        _require(reply["serving_sha256"] == scope["serving_sha256"])
        _require(all(reply[key] == draft["signed_choice"][key] for key in ("bundle_id", "model_version", "manifest_sha256")))
        _require(job_checks._stamp(reply["data_cutoff_boston_time"]) == cutoff)
    for ready in (observed["ready_before"], observed["ready_after"]):
        _require(ready["status"] == "ready" and all(ready[flag] is False for flag in job_checks.SIGNALS))
        age = ready["data_age_hours"]
        _require(type(age) in (int, float) and 0 <= age <= quality.RULES["service_behind"]["threshold"]
                 and abs(elapsed - age) <= .1)
    model = observed["model"]
    _require(model["recipe"] == _RECIPE and job_checks._floor_ok(model["enforced_floor"], model["release_policy"], _RECIPE))
    _require(model["provenance"]["snapshot_id"] == draft["applied"]["snapshot_id"])
    _require(set(model["release_policy"]["limited_services"]) == set(preflight["holds"]))
    return True
