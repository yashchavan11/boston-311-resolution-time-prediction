"""Private, delivery-independent filing recount of the single approved incumbent.

The caller supplies an authenticated state restore, a private asset reader
and an empty private temporary directory. The reviewed source pins the exact
authorization bytes. There is no command-line or environment unlock.

Return only the bundle to the private renderer. Never serialize the result,
scratch files, filesystem paths, exceptions or input metadata to a public site.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Mapping

import pandas as pd

from b311 import snapshot
from b311.asof import cutoff_to_utc
from b311.bundle import Bundle, load_bundle
from b311.ops import cli, hosted, pipeline, quality, source_evidence
from b311.ops.publish import POINTER, strict_json
from b311.ops.store import OpsStore
from b311.serving import fetch, predictor

RECEIPT_SHA256 = "47aa737886561b4f224fcb9e57447372e50d7d6fabfb54dd245efc39c1ca8820"
RECIPE = "blend_slot_curve_joint_gbm"
STATE_RELEASE = "staging-state"
# Independently reviewed December 24 suspension. This binds the exact
# encrypted-state asset, release, signed publication approval and former
# probe destination. It never establishes health of that destination.
STATIC_HANDOFF = "7ef650542cd51072929f371a5789363c27fad829ab3160ec56d8c93cc7cd67a5"
FLOOR = Path(__file__).resolve().parents[1] / "release_floor.json"
_DIGESTS = {"evaluation_completion_sha256", "floor_sha256", "announcement_sha256", "archive_sha256"}
_CONTEXT = ("B311_OPS_STORE", "B311_SNAPSHOT_STORE", "B311_LOADED_STATE", "B311_STATE_REPO",
            "B311_STATE_RELEASE", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")


class RecountRefused(RuntimeError):
    """No underlying exception, submitted value, count or identity is safe to log."""

    def __init__(self, stage="unverified"):
        self.stage = stage if stage in {
            "approval", "restore", "pause", "active", "inventory", "applied", "prior_job", "monitor",
            "prior_alerts", "prior_critical", "host_unreachable", "predecessor", "state_changed",
            "holds", "daily", "scratch",
        } else "unverified"
        super().__init__("Approved filing recount unavailable.")


@contextmanager
def _stage(name):
    try:
        yield
    except (Exception, SystemExit):
        raise RecountRefused(name) from None


def _require(ok):
    if not ok:
        raise RecountRefused()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _plain(path: Path, *, directory=False):
    for item in (path, *path.absolute().parents):
        info = item.lstat()
        _require(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400)
    info = path.lstat()
    _require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1)


def _read(path: Path, limit=1024 * 1024):
    _plain(path)
    _require(0 < path.stat().st_size <= limit)
    raw = path.read_bytes()
    _require(0 < len(raw) <= limit)
    return raw


def _approval(receipt):
    _require(type(receipt) is bytes and 0 < len(receipt) <= 2048 and _sha(receipt) == RECEIPT_SHA256)
    approved = strict_json(receipt)
    _require(type(approved) is dict and set(approved) == {"version", "purpose", *_DIGESTS}
             and type(approved["version"]) is int and approved["version"] == 1
             and approved["purpose"] == "private_filing_recount"
             and all(re.fullmatch(r"[0-9a-f]{64}", approved[k]) for k in _DIGESTS))
    _require(predictor.FLOOR_FILE == FLOOR)
    raw = _read(FLOOR)
    _require(_sha(raw.replace(b"\r\n", b"\n")) == approved["floor_sha256"])
    floor = predictor.load_floor()
    _require(floor == strict_json(raw) and floor["forecasts_released"] is True
             and floor["released_recipe"] == RECIPE and 30 in floor["labelled_horizons"]
             and "Illegal Graffiti" in floor["limited_services"])
    return approved, floor


@dataclass(frozen=True, repr=False)
class _Restore:
    scope: str
    active: dict
    holds: frozenset[str]
    inventory: bytes
    signed_inventory: bytes
    evidence: tuple
    critical: frozenset[str]


def _holds(root):
    folder = root / "policy"
    if os.path.lexists(folder):
        _plain(folder, directory=True)
    path = root / pipeline.OPERATOR_POLICY
    if not os.path.lexists(path):
        _require(not os.path.lexists(root / pipeline.POLICY_HISTORY))
        return frozenset()
    edits = strict_json(_read(path))
    _require(type(edits) is dict and set(edits) == {"limited", "restored"})
    for group in edits.values():
        _require(type(group) is dict and all(isinstance(k, str) and k and k.strip() == k
                                             and isinstance(v, str) and v.strip() for k, v in group.items()))
    _require(edits["limited"].keys().isdisjoint(edits["restored"]))
    # A restore can never remove a hold carried by the signed predecessor.
    return frozenset(edits["limited"])


def _context(state_env: Mapping[str, str], scratch: Path):
    env = {k: state_env[k] for k in _CONTEXT}
    _require(all(type(v) is str and v.strip() == v and v for v in env.values())
             and env["B311_STATE_RELEASE"] == STATE_RELEASE
             and env["B311_STATE_REPO"].casefold() == "yashchavan11/boston-311-state"
             and all(re.fullmatch(r"[1-9][0-9]*", env[k]) for k in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")))
    ops, snapshots = Path(env["B311_OPS_STORE"]), Path(env["B311_SNAPSHOT_STORE"])
    for directory in (ops, snapshots, scratch):
        _plain(directory, directory=True)
    roots = [p.resolve() for p in (ops, snapshots, scratch)]
    _require(all(not a.is_relative_to(b) for i, a in enumerate(roots) for j, b in enumerate(roots) if i != j))
    _plain(Path(env["B311_LOADED_STATE"]))
    loaded = hosted._receipt(env)
    _require(loaded["phase"] == "loaded")
    return loaded["checksum"], ops, snapshots


def _source(inventory):
    record, = (r for r in inventory["resources"] if r["family"] == "new_system")
    _require(record["source_key"] == "new_system" and type(record["row_count"]) is int and record["row_count"] > 0
             and re.fullmatch(r"[a-f0-9]{64}", record["sha256"])
             and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", key)
                     for key in (inventory["dataset"]["dataset_id"], record["resource_id"]))
             and sum(r["source_key"] == "new_system" for r in inventory["resources"]) == 1
             and sum(r["resource_id"] == record["resource_id"] for r in inventory["resources"]) == 1)
    return record


def _inventories(root, provenance):
    """Trace every later inventory back to the signed input. Never search for an older usable copy."""
    signed = provenance["snapshot_id"]
    latest = _read(root / "LATEST", 128).decode("ascii").strip()
    _require(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", signed) and latest >= signed)
    current = latest
    history = []
    while True:
        _require(len(history) < hosted.KEEP_MANIFESTS and re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", current))
        raw = _read(root / "runs" / current / "manifest.json")
        doc = strict_json(raw)
        record = _source(doc)
        start, finish = (source_evidence.utc(doc[k]) for k in ("started_at_utc", "finished_at_utc"))
        retrieved = source_evidence.utc(record["retrieved_at_utc"])
        published = source_evidence.utc(record["catalog_last_modified"], catalog=True)
        _require(doc["snapshot_id"] == start.strftime("%Y%m%dT%H%M%SZ") == current
                 and doc["status"] == "complete" and doc["dataset"]["dataset_name"] == source_evidence.DATASET
                 and doc["content_hash"] == provenance["snapshot_content_hash"] == snapshot.content_hash(doc["resources"])
                 and record["download_host"] in source_evidence.LEGACY_NETLOCS and "carried_over_from" not in record
                 and type(record["size_bytes"]) is int and record["size_bytes"] > 0
                 and start <= retrieved <= finish and published <= retrieved)
        identity = (doc["dataset"]["dataset_id"], record["resource_id"], record["sha256"], record["row_count"],
                    record["size_bytes"], record.get("source_sha256"), record.get("source_size_bytes"))
        if history:
            newer = history[-1]
            _require(identity == newer[0] and finish <= newer[1] and retrieved < newer[2] and published <= newer[3])
        history.append((identity, start, retrieved, published, raw, current))
        if current == signed:
            return raw, history[0][4], history[0][2], [item[5] for item in reversed(history)]
        _require(record["unchanged_since_previous"] is True
                 and record["previous_row_count"] == record["row_count"]
                 and signed <= doc["previous_snapshot_id"] < current)
        current = doc["previous_snapshot_id"]


def _applied(ops, provenance, inventory, active):
    """Only the application receipt. Never read the case registry or any individual forecasts."""
    raw = _read(ops / pipeline.APPLIED)
    entries = strict_json(raw)["snapshots"]
    _require(type(entries) is list and entries)
    tail = entries[-1]
    retrieved = source_evidence.utc(_source(strict_json(inventory))["retrieved_at_utc"])
    _require(tail["snapshot_id"] == provenance["snapshot_id"]
             and tail["content_hash"] == provenance["snapshot_content_hash"]
             and tail.get("activation_pending", False) is False
             and retrieved <= source_evidence.utc(tail["applied_at_utc"])
             <= source_evidence.utc(active["activated_at_utc"]) <= datetime.now(timezone.utc))
    if "retrieved_at_utc" in tail:
        _require(source_evidence.utc(tail["retrieved_at_utc"], catalog=True) == retrieved)
    return _sha(raw)


_RUN = re.compile(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}")


def _ids(items):
    _require(type(items) is list and len(set(items)) == len(items) and all(k in quality.RULES for k in items))
    return frozenset(items)


def _pick(record, keys):
    _require(type(record) is dict)
    return {key: record[key] for key in keys if key in record}


def _run_metadata(raw):
    """Keep only the run clock, status and control decisions. Drop counts and diagnostics."""
    row = strict_json(raw)
    result = _pick(row, ("run_id", "job", "trigger", "started_at_utc", "sequence", "finished_at_utc", "status"))
    if "error" in row:
        result["error"] = True
    result["result"] = _pick(row.get("result", {}), ("snapshot_id", "new_data", "what_may_be_shown_changed",
                                                     "bundle_id", "alerts_open", "critical_alerts"))
    steps = []
    for step in row["steps"]:
        meta = _pick(step, ("step", "bundle_id", "manifest_sha256", "data_cutoff", "folder",
                            "model_version", "recipe", "activated_at_utc"))
        if "failed" in step:
            meta["failed"] = True
        if meta["step"] == "registry" and not set(step) <= {"step", "note"}:
            meta["changed"] = True
        steps.append(meta)
    result["steps"] = steps
    return result


def _daily_record(ops, active, chain):
    """Select daily jobs by the writer's start clock and sequence, never by filename alone."""
    runs = ops / "runs" / "daily_refresh"
    _plain(runs, directory=True)
    jobs = {}
    for path in runs.glob("*.json"):
        raw = _read(path)
        record = _run_metadata(raw)
        key = (source_evidence.utc(record["started_at_utc"]), record["sequence"])
        _require(_RUN.fullmatch(path.stem) and path.stem == record["run_id"]
                 and path.stem.startswith(key[0].strftime("%Y%m%dT%H%M%SZ") + "-")
                 and record["job"] == "daily_refresh" and type(key[1]) is int and key[1] > 0 and key not in jobs)
        jobs[key] = (record, _sha(raw))
    _require(jobs)
    ordered = sorted(jobs)
    last = ordered[-1]
    run, digest = jobs[last]
    finished = source_evidence.utc(run["finished_at_utc"])
    _require(run["status"] == "succeeded" and "error" not in run and run["trigger"] in {"manual", "schedule"}
             and last[0] <= finished <= datetime.now(timezone.utc))
    result = run["result"]
    _require(type(result["new_data"]) is bool and type(result["what_may_be_shown_changed"]) is bool
             and result.get("snapshot_id", chain[-1]) == chain[-1])
    if len(chain) > 1:
        # A later identical download is safe only when all intermediate
        # attempts were explicit successful no-ops, with no failed build.
        _require(len(ordered) >= len(chain) - 1)
        for name, stamp in zip(chain[1:], ordered[-(len(chain) - 1):]):
            job = jobs[stamp][0]
            details = job["result"]
            _require(job["status"] == "succeeded" and "error" not in job
                     and job["trigger"] in {"manual", "schedule"}
                     and stamp[0] <= source_evidence.utc(job["finished_at_utc"]) <= finished
                     and details["snapshot_id"] == name and details["new_data"] is False
                     and details["what_may_be_shown_changed"] is False and "bundle_id" not in details
                     and len(job["steps"]) == 1 and job["steps"][0]["step"] == "registry"
                     and set(job["steps"][0]) <= {"step", "note"})
    else:
        _require(result["new_data"] is True and result.get("bundle_id", active["bundle_id"]) == active["bundle_id"]
                 and [s["step"] for s in run["steps"]] == ["registry", "forecasts", "activate"]
                 and all("failed" not in s for s in run["steps"]))
        activated = run["steps"][-1]
        _require(all(activated[k] == active[k] for k in ("bundle_id", "manifest_sha256", "data_cutoff", "folder",
                                                          "model_version", "recipe", "activated_at_utc")))
    open_ids, critical = _ids(result["alerts_open"]), _ids(result["critical_alerts"])
    _require(critical == {k for k in open_ids if quality.RULES[k]["severity"] == quality.CRITICAL})
    prior_calibration = [jobs[k][0]["run_id"] for k in ordered[:-1]
                         if "calibration_off" in jobs[k][0].get("result", {}).get("critical_alerts", [])]
    return run["run_id"], run["trigger"], finished, open_ids, critical, prior_calibration[-1:], digest


def _monitor_metadata(raw):
    """Only old, unscored cohort metric slots can carry pandas' bare NaN sentinel."""
    sentinel = object()

    def missing(word):
        _require(word == "NaN")
        return sentinel

    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs))
        return obj

    def check(value):
        if isinstance(value, dict):
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
        else:
            _require(value is not sentinel and (type(value) is not float or math.isfinite(value)))

    doc = json.loads(raw.decode("utf-8"), parse_constant=missing, object_pairs_hook=unique)
    for rows in (doc.get("cohorts") or [], (doc.get("quality_recent_window") or {}).get("by_horizon") or []):
        for row in rows:
            if type(row) is dict and type(row.get("scored")) is int and row["scored"] == 0:
                for k in ("gap", "observed_share", "mean_forecast", "brier"):
                    if row.get(k) is sentinel:
                        row.pop(k)
    check(doc)
    metadata = _pick(doc, ("run_id", "trigger", "paused", "generated_at_utc"))
    metadata["source"] = _pick(doc["source"], ("snapshot_id", "retrieved_at_utc"))
    metadata["in_service"] = _pick(doc["in_service"], ("bundle_id", "recipe", "model_version", "data_cutoff",
                                                        "activated_at_utc", "manifest_sha256", "folder"))
    metadata["alerts"] = _pick(doc["alerts"], ("raised_this_run", "cleared_this_run"))
    metadata["alerts"]["open"] = _alerts(doc["alerts"]["open"])
    probe = doc.get("service_probe")
    if type(probe) is dict:
        metadata["probe"] = _pick(probe, ("reachable", "url", "bundle_id"))
    return metadata


def _alerts(rows):
    _require(type(rows) is list)
    found = {}
    for row in rows:
        name = row["id"]
        _require(name not in found and name in quality.RULES and row["severity"] == quality.RULES[name]["severity"]
                 and _RUN.fullmatch(row["run_id"]) and "cleared_at_utc" not in row)
        found[name] = (row["severity"], row["run_id"])
    return found


def _evidence(ops, active, chain, retrieved):
    with _stage("prior_job"):
        run_id, trigger, finished, opened, critical, earlier, run_digest = _daily_record(ops, active, chain)
    with _stage("monitor"):
        raw = _read(ops / pipeline.MONITORING, 5 * 1024 * 1024)
        report = _monitor_metadata(raw)
        source, current = report["source"], report["in_service"]
        _require(report["paused"] is False and report["run_id"] == run_id and report["trigger"] == trigger
                 and source["snapshot_id"] == chain[-1]
                 and source_evidence.utc(source["retrieved_at_utc"], catalog=True) == retrieved
                 and retrieved <= source_evidence.utc(report["generated_at_utc"]) <= finished
                 and source_evidence.utc(active["activated_at_utc"]) <= source_evidence.utc(report["generated_at_utc"])
                 and all(current[k] == active[k] for k in ("bundle_id", "recipe", "model_version", "data_cutoff", "activated_at_utc"))
                 and all(current.get(k, active[k]) == active[k] for k in ("manifest_sha256", "folder")))
    with _stage("prior_alerts"):
        raw_alerts = _read(ops / "alerts" / "open.json")
        active_alerts = _alerts(strict_json(raw_alerts))
        reported = report["alerts"]
        _require(active_alerts == reported["open"] and set(active_alerts) == opened
                 and _ids(reported["raised_this_run"]) <= opened
                 and _ids(reported["cleared_this_run"]).isdisjoint(opened))
        if earlier and "calibration_off" not in opened:
            # Require a recorded clearance for a previous critical. This is
            # operational history, never an inference of restored accuracy.
            history = _read(ops / "alerts" / "history.jsonl", 5 * 1024 * 1024)
            closed = (strict_json(line) for line in history.splitlines() if line.strip())
            _require(any(row["id"] == "calibration_off" and row["run_id"] == earlier[0]
                         and row["severity"] == quality.CRITICAL
                         and source_evidence.utc(row["last_seen_at_utc"]) <= source_evidence.utc(row["cleared_at_utc"]) <= finished
                         for row in closed))
    return (run_digest, _sha(raw), _sha(raw_alerts)), critical


def _restore(state_env: Mapping[str, str], scratch: Path):
    with _stage("restore"):
        scope, ops, snapshots = _context(state_env, scratch)
    with _stage("pause"):
        _require(not os.path.lexists(ops / "PAUSE"))
    with _stage("holds"):
        holds = _holds(ops)
    with _stage("active"):
        current = strict_json(_read(ops / pipeline.ACTIVE))["current"]
        _require(type(current) is dict and re.fullmatch(r"[a-zA-Z0-9_.-]+", current["folder"])
                 and not current["folder"].startswith(".") and current["folder"] == current["bundle_id"].replace("+", "_"))
        stored = _read(ops / "bundles" / current["folder"] / "manifest.json")
        _require(_sha(stored) == current["manifest_sha256"])
        provenance = strict_json(stored)["provenance"]
    with _stage("inventory"):
        original, latest, retrieved, chain = _inventories(snapshots, provenance)
    with _stage("applied"):
        applied = _applied(ops, provenance, original, current)
    evidence, critical = _evidence(ops, current, chain, retrieved)
    return _Restore(scope, current, holds, latest, original, (applied, *evidence), critical)


def _incumbent(reader, signing_key, approved, floor, restored, scratch):
    _require(type(signing_key) is bytes and signing_key.strip())

    def pinned(name, limit):
        raw = reader(name, limit)
        digest = approved["announcement_sha256" if name == POINTER else "archive_sha256"]
        _require(type(raw) is bytes and len(raw) <= limit and _sha(raw) == digest)
        return raw

    pointer = fetch._pointer(pinned, signing_key, POINTER)
    _require(pointer["archive_sha256"] == approved["archive_sha256"]
             and pointer["manifest_sha256"] == restored.active["manifest_sha256"]
             and pointer["bundle_id"] == restored.active["bundle_id"])
    target = scratch / "predecessor"
    target.mkdir(mode=0o700, exist_ok=False)
    fetch._download(pinned, signing_key, POINTER, pointer, target, check_release=True)
    incumbent = load_bundle(target, pointer["manifest_sha256"])
    provenance = incumbent.manifest["provenance"]
    previous = strict_json(restored.signed_inventory)
    _require(incumbent.recipe == RECIPE and incumbent.trees_text and incumbent.open_requests is None
             and incumbent.legacy is None and incumbent.bundle_id == pointer["bundle_id"]
             and restored.active["model_version"] == incumbent.model_version
             and restored.active["recipe"] == incumbent.recipe and restored.active["data_cutoff"] == str(incumbent.data_cutoff)
             and all(provenance.get(k, False) is False for k in ("example_history", "invented_resident_preview"))
             and previous["content_hash"] == provenance["snapshot_content_hash"]
             and previous["snapshot_id"] == provenance["snapshot_id"])
    _source(previous)
    policy = incumbent.options["release_policy"]
    _require(policy["forecasts_released"] is True and policy["released_recipe"] == RECIPE
             and type(policy["limited_services"]) is dict
             and set(floor["limited_services"]) <= set(policy["limited_services"])
             and all(policy["horizon_notes"].get(str(h)) for h in floor["labelled_horizons"])
             and type(policy["longest_horizon_days"]) is int
             and policy["longest_horizon_days"] <= floor["longest_horizon_days"])
    predictor.check_floor(incumbent, floor)
    # Do not propagate any embedded evaluation summary into a recount.
    return replace(incumbent, evaluation={})


def _daily(incumbent, restored, scratch):
    inventory = strict_json(restored.inventory)
    previous = inventory["snapshot_id"]
    # Only the prior inventory is needed to establish resource continuity and
    # the row-loss check. Its historical file need not have been projected.
    fresh = snapshot.SnapshotStore(scratch / "snapshots")
    fresh.ensure()
    run = fresh.runs / previous
    run.mkdir(exist_ok=False)
    (run / "manifest.json").write_bytes(restored.inventory)
    fresh.latest_file.write_text(previous + "\n", encoding="ascii")
    started = datetime.now(timezone.utc).replace(microsecond=0)
    manifest = snapshot.take_snapshot(fresh, only=["new_system"], verified_daily=True, log=lambda _: None)
    _require(manifest["previous_snapshot_id"] == previous and manifest["snapshot_id"] > previous)
    source = cli._verified_daily_snapshot(fresh, manifest)
    now = datetime.now(timezone.utc)
    evidence = source.source_evidence
    published, received, cutoff = source_evidence.validate(evidence, source.snapshot_id, source.content_hash)
    source_evidence.require_resource(evidence, _source(manifest))
    _require(evidence["resource_id"] == _source(inventory)["resource_id"]
             and evidence["dataset_id"] == inventory["dataset"]["dataset_id"]
             and started <= source_evidence.utc(evidence["started_at_utc"]) <= received <= now
             and pd.Timestamp(cutoff) >= incumbent.data_cutoff
             and timedelta(0) <= now - published <= timedelta(hours=36))
    known = [s["name"] for s in incumbent.options["services"]]
    checks = quality.data_checks(source.new_system, source.data_end, known)
    age = (now - cutoff_to_utc(source.data_end)).total_seconds() / 3600
    _require(0 <= age <= 36 and checks["cases_last_7_days"] > 0)
    additions = max((checks.get("new_services") or {}).values(), default=0)
    missing = max(checks["missing_service_share"], checks["missing_neighborhood_share"])
    facts = {"source_stale": {"value": age, "count": 0},
             "new_categories": {"value": additions, "count": additions},
             "missing_fields": {"value": missing, "count": checks["cases_last_7_days"]}}
    _require(not any(a["severity"] == quality.CRITICAL for a in quality.evaluate_rules(facts)))
    policy = dict(incumbent.options["release_policy"])
    held = set(policy["limited_services"]) | restored.holds
    held.update(s["name"] for s in incumbent.options["services"] if s.get("held_back_by_policy"))
    policy["limited_services"] = dict.fromkeys(sorted(held))
    policy.pop("operator_edits", None)
    _, result = pipeline._build_and_check(
        OpsStore(scratch / "derived"), source, model_version=incumbent.model_version, trained=None,
        carry_from=incumbent, recipe=None, now_utc=pd.Timestamp(now).tz_localize(None), evaluation={}, policy=policy)
    checked = datetime.now(timezone.utc)
    proof = source_evidence.from_manifest(result.manifest, result.manifest_sha256, now_utc=checked)
    _require(proof.snapshot_id == source.snapshot_id and result.manifest["provenance"][source_evidence.FIELD] == evidence
             and timedelta(0) <= checked - proof.published_utc <= timedelta(hours=36)
             and timedelta(0) <= checked - cutoff_to_utc(source.data_end) <= timedelta(hours=36)
             and result.model_version == incumbent.model_version and result.recipe == incumbent.recipe
             and result.trees_text == incumbent.trees_text and result.manifest["trees"] == incumbent.manifest["trees"]
             and result.open_requests is None and result.evaluation == {})
    predictor.check_return_scope(incumbent, result, pending_holds=restored.holds)
    return result


def _suspended_origin(state_env, restored):
    """The one known offline Render observation cannot certify or stop an independent Pages host."""
    try:
        if restored.critical != {"service_unreachable"}:
            return False
        loaded = hosted._receipt(state_env)
        active = _read(Path(state_env["B311_OPS_STORE"]) / pipeline.MONITORING, 5 * 1024 * 1024)
        report = _monitor_metadata(active)
        probe = report["probe"]
        if (loaded["phase"] != "loaded" or loaded["checksum"] != restored.scope
                or report["trigger"] != "schedule" or probe.get("reachable") is not False
                or "bundle_id" in probe or type(probe.get("url")) is not str
                or report["alerts"]["open"]["service_unreachable"] != (quality.CRITICAL, report["run_id"])):
            return False
        scope = "|".join(("pages-only", "private-state-restore", str(loaded["release_id"]),
                          *map(str, loaded["head"]), RECEIPT_SHA256, probe["url"].rstrip("/")))
        return _sha(scope.encode("utf-8")) == STATIC_HANDOFF
    except (Exception, SystemExit):
        return False


def _checked(receipt, state_env, reader, signing_key, scratch, *, daily, pages=False):
    with _stage("approval"):
        approved, floor = _approval(receipt)
    with _stage("scratch"):
        scratch = Path(scratch)
        _plain(scratch, directory=True)
        _require(not any(scratch.iterdir()))
    restored = _restore(state_env, scratch)
    with _stage("predecessor"):
        prior = _incumbent(reader, signing_key, approved, floor, restored, scratch)
    with _stage("state_changed"):
        _require(_restore(state_env, scratch) == restored)
    if restored.critical and not (pages is True and _suspended_origin(state_env, restored)):
        raise RecountRefused("host_unreachable" if restored.critical == {"service_unreachable"} else "prior_critical")
    if daily:
        with _stage("daily"):
            work = scratch / "daily"
            work.mkdir(mode=0o700, exist_ok=False)
            result = _daily(prior, restored, work)
    else:
        with _stage("holds"):
            predictor.check_return_scope(prior, prior, pending_holds=restored.holds)
            result = prior
    with _stage("state_changed"):
        _require(_approval(receipt) == (approved, floor) and _restore(state_env, scratch) == restored)
    return result


def verified_predecessor(*, receipt: bytes, state_env: Mapping[str, str], reader: fetch.Reader,
                         signing_key: bytes, scratch: Path) -> Bundle:
    """Private manual-path input. The renderer must also enforce its 36-hour freshness budget."""
    return _checked(receipt, state_env, reader, signing_key, scratch, daily=False)


def recount(*, receipt: bytes, state_env: Mapping[str, str], reader: fetch.Reader,
            signing_key: bytes, scratch: Path) -> Bundle:
    """Recount the authenticated incumbent on one official, newly verified daily projection."""
    return _checked(receipt, state_env, reader, signing_key, scratch, daily=True)


def for_static_reader(*, receipt, state_env, reader, signing_key, scratch, daily):
    """Static decisions only. This entry point cannot activate a model or rearm a monitor."""
    _require(type(daily) is bool)
    return _checked(receipt, state_env, reader, signing_key, scratch, daily=daily, pages=True)
