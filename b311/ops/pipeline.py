"""The scheduled jobs: daily refresh, weekly quality report, candidate training.

Each job takes a snapshot of the City's data that has already been
downloaded and verified (``b311.snapshot``), and a store that holds
everything remembered between runs (``b311.ops.store``). Jobs are safe to
run twice: a snapshot is applied once, a case is forecast once, a file of
forecasts is written once.

Daily refresh, in order
-----------------------
1. Fold the snapshot into the case registry (new cases, closures,
   reopenings, corrections, disappearances).
2. Where possible, forecast newly seen cases with the writer's last
   selected bundle at opening. This model log cannot prove delivery.
3. Rebuild the daily state into a new bundle that keeps the trained parts
   of the model unchanged, run the release check, and update the local
   selection. Upload and observed activation are verified separately.
4. Score matured forecasts, run the data and drift checks, update the
   alerts and write the operator summary.

Nothing here downloads anything or talks to the web service, so the same
code runs in the scheduler, by hand and in the historical simulation.
``trigger`` records which of the three it was.
"""

from __future__ import annotations

import io
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from b311.bundle import Bundle, BundleError, load_bundle
from b311.clock import local_to_utc
from b311.ops import predictions as prediction_log
from b311.ops import promotion, quality, scoring, training_guard
from b311.ops.disclosure import safe_monitoring
from b311.ops.registry import reconcile
from b311.ops.store import OpsStore, Paused, iso
from b311.recipes import FittedModel
from b311.release import build_bundle
from b311.schema import NEW_SYSTEM
from b311.serving.predictor import Predictor, check_return_scope, release_check

ACTIVE = "bundles/ACTIVE.json"
HISTORY = "bundles/history.jsonl"
APPLIED = "registry/applied.json"
REGISTRY = "registry/cases.parquet"
MONITORING = "monitoring/latest.json"


@dataclass
class Snapshot:
    """A verified snapshot, reduced to what the jobs need."""

    snapshot_id: str
    content_hash: str
    retrieved_at_utc: pd.Timestamp
    cases: pd.DataFrame                    # normalised cases (new-system rows are used)
    checks_verified: bool = False
    source_evidence: Optional[dict] = None  # only fresh, verified daily observations

    @property
    def new_system(self) -> pd.DataFrame:
        return self.cases[self.cases["source_system"] == NEW_SYSTEM]

    @property
    def retrieved_local(self) -> pd.Timestamp:
        """Retrieval time on the Boston wall clock."""
        return _naive_utc(self.retrieved_at_utc).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)

    @property
    def data_end(self) -> pd.Timestamp:
        new = self.new_system
        return min(max(new["opened_at"].max(), new["closed_at"].max()), self.retrieved_local)


def _naive_utc(moment) -> pd.Timestamp:
    moment = pd.Timestamp(moment)
    return moment.tz_convert("UTC").tz_localize(None) if moment.tzinfo is not None else moment


# ---------------------------------------------------------------------------
# Bundles in service
# ---------------------------------------------------------------------------

def read_registry(store: OpsStore) -> Optional[pd.DataFrame]:
    path = store.path(REGISTRY)
    return pd.read_parquet(path) if path.exists() else None


def active_pointer(store: OpsStore) -> Dict[str, Any]:
    return store.read_json(ACTIVE, {"current": None, "previous": None})


def load_active(store: OpsStore) -> Optional[Bundle]:
    pointer = active_pointer(store)
    if not pointer.get("current"):
        return None
    return load_bundle(store.path("bundles", pointer["current"]["folder"]), pointer["current"]["manifest_sha256"])


def activate(store: OpsStore, folder: str, bundle: Bundle, now_utc: pd.Timestamp, reason: str) -> Dict[str, Any]:
    """Record local selection. The replaced bundle is kept for a policy-compatible return."""
    pointer = active_pointer(store)
    entry = {"folder": folder, "bundle_id": bundle.bundle_id, "model_version": bundle.model_version, "recipe": bundle.recipe,
             "manifest_sha256": bundle.manifest_sha256, "data_cutoff": str(bundle.data_cutoff), "activated_at_utc": iso(_naive_utc(now_utc).tz_localize("UTC")),
             "reason": reason}
    store.write_json(ACTIVE, {"current": entry, "previous": pointer.get("current")})
    store.append_line(HISTORY, entry)
    return entry


def _verify_return(store: OpsStore, target: Bundle) -> None:
    current = load_active(store)
    if current is None:
        raise BundleError("The current restrictions could not be verified")
    check_return_scope(current, target, pending_holds=operator_policy(store)["limited"])
    release_check(Predictor(target))


def rollback(store: OpsStore, now_utc: pd.Timestamp, reason: str) -> Dict[str, Any]:
    """Return to the bundle that was in service before the current one, after checking it still loads.

    The bundle that is left is recorded as withdrawn and is not kept as
    "previous": a second rollback must never lead back to it. Any earlier
    bundle can still be put in service by name with ``activate_by_id``.
    """
    pointer = active_pointer(store)
    previous = pointer.get("previous")
    if not previous:
        raise BundleError("there is no earlier bundle to return to")
    bundle = load_bundle(store.path("bundles", previous["folder"]), previous["manifest_sha256"])
    _verify_return(store, bundle)
    entry = {**previous, "activated_at_utc": iso(_naive_utc(now_utc).tz_localize("UTC")), "reason": f"rollback: {reason}",
             "withdrawn": (pointer.get("current") or {}).get("bundle_id")}
    store.write_json(ACTIVE, {"current": entry, "previous": None})
    store.append_line(HISTORY, entry)
    return entry


def activate_by_id(store: OpsStore, bundle_id: str, now_utc: pd.Timestamp, reason: str) -> Dict[str, Any]:
    """Put a bundle that was in service before back in service, by its id, after checking it."""
    matches = [e for e in store.read_lines(HISTORY) if e["bundle_id"] == bundle_id]
    if not matches:
        raise BundleError(f"no bundle with id {bundle_id!r} has ever been in service here")
    bundle = load_bundle(store.path("bundles", matches[-1]["folder"]), matches[-1]["manifest_sha256"])
    _verify_return(store, bundle)
    return activate(store, matches[-1]["folder"], bundle, _naive_utc(now_utc), reason)


def fallback_for_publication(store: OpsStore) -> Dict[str, Any]:
    """Which bundle a starting service may use when it cannot use the one in service.

    Returns ``{"folder", "bundle_id", "why"}``. The earlier bundle is
    offered only when it is the current one a day or more younger in its
    data and nothing else: the same model, the same recipe, the same
    things shown, an earlier data cutoff, and it still passes the release
    check. Every other earlier bundle was replaced for a reason, and a
    fallback must never undo a reason: an issue type that was held back
    since, a model that was replaced, a bundle that was withdrawn (a
    rollback keeps no "previous" at all) or one an operator stepped away
    from by name. In those cases the fallback is the current bundle
    itself, which still protects against a pointer that was lost.
    """
    pointer = active_pointer(store)
    current, previous = pointer.get("current"), pointer.get("previous")
    if not current:
        raise BundleError("no bundle is in service")
    same = {"folder": current["folder"], "bundle_id": current["bundle_id"]}
    if not previous:
        return {**same, "why": "no earlier bundle is kept"}
    try:
        now_in_service = load_bundle(store.path("bundles", current["folder"]), current["manifest_sha256"])
        before = load_bundle(store.path("bundles", previous["folder"]), previous["manifest_sha256"])
        if (before.model_version, before.recipe) != (now_in_service.model_version, now_in_service.recipe):
            return {**same, "why": "the earlier bundle is another model"}
        if _what_is_shown(before.options.get("release_policy")) != _what_is_shown(now_in_service.options.get("release_policy")):
            return {**same, "why": "the earlier bundle shows other things"}
        if not pd.Timestamp(before.data_cutoff) < pd.Timestamp(now_in_service.data_cutoff):
            return {**same, "why": "the earlier bundle is not an earlier state of the same data"}
        release_check(Predictor(before))
    except Exception as exc:  # noqa: BLE001 - an earlier bundle that cannot be read or checked is simply not offered
        return {**same, "why": f"the earlier bundle cannot be used ({type(exc).__name__})"}
    return {"folder": previous["folder"], "bundle_id": previous["bundle_id"], "why": "the daily state before the one in service"}


def bundle_live_at(store: OpsStore, moment_utc: pd.Timestamp) -> Optional[Dict[str, Any]]:
    """The writer's intended bundle at a moment. Upload and serving may have diverged."""
    live = None
    for entry in store.read_lines(HISTORY):
        if pd.Timestamp(entry["activated_at_utc"]).tz_localize(None) <= moment_utc:
            live = entry
        else:
            break
    return live


def _build_and_check(store: OpsStore, snapshot: Snapshot, *, model_version: str, trained: Optional[FittedModel], carry_from: Optional[Bundle],
                     recipe: Optional[str], now_utc: pd.Timestamp, evaluation: Optional[Dict[str, Any]] = None, area: str = "bundles",
                     policy: Optional[Dict[str, Any]] = None) -> tuple:
    """Build a bundle into the store under a temporary name, verify it, then give it its final name."""
    parent = store.path(area)
    if parent.is_symlink() or not parent.resolve().is_relative_to(store.root.resolve()):
        raise BundleError("Invalid staging location")
    parent.mkdir(parents=True, exist_ok=True)
    # The old timestamp alone could collide with files left by another job.
    with tempfile.TemporaryDirectory(dir=parent, prefix=f".staging-{pd.Timestamp(now_utc):%Y%m%dT%H%M%S}-") as work:
        staging = Path(work) / "bundle"
        provenance = {"snapshot_id": snapshot.snapshot_id, "snapshot_content_hash": snapshot.content_hash}
        if snapshot.source_evidence is not None:
            from b311.dataset import mappings_hash, records_hash
            from b311.ops import source_evidence
            _, received, _ = source_evidence.validate(snapshot.source_evidence, snapshot.snapshot_id, snapshot.content_hash)
            source_evidence.check_events(snapshot.source_evidence, snapshot.cases)
            reading = snapshot.source_evidence["clock"]
            if (snapshot.checks_verified is not True or _naive_utc(received) != _naive_utc(snapshot.retrieved_at_utc)
                    or not snapshot.cases["source_system"].eq(NEW_SYSTEM).fillna(False).all()
                    or snapshot.source_evidence["mappings_hash"] != mappings_hash()
                    or snapshot.source_evidence["records_hash"] != records_hash(snapshot.cases, clock_reading=reading)
                    or snapshot.source_evidence["newest_event_boston_time"] != str(snapshot.data_end)):
                raise BundleError("The source receipt does not match this snapshot")
            provenance[source_evidence.FIELD] = snapshot.source_evidence.copy()
        if trained is not None and trained.trees is not None and carry_from is None:
            provenance["trained_as_of"] = str(release_cutoff(snapshot))
        build_bundle(snapshot.cases, staging, model_version=model_version, recipe=recipe, trained=trained, carry_from=carry_from,
                     evaluation=evaluation, retrieved_at=snapshot.retrieved_local, provenance=provenance,
                     created_at_utc=iso(pd.Timestamp(now_utc).tz_localize("UTC")), policy=policy)
        bundle = load_bundle(staging)
        if snapshot.source_evidence is not None:
            source_evidence.from_manifest(bundle.manifest, bundle.manifest_sha256, now_utc=_naive_utc(now_utc).tz_localize("UTC"))
        release_check(Predictor(bundle))
        folder = bundle.bundle_id.replace("+", "_")
        final = parent / folder
        if (not folder or Path(folder).name != folder or "/" in folder or "\\" in folder
                or final.is_symlink() or final.resolve().parent != parent.resolve()):
            raise BundleError("Invalid bundle destination")
        if not final.exists():
            staging.rename(final)
        # Identical reruns may reuse only the exact original manifest.
        return folder, load_bundle(final, bundle.manifest_sha256)



# ---------------------------------------------------------------------------
# What may be shown: the evaluation's decision plus the operator's own edits
# ---------------------------------------------------------------------------

OPERATOR_POLICY = "policy/operator.json"
POLICY_HISTORY = "policy/history.jsonl"


def operator_policy(store: OpsStore) -> Dict[str, Dict[str, str]]:
    edits = store.read_json(OPERATOR_POLICY, None) or {}
    return {"limited": dict(edits.get("limited") or {}), "restored": dict(edits.get("restored") or {})}


def _edit_policy(store: OpsStore, kind: str, service: str, reason: str, by: str, now_utc: pd.Timestamp) -> Dict[str, Any]:
    if not reason.strip() or not by.strip():
        raise ValueError("a change to what residents are shown needs a reason and a name")
    edits = operator_policy(store)
    other = "restored" if kind == "limited" else "limited"
    edits[other].pop(service, None)
    edits[kind][service] = reason.strip()
    store.write_json(OPERATOR_POLICY, edits)
    record = {"at_utc": iso(pd.Timestamp(_naive_utc(now_utc)).tz_localize("UTC")), "change": kind, "service": service, "reason": reason.strip(), "by": by.strip()}
    store.append_line(POLICY_HISTORY, record)
    return record


def limit_service(store: OpsStore, service: str, *, reason: str, by: str, now_utc: pd.Timestamp) -> Dict[str, Any]:
    """Withhold the forecast for one issue type, starting with the next bundle."""
    return _edit_policy(store, "limited", service, reason, by, now_utc)


def restore_service(store: OpsStore, service: str, *, reason: str, by: str, now_utc: pd.Timestamp) -> Dict[str, Any]:
    """Give an issue type its forecast back, from the next bundle on. The support rule still applies."""
    return _edit_policy(store, "restored", service, reason, by, now_utc)


def _what_is_shown(policy: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The parts of a policy that change what a resident sees. Notes on where the policy came from are left out."""
    policy = policy or {}
    return {"forecasts_released": bool(policy.get("forecasts_released", True)), "released_recipe": policy.get("released_recipe"),
            "limited_services": dict(policy.get("limited_services") or {}), "longest_horizon_days": int(policy.get("longest_horizon_days") or 30),
            "horizon_notes": dict(policy.get("horizon_notes") or {})}


def merged_policy(store: OpsStore, base: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The evaluation's policy with the operator's edits applied on top.

    The operator can hold an issue type back (an alert said its forecasts
    are off) or restore one, each with a written reason. The operator
    cannot release forecasts the evaluation did not release.
    """
    edits = operator_policy(store)
    if base is None and not edits["limited"] and not edits["restored"]:
        return None
    policy = dict(base or {"forecasts_released": True, "released_recipe": None, "limited_services": {}, "longest_horizon_days": 30, "horizon_notes": {}, "basis": "operator"})
    by_evaluation = dict(policy.get("limited_services") or {})
    limited = dict(by_evaluation)
    limited.update(edits["limited"])
    for name in edits["restored"]:
        if name not in by_evaluation:            # what the evaluation held back stays held back until a new evaluation says otherwise
            limited.pop(name, None)
    policy["limited_services"] = limited
    policy["operator_edits"] = {"limited": sorted(edits["limited"]), "restored": sorted(edits["restored"])}
    return policy


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def bootstrap(store: OpsStore, snapshot: Snapshot, *, salt: bytes, now_utc: pd.Timestamp, model_version: str, recipe: Optional[str] = None,
              trained: Optional[FittedModel] = None, evaluation: Optional[Dict[str, Any]] = None, trigger: str = "manual",
              policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Start monitoring: register every case already published and put the first bundle in service.

    Cases already in the file get no forecast: no bundle was in service
    when they were opened, and pretending otherwise would be hindsight.
    """
    now_utc = _naive_utc(now_utc)
    with store.run("bootstrap", trigger, respect_pause=False) as run:
        if active_pointer(store).get("current"):
            raise RuntimeError("monitoring has already been started in this store")
        registry, events, _ = reconcile(None, snapshot.new_system, snapshot.snapshot_id, snapshot.retrieved_at_utc, salt)
        registry.to_parquet(store.path(REGISTRY), index=False)
        store.write_json(APPLIED, {"snapshots": [{"snapshot_id": snapshot.snapshot_id, "content_hash": snapshot.content_hash,
                                                 "retrieved_at_utc": str(_naive_utc(snapshot.retrieved_at_utc)),
                                                 "applied_at_utc": iso(pd.Timestamp(now_utc).tz_localize("UTC"))}]})
        folder, bundle = _build_and_check(store, snapshot, model_version=model_version, trained=trained, carry_from=None, recipe=recipe, now_utc=now_utc,
                                          evaluation=evaluation, policy=policy)
        entry = activate(store, folder, bundle, now_utc, "first bundle")
        run["steps"] += [{"step": "registry"}, {"step": "activate", "bundle_id": entry["bundle_id"]}]
        run["result"] = {"bundle_id": bundle.bundle_id}
        return {**run["result"], "cases_registered_without_forecast": events["new_cases"]}


def daily(store: OpsStore, snapshot: Snapshot, *, salt: bytes, now_utc: pd.Timestamp, trigger: str = "manual",
          service_probe: Optional[Callable[[], Dict[str, Any]]] = None, webhook_url: Optional[str] = None,
          policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The daily refresh. Returns the operator summary it wrote.

    ``policy`` is what may be shown (``release.apply_policy``). Given none,
    the new bundle keeps the policy of the bundle it continues.
    """
    now_utc = _naive_utc(now_utc)
    with store.run("daily_refresh", trigger) as run:
        champion = load_active(store)
        if champion is None:
            raise RuntimeError("monitoring has not been started: run bootstrap first")
        applied = store.read_json(APPLIED, {"snapshots": []})
        last = applied["snapshots"][-1] if applied["snapshots"] else {}
        already = last.get("content_hash") == snapshot.content_hash
        if not already and any(s["content_hash"] == snapshot.content_hash for s in applied["snapshots"]):
            raise ValueError("An older snapshot cannot replace a newer one")
        if not already and last.get("retrieved_at_utc") and _naive_utc(snapshot.retrieved_at_utc) <= _naive_utc(last["retrieved_at_utc"]):
            raise ValueError("A snapshot cannot move the observation clock backwards")
        retry_build = already and last.get("activation_pending") is True
        registry = read_registry(store)
        facts: Dict[str, Dict[str, Any]] = {}
        result: Dict[str, Any] = {"snapshot_id": snapshot.snapshot_id, "new_data": not already}
        # What may be shown can change without a new file: the operator held an issue type back, or lifted a hold. That must
        # reach the service now, not whenever the City next publishes. The bundle is then rebuilt from the file already applied.
        policy_changed = policy is not None and _what_is_shown(policy) != _what_is_shown(champion.options.get("release_policy"))
        result["what_may_be_shown_changed"] = bool(policy_changed)

        if already and not policy_changed:
            run["steps"].append({"step": "registry", "note": "this snapshot was applied before; nothing to do"})
        elif already:
            run["steps"].append({"step": "registry", "note": "this snapshot was applied before; only what may be shown has changed"})
        else:
            # 1. registry
            registry, events, new_rows = reconcile(registry, snapshot.new_system, snapshot.snapshot_id, snapshot.retrieved_at_utc, salt)
            run["steps"].append({"step": "registry"})
            result["registry"] = events

            # 2. Case-level model diagnostics under the writer's historical
            # choice. No statement about live delivery or the resident UI.
            opened_utc = local_to_utc(pd.to_datetime(new_rows["opened_at"])).dt.tz_localize(None) if len(new_rows) else pd.Series(dtype="datetime64[ns]")
            live = [bundle_live_at(store, moment) for moment in opened_utc]
            folders = pd.Series([entry["folder"] if entry else None for entry in live], dtype="object")
            pieces, skipped, no_longer_kept = [], int(folders.isna().sum()), 0
            for folder in folders.dropna().unique():
                if not store.path("bundles", folder).exists():
                    # Old bundles are pruned on a hosted machine. A case that turns up weeks late is counted, not forecast with another bundle.
                    no_longer_kept += int((folders == folder).sum())
                    continue
                entry = next(e for e in live if e and e["folder"] == folder)
                bundle = load_bundle(store.path("bundles", folder), entry["manifest_sha256"])
                rows = new_rows[(folders == folder).to_numpy()]
                pieces.append(prediction_log.forecast_cases(rows, bundle, kind_if_open=prediction_log.BEFORE_OUTCOME, snapshot_id=snapshot.snapshot_id,
                                                            seen_at_utc=snapshot.retrieved_at_utc, predicted_at_utc=now_utc, data_end=snapshot.data_end))
            stored = prediction_log.append(store, pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=prediction_log.COLUMNS), run["run_id"])
            stored["opened_before_any_bundle_was_in_service"] = skipped
            stored["opened_under_a_bundle_no_longer_kept"] = no_longer_kept
            run["steps"].append({"step": "forecasts", "skipped_before_start": skipped > 0,
                                 "missing_old_bundle": no_longer_kept > 0})
            result["forecasts"] = stored

            # Registry and the list of applied snapshots are saved only after the forecasts are safely stored.
            buffer = io.BytesIO()
            registry.to_parquet(buffer, index=False)
            store.write_bytes_atomic(REGISTRY, buffer.getvalue())
            applied["snapshots"].append({"snapshot_id": snapshot.snapshot_id, "content_hash": snapshot.content_hash,
                                         "applied_at_utc": iso(pd.Timestamp(now_utc).tz_localize("UTC")),
                                         "retrieved_at_utc": str(_naive_utc(snapshot.retrieved_at_utc)), "activation_pending": True})
            store.write_json(APPLIED, applied)

        # 3. new daily state, same model: for a new file, or when what may be shown has changed
        if not already or policy_changed or retry_build:
            try:
                folder, bundle = _build_and_check(store, snapshot, model_version=champion.model_version, trained=None, carry_from=champion, recipe=None, now_utc=now_utc,
                                                  policy=policy)
                if bundle.manifest_sha256 != champion.manifest_sha256:
                    entry = activate(store, folder, bundle, now_utc, "daily state refresh" if not already or retry_build else "what may be shown changed")
                    run["steps"].append({"step": "activate", **entry})
                result["bundle_id"] = bundle.bundle_id
                applied["snapshots"][-1]["activation_pending"] = False
                store.write_json(APPLIED, applied)
            except Exception as exc:  # noqa: BLE001 - a bundle that fails its check is never put in service
                facts["release_check_failed"] = {"value": 1, "count": 1, "detail": type(exc).__name__}
                run["steps"].append({"step": "activate", "failed": type(exc).__name__, "still_serving": champion.bundle_id})
                result["bundle_id"] = champion.bundle_id

        # 4. scores, checks, alerts, summary
        data_end = snapshot.data_end
        forecasts = prediction_log.read_all(store, verify=True)
        labelled = scoring.with_labels(forecasts, registry, data_end, observed_at_utc=snapshot.retrieved_at_utc)
        quality_now = scoring.quality_summary(labelled, data_end) if len(forecasts) else {"requests": 0, "answered": 0, "primary": {"cases": 0, "pending": 0, "primary_brier": None}}
        cohorts = scoring.scorecard(labelled.assign(opened_week=pd.to_datetime(labelled["opened_at"]).dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")),
                                    by=["opened_week", "kind"]) if len(forecasts) else pd.DataFrame()
        known_services = [s["name"] for s in champion.options["services"]]
        checks = quality.data_checks(snapshot.new_system, data_end, known_services)
        drift = quality.drift_checks(forecasts, data_end)
        first_snapshot = store.read_json(APPLIED, {"snapshots": [{}]})["snapshots"][0].get("snapshot_id")
        observed = scoring.observation_summary(registry, since=scoring.shift_boston(data_end, days=-28), exclude_snapshot=first_snapshot,
                                               observed_at_utc=snapshot.retrieved_at_utc)

        from b311.asof import cutoff_to_utc
        source_age = (now_utc.tz_localize("UTC") - cutoff_to_utc(data_end)).total_seconds() / 3600.0
        facts["source_stale"] = {"value": source_age, "count": 0, "detail": f"newest event {data_end}"}
        scored = quality_now["primary"]["cases"]
        if quality_now.get("largest_gap") is not None:
            facts["calibration_drifting"] = {"value": quality_now["largest_gap"], "count": scored}
        latest = (quality_now.get("weekly_calibration") or {}).get("latest") or {}
        if latest.get("gap") is not None:
            facts["calibration_off"] = {"value": abs(latest["gap"]), "count": latest["scored"]}
        if quality_now.get("services_over_limit"):
            worst = max(quality_now["services_over_limit"], key=lambda s: abs(s["gap"]))
            facts["service_off"] = {"value": abs(worst["gap"]), "count": worst["scored"], "detail": f"{len(quality_now['services_over_limit'])} service(s); largest gap: {worst['service']}"}
        if "forecast_stability_index" in drift and drift["days_in_reference_period"] >= 14:
            facts["forecast_drift"] = {"value": drift["forecast_stability_index"], "count": min(drift["forecasts_compared"].values())}
        if "share_answered_last_7_days" in drift:
            facts["coverage_drop"] = {"value": drift["share_answered_last_7_days"], "count": drift["requests_last_7_days"]}
        new_services = checks.get("new_services") or {}
        if new_services:
            facts["new_categories"] = {"value": max(new_services.values()), "count": max(new_services.values()), "detail": ", ".join(sorted(new_services)[:5])}
        missing = max(checks.get("missing_service_share") or 0.0, checks.get("missing_neighborhood_share") or 0.0)
        facts["missing_fields"] = {"value": missing, "count": checks["cases_last_7_days"]}
        if observed.get("cases"):
            closed_at = local_to_utc(registry["first_closure_at"])
            end = cutoff_to_utc(data_end)
            observed_by = pd.to_datetime(registry["first_closure_seen_at_utc"], utc=True)
            closed_recently = registry[closed_at.between(end - pd.Timedelta(days=28), end)
                                       & observed_by.ge(closed_at) & observed_by.le(_naive_utc(snapshot.retrieved_at_utc).tz_localize("UTC"))]
            if len(closed_recently):
                rewritten = float(((closed_recently["times_closure_changed"] > 0) | (closed_recently["times_reopened"] > 0)).mean())
                facts["outcomes_rewritten"] = {"value": rewritten, "count": int(len(closed_recently))}
        failed_before = [r for r in store.runs("daily_refresh", limit=3) if r["run_id"] != run["run_id"]][:1]
        if failed_before and failed_before[0]["status"] == "failed":
            facts["job_failed"] = {"value": 1, "count": 1, "detail": failed_before[0].get("error", "")}
        probe = None
        if service_probe is not None:
            probe = service_probe()
            if not probe.get("reachable", False):
                facts["service_unreachable"] = {"value": 1, "count": 1, "detail": str(probe.get("error", ""))}
            elif probe.get("data_age_hours") is not None:
                # At this point the site still serves what the previous run published: about a day old. Much older means it stopped loading bundles.
                facts["service_behind"] = {"value": float(probe["data_age_hours"]), "count": 1, "detail": f"the site is serving {probe.get('bundle_id')}"}
            if probe.get("latency_band") is not None:
                facts["service_slow"] = {"band": probe["latency_band"]}
            elif probe.get("p95_ms") is not None:
                facts["service_slow"] = {"value": probe["p95_ms"], "count": int(probe.get("prediction_requests", 0))}
            if probe.get("error_band") is not None:
                facts["service_errors"] = {"band": probe["error_band"]}
            elif probe.get("error_share") is not None:
                facts["service_errors"] = {"value": probe["error_share"], "count": int(probe.get("api_requests", 0))}

        if probe and probe.get("degraded"):
            facts["release_check_failed"] = {"value": 1, "count": 1}
        assessed = quality.assessable_rules(facts)
        if quality_now.get("services_checked", 0) > 0:
            assessed.add("service_off")
        alerts = quality.update_alerts(store, quality.evaluate_rules(facts), run["run_id"], assessed=assessed)
        delivery = quality.deliver(store, alerts["raised"], webhook_url=webhook_url)
        pointer = active_pointer(store)
        serving = dict(pointer["current"])
        active = load_active(store)
        fitted = active.manifest.get("provenance", {}).get("trained_as_of") if active.trees_text else None
        if fitted:
            fit_hours = (now_utc.tz_localize("UTC") - cutoff_to_utc(fitted)).total_seconds() / 3600
            if fit_hours >= 0:
                serving.update(trained_as_of=str(fitted), model_age_days=fit_hours / 24)
        summary = {
            "generated_at_utc": iso(pd.Timestamp(now_utc).tz_localize("UTC")), "trigger": trigger, "run_id": run["run_id"],
            "source": {"snapshot_id": snapshot.snapshot_id, "retrieved_at_utc": str(snapshot.retrieved_at_utc), "newest_event_boston_time": str(data_end),
                       "age_hours": round(source_age, 1), **checks},
            "in_service": serving, "previous_bundle": pointer.get("previous"),
            "observation": observed, "quality_recent_window": quality_now, "cohorts": cohorts.to_dict("records") if len(cohorts) else [],
            "drift": drift, "service_probe": probe,
            "forecasts_stored": {"total": int(len(forecasts)), "by_kind": {str(k): int(v) for k, v in forecasts["kind"].value_counts().items()} if len(forecasts) else {}},
            "alerts": {"open": alerts["open"], "raised_this_run": [a["id"] for a in alerts["raised"]], "cleared_this_run": [a["id"] for a in alerts["cleared"]],
                       "delivery": {"sent": delivery["sent"], "webhook_configured": delivery["webhook_configured"]}},
            # The run that writes this summary is still going while it writes, so it is named as such instead of "running".
            "jobs": [dict({k: r.get(k) for k in ("job", "run_id", "trigger", "status", "started_at_utc", "seconds", "error")},
                          **({"status": "this run (wrote this summary)"} if r["run_id"] == run["run_id"] else {})) for r in store.runs(limit=15)],
            "paused": store.paused(),
        }
        safe = safe_monitoring(summary)
        store.write_json(MONITORING, safe)
        store.append_line("monitoring/history.jsonl", {"generated_at_utc": safe["generated_at_utc"], "snapshot_id": safe["source"]["snapshot_id"],
                                                       "trigger": safe["trigger"], "source_age_hours": safe["source"]["age_hours"],
                                                       "primary": safe["quality_recent_window"]["primary"],
                                                       "open_alerts": [a["id"] for a in safe["alerts"]["open"]]})
        result["alerts_open"] = [a["id"] for a in alerts["open"]]
        result["critical_alerts"] = [a["id"] for a in alerts["open"] if a["severity"] == quality.CRITICAL]
        run["result"] = {key: result[key] for key in ("new_data", "what_may_be_shown_changed", "alerts_open", "critical_alerts")}
        return summary


def record_rejected_refresh(store: OpsStore, error: str, now_utc: pd.Timestamp, trigger: str = "manual", webhook_url: Optional[str] = None) -> Dict[str, Any]:
    """A download failed validation. Nothing is changed; the failure is recorded and an alert goes out."""
    with store.run("daily_refresh", trigger) as run:
        run["status"] = "failed"; run["error"] = "refresh rejected"
        alerts = quality.update_alerts(store, quality.evaluate_rules({"refresh_rejected": {"value": 1, "count": 1, "detail": error}})
                                       + [a for a in store.read_json("alerts/open.json", []) if a["id"] != "refresh_rejected"], run["run_id"])
        delivery = quality.deliver(store, alerts["raised"], webhook_url=webhook_url)
        pointer = active_pointer(store)
        return {"still_serving": (pointer.get("current") or {}).get("bundle_id"), "alerts_raised": [a["id"] for a in alerts["raised"]], "sent": delivery["sent"]}


# ---------------------------------------------------------------------------
# Candidates: train, compare, wait for approval
# ---------------------------------------------------------------------------

MIN_WINDOW_REQUESTS = 3000          # P2
TOLERANCE_VS_CHAMPION = 0.01        # P3
CALIBRATION_LIMIT = 0.05            # P4
SERVICE_LIMIT = 0.10                # P5


def replay_forecasts(snapshot: Snapshot, window_cases: pd.DataFrame, *, trained: Optional[FittedModel], recipe: Optional[str], scratch: Path,
                     with_curves: bool = False, ignore_support: bool = False) -> pd.DataFrame:
    """Reconstruct historical features under the assumed publication clock.

    One bundle is built per assumed data cutoff from a later snapshot.
    This is an approximation, never proof of observed availability.
    """
    from b311.features import information_cutoff
    cutoffs = information_cutoff(pd.to_datetime(window_cases["opened_at"]))
    pieces = []
    for cutoff, rows in window_cases.groupby(cutoffs.to_numpy()):
        folder = scratch / f"asof-{pd.Timestamp(cutoff):%Y%m%dT%H%M}"
        build_bundle(snapshot.cases, folder, model_version="replay", recipe=recipe, trained=trained, as_of_time=pd.Timestamp(cutoff))
        predictor = Predictor(load_bundle(folder))
        table = predictor.forecast(pd.DataFrame({"service": rows["service"].to_numpy(), "neighborhood": rows["neighborhood"].to_numpy(),
                                                 "opened_at": pd.to_datetime(rows["opened_at"]).to_numpy()}), with_curves=with_curves, ignore_support=ignore_support)
        table.insert(0, "match_key", rows["match_key"].to_numpy())
        table["data_cutoff"] = pd.Timestamp(cutoff)
        pieces.append(table)
        shutil.rmtree(folder, ignore_errors=True)
    return pd.concat(pieces, ignore_index=True)


def _window_metrics(frame: pd.DataFrame, labels: pd.DataFrame) -> Dict[str, Any]:
    """Primary metric, calibration and per-service gaps of one model's forecasts on the comparison cases."""
    merged = promotion.paired(frame, labels)
    primary = scoring.primary_metric(merged)
    card = scoring.scorecard(merged, by=[], horizons=(1, 3, 7))
    per_service = scoring.scorecard(merged, by=["service"], horizons=(7,))
    per_service = per_service[per_service["scored"] >= scoring.SERVICE_MIN_CASES]
    return {"cases": primary["cases"], "primary_brier": primary["primary_brier"],
            "gaps": {int(r["horizon_days"]): float(r["gap"]) for _, r in card.iterrows() if "gap" in r and not pd.isna(r.get("gap"))},
            "largest_gap": float(card["gap"].abs().max()) if "gap" in card and card["gap"].notna().any() else None,
            "services_over_limit": sorted(str(r["service"]) for _, r in per_service.iterrows() if abs(r["gap"]) > SERVICE_LIMIT),
            "could_not_forecast": 0}


def train_candidate(store: OpsStore, snapshot: Snapshot, *, name: str, recipe: str, now_utc: pd.Timestamp, trigger: str = "manual",
                    fit: Optional[Callable[[str, pd.DataFrame, pd.Timestamp], tuple]] = None, data_checks_passed: bool = True,
                    policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rehearse a challenger comparison in a bound synthetic store.

    A historical selection can span multiple bundles. This rehearses the
    comparison and recovery logic only. It cannot establish operational
    superiority or authorize a deployment.
    """
    training_guard.require_training(store, snapshot)
    from b311.training import fit_recipe
    from b311.features import information_cutoff
    promotion.candidate_name(name)
    now_utc = _naive_utc(now_utc)
    fit = fit or (lambda recipe_name, cases, cutoff: fit_recipe(recipe_name, cases, cutoff))
    with store.run("candidate_training", trigger) as run:
        if store.path("candidates", name).exists():
            raise RuntimeError("Candidate name already exists. Keep the original review and select a new name.")
        champion = load_active(store)
        if champion is None:
            raise RuntimeError("monitoring has not been started")
        registry = read_registry(store)
        data_end = snapshot.data_end
        labelled = scoring.with_labels(prediction_log.read_all(store, verify=True), registry, data_end,
                                       observed_at_utc=snapshot.retrieved_at_utc)
        window = scoring.recent_window(labelled, data_end)
        window = window[(window["status"] == scoring.SUPPORTED) & window["kind"].isin(scoring.MONITORED)]
        complete = window[promotion.LABEL].notna().all(axis=1)
        if not complete.all():
            raise promotion.IncompleteComparison("The comparison window contains unverified outcomes")
        if window["match_key"].duplicated().any():
            raise promotion.IncompleteComparison("A filing occurs more than once in the logged comparison window")
        window_start = scoring.shift_boston(data_end, days=-scoring.WINDOW_OLDEST_DAYS)
        train_cutoff = information_cutoff(pd.Series([window_start])).iloc[0]
        report: Dict[str, Any] = {"name": name, "recipe": recipe, "champion": {"bundle_id": champion.bundle_id, "model_version": champion.model_version,
                                  "recipe": champion.recipe, "manifest_sha256": champion.manifest_sha256},
                                  "created_at_utc": iso(pd.Timestamp(now_utc).tz_localize("UTC")), "trigger": trigger, "snapshot_id": snapshot.snapshot_id,
                                  "snapshot_content_hash": snapshot.content_hash, "inputs_version": prediction_log.inputs_version(),
                                  "window": {"from": str(window_start), "to": str(scoring.shift_boston(data_end, days=-scoring.WINDOW_NEWEST_DAYS)),
                                             "training_cutoff": str(train_cutoff)},
                                  "requests_in_window": int(len(window))}
        folder = f"candidates/{name}"
        if len(window) < MIN_WINDOW_REQUESTS:
            report.update(status="not_trained", recommendation="wait",
                          reason=f"At least {MIN_WINDOW_REQUESTS:,} verified, answered requests are needed")
            store.write_json(f"{folder}/report.json", promotion.review_record(report))
            run["result"] = {"recommendation": "wait"}
            return report

        if data_checks_passed is not True or snapshot.checks_verified is not True:
            raise promotion.IncompleteComparison("Snapshot integrity evidence required before candidate training")
        # Keep the comparison separate from future training data, even for injected estimators.
        from b311.asof import as_of
        challenger_then, info_then = fit(recipe, as_of(snapshot.cases, train_cutoff), train_cutoff)
        cases_in_window = window[["match_key", "service", "neighborhood", "opened_at"]]
        labels = window[["match_key", "service", *promotion.LABEL]]
        with tempfile.TemporaryDirectory(dir=store.path("candidates")) as work:
            shadow = replay_forecasts(snapshot, cases_in_window, trained=challenger_then, recipe=None, scratch=Path(work))
            baseline = replay_forecasts(snapshot, cases_in_window, trained=None, recipe="service_curve_daily", scratch=Path(work))
        logged = window[["match_key", "service", "closed_within_1d", "closed_within_3d", "closed_within_7d"]]
        metrics = {"champion_as_logged": _window_metrics(logged, labels),
                   "challenger_replayed": _window_metrics(shadow, labels),
                   "simple_baseline_replayed": _window_metrics(baseline, labels)}
        champ, chall, base = (metrics[k] for k in ("champion_as_logged", "challenger_replayed", "simple_baseline_replayed"))

        # The bundle that would go into service: the same recipe fitted on everything known now.
        challenger_now, info_now = fit(recipe, snapshot.cases, release_cutoff(snapshot))
        bundle_checks_ok, bundle_error, candidate_id, candidate_manifest = True, None, None, None
        try:
            _, bundle = _build_and_check(store, snapshot, model_version=name, trained=challenger_now, carry_from=None, recipe=None, now_utc=now_utc,
                                         evaluation=champion.evaluation, area=folder,
                                         policy=policy if policy is not None else champion.options.get("release_policy"))
            candidate_id = bundle.bundle_id
            candidate_manifest = bundle.manifest_sha256
        except Exception as exc:  # noqa: BLE001
            bundle_checks_ok, bundle_error = False, f"Bundle or release policy check failed ({type(exc).__name__})"

        new_service_problems = [s for s in chall["services_over_limit"] if s not in champ["services_over_limit"]]
        gates = {
            "P1_data_checks_passed": bool(data_checks_passed),
            "P2_enough_requests": chall["cases"] >= MIN_WINDOW_REQUESTS,
            "P3_not_worse_than_champion_by_more_than_1pct": chall["primary_brier"] <= champ["primary_brier"] * (1 + TOLERANCE_VS_CHAMPION),
            "P3_not_worse_than_simple_baseline": chall["primary_brier"] <= base["primary_brier"] + 1e-12,
            "P4_calibration_within_0.05": chall["largest_gap"] is not None and chall["largest_gap"] <= CALIBRATION_LIMIT,
            "P5_no_new_service_over_0.10": not new_service_problems,
            "P6_bundle_passes_release_check": bundle_checks_ok,
        }
        same_recipe = recipe == champion.recipe
        report.update(
            status="awaiting_approval", metrics=metrics, gates=gates, candidate_bundle_id=candidate_id,
            candidate_manifest_sha256=candidate_manifest, bundle_error=bundle_error,
            training={"for_comparison": info_then, "for_release": info_now}, same_recipe_as_champion=same_recipe,
            recommendation="verify_budget" if all(gates.values()) and same_recipe else ("shadow_first" if all(gates.values()) else "reject"),
            notes=["This is a rehearsal. The recorded model log follows writer selections. Both alternatives use historical replays.",
                   "A change of recipe also needs eight weeks in shadow and a 2% gain before promotion (evaluation plan, section 7)."] if not same_recipe else
                  ["Rehearsal only. The model log follows writer selections and cannot establish which answers reached visitors."],
        )
        store.write_json(f"{folder}/report.json", promotion.review_record(report))
        run["result"] = {"recommendation": report["recommendation"], "gates": gates}
        return report


def release_cutoff(snapshot: Snapshot) -> pd.Timestamp:
    from b311.release import data_cutoff
    return data_cutoff(snapshot.cases, snapshot.retrieved_local)


def approve_promotion(store: OpsStore, name: str, *, approved_by: str, now_utc: pd.Timestamp, override_reason: Optional[str] = None,
                      post_check: Optional[Callable[[], bool]] = None, budget: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Promote only the candidate whose checks and serving measurements were reviewed."""
    training_guard.require_review(store)
    name = promotion.candidate_name(name)
    now_utc = _naive_utc(now_utc)
    with store.run("promotion", "manual") as run:
        report = store.read_json(f"candidates/{name}/report.json")
        champion = load_active(store)
        if champion is None or not approved_by.strip():
            raise RuntimeError("An approval needs an active champion and a name")
        promotion.verify_report(report, champion, name)
        if report.get("inputs_version") != prediction_log.inputs_version():
            raise RuntimeError("The forecasting inputs changed after review")
        # Resolve the exact artifact by the full recorded identity. Do not
        # choose the first directory found, including a failed staging build.
        folder = report["candidate_bundle_id"].replace("+", "_")
        if not folder or not folder.startswith(name + "_") or Path(folder).name != folder or "/" in folder or "\\" in folder:
            raise RuntimeError("Invalid candidate location")
        source = store.path("candidates", name, folder)
        if source.is_symlink() or not source.is_dir() or source.resolve().parent != store.path("candidates", name).resolve():
            raise RuntimeError("The reviewed candidate has no bundle at its expected location")
        manifest = report["candidate_manifest_sha256"]
        bundle = load_bundle(source, manifest)
        now_policy = merged_policy(store, champion.options.get("release_policy"))
        if (bundle.bundle_id != report["candidate_bundle_id"] or bundle.model_version != name or bundle.recipe != report["recipe"]
                or bundle.manifest["provenance"].get("snapshot_content_hash") != report["snapshot_content_hash"]
                or bundle.manifest["provenance"].get("snapshot_id") != report["snapshot_id"]
                or _what_is_shown(bundle.options.get("release_policy")) != _what_is_shown(now_policy)):
            raise RuntimeError("The bundle, snapshot or release policy changed after review")
        if bundle.data_cutoff < champion.data_cutoff:
            raise RuntimeError("The candidate is older than the active publication")
        from b311.asof import cutoff_to_utc
        from b311.serving.predictor import STALE_AFTER_HOURS
        age = now_utc.tz_localize("UTC") - cutoff_to_utc(bundle.data_cutoff)
        if age < pd.Timedelta(0) or age > pd.Timedelta(hours=STALE_AFTER_HOURS):
            raise RuntimeError("Refresh and review the stale or future-dated candidate before activation")
        promotion.require_budget(budget, bundle)
        if not callable(post_check):
            raise RuntimeError("An independent post-activation check is required")
        release_check(Predictor(bundle))
        target = store.path("bundles", folder)
        if not target.exists():
            shutil.copytree(source, target)
        installed = load_bundle(target, manifest)
        if load_active(store).manifest_sha256 != champion.manifest_sha256:
            raise RuntimeError("The active model changed before activation")
        if _what_is_shown(merged_policy(store, champion.options.get("release_policy"))) != _what_is_shown(now_policy):
            raise RuntimeError("The release policy changed during installation")
        if store.paused():
            raise Paused("Candidate activation stopped by an operator pause")
        entry = activate(store, folder, installed, now_utc, f"promotion of {name}, approved by {approved_by}")
        outcome = {"activated": entry["bundle_id"], "approved_by": approved_by, "override_reason": override_reason, "rolled_back": False}
        try:
            live = load_active(store)
            if live is None or live.manifest_sha256 != manifest:
                raise BundleError("Unexpected artifact after activation")
            release_check(Predictor(live))
            if post_check() is not True or store.paused():
                raise BundleError("Smoke check failed")
        except Exception:
            back = rollback(store, now_utc, "the check after promotion failed")
            outcome.update(rolled_back=True, serving=back["bundle_id"])
        report.update(status="rolled_back" if outcome["rolled_back"] else "promoted", needs_budget_check=False,
                      decision={**outcome, "at_utc": iso(pd.Timestamp(now_utc).tz_localize("UTC"))})
        store.write_json(f"candidates/{name}/report.json", report)
        run["result"] = {"activated": entry["bundle_id"], "rolled_back": outcome["rolled_back"]}
        return outcome


def decline_promotion(store: OpsStore, name: str, *, declined_by: str, reason: str, now_utc: pd.Timestamp) -> Dict[str, Any]:
    promotion.candidate_name(name)
    report = store.read_json(f"candidates/{name}/report.json")
    if not report or report.get("status") != "awaiting_approval" or not declined_by.strip() or not reason.strip():
        raise RuntimeError("Declining requires an undecided candidate, reviewer and reason")
    report.update(status="declined", decision={"declined_by": declined_by, "reason": reason, "at_utc": iso(pd.Timestamp(_naive_utc(now_utc)).tz_localize("UTC"))})
    store.write_json(f"candidates/{name}/report.json", report)
    return report["decision"]
