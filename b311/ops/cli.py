"""Operator commands for the monitoring loop.

    python -m b311.ops start --recipe service_curve_daily     begin monitoring: first bundle, case registry
    python -m b311.ops daily --publish <folder>               refresh, reconcile, forecast, rebuild, check, alert
    python -m b311.ops weekly-report                          quality report on matured forecasts
    python -m b311.ops train-candidate --name v2 --recipe R   train a challenger and compare (promotes nothing)
    python -m b311.ops approve --name v2 --by "Your Name" --budget <receipt>
    python -m b311.ops decline --name v2 --by "Your Name" --reason "..."
    python -m b311.ops rollback --reason "..."                return to the previous bundle
    python -m b311.ops activate --bundle-id ID --reason "..." put a named earlier bundle back in service
    python -m b311.ops pause --reason "..." / resume          stop and restart the scheduled jobs
    python -m b311.ops test-alert                             send a clearly labelled test alert
    python -m b311.ops status                                 what is in service, open alerts, recent runs

Settings come from the environment. Secrets are never passed on the
command line or written to the store.

B311_OPS_STORE      folder holding the loop's state (default data/ops)
B311_SNAPSHOT_STORE folder holding raw snapshots (default data/snapshots)
B311_MATCH_SALT     key for the case identifiers in the registry and the forecast log (secret)
B311_BUNDLE_KEY     key that signs published bundles (secret; needed with --publish)
B311_TRIGGER        "schedule" when a scheduler starts the job; anything started by hand is "manual"
B311_ALERT_WEBHOOK  optional address that receives alerts (secret)
B311_SERVICE_URL    public address of the web service, for the health probe
B311_ADMIN_TOKEN    lets the probe read the service's own counters (secret)

Exit status: 0 fine, 2 the job ran and a critical alert is open, 3 paused, 1 the job failed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from b311 import holdout
from b311.config import FINAL_HOLDOUT_START
from b311.dataset import build_cases, mappings_hash, records_hash
from b311.ops.disclosure import safe_monitoring, safe_weekly_report
from b311.ops import pipeline, predictions as prediction_log, quality, scoring
from b311.ops.publish import FALLBACK, publish, remember_publication
from b311.ops.store import OpsStore, Paused
from b311.recipes import RECIPES
from b311.release import data_cutoff
from b311.snapshot import DEFAULT_STORE, PROJECT_ROOT, SnapshotError, SnapshotStore, take_snapshot, verify_snapshot
from b311.training import fit_recipe

DEFAULT_OPS = PROJECT_ROOT / "data" / "ops"


def ops_store() -> OpsStore:
    return OpsStore(Path(os.environ.get("B311_OPS_STORE") or DEFAULT_OPS))


def snapshot_store() -> SnapshotStore:
    return SnapshotStore(Path(os.environ.get("B311_SNAPSHOT_STORE") or DEFAULT_STORE))


def trigger() -> str:
    return "schedule" if os.environ.get("B311_TRIGGER") == "schedule" else "manual"


def salt(store: OpsStore) -> bytes:
    # From B311_MATCH_SALT if set. Otherwise a key kept beside the store, for a private store on one machine.
    from b311.ops.registry import load_or_create_salt
    return load_or_create_salt(store.path("match_salt"))


def shown_policy(store: OpsStore) -> Optional[Dict[str, Any]]:
    """What residents may be shown: the finished final evaluation's decision, with the operator's edits on top."""
    try:
        base = holdout.release_policy()
    except holdout.HoldoutLocked:
        base = None                      # no finished evaluation: only possible on data that end before the reserved period
    return pipeline.merged_policy(store, base)


def evaluation_for_the_page(policy: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The accuracy section of the methodology page, built from the final evaluation's own report."""
    from b311.release import evaluation_summary
    folder = holdout.UNLOCK_LOG.parent
    if not holdout.is_unlocked() or not (folder / "summary.json").exists():
        return None
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return evaluation_summary(report, pd.read_csv(folder / "by_horizon.csv"), policy)


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def load_snapshot(snapshots: SnapshotStore, snapshot_id: Optional[str], sources: Optional[List[str]]) -> pipeline.Snapshot:
    from b311.adapters.projected_snapshot import PROJECTION_VERSION
    from b311.raw_schema import NEW_SYSTEM_ARCHIVE_COLUMNS
    manifest = snapshots.load_manifest(snapshot_id)
    current = [r for r in manifest["resources"] if r["family"] == "new_system"]
    if (len(current) != 1 or current[0].get("projection_version") != PROJECTION_VERSION
            or current[0].get("schema", {}).get("needs_review") is not False
            or tuple(current[0].get("columns", ())) != tuple(NEW_SYSTEM_ARCHIVE_COLUMNS)):
        raise SnapshotError("Use a verified 22-column publication for operational builds")
    cases, report = build_cases(snapshots, manifest["snapshot_id"], sources=sources, log=lambda _m: None)
    # Every command that fits, forecasts or scores gets its data here, so this is where the reserved period is protected.
    holdout.require_unlocked(data_cutoff(cases), "python -m b311.ops", holdout.UNLOCK_LOG)
    retrieved = max(pd.Timestamp(r["retrieved_at_utc"]) for r in manifest["resources"] if r["family"] == "new_system").tz_localize(None)
    verified = (report.get("snapshot_content_hash") == manifest["content_hash"]
                and report.get("clock_checks_enforced") is True and report.get("mappings_hash") == mappings_hash()
                and report.get("records_hash") == records_hash(cases)
                and all(not item.get("schema", {}).get("needs_review") for item in manifest["resources"]))
    if not verified:
        raise SnapshotError("The normalized build, clock or schema evidence is incomplete")
    return pipeline.Snapshot(manifest["snapshot_id"], manifest["content_hash"], retrieved, cases, checks_verified=True)


def probe(url: str, token: Optional[str], patience_seconds: float = 240.0, fetch=None, sleep=time.sleep, clock=time.monotonic) -> Dict[str, Any]:
    """Look at the public service from outside: is it up, and what do its own counters say?

    A free host puts the service to sleep when nobody uses it and needs
    about a minute to wake it. So one unanswered call is not a finding.
    The probe keeps asking for up to ``patience_seconds`` and reports the
    service as unreachable only if it never becomes ready in that time.
    """
    def get(path: str, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        request = urllib.request.Request(f"{url.rstrip('/')}{path}", headers={"User-Agent": "b311-ops", **(headers or {})})
        with urllib.request.urlopen(request, timeout=45) as response:  # noqa: S310
            return json.loads(response.read().decode("utf-8"))
    fetch = fetch or get
    out: Dict[str, Any] = {"reachable": False}
    started = clock()
    while True:
        try:
            ready = fetch("/readyz")
            problem = None if ready.get("status") == "ready" else f"the service answered but is not ready ({ready.get('status')})"
        except Exception as exc:  # noqa: BLE001 - asleep, starting, or down: all look the same from outside
            problem = type(exc).__name__
        if problem is None:
            break
        if clock() - started >= patience_seconds:
            out["error"] = f"not ready after {patience_seconds:.0f} seconds. Last answer: {problem}"[:300]
            return out
        sleep(10)
    out.update(reachable=True, bundle_id=ready.get("bundle_id"), data_age_hours=ready.get("data_age_hours"), seconds_until_ready=round(clock() - started, 1))
    flags = ("answering_from_fallback", "refresh_failed", "rolled_back")
    out["active_publication"] = all(ready.get(field) is False for field in flags)
    out["degraded"] = any(ready.get(field) is True for field in flags)
    try:
        if token:
            counters = fetch("/admin/metrics", {"X-Admin-Token": token})
            requests = counters.get("requests", {})
            api = {k: v for k, v in requests.items() if k.startswith("/api/")}
            total = sum(api.values()); errors = sum(v for k, v in api.items() if k.rsplit(" ", 1)[-1].startswith("5"))
            out.update(uptime_seconds=counters.get("uptime_seconds"), api_requests=total, error_share=(errors / total) if total else None,
                       prediction_requests=sum(v for k, v in api.items() if k.startswith("/api/v1/predictions")),
                       p50_ms=counters.get("prediction_latency_ms_upper_bound", {}).get("p50"), p95_ms=counters.get("prediction_latency_ms_upper_bound", {}).get("p95"),
                       counters=counters.get("counters", {}))
    except Exception as exc:  # noqa: BLE001 - an unreachable service is a finding, not a crash
        out["error"] = type(exc).__name__
    return out


def do_publish(store: OpsStore, folder: Path) -> Dict[str, Any]:
    """Write what the service downloads: the bundle in service, and the one to fall back on.

    The fallback is written first. A folder the service reads directly
    then never holds a new current pointer beside an old fallback that
    names a bundle no longer meant to be offered.
    """
    key = os.environ.get("B311_BUNDLE_KEY", "").encode("utf-8")
    if not key:
        raise SystemExit("B311_BUNDLE_KEY is not set: a bundle cannot be published without a signature")
    current = pipeline.active_pointer(store)["current"]
    fallback = pipeline.fallback_for_publication(store)
    publish(store.path("bundles", fallback["folder"]), folder, key, pointer_name=FALLBACK)
    summary = store.read_json(pipeline.MONITORING)
    pointer = publish(store.path("bundles", current["folder"]), folder, key, monitoring=safe_monitoring(summary) if summary else None)
    remember_publication(store, folder, key)
    print(f"fallback for a service that cannot use it: {fallback['bundle_id']} ({fallback['why']})")
    return pointer


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_start(args) -> int:
    store, snapshots = ops_store(), snapshot_store()
    policy = shown_policy(store)
    if policy and policy.get("released_recipe") and policy["released_recipe"] != args.recipe:
        raise SystemExit(f"The final evaluation released the recipe {policy['released_recipe']!r}. Starting the service with {args.recipe!r} would show "
                         "residents a model that was never evaluated. Use --recipe " + policy["released_recipe"] + ".")
    if policy and not policy.get("forecasts_released", True):
        print("The final evaluation released no forecast. The service will show counts of recent cases only.")
    needs_legacy = RECIPES[args.recipe].needs_legacy
    snapshot = load_snapshot(snapshots, args.snapshot, None if needs_legacy else ["new_system"])
    trained, provenance = None, {}
    if needs_legacy:
        trained, info = fit_recipe(args.recipe, snapshot.cases, data_cutoff(snapshot.cases, snapshot.retrieved_local))
        provenance = info
    evaluation = json.loads(Path(args.evaluation).read_text(encoding="utf-8")) if args.evaluation else evaluation_for_the_page(policy)
    out = pipeline.bootstrap(store, snapshot, salt=salt(store), now_utc=now_utc(), model_version=args.model_version or f"{args.recipe}-1", recipe=args.recipe,
                             trained=trained, evaluation=evaluation, trigger=trigger(), policy=policy)
    print("Initial bundle verified")
    if args.publish:
        do_publish(store, Path(args.publish))
        print("Initial bundle published")
    return 0


def cmd_daily(args) -> int:
    store, snapshots = ops_store(), snapshot_store()
    webhook = os.environ.get("B311_ALERT_WEBHOOK") or None
    if store.paused():
        print("Paused by the operator")
        try:
            with store.run("daily_refresh", trigger()):
                pass
        except Paused:
            pass
        return 3
    snapshot_id = args.snapshot
    if not args.skip_refresh and snapshot_id is None:
        try:
            manifest = take_snapshot(snapshots, only=["new_system"], log=lambda _message: None)
            snapshot_id = manifest["snapshot_id"]
        except SnapshotError as exc:
            out = pipeline.record_rejected_refresh(store, str(exc)[:500], now_utc(), trigger=trigger(), webhook_url=webhook)
            reason = "catalog could not be read" if "catalog could not be read" in str(exc) else "source checks failed"
            print(json.dumps({"refresh_rejected": reason, "alerts_raised": out["alerts_raised"]}, indent=1))
            # The City's file was refused, not the bundle in service. Publishing that bundle again changes nothing on a release
            # that is whole and repairs one that is not, so a service without a bundle does not have to wait for the City.
            if args.publish and pipeline.active_pointer(store).get("current"):
                print(f"published {do_publish(store, Path(args.publish))['bundle_id']}, which stays in service")
            return 2
    try:
        snapshot = load_snapshot(snapshots, snapshot_id, ["new_system"])
    except (SnapshotError, ValueError, OSError):
        pipeline.record_rejected_refresh(store, "Publication checks failed", now_utc(), trigger=trigger(), webhook_url=webhook)
        if args.publish and pipeline.active_pointer(store).get("current"):
            do_publish(store, Path(args.publish))
        print("The input was refused. The previous bundle stays in service.")
        return 2
    url = os.environ.get("B311_SERVICE_URL")
    summary = pipeline.daily(store, snapshot, salt=salt(store), now_utc=now_utc(), trigger=trigger(), webhook_url=webhook,
                             service_probe=(lambda: probe(url, os.environ.get("B311_ADMIN_TOKEN"))) if url else None, policy=shown_policy(store))
    if args.publish:
        pointer = do_publish(store, Path(args.publish))
        print(f"published {pointer['bundle_id']}")
    summary = safe_monitoring(summary)
    critical = [a["id"] for a in summary["alerts"]["open"] if a["severity"] == quality.CRITICAL]
    print(json.dumps({"snapshot": summary["source"]["snapshot_id"], "source_age_hours": summary["source"]["age_hours"], "in_service": (summary["in_service"] or {}).get("bundle_id"),
                      "forecasts_stored": summary["forecasts_stored"], "recent_window": summary["quality_recent_window"].get("primary"),
                      "open_alerts": [a["id"] for a in summary["alerts"]["open"]], "critical": critical}, indent=1, default=str))
    return 2 if critical else 0


def weekly_report(store: OpsStore, data_end: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """The dashboard and both weekly formats must agree, including on withholding."""
    registry = pipeline.read_registry(store)
    forecasts = prediction_log.read_all(store, verify=True)
    source = safe_monitoring(store.read_json(pipeline.MONITORING, {}))["source"]
    if data_end is None:
        if not source.get("newest_event_boston_time"):
            raise ValueError("No verified observation cutoff is available")
        data_end = pd.Timestamp(source["newest_event_boston_time"])
    retrieved = source.get("retrieved_at_utc")
    observed = pd.Timestamp(retrieved) if retrieved and str(data_end) == source.get("newest_event_boston_time") else None
    labelled = scoring.with_labels(forecasts, registry, data_end, observed_at_utc=observed)
    first = store.read_json(pipeline.APPLIED, {}).get("snapshots") or [{}]
    report = safe_weekly_report({
        "generated_at_utc": str(now_utc()), "data_end_boston_time": str(data_end), "forecasts": len(forecasts),
        "recent_window": scoring.quality_summary(labelled, data_end),
        "observation": scoring.observation_summary(registry, since=scoring.shift_boston(data_end, days=-28),
                                                   exclude_snapshot=first[0].get("snapshot_id"), observed_at_utc=observed),
        "open_alerts": store.read_json("alerts/open.json", []),
    })
    name = f"reports/quality/{pd.Timestamp(data_end):%Y-%m-%d}"
    store.write_json(f"{name}.json", report)
    recent = report["recent_window"]
    lines = [f"# Weekly quality report through {pd.Timestamp(data_end):%d %B %Y}", "",
             "The comparison uses requests aged 7 to 35 days with all three outcomes known. "
             "The estimates describe recorded closures. Weekly, service and request-type breakdowns are withheld.", ""]
    if recent["state"] == "qualified":
        lines += [f"Mean Brier score in the range {recent['primary']['primary_brier']}. Lower is better.", "",
                  "| Horizon | Forecast minus observed | Ten-band calibration error | Brier score |",
                  "| --- | --- | --- | --- |"]
        for row in recent["by_horizon"]:
            lines.append(f"| {row['horizon_days']} days | {row['gap_band']} | {row['ece_band']} | {row['brier']} |")
    else:
        lines.append("Quality estimates withheld. Check label maturity, missing records and disclosure requirements.")
    for alert in report["open_alerts"]:
        lines.append(f"\n- **{alert['id']}** — {alert['action']}")
    store.write_bytes_atomic(f"{name}.md", ("\n".join(lines) + "\n").encode("utf-8"))
    return report


def cmd_weekly(args) -> int:
    store = ops_store()
    with store.run("weekly_report", trigger()) as run:
        report = weekly_report(store)
        run["result"] = {"forecasts": report["forecasts"], "primary": report["recent_window"].get("primary")}
    print(json.dumps({"forecasts": report["forecasts"], "recent_window_primary": report["recent_window"].get("primary"),
                      "open_alerts": [a["id"] for a in report["open_alerts"]]}, indent=1, default=str))
    return 0


def cmd_train(args) -> int:
    store, snapshots = ops_store(), snapshot_store()
    manifest = snapshots.load_manifest(args.snapshot)
    # Do not load a current or winter file and attempt to remove the protected cases afterwards.
    from b311.asof import cutoff_to_utc
    dates = [pd.to_datetime(row["retrieved_at_utc"], utc=True) for row in manifest["resources"]]
    if not dates or any(pd.isna(t) or t >= cutoff_to_utc(FINAL_HOLDOUT_START) for t in dates):
        raise SystemExit("Training requires a separately reviewed development-only input")
    if not verify_snapshot(snapshots, manifest["snapshot_id"])["ok"]:
        raise SnapshotError("Candidate source files do not match the approved snapshot")
    snapshot = load_snapshot(snapshots, manifest["snapshot_id"], None if RECIPES[args.recipe].needs_legacy else ["new_system"])
    if snapshot.data_end >= FINAL_HOLDOUT_START:
        raise SystemExit("Experimental retraining is locked outside the approved development window")
    report = pipeline.train_candidate(store, snapshot, name=args.name, recipe=args.recipe, now_utc=now_utc(), trigger=trigger(), policy=shown_policy(store))
    print(json.dumps({k: report.get(k) for k in ("recipe", "status", "recommendation", "gates")}, indent=1, default=str))
    print("Nothing was promoted. A passing comparison still requires budget evidence and owner approval.")
    return 0


def publish_if_asked(store: OpsStore, args) -> None:
    """After a command that changed which bundle is in service, publish it so that the web service picks it up."""
    if getattr(args, "publish", None):
        print(f"published {do_publish(store, Path(args.publish))['bundle_id']}")


def cmd_approve(args) -> int:
    store = ops_store()
    from b311.ops.publish import strict_json
    from b311.ops.promotion import candidate_name
    folder = store.path("candidates", candidate_name(args.name))
    receipt = Path(args.budget) if getattr(args, "budget", None) else folder / "budget.json"
    if not receipt.is_file() or receipt.is_symlink() or receipt.stat().st_size > 8192:
        raise SystemExit("Provide the measured serving budget for the exact reviewed bundle")
    out = pipeline.approve_promotion(store, args.name, approved_by=args.by, now_utc=now_utc(),
                                     override_reason=args.override_reason, budget=strict_json(receipt.read_bytes()))
    print(json.dumps({"rolled_back": out["rolled_back"]}))
    publish_if_asked(store, args)
    return 2 if out["rolled_back"] else 0


def cmd_decline(args) -> int:
    pipeline.decline_promotion(ops_store(), args.name, declined_by=args.by, reason=args.reason, now_utc=now_utc())
    print("Candidate declined")
    return 0


def cmd_rollback(args) -> int:
    store = ops_store()
    with store.run("rollback", "manual", respect_pause=False) as run:
        run["result"] = pipeline.rollback(store, now_utc(), args.reason)
    print("Rollback verified")
    publish_if_asked(store, args)
    return 0


def cmd_activate(args) -> int:
    store = ops_store()
    with store.run("activate", "manual", respect_pause=False) as run:
        run["result"] = pipeline.activate_by_id(store, args.bundle_id, now_utc(), args.reason)
    print("Activation verified")
    publish_if_asked(store, args)
    return 0


def cmd_backfill(args) -> int:
    """The prior shortcut used the current trees at earlier forecast dates.

    Keep historical comparisons separate from the operational registry.
    The development experiments replay a model trained before each window.
    """
    raise SystemExit("The live registry cannot be backfilled with hindsight forecasts. Use a development-only replay.")

def cmd_limit(args) -> int:
    record = pipeline.limit_service(ops_store(), args.service, reason=args.reason, by=args.by, now_utc=now_utc())
    print("The next successful daily run will withhold this forecast.")
    return 0


def cmd_restore(args) -> int:
    try:
        held_by_evaluation = args.service in holdout.release_policy()["limited_services"]
    except holdout.HoldoutLocked:
        held_by_evaluation = False
    if held_by_evaluation:
        raise SystemExit(f"{args.service} was held back by the final evaluation, not by an operator. It gets its forecast back only through a new evaluation, "
                         "recorded in the repository.")
    record = pipeline.restore_service(ops_store(), args.service, reason=args.reason, by=args.by, now_utc=now_utc())
    print("From the next daily run this issue type gets a forecast again, if it has enough history.")
    return 0


def cmd_pause(args) -> int:
    ops_store().pause(args.reason)
    print("paused")
    return 0


def cmd_resume(_args) -> int:
    ops_store().resume()
    print("resumed")
    return 0


def cmd_test_alert(_args) -> int:
    store = ops_store()
    with store.run("test_alert", "manual", respect_pause=False) as run:
        alert = {"id": "test_alert", "severity": quality.WARNING, "value": 1, "threshold": 1, "unit": "a test of the alert channel", "count": 1,
                 "detail": "Sent by 'python -m b311.ops test-alert'.", "action": "Nothing. If you can read this, alerts reach you."}
        run["result"] = quality.deliver(store, [alert], test=True)
    print(json.dumps({"sent": run["result"]["sent"], "webhook_configured": run["result"]["webhook_configured"],
                      "webhook_result": run["result"]["records"][0]["webhook"], "text": run["result"]["records"][0]["text"]}, indent=1))
    return 0


def cmd_status(_args) -> int:
    store = ops_store()
    pointer = pipeline.active_pointer(store)
    summary = safe_monitoring({"in_service": pointer.get("current"), "previous_bundle": pointer.get("previous"),
                               "paused": store.paused(), "alerts": {"open": store.read_json("alerts/open.json", [])}})
    print(json.dumps({k: summary[k] for k in ("paused", "in_service", "previous_bundle", "alerts")}, indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m b311.ops", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("start"); p.add_argument("--recipe", required=True, choices=sorted(RECIPES)); p.add_argument("--model-version"); p.add_argument("--snapshot")
    p.add_argument("--evaluation"); p.add_argument("--publish"); p.set_defaults(run=cmd_start)
    p = sub.add_parser("daily"); p.add_argument("--snapshot"); p.add_argument("--skip-refresh", action="store_true"); p.add_argument("--publish"); p.set_defaults(run=cmd_daily)
    p = sub.add_parser("weekly-report"); p.set_defaults(run=cmd_weekly)
    p = sub.add_parser("train-candidate"); p.add_argument("--name", required=True); p.add_argument("--recipe", required=True, choices=sorted(RECIPES)); p.add_argument("--snapshot")
    p.set_defaults(run=cmd_train)
    p = sub.add_parser("approve"); p.add_argument("--name", required=True); p.add_argument("--by", required=True); p.add_argument("--override-reason"); p.add_argument("--publish")
    p.add_argument("--budget", help="Reviewed measurements for this exact bundle, defaults to budget.json in the candidate folder")
    p.set_defaults(run=cmd_approve)
    p = sub.add_parser("decline"); p.add_argument("--name", required=True); p.add_argument("--by", required=True); p.add_argument("--reason", required=True); p.set_defaults(run=cmd_decline)
    p = sub.add_parser("rollback"); p.add_argument("--reason", required=True); p.add_argument("--publish"); p.set_defaults(run=cmd_rollback)
    p = sub.add_parser("activate"); p.add_argument("--bundle-id", required=True); p.add_argument("--reason", required=True); p.add_argument("--publish"); p.set_defaults(run=cmd_activate)
    p = sub.add_parser("backfill"); p.add_argument("--from", dest="since", required=True); p.add_argument("--snapshot"); p.set_defaults(run=cmd_backfill)
    p = sub.add_parser("limit"); p.add_argument("--service", required=True); p.add_argument("--reason", required=True); p.add_argument("--by", required=True); p.set_defaults(run=cmd_limit)
    p = sub.add_parser("restore"); p.add_argument("--service", required=True); p.add_argument("--reason", required=True); p.add_argument("--by", required=True); p.set_defaults(run=cmd_restore)
    p = sub.add_parser("pause"); p.add_argument("--reason", required=True); p.set_defaults(run=cmd_pause)
    p = sub.add_parser("resume"); p.set_defaults(run=cmd_resume)
    p = sub.add_parser("test-alert"); p.set_defaults(run=cmd_test_alert)
    p = sub.add_parser("status"); p.set_defaults(run=cmd_status)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.run(args))
    except Paused as exc:
        print(str(exc))
        return 3


if __name__ == "__main__":
    sys.exit(main())
