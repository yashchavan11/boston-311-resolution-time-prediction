"""Operator commands for the monitoring loop.

    python -m b311.ops start --recipe service_curve_daily     begin monitoring: first bundle, case registry
    python -m b311.ops daily --publish <folder>               refresh, reconcile, forecast, rebuild, check, alert
    python -m b311.ops weekly-report                          quality report on matured forecasts
    python -m b311.ops train-candidate --name v2 --recipe R   train a challenger and compare (promotes nothing)
    python -m b311.ops approve --name v2 --by "Your Name"     put an approved challenger in service
    python -m b311.ops decline --name v2 --by "Your Name" --reason "..."
    python -m b311.ops rollback --reason "..."                return to the previous bundle
    python -m b311.ops activate --bundle-id ID --reason "..." put a named earlier bundle back in service
    python -m b311.ops backfill --from 2026-11-23             replay forecasts for cases opened before monitoring began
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
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from b311 import holdout
from b311.dataset import build_cases
from b311.ops import pipeline, predictions as prediction_log, quality, scoring
from b311.ops.publish import FALLBACK, publish
from b311.ops.store import OpsStore, Paused
from b311.recipes import RECIPES
from b311.release import data_cutoff
from b311.snapshot import DEFAULT_STORE, PROJECT_ROOT, SnapshotError, SnapshotStore, take_snapshot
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
    manifest = snapshots.load_manifest(snapshot_id)
    cases, _ = build_cases(snapshots, manifest["snapshot_id"], sources=sources, log=lambda _m: None)
    # Every command that fits, forecasts or scores gets its data here, so this is where the reserved period is protected.
    holdout.require_unlocked(data_cutoff(cases), "python -m b311.ops", holdout.UNLOCK_LOG)
    retrieved = max(pd.Timestamp(r["retrieved_at_utc"]) for r in manifest["resources"] if r["family"] == "new_system").tz_localize(None)
    return pipeline.Snapshot(manifest["snapshot_id"], manifest["content_hash"], retrieved, cases)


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
    out: Dict[str, Any] = {"url": url, "reachable": False}
    started = clock()
    while True:
        try:
            ready = fetch("/readyz")
            problem = None if ready.get("status") == "ready" else f"the service answered but is not ready ({ready.get('status')})"
        except Exception as exc:  # noqa: BLE001 - asleep, starting, or down: all look the same from outside
            problem = f"{type(exc).__name__}: {exc}"
        if problem is None:
            break
        if clock() - started >= patience_seconds:
            out["error"] = f"not ready after {patience_seconds:.0f} seconds. Last answer: {problem}"[:300]
            return out
        sleep(10)
    out.update(reachable=True, bundle_id=ready.get("bundle_id"), data_age_hours=ready.get("data_age_hours"), seconds_until_ready=round(clock() - started, 1))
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
        out["error"] = f"{type(exc).__name__}: {exc}"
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
    pointer = publish(store.path("bundles", current["folder"]), folder, key, monitoring=store.read_json(pipeline.MONITORING))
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
    print(json.dumps({**out, "training": provenance}, indent=1, default=str))
    if args.publish:
        print(json.dumps(do_publish(store, Path(args.publish)), indent=1))
    return 0


def cmd_daily(args) -> int:
    store, snapshots = ops_store(), snapshot_store()
    webhook = os.environ.get("B311_ALERT_WEBHOOK") or None
    if store.paused():
        print("paused: " + str(store.read_json("PAUSE", {}).get("reason", "")))
        try:
            with store.run("daily_refresh", trigger()):
                pass
        except Paused:
            pass
        return 3
    snapshot_id = args.snapshot
    if not args.skip_refresh and snapshot_id is None:
        try:
            manifest = take_snapshot(snapshots, only=["new_system"], log=lambda message: print(message, flush=True))
            snapshot_id = manifest["snapshot_id"]
        except SnapshotError as exc:
            out = pipeline.record_rejected_refresh(store, str(exc)[:500], now_utc(), trigger=trigger(), webhook_url=webhook)
            print(json.dumps({"refresh_rejected": str(exc)[:500], **out}, indent=1))
            # The City's file was refused, not the bundle in service. Publishing that bundle again changes nothing on a release
            # that is whole and repairs one that is not, so a service without a bundle does not have to wait for the City.
            if args.publish and pipeline.active_pointer(store).get("current"):
                print(f"published {do_publish(store, Path(args.publish))['bundle_id']}, which stays in service")
            return 2
    snapshot = load_snapshot(snapshots, snapshot_id, ["new_system"])
    url = os.environ.get("B311_SERVICE_URL")
    summary = pipeline.daily(store, snapshot, salt=salt(store), now_utc=now_utc(), trigger=trigger(), webhook_url=webhook,
                             service_probe=(lambda: probe(url, os.environ.get("B311_ADMIN_TOKEN"))) if url else None, policy=shown_policy(store))
    if args.publish:
        pointer = do_publish(store, Path(args.publish))
        print(f"published {pointer['bundle_id']}")
    critical = [a["id"] for a in summary["alerts"]["open"] if a["severity"] == quality.CRITICAL]
    print(json.dumps({"snapshot": summary["source"]["snapshot_id"], "source_age_hours": summary["source"]["age_hours"], "in_service": summary["in_service"]["bundle_id"],
                      "forecasts_stored": summary["forecasts_stored"], "recent_window": summary["quality_recent_window"].get("primary"),
                      "open_alerts": [a["id"] for a in summary["alerts"]["open"]], "critical": critical}, indent=1, default=str))
    return 2 if critical else 0


def weekly_report(store: OpsStore, data_end: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """Accuracy by opening week and horizon, on matured forecasts only, with pending counts."""
    registry = pipeline.read_registry(store)
    forecasts = prediction_log.read_all(store, verify=True)
    summary = store.read_json(pipeline.MONITORING, {})
    data_end = data_end or pd.Timestamp(summary.get("source", {}).get("newest_event_boston_time") or registry["opened_at_first"].max())
    labelled = scoring.with_labels(forecasts, registry, data_end)
    week = pd.to_datetime(labelled["opened_at"]).dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
    by_week = scoring.scorecard(labelled.assign(opened_week=week), by=["opened_week"])
    by_week_kind = scoring.scorecard(labelled.assign(opened_week=week), by=["opened_week", "kind"], horizons=(1, 7))
    by_service = scoring.scorecard(scoring.recent_window(labelled, data_end), by=["service"], horizons=(7,))
    by_service = by_service[by_service["scored"] > 0].sort_values("scored", ascending=False)
    report = {"generated_at_utc": str(now_utc()), "data_end_boston_time": str(data_end), "forecasts": int(len(forecasts)),
              "by_kind": {str(k): int(v) for k, v in forecasts["kind"].value_counts().items()} if len(forecasts) else {},
              "recent_window": scoring.quality_summary(labelled, data_end) if len(forecasts) else {},
              "observation": scoring.observation_summary(registry, since=data_end - pd.Timedelta(days=28)),
              "by_opening_week": by_week.round(4).to_dict("records"), "by_opening_week_and_kind": by_week_kind.round(4).to_dict("records"),
              "by_service_recent_window": by_service.round(4).to_dict("records"), "open_alerts": store.read_json("alerts/open.json", [])}
    name = f"reports/quality/{pd.Timestamp(data_end):%Y-%m-%d}"
    store.write_json(f"{name}.json", report)
    lines = [f"# Weekly quality report, data to {pd.Timestamp(data_end):%d %B %Y}", "",
             "Forecasts for real cases, scored only where the case is old enough for the horizon. Pending means not old enough yet.", "",
             "| Week of | Days | Scored | Pending | Share closed | Average forecast | Gap | Brier |", "|---|---|---|---|---|---|---|---|"]
    for row in by_week.itertuples(index=False):
        if row.horizon_days in (1, 7):
            scored = getattr(row, "observed_share", None) is not None and row.scored > 0
            lines.append(f"| {row.opened_week} | {row.horizon_days} | {row.scored:,} | {row.pending:,} | " +
                         (f"{row.observed_share:.1%} | {row.mean_forecast:.1%} | {row.gap:+.3f} | {row.brier:.4f} |" if scored else "insufficient follow-up | | | |"))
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
    snapshot = load_snapshot(snapshots, args.snapshot, None if RECIPES[args.recipe].needs_legacy else ["new_system"])
    report = pipeline.train_candidate(store, snapshot, name=args.name, recipe=args.recipe, now_utc=now_utc(), trigger=trigger(), policy=shown_policy(store))
    print(json.dumps({k: report.get(k) for k in ("name", "recipe", "status", "recommendation", "reason", "requests_in_window", "gates", "metrics")}, indent=1, default=str))
    print("Nothing was promoted. To promote: python -m b311.ops approve --name", args.name, '--by "<your name>"')
    return 0


def publish_if_asked(store: OpsStore, args) -> None:
    """After a command that changed which bundle is in service, publish it so that the web service picks it up."""
    if getattr(args, "publish", None):
        print(f"published {do_publish(store, Path(args.publish))['bundle_id']}")


def cmd_approve(args) -> int:
    store = ops_store()
    out = pipeline.approve_promotion(store, args.name, approved_by=args.by, now_utc=now_utc(), override_reason=args.override_reason)
    print(json.dumps(out, indent=1, default=str))
    publish_if_asked(store, args)
    return 0


def cmd_decline(args) -> int:
    print(json.dumps(pipeline.decline_promotion(ops_store(), args.name, declined_by=args.by, reason=args.reason, now_utc=now_utc()), indent=1))
    return 0


def cmd_rollback(args) -> int:
    store = ops_store()
    with store.run("rollback", "manual", respect_pause=False) as run:
        run["result"] = pipeline.rollback(store, now_utc(), args.reason)
    print(json.dumps(run["result"], indent=1))
    publish_if_asked(store, args)
    return 0


def cmd_activate(args) -> int:
    store = ops_store()
    with store.run("activate", "manual", respect_pause=False) as run:
        run["result"] = pipeline.activate_by_id(store, args.bundle_id, now_utc(), args.reason)
    print(json.dumps(run["result"], indent=1))
    publish_if_asked(store, args)
    return 0


def cmd_backfill(args) -> int:
    """Forecast cases opened before monitoring began, by replay. They are stored as replays and reported apart."""
    store, snapshots = ops_store(), snapshot_store()
    champion = pipeline.load_active(store)
    snapshot = load_snapshot(snapshots, args.snapshot, None if RECIPES[champion.recipe].needs_legacy else ["new_system"])
    with store.run("backfill", trigger(), respect_pause=False) as run:
        from b311.ops.registry import match_keys
        from b311.recipes import FittedModel, load_model
        new = snapshot.new_system
        rows = new[new["opened_at"] >= pd.Timestamp(args.since)]
        keys = match_keys(rows["case_key"], salt(store))
        done = set(prediction_log.read_all(store)["match_key"])
        rows = rows[~keys.isin(done).to_numpy()]; keys = keys[~keys.isin(done).to_numpy()]
        requests = pd.DataFrame({"match_key": keys.to_numpy(), "service": rows["service_raw"].astype("object").where(rows["service_raw"].notna(), "unknown").to_numpy(),
                                 "neighborhood": rows["neighborhood"].astype("object").where(rows["neighborhood"].notna(), None).to_numpy(), "opened_at": rows["opened_at"].to_numpy()})
        trained = load_model(champion.recipe, champion.curves, champion.trees_text, champion.manifest.get("trees")) if champion.trees_text else None
        scratch = store.path("candidates", ".backfill"); shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
        table = pipeline.replay_forecasts(snapshot, requests, trained=trained, recipe=None if trained is not None else champion.recipe, scratch=scratch)
        shutil.rmtree(scratch, ignore_errors=True)
        table = requests.merge(table, on="match_key", validate="one_to_one")
        out = pd.DataFrame({"match_key": table["match_key"], "kind": prediction_log.REPLAY, "service": table["service"], "neighborhood": table["neighborhood"],
                            "opened_at": table["opened_at"], "first_seen_at_utc": snapshot.retrieved_at_utc, "predicted_at_utc": now_utc(), "status": table["status"]})
        for column in prediction_log.PROBABILITY_COLUMNS + ["typical_days", "range_low_days", "range_high_days", "data_age_hours"]:
            out[column] = table[column].to_numpy(dtype="float64")
        out["model_version"] = champion.model_version; out["recipe"] = champion.recipe; out["bundle_id"] = "replay"; out["bundle_manifest_sha256"] = ""
        out["bundle_data_cutoff"] = table["data_cutoff"].to_numpy(); out["inputs_version"] = prediction_log.inputs_version(); out["first_seen_snapshot"] = snapshot.snapshot_id
        run["result"] = prediction_log.append(store, out[prediction_log.COLUMNS], run["run_id"])
    print(json.dumps(run["result"], indent=1))
    return 0


def cmd_limit(args) -> int:
    record = pipeline.limit_service(ops_store(), args.service, reason=args.reason, by=args.by, now_utc=now_utc())
    print(json.dumps(record, indent=1))
    print("From the next daily run this issue type shows counts and no forecast. To apply it now: python -m b311.ops daily --skip-refresh")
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
    print(json.dumps(record, indent=1))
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
    print(json.dumps({"paused": store.paused(), "in_service": pointer.get("current"), "previous": (pointer.get("previous") or {}).get("bundle_id"),
                      "open_alerts": [(a["severity"], a["id"]) for a in store.read_json("alerts/open.json", [])],
                      "recent_runs": [(r["started_at_utc"], r["job"], r["trigger"], r["status"]) for r in store.runs(limit=10)]}, indent=1, default=str))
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
    p = sub.add_parser("approve"); p.add_argument("--name", required=True); p.add_argument("--by", required=True); p.add_argument("--override-reason"); p.add_argument("--publish"); p.set_defaults(run=cmd_approve)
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
