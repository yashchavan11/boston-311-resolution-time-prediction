"""An accelerated replay of real history through the real pipeline.

The City's file as it stands today is turned back into the file it would
have published on each past morning: cases opened later are removed and
closures recorded later are blanked. Those files are then fed, one
simulated day at a time, through exactly the code that runs in
production: download and validation (``b311.snapshot``, with a local
stand-in for the City's server), the source adapter with its clock
checks, and the scheduled jobs (``b311.ops.pipeline``).

Along the way the replay stages the events the loop has to survive:

* cases arriving, and closing days after they were first seen;
* the same snapshot delivered twice;
* a refresh that fails validation (the file arrives truncated);
* a challenger that is worse than the model in service;
* a challenger that passes, is approved and promoted in a staging store;
* a promotion whose check afterwards fails, and the automatic return;
* an operator rollback;
* the pause switch.

Everything here is a simulation and is labelled as one: every run record
and every summary it writes carries ``trigger = "simulation"``. It says
nothing about whether a scheduler has ever run. Only development data is
used: the replay must end before the reserved period begins.

Run:  python -m b311.ops.simulate --days 46
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.dataset import build_cases
from b311.ops import pipeline, predictions as prediction_log, scoring
from b311.ops.store import OpsStore, Paused
from b311.snapshot import DEFAULT_STORE, PROJECT_ROOT, SnapshotError, SnapshotStore, take_snapshot

URL = "https://simulation.invalid/new_system.csv"
OUTCOME_FIELDS = ("closure_reason", "closure_comments", "close_date", "on_time", "closed_photo")
OPEN_STATUS = "In progress"


def raw_as_of(raw: pd.DataFrame, opened: pd.Series, closed: pd.Series, cutoff: pd.Timestamp) -> pd.DataFrame:
    """The raw file as it would have been published at ``cutoff``: later cases absent, later closures blanked."""
    view = raw[(opened < cutoff).to_numpy()].copy()
    hidden = (closed[view.index] >= cutoff).to_numpy()
    for column in OUTCOME_FIELDS:
        if column in view.columns:
            view.loc[hidden, column] = ""
    view.loc[hidden, "case_status"] = OPEN_STATUS
    return view


def csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


class _Response:
    def __init__(self, body: bytes, url: str):
        self.body, self.url, self.status_code = body, url, 200
        self.headers = {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 1 << 20):
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start:start + chunk_size]


class LocalSession:
    """Stands in for the City's server: serves one body per address."""

    def __init__(self, bodies: Dict[str, bytes]):
        self.bodies = bodies

    def get(self, url: str, **_kwargs) -> _Response:
        return _Response(self.bodies[url], url)


def catalog(modified: str) -> Dict[str, Any]:
    return {"success": True, "result": {
        "id": "simulated", "name": "311-service-requests", "title": "311 Service Requests", "license_id": "odc-pddl", "license_title": "PDDL", "isopen": True,
        "accrual_periodicity": "R/P1D", "metadata_modified": modified,
        "resources": [{"id": "simulated-new-system", "name": "311 Service Requests - NEW SYSTEM", "format": "CSV", "url": URL, "last_modified": modified, "size": 1}]}}


def boston_to_utc(moment: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(moment).tz_localize("America/New_York").tz_convert("UTC")


def run(days: int = 46, start: str = "2026-10-01", work: Optional[Path] = None, report_dir: Optional[Path] = None, recipe: str = "service_curve_daily",
        source_store: Path = DEFAULT_STORE, source_snapshot: str = DEVELOPMENT_SNAPSHOT, log=print) -> Dict[str, Any]:
    started = time.time()
    # The replay rebuilds history with the reference recipe and serves nobody, so the release floor does not apply to it.
    from b311.serving import predictor as serving_predictor
    serving_predictor.FLOOR_FILE = None
    first_cutoff = pd.Timestamp(start) + pd.Timedelta(hours=8, minutes=30)
    last_cutoff = first_cutoff + pd.Timedelta(days=days)
    if last_cutoff > FINAL_HOLDOUT_START:
        raise ValueError(f"the replay would run to {last_cutoff}, into the reserved period that starts {FINAL_HOLDOUT_START}")
    work = Path(work or PROJECT_ROOT / "outputs" / "simulation")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    report_dir = Path(report_dir or PROJECT_ROOT / "reports" / "simulation")
    report_dir.mkdir(parents=True, exist_ok=True)

    real = SnapshotStore(source_store)
    raw = pd.read_csv(real.resource_path(real.load_manifest(source_snapshot), "new_system"), dtype=str, keep_default_na=False)
    opened = pd.to_datetime(raw["open_date"].str.slice(0, 19)); closed = pd.to_datetime(raw["close_date"].str.slice(0, 19).replace("", None))
    snapshots = SnapshotStore(work / "snapshots")
    store = OpsStore(work / "store")
    salt = b"simulation-only-salt"
    events: List[Dict[str, Any]] = []

    def note(day: int, what: str, **detail) -> None:
        events.append({"day": day, "date": str((first_cutoff + pd.Timedelta(days=day)).date()), "event": what, **detail})
        log(f"  day {day:2d}  {what}  {json.dumps(detail, default=str)[:200]}")

    def fetch(day: int, damage: Optional[str] = None) -> pipeline.Snapshot:
        """Publish, download, validate and normalise the file for one simulated morning."""
        cutoff = first_cutoff + pd.Timedelta(days=day)
        frame = raw_as_of(raw, opened, closed, cutoff)
        if damage == "truncated":
            frame = frame.iloc[: int(len(frame) * 0.6)]
        fetched_at = boston_to_utc(cutoff + pd.Timedelta(hours=3, minutes=25))            # 11:55 Boston time
        manifest = take_snapshot(snapshots, session=LocalSession({URL: csv_bytes(frame)}), catalog_payload=catalog(str(boston_to_utc(cutoff + pd.Timedelta(hours=1)))),
                                 now=fetched_at.to_pydatetime(), log=lambda _m: None)
        cases, _ = build_cases(snapshots, manifest["snapshot_id"], sources=["new_system"], out_root=work / "normalized", log=lambda _m: None)
        return pipeline.Snapshot(manifest["snapshot_id"], manifest["content_hash"], fetched_at.tz_localize(None), cases)

    def noon(day: int) -> pd.Timestamp:
        return boston_to_utc(first_cutoff.normalize() + pd.Timedelta(days=day, hours=12)).tz_localize(None)

    log(f"replaying {days} days from {first_cutoff.date()} with recipe {recipe}; raw rows available {len(raw):,}")
    snap = fetch(0)
    boot = pipeline.bootstrap(store, snap, salt=salt, now_utc=noon(0), model_version=f"{recipe}-sim-1", recipe=recipe, trigger="simulation")
    note(0, "monitoring started", cases_registered_without_forecast=boot["cases_registered_without_forecast"], bundle=boot["bundle_id"])

    duplicate_day, failed_day, pause_day = 3, 5, 8
    summary: Dict[str, Any] = {}
    for day in range(1, days + 1):
        if day == failed_day:
            serving = pipeline.active_pointer(store)["current"]["bundle_id"]
            try:
                fetch(day, damage="truncated")
                raise AssertionError("a truncated file must not pass validation")
            except SnapshotError as exc:
                out = pipeline.record_rejected_refresh(store, str(exc)[:200], noon(day), trigger="simulation")
                note(day, "refresh rejected: file arrived truncated", error=str(exc)[:120], still_serving=out["still_serving"], unchanged=out["still_serving"] == serving,
                     alert=out["alerts_raised"])
            continue
        snap = fetch(day)
        if day == pause_day:
            store.pause("simulated operator hold")
            try:
                pipeline.daily(store, snap, salt=salt, now_utc=noon(day), trigger="simulation")
                raise AssertionError("a paused job must not run")
            except Paused:
                note(day, "pause switch on: the job did not run")
            store.resume()
        summary = pipeline.daily(store, snap, salt=salt, now_utc=noon(day), trigger="simulation")
        if day == duplicate_day:
            before = (len(prediction_log.read_all(store)), pipeline.active_pointer(store)["current"]["bundle_id"], len(pipeline.read_registry(store)))
            pipeline.daily(store, snap, salt=salt, now_utc=noon(day) + pd.Timedelta(hours=2), trigger="simulation")
            after = (len(prediction_log.read_all(store)), pipeline.active_pointer(store)["current"]["bundle_id"], len(pipeline.read_registry(store)))
            note(day, "same snapshot delivered twice", forecasts_bundle_registry_before=before, after=after, unchanged=before == after)
        if day in (1, failed_day + 1) or day % 10 == 0:
            note(day, "daily refresh", new_cases=summary["source"]["cases_last_7_days"], forecasts_stored=summary["forecasts_stored"]["total"],
                 open_alerts=[a["id"] for a in summary["alerts"]["open"]], cleared=summary["alerts"]["cleared_this_run"])
        for blob in (work / "snapshots" / "blobs").glob("*.csv"):                    # the replay keeps manifests, not 40 MB a day
            blob.unlink()
        shutil.rmtree(work / "normalized", ignore_errors=True)

    # Candidates, on the last day's data (the snapshot object still holds its cases).
    final_day = days
    worse = pipeline.train_candidate(store, snap, name="one-curve-for-everything", recipe="overall_curve", now_utc=noon(final_day) + pd.Timedelta(hours=1), trigger="simulation")
    note(final_day, "challenger compared: one curve for every request", recommendation=worse["recommendation"],
         challenger=worse.get("metrics", {}).get("challenger_replayed", {}).get("primary_brier"), champion=worse.get("metrics", {}).get("champion_as_logged", {}).get("primary_brier"),
         failed_checks=[k for k, v in worse.get("gates", {}).items() if not v])
    refused = None
    try:
        pipeline.approve_promotion(store, "one-curve-for-everything", approved_by="simulation", now_utc=noon(final_day) + pd.Timedelta(hours=1))
    except RuntimeError as exc:
        refused = str(exc)
    note(final_day, "promotion of the worse challenger refused", reason=refused)

    before = pipeline.active_pointer(store)["current"]["bundle_id"]
    same = pipeline.train_candidate(store, snap, name=f"{recipe}-sim-2", recipe=recipe, now_utc=noon(final_day) + pd.Timedelta(hours=2), trigger="simulation")
    note(final_day, "challenger compared: same recipe refitted", recommendation=same["recommendation"], requests=same["requests_in_window"],
         challenger=same.get("metrics", {}).get("challenger_replayed", {}).get("primary_brier"), champion=same.get("metrics", {}).get("champion_as_logged", {}).get("primary_brier"),
         baseline=same.get("metrics", {}).get("simple_baseline_replayed", {}).get("primary_brier"))
    if same["recommendation"] == "promote":
        promoted = pipeline.approve_promotion(store, f"{recipe}-sim-2", approved_by="simulation (staging store)", now_utc=noon(final_day) + pd.Timedelta(hours=3), post_check=lambda: True)
        note(final_day, "approved and promoted in the staging store", activated=promoted["activated"], previous_kept=before)
        back = pipeline.rollback(store, noon(final_day) + pd.Timedelta(hours=4), "simulated operator rollback")
        note(final_day, "operator rollback", serving=back["bundle_id"], equals_bundle_before_promotion=back["bundle_id"] == before, withdrawn=back["withdrawn"])
        again = pipeline.train_candidate(store, snap, name=f"{recipe}-sim-3", recipe=recipe, now_utc=noon(final_day) + pd.Timedelta(hours=5), trigger="simulation")
        if again["recommendation"] == "promote":
            failed = pipeline.approve_promotion(store, f"{recipe}-sim-3", approved_by="simulation (staging store)", now_utc=noon(final_day) + pd.Timedelta(hours=6),
                                                post_check=lambda: False)
            note(final_day, "promotion whose check afterwards failed: previous bundle restored automatically", rolled_back=failed["rolled_back"],
                 serving=failed.get("serving"), equals_bundle_before_promotion=failed.get("serving") == before)

    registry = pipeline.read_registry(store)
    forecasts = prediction_log.read_all(store, verify=True)
    labelled = scoring.with_labels(forecasts, registry, snap.data_end)
    monitored = registry[registry["first_seen_snapshot"] != store.read_json(pipeline.APPLIED)["snapshots"][0]["snapshot_id"]]
    late = monitored[monitored["open_at_first_seen"] & monitored["first_closure_at"].notna()]
    days_to_seen = (late["first_closure_seen_at_utc"] - late["first_seen_at_utc"]).dt.total_seconds() / 86400.0
    cohorts = scoring.scorecard(labelled.assign(opened_week=pd.to_datetime(labelled["opened_at"]).dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")), by=["opened_week"], horizons=(1, 7))
    by_kind = {kind: scoring.primary_metric(labelled[labelled["kind"] == kind]) for kind in sorted(labelled["kind"].unique())}
    runs = store.runs(limit=10_000)
    report = {
        "what_this_is": "A simulation: real history replayed through the production code at high speed. It is not evidence that any scheduled job has run.",
        "replayed": {"from": str(first_cutoff), "to": str(first_cutoff + pd.Timedelta(days=days)), "days": days, "recipe": recipe, "source_snapshot": source_snapshot},
        "events": events,
        "arrivals": {"cases_first_seen_during_replay": int(len(monitored)), "already_closed_when_first_seen": int((~monitored["open_at_first_seen"]).sum()),
                     "share_already_closed_when_first_seen": round(float((~monitored["open_at_first_seen"]).mean()), 4)},
        "delayed_closures": {"cases_seen_open_then_closed_later": int(len(late)), "median_days_until_closure_was_seen": round(float(days_to_seen.median()), 2),
                             "seen_closing_a_week_or_more_later": int((days_to_seen >= 7).sum())},
        "corrections_seen": {"reopened": int((registry["times_reopened"] > 0).sum()), "closure_rewritten": int((registry["times_closure_changed"] > 0).sum()),
                             "details_changed": int((registry["times_details_changed"] > 0).sum()), "missing_from_feed_at_end": int(registry["missing_since_snapshot"].notna().sum())},
        "forecasts": {"stored": int(len(forecasts)), "files": len(store.read_lines(prediction_log.INDEX)), "every_file_matches_its_hash": True,
                      "one_per_case_and_model": bool(not forecasts.duplicated(["match_key", "model_version"]).any()),
                      "by_kind": {str(k): int(v) for k, v in forecasts["kind"].value_counts().items()}, "by_status": {str(k): int(v) for k, v in forecasts["status"].value_counts().items()}},
        "primary_metric_by_kind": by_kind,
        "primary_metric_all_answered": scoring.primary_metric(labelled),
        "by_opening_week": cohorts.round(4).to_dict("records"),
        "job_runs": {status: sum(1 for r in runs if r["status"] == status) for status in sorted({r["status"] for r in runs})},
        "all_runs_labelled_simulation": all(r["trigger"] == "simulation" or r["job"] == "promotion" for r in runs),
        "bundles_put_in_service": len(store.read_lines(pipeline.HISTORY)),
        "final_alerts_open": [a["id"] for a in store.read_json("alerts/open.json", [])],
        "seconds": round(time.time() - started, 1),
    }
    (report_dir / "summary.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    pd.DataFrame(events).to_csv(report_dir / "events.csv", index=False)
    cohorts.round(4).to_csv(report_dir / "accuracy_by_opening_week.csv", index=False)
    log(f"done in {report['seconds']}s; summary in {report_dir}")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay real history through the monitoring loop at high speed.")
    parser.add_argument("--days", type=int, default=46)
    parser.add_argument("--start", default="2026-10-01")
    parser.add_argument("--recipe", default="service_curve_daily")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = run(args.days, args.start, args.work, args.report, args.recipe)
    print(json.dumps({k: report[k] for k in ("arrivals", "delayed_closures", "forecasts", "primary_metric_by_kind", "job_runs", "final_alerts_open")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
