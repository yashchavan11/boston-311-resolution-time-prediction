"""Optional offline comparison of invented histories under the release gates.

Run python -m benchmarks.service.retraining_rehearsal without arguments
in a development checkout. This can take a few minutes. All cases, keys,
fits, writer selections and any serving-budget fixture are temporary.

This rehearses a comparison of case-level writer diagnostics. It does
not measure what residents received or authorize real training or release.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import warnings

if __name__ == "__main__":
    # Set limits before loading numerical libraries in this standalone process.
    os.environ.update(OMP_NUM_THREADS="2", OMP_THREAD_LIMIT="2", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

import pandas as pd

from b311 import schema
from b311.adapters import adapt_legacy, adapt_new_system
from b311.adapters.projected_snapshot import project_new_system
from b311.asof import as_of, cutoff_to_utc
from b311.clock import local_to_utc
from b311.dataset import records_hash
from b311.features import information_cutoff
from b311.ops import pipeline, predictions, promotion, quality, registry, scoring, simulate, training_guard
from b311.raw_schema import LEGACY_COLUMNS, NEW_SYSTEM_COLUMNS
from b311.serving import predictor
from b311.training import fit_recipe


_END = pd.Timestamp("2026-10-21 08:30")
_DAYS = 37
_RECIPE = "blend_slot_curve_joint_gbm"
_HELD = "Illegal Graffiti"
_NAME = "invented-challenger"
_MODEL = "invented-rehearsal"
_ROUNDS = 3
_REASONS = {
    "P1_data_checks_passed": "input_checks",
    "P2_enough_requests": "comparison_size",
    "P3_not_worse_than_champion_by_more_than_1pct": "incumbent_comparison",
    "P3_not_worse_than_simple_baseline": "simple_baseline",
    "P4_calibration_within_0.05": "calibration",
    "P5_no_new_service_over_0.10": "service_gap",
    "P6_bundle_passes_release_check": "release_checks",
}


def _require(valid):
    if not valid:
        raise RuntimeError("The invented comparison failed a consistency check.")


def _policy():
    expected = Path(predictor.__file__).resolve().parents[1] / "release_floor.json"
    _require(predictor.FLOOR_FILE == expected)
    floor = predictor.load_floor()
    _require(floor and floor["forecasts_released"] is True and floor["released_recipe"] == _RECIPE
             and _HELD in floor["limited_services"] and 30 in floor["labelled_horizons"])
    _require(pipeline.MIN_WINDOW_REQUESTS == 3000 and scoring.SERVICE_MIN_CASES == 200
             and (scoring.WINDOW_OLDEST_DAYS, scoring.WINDOW_NEWEST_DAYS) == (35, 7)
             and (pipeline.TOLERANCE_VS_CHAMPION, pipeline.CALIBRATION_LIMIT, pipeline.SERVICE_LIMIT) == (0.01, 0.05, 0.10)
             and set(_REASONS) == promotion.GATES)
    policy = {k: floor[k] for k in ("forecasts_released", "released_recipe", "longest_horizon_days")}
    policy.update(limited_services=dict.fromkeys(floor["limited_services"]),
                  horizon_notes={str(h): "Independent review pending" for h in floor["labelled_horizons"]})
    return policy


def _invented(folder):
    """Full synthetic adapters, including the current projection and clock checks."""
    from tests.resident_world import resident_rows
    from tests.test_adapters import new_row, write_csv
    from tests.worlds import legacy_rows

    old_rows = legacy_rows(start="2025-06-01 09:15", days=340, per_day=5)
    older, _ = adapt_legacy(write_csv(folder / "older.csv", LEGACY_COLUMNS, old_rows), "invented-legacy")
    rows = resident_rows(_END + pd.Timedelta(hours=5), seed=311, established_graffiti=True, demo_catalog=True)
    # Make every source end in the last minute before the assumed 08:30
    # cutoff. Include filings either side of the noon availability boundary.
    for day in pd.date_range(_END.normalize() - pd.Timedelta(days=_DAYS), _END.normalize()):
        for offset in ("08:29:30", "11:59:30", "12:00:00"):
            opened = day + pd.Timedelta(offset)
            if opened < _END:
                rows.append(new_row("BCS-" + str(len(rows)).zfill(20), str(opened) + "+00"))
    wire = io.StringIO(newline="")
    writer = csv.DictWriter(wire, fieldnames=NEW_SYSTEM_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    projected = folder / "projected.csv"
    with projected.open("xb") as destination:
        facts = project_new_system([wire.getvalue().encode("utf-8")], destination)
    _require(facts["row_count"] == len(rows) and facts["schema"]["needs_review"] is False)
    latest, _ = adapt_new_system(projected, source_file="invented-current")
    cases = pd.concat([older, latest], ignore_index=True)
    _require(len(cases) == len(rows) + len(old_rows) and schema.validate(cases)["date_problems"] == 0)
    return cases


def _visible(cases, cutoff):
    bound = cutoff_to_utc(cutoff)
    _require(cases["opened_at_utc"].lt(bound).all()
             and cases["closed_at_utc"].dropna().lt(bound).all()
             and cases["file_last_event_at"].dropna().le(cutoff).all())


def _observations(cases):
    dates = pd.date_range(_END - pd.Timedelta(days=_DAYS), _END)
    snapshots = []
    for cutoff in dates:
        snapshot = simulate._snapshot(cases, cutoff)
        _visible(snapshot.cases, cutoff)
        _require(snapshot.checks_verified is True and pipeline.release_cutoff(snapshot) == cutoff
                 and snapshot.retrieved_local == cutoff + pd.Timedelta(hours=3)
                 and snapshot.content_hash == records_hash(snapshot.cases))
        snapshots.append(snapshot)
    _require(len({s.content_hash for s in snapshots}) == len(dates))
    return snapshots


def _handoff(snapshot):
    """Observe at 11:30 Boston time and make the writer selection at noon."""
    when = snapshot.retrieved_at_utc + pd.Timedelta(minutes=30)
    _require(when.tz_localize("UTC").tz_convert("America/New_York").strftime("%H:%M:%S") == "12:00:00")
    return when


def _active(store, snapshot, policy):
    current = pipeline.load_active(store)
    _require(current and current.model_version == _MODEL and current.recipe == _RECIPE
             and current.data_cutoff == pipeline.release_cutoff(snapshot)
             and current.options["release_policy"] == policy
             and current.manifest["provenance"]["snapshot_content_hash"] == snapshot.content_hash)
    holds = {s["name"] for s in current.options["services"] if s.get("held_back_by_policy")}
    _require(_HELD in holds and holds <= set(policy["limited_services"]))
    return current


def _writer(store, snapshots, policy, salt):
    first = snapshots[0]
    training_guard.require_training(store, first)
    learner, _ = fit_recipe(_RECIPE, first.cases, pipeline.release_cutoff(first), seed=42, n_rounds=_ROUNDS)
    pipeline.bootstrap(store, first, salt=salt, now_utc=_handoff(first), model_version=_MODEL,
                       recipe=_RECIPE, trained=learner, trigger="simulation", policy=policy)
    previous = _active(store, first, policy)
    _require(not store.read_lines(predictions.INDEX))
    for observed in snapshots[1:]:
        training_guard.require_training(store, observed)
        pipeline.daily(store, observed, salt=salt, now_utc=_handoff(observed),
                       trigger="simulation", webhook_url="", policy=policy)
        current = _active(store, observed, policy)
        _require(current.data_cutoff > previous.data_cutoff and current.trees_text == previous.trees_text)
        previous = current
    history = store.read_lines(pipeline.HISTORY)
    _require(len(history) == len(snapshots))
    for entry, observation in zip(history, snapshots):
        _require(pd.Timestamp(entry["activated_at_utc"]).tz_localize(None) == _handoff(observation)
                 and pd.Timestamp(entry["data_cutoff"]) == pipeline.release_cutoff(observation))
    _require(len(store.read_lines(predictions.INDEX)) == len(snapshots) - 1)
    return previous, history


def _timing(window, history):
    """Check each logged choice against the filing time, independently of the writer."""
    opened = pd.to_datetime(window["opened_at"])
    day = opened.dt.normalize()
    cutoff = information_cutoff(opened)
    _require(pd.to_datetime(window["bundle_data_cutoff"]).eq(cutoff).all())
    choices = {pd.Timestamp(item["data_cutoff"]): item for item in history}
    _require(len(choices) == len(history))
    for field, column in (("bundle_id", "bundle_id"), ("manifest_sha256", "bundle_manifest_sha256")):
        lookup = {k: item[field] for k, item in choices.items()}
        _require(cutoff.map(lookup).eq(window[column]).all())
    seen_day = day + pd.to_timedelta(opened.ge(day + pd.Timedelta("08:30:00")).astype(int), unit="D")
    observed = local_to_utc(seen_day + pd.Timedelta("11:30:00"))
    _require(pd.to_datetime(window["first_seen_at_utc"], utc=True).eq(observed).all()
             and pd.to_datetime(window["predicted_at_utc"], utc=True).eq(observed + pd.Timedelta(minutes=30)).all())
    clock = opened - day
    _require(clock.eq(pd.Timedelta("11:59:30")).any() and clock.eq(pd.Timedelta("12:00:00")).any()
             and observed.gt(local_to_utc(opened)).all())


def _coverage(window, expected, held_services):
    """Match every service and opening to the generated feed, including refusals."""
    _require(len(window) == len(expected) and expected.index.is_unique and window["match_key"].is_unique
             and set(window["match_key"]) == set(expected.index))
    actual = expected.reindex(window["match_key"])
    _require(window.service.eq(actual.service_raw.to_numpy()).all()
             and window.opened_at.eq(actual.opened_at.to_numpy()).all()
             and window["label_status"].eq("observed").all()
             and window["open_at_first_seen"].notna().all()
             and window["kind"].eq(predictions.BEFORE_OUTCOME).eq(window["open_at_first_seen"]).all()
             and set(window["kind"]) == set(scoring.MONITORED))
    answered = window.status.eq(scoring.SUPPORTED)
    held = window.service.isin(held_services)
    _require(window.service.eq(_HELD).any() and not (held & answered).any()
             and window.loc[~answered, predictions.PROBABILITY_COLUMNS].isna().all().all()
             and window.loc[~answered, "closing_curve"].isna().all()
             and window.loc[answered, "closing_curve"].notna().all()
             and window.loc[answered, promotion.LABEL + promotion.FORECAST].notna().all().all())
    return answered


def _comparison_cohort(store, snapshot, history, salt, policy):
    """Verify all window openings, including abstentions, before selecting answered cases."""
    training_guard.require_training(store, snapshot)
    log = predictions.read_all(store, verify=True)
    _require(log["match_key"].is_unique and set(log["kind"]) == set(scoring.MONITORED)
             and log["inputs_version"].eq(predictions.inputs_version()).all())
    labelled = scoring.with_labels(log, pipeline.read_registry(store), snapshot.data_end,
                                   observed_at_utc=snapshot.retrieved_at_utc)
    window = scoring.recent_window(labelled, snapshot.data_end)
    end = cutoff_to_utc(snapshot.data_end)
    newer = snapshot.new_system
    eligible = newer.loc[newer["opened_at_utc"].ge(end - pd.Timedelta(days=35))
                         & newer["opened_at_utc"].lt(end - pd.Timedelta(days=7)),
                         ["case_key", "opened_at", "service_raw"]].copy()
    eligible.index = registry.match_keys(eligible.pop("case_key"), salt)
    answered = _coverage(window, eligible, policy["limited_services"])
    _timing(window, history)
    summary = scoring.quality_summary(labelled, snapshot.data_end)
    count = int(answered.sum())
    _require(summary["requests"] == len(window) and summary["answered"] == count
             and summary["primary"]["cases"] == count >= pipeline.MIN_WINDOW_REQUESTS
             and summary["primary"]["pending"] == 0)
    return count, window.loc[answered, "opened_at"].min()


def _decision(report, count):
    gates, metrics = report["gates"], report["metrics"]
    _require(report["status"] == "awaiting_approval" and report["same_recipe_as_champion"] is True
             and set(gates) == promotion.GATES and all(type(value) is bool for value in gates.values())
             and gates["P1_data_checks_passed"] and gates["P2_enough_requests"]
             and report["requests_in_window"] == count >= pipeline.MIN_WINDOW_REQUESTS)
    _require(set(metrics) == {"champion_as_logged", "challenger_replayed", "simple_baseline_replayed"}
             and all(m["cases"] == count and m["could_not_forecast"] == 0 for m in metrics.values()))
    failures = tuple(description for key, description in _REASONS.items() if not gates[key])
    _require(report["recommendation"] == ("reject" if failures else "verify_budget"))
    return failures


def _invented_budget(report):
    """Invented in-memory boundary values, never a measurement or a hosted release receipt."""
    return {"manifest_sha256": report["candidate_manifest_sha256"], "bundle_id": report["candidate_bundle_id"],
            "recipe": report["recipe"], "serving_cpus": 1, "memory_limit_mb": 512, "ready_seconds": 15,
            "requests": 2000, "concurrency": 20, "p95_ms": 250, "memory_mb": 400, "failed_requests": 0,
            "training_seconds": 1800, "training_cores": 2, "refresh_seconds": 600}


def _refusal_and_return(store, report, champion, now):
    """Only reached after the real same-recipe comparison passed every gate."""
    training_guard.require_review(store)
    promotion.verify_report(report, champion, _NAME)
    checks = []

    def smoke():
        checks.append(pipeline.load_active(store).manifest_sha256)
        return False

    try:
        pipeline.approve_promotion(store, _NAME, approved_by="invented reviewer", now_utc=now, post_check=smoke)
    except RuntimeError as exc:
        _require("budget" in str(exc).lower() and not checks
                 and pipeline.load_active(store).manifest_sha256 == champion.manifest_sha256)
    else:
        raise RuntimeError("A missing resource receipt was accepted")
    outcome = pipeline.approve_promotion(store, _NAME, approved_by="invented reviewer", now_utc=now,
                                         budget=_invented_budget(report), post_check=smoke)
    _require(outcome["rolled_back"] is True and checks == [report["candidate_manifest_sha256"]]
             and outcome["serving"] == champion.bundle_id
             and pipeline.load_active(store).manifest_sha256 == champion.manifest_sha256)


def _rehearse():
    policy = _policy()
    with tempfile.TemporaryDirectory(prefix="b311-comparison-") as scratch:
        folder = Path(scratch).resolve(strict=True)
        observations = _observations(_invented(folder))
        store = training_guard.synthetic_store(folder / "ops", snapshots=observations)
        salt = secrets.token_bytes(32)
        incumbent, history = _writer(store, observations, policy, salt)
        latest = observations[-1]
        count, first_opening = _comparison_cohort(store, latest, history, salt, policy)
        requested = _handoff(latest) + pd.Timedelta(minutes=1)
        start = scoring.shift_boston(latest.data_end, days=-scoring.WINDOW_OLDEST_DAYS)
        compare_at = information_cutoff(pd.Series([start])).iloc[0]
        refit_at = pipeline.release_cutoff(latest)
        _require(compare_at < start <= first_opening < refit_at)
        fits = []

        def short_fit(recipe, cases, cutoff):
            _require(recipe == _RECIPE and len(fits) < 2 and cutoff == (compare_at, refit_at)[len(fits)])
            _visible(cases, cutoff)
            _require(records_hash(cases) == records_hash(as_of(latest.cases, cutoff)))
            fits.append(cutoff)
            return fit_recipe(recipe, cases, cutoff, seed=42, n_rounds=_ROUNDS)

        report = pipeline.train_candidate(store, latest, name=_NAME, recipe=_RECIPE, now_utc=requested,
                                          trigger="simulation", policy=policy, fit=short_fit)
        _require(fits == [compare_at, refit_at] and report["window"]["training_cutoff"] == str(compare_at))
        failures = _decision(report, count)
        _require(pipeline.load_active(store).manifest_sha256 == incumbent.manifest_sha256
                 and store.read_lines(pipeline.HISTORY) == history)
        notices = store.read_json("alerts/open.json")
        incident = any(row["severity"] == quality.CRITICAL for row in notices)
        exercise = not failures and not incident and not store.paused()
        if exercise:
            _refusal_and_return(store, report, incumbent, requested + pd.Timedelta(minutes=1))
        _require(_policy() == policy and _active(store, latest, policy).manifest_sha256 == incumbent.manifest_sha256)
        return {"mode": "invented_rehearsal", "comparison_size": "passed",
                "writer_coverage": "verified_including_abstentions", "handoff": "verified",
                "holds": "preserved", "comparison": "rejected" if failures else "gates_passed",
                "failed_checks": list(failures), "monitoring": "critical_open" if incident else "no_critical_open",
                "missing_budget": "refused" if exercise else "not_exercised",
                "failed_smoke_check": "rolled_back" if exercise else "not_exercised",
                "incumbent": "unchanged"}


def run():
    """Return categorical outcomes only. Do not accept an external store or dataset."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
            return _rehearse()
    except (Exception, SystemExit):
        raise RuntimeError("The invented comparison could not be verified.") from None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    if args:
        print("The invented comparison accepts no files, stores, credentials or options.")
        return 2
    try:
        result = run()
    except RuntimeError:
        print("The invented comparison could not be verified.")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
