"""Synthetic observations only. Never read an operations store or send an alert."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from b311.asof import cutoff_to_utc
from b311.ops import disclosure, quality, scoring
from b311.ops.predictions import AFTER_OUTCOME, BEFORE_OUTCOME, REPLAY
from b311.ops.store import OpsStore

T = pd.Timestamp
END = T("2026-06-15 08:30")
OBSERVED = T("2026-06-15 15:30")
BUNDLE = "counting-v1+20260615T0830+abcd1234"
PRIVATE = "invented-private-detail"


def pair(opened="2026-06-01 08:30", closed="2026-06-03 08:30", kind="resolved"):
    opened = T(opened)
    when = T(closed) if closed is not None else pd.NaT
    seen = cutoff_to_utc(opened).tz_localize(None) + pd.Timedelta(minutes=30)
    seen_close = max(seen, cutoff_to_utc(when).tz_localize(None)) if closed is not None else pd.NaT
    forecast = pd.DataFrame([{"match_key": "invented", "opened_at": opened, "status": "supported",
                              "service": "Synthetic", "kind": BEFORE_OUTCOME, "first_seen_data_end": opened}])
    registry = pd.DataFrame([{
        "match_key": "invented", "first_closure_at": when, "first_closure_class": kind if closed else None,
        "open_at_first_seen": True, "first_seen_at_utc": seen, "first_closure_seen_at_utc": seen_close,
        "opened_at_first": opened, "missing_since_snapshot": None,
        "times_reopened": 0, "times_closure_changed": 0,
    }])
    return forecast, registry


@pytest.mark.parametrize("problem", ["no_registry", "no_key", "no_evidence", "unmatched", "duplicate", "null_key", "disappeared",
                                      "changed_opening", "before_open", "future_opening", "future_close", "seen_later",
                                      "future_sighting", "first_seen_before_open", "not_observed", "invalid_kind", "invalid_date"])
def test_invalid_registry_evidence_never_turns_into_a_negative(problem):
    forecast, registry = pair()
    if problem == "no_registry":
        registry = None
    elif problem == "no_key":
        registry = registry.drop(columns="match_key")
    elif problem == "no_evidence":
        registry = registry.drop(columns="missing_since_snapshot")
    elif problem == "unmatched":
        registry["match_key"] = "different"
    elif problem == "duplicate":
        registry = pd.concat([registry, registry], ignore_index=True)
    elif problem == "null_key":
        registry["match_key"] = forecast["match_key"] = None
    elif problem == "disappeared":
        registry["missing_since_snapshot"] = PRIVATE
    elif problem == "changed_opening":
        registry["opened_at_first"] = T("2026-06-02")
    elif problem == "before_open":
        registry["first_closure_at"] = T("2026-05-20")
    elif problem == "future_opening":
        forecast["opened_at"] = registry["opened_at_first"] = T("2026-06-16")
    elif problem == "future_close":
        registry["first_closure_at"] = END + pd.Timedelta(minutes=1)
        registry["first_closure_seen_at_utc"] = OBSERVED
    elif problem == "seen_later":
        registry["first_closure_seen_at_utc"] = OBSERVED + pd.Timedelta(minutes=1)
    elif problem == "future_sighting":
        forecast["first_seen_data_end"] = END + pd.Timedelta(hours=1)
    elif problem == "first_seen_before_open":
        registry["first_seen_at_utc"] = T("2026-05-10")
    elif problem == "not_observed":
        registry["first_closure_seen_at_utc"] = pd.NaT
    elif problem == "invalid_kind":
        registry["first_closure_class"] = PRIVATE
    elif problem == "invalid_date":
        registry["first_closure_at"] = "invalid"
    labelled = scoring.with_labels(forecast, registry, END, observed_at_utc=OBSERVED)
    assert labelled[["label_1d", "label_3d", "label_7d", "event_days"]].isna().all().all()
    assert labelled[["first_closure_at", "first_closure_class", "open_at_first_seen"]].isna().all().all()
    assert labelled.label_status.iloc[0] != "observed"


@pytest.mark.parametrize("kind, expected", [("noted", 1), ("resolved", 1), ("unclassified", 1),
                                             ("transferred", 0), ("duplicate", 0), ("referred", 0)])
def test_closure_kinds_and_reopenings_preserve_first_recorded_outcome(kind, expected):
    forecast, registry = pair(kind=kind)
    registry["times_reopened"] = 1
    registry["latest_is_closed"] = False
    labelled = scoring.with_labels(forecast, registry, END, observed_at_utc=OBSERVED)
    assert labelled.label_status.iloc[0] == "observed"
    assert labelled.label_1d.iloc[0] == 0 and labelled.label_3d.iloc[0] == expected


def test_ongoing_case_is_negative_only_while_observable():
    forecast, registry = pair(closed=None)
    row = scoring.with_labels(forecast, registry, END).iloc[0]
    assert row.label_7d == 0 and pd.isna(row.label_30d)
    registry["missing_since_snapshot"] = "invented"
    assert scoring.with_labels(forecast, registry, END).label_7d.isna().all()


def test_observation_clock_is_distinct_from_latest_included_event():
    forecast, registry = pair(closed=END)
    registry["first_closure_seen_at_utc"] = OBSERVED
    assert scoring.with_labels(forecast, registry, END).label_14d.isna().all()
    assert scoring.with_labels(forecast, registry, END, observed_at_utc=OBSERVED).label_14d.iloc[0] == 1
    with pytest.raises(ValueError, match="clock"):
        scoring.with_labels(forecast, registry, END, observed_at_utc=OBSERVED - pd.Timedelta(hours=6))


@pytest.mark.parametrize("start, stop, elapsed, known", [
    ("2026-03-07 08:00", "2026-03-08 08:30", 23.5, False),
    ("2026-10-31 08:00", "2026-11-01 07:00", 24.0, True),
])
def test_maturity_and_feed_delay_are_elapsed_hours(start, stop, elapsed, known):
    forecast, registry = pair(start, closed=None)
    registry["first_seen_at_utc"] = cutoff_to_utc(stop).tz_localize(None)
    labelled = scoring.with_labels(forecast, registry, T(stop))
    assert bool(labelled.label_1d.notna().iloc[0]) is known
    assert labelled.follow_up_days.iloc[0] == pytest.approx(elapsed / 24)
    observations = pd.concat([registry] * 200, ignore_index=True)
    summary = scoring.observation_summary(observations)
    assert summary["median_hours_from_opening_to_first_seen"] == elapsed
    assert summary["p90_hours_from_opening_to_first_seen"] == elapsed


def test_elapsed_window_excludes_newer_cases_across_the_clock_change():
    end = T("2026-03-13 08:30")
    assert scoring.shift_boston(end, days=-7) == T("2026-03-06 07:30")
    frame = pd.DataFrame({"opened_at": [T("2026-03-06 07:29"), T("2026-03-06 07:30"), T("2026-03-06 08:29")]})
    assert scoring.recent_window(frame, end).index.tolist() == [0]


def test_empty_windows_never_claim_success_or_divide_by_zero():
    frame = pd.DataFrame()
    assert scoring.with_labels(frame, None, END).empty
    assert set(scoring.scorecard(frame, by=["service"])) >= {"service", "scored", "pending", "gap"}
    summary = scoring.quality_summary(frame, END)
    assert summary["primary"] == {"cases": 0, "pending": 0, "primary_brier": None}
    assert summary["largest_gap"] is None and summary["weekly_calibration"]["review_rollback"] is None
    assert scoring.observation_summary(None) == {"cases": 0}
    assert quality.drift_checks(frame, END)["forecasts_compared"] == {"last_7_days": 0, "before": 0}
    assert quality.data_checks(frame, END)["newest_opening"] is None
    assert quality.population_stability(np.array([]), np.array([0.3])) is None
    json.dumps(summary, allow_nan=False)


def labelled():
    rows = np.arange(2400)
    values = pd.DataFrame({"opened_at": END - pd.to_timedelta(np.where(rows < 1200, 9, 16), unit="D"),
                           "service": np.where(rows % 2 == 0, "Invented A", "Invented B"),
                           "kind": np.where(rows % 2 == 0, AFTER_OUTCOME, BEFORE_OUTCOME),
                           "status": "supported", "label_status": "observed"})
    for h, threshold, p in [(1, 30, 0.31), (3, 55, 0.58), (7, 80, 0.84)]:
        values[f"label_{h}d"] = (rows % 100 < threshold).astype(float)
        values[f"closed_within_{h}d"] = p
    return values


def test_calibration_and_latest_week_are_separate_and_do_not_include_replays():
    frame = labelled()
    frame.loc[:1199, "closed_within_7d"] = 0.90
    frame.loc[1200:, "closed_within_7d"] = 0.70
    replay = frame.copy()
    replay["kind"] = REPLAY
    replay["closed_within_7d"] = 0.01
    result = scoring.quality_summary(pd.concat([frame, replay], ignore_index=True), END)
    assert result["primary"]["cases"] == len(frame)
    assert result["primary_by_kind"][REPLAY]["cases"] == len(replay)
    stability = result["weekly_calibration"]
    assert stability["review_rollback"] is True and stability["change_in_gap"] == pytest.approx(0.2)
    seven = next(r for r in result["by_horizon"] if r["horizon_days"] == 7)
    assert seven["gap"] == pytest.approx(0) and seven["ece"] == pytest.approx(0.1)
    small = scoring.quality_summary(frame.iloc[:999], END)
    assert small["weekly_calibration"]["review_rollback"] is None
    assert small["weekly_calibration"]["change_in_gap"] is None


def test_malformed_probabilities_are_refused_without_echoing_a_value():
    frame = labelled()
    frame["closed_within_7d"] = PRIVATE
    with pytest.raises(ValueError) as error:
        scoring.scorecard(frame, by=[])
    assert PRIVATE not in str(error.value)
    frame["closed_within_7d"] = np.inf
    with pytest.raises(ValueError):
        scoring.primary_metric(frame)


def distribution(old_share=0.8, new_share=0.2, shift=0):
    n = 1400
    period = np.arange(n)
    age = np.r_[8 + period % 28, period % 7]
    service = np.r_[period % 10 < 10 * old_share, period % 10 < 10 * new_share]
    return pd.DataFrame({"opened_at": END - pd.to_timedelta(age, unit="D"),
                         "service": np.where(service, "A", "B"), "status": "supported",
                         "kind": BEFORE_OUTCOME, "closed_within_7d": np.where(service, 0.2, 0.75) + np.where(age < 7, shift, 0)})


def test_mix_shift_is_distinct_from_change_within_services():
    frame = distribution()
    future = frame.iloc[:500].copy()
    future["opened_at"] = END + pd.Timedelta(hours=1)
    replay = frame.copy()
    replay["kind"] = REPLAY
    out = quality.drift_checks(pd.concat([frame, future, replay], ignore_index=True), END)
    assert out["service_mix_total_variation"] == pytest.approx(0.6)
    assert out["within_service_absolute_change"] == pytest.approx(0)
    assert out["shared_forecast_mass"] == pytest.approx(0.4)
    assert out["forecast_stability_index"] > 0.25
    shifted = quality.drift_checks(distribution(new_share=0.8, shift=0.08), END)
    assert shifted["service_mix_total_variation"] == pytest.approx(0)
    assert shifted["within_service_forecast_change"] == pytest.approx(0.08)


def test_alerts_keep_approved_operating_thresholds_and_cannot_launder_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(quality.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network"))
    store = OpsStore(tmp_path)
    facts = {"calibration_off": {"count": 1000, "value": 0.08, "detail": PRIVATE}}
    assert not quality.evaluate_rules(facts)
    facts["calibration_off"]["value"] = 0.081
    fired = quality.evaluate_rules(facts)
    assert quality.assessable_rules(facts) == {"calibration_off"}
    now = quality.update_alerts(store, fired, "r1")
    assert now["open"][0]["id"] == "calibration_off"
    assert not quality.assessable_rules({"calibration_off": {"value": np.nan, "count": 1000}})
    held = quality.update_alerts(store, [], "r2", assessed=set())
    assert held["open"] and not held["cleared"]
    cleared = quality.update_alerts(store, [], "r3", assessed={"calibration_off"})
    assert cleared["cleared"] and not cleared["open"]
    delivery = quality.deliver(store, fired, test=True, webhook_url="")
    assert not delivery["webhook_configured"]
    assert delivery["records"][0]["text"].startswith("TEST ALERT")
    for obj in (store.read_lines("alerts/history.jsonl"), store.read_lines("alerts/outbox.jsonl"), now, held, cleared):
        assert PRIVATE not in json.dumps(obj)
        assert '"count":' not in json.dumps(obj) and '"value":' not in json.dumps(obj)


def raw_summary():
    return {
        "generated_at_utc": "2026-06-15T16:00:00Z", "trigger": "schedule", "run_id": "20260615T160000Z-abcdef",
        "source": {"snapshot_id": "20260615T152000Z", "retrieved_at_utc": "2026-06-15 15:30:00",
                   "newest_event_boston_time": "2026-06-15 08:30:00.135792", "age_hours": 3.5,
                   "cases_total": 4, "new_services": {PRIVATE: 3}},
        "in_service": {"bundle_id": BUNDLE, "model_version": PRIVATE, "activated_at_utc": "2026-06-15T16:00:00Z",
                       "recipe": "blend_slot_curve_joint_gbm", "reason": PRIVATE},
        "previous_bundle": {"bundle_id": PRIVATE}, "forecasts_stored": {"total": 4500, "by_kind": {PRIVATE: 2}},
        "quality_recent_window": scoring.quality_summary(labelled(), END),
        "drift": quality.drift_checks(distribution(), END),
        "observation": {"cases": 3200, "median_hours_from_opening_to_first_seen": 8.0, "p90_hours_from_opening_to_first_seen": 16.0},
        "alerts": {"open": [{"id": "service_off", "severity": PRIVATE, "detail": PRIVATE, "value": 0.9, "count": 3},
                            {"id": PRIVATE}], "raised_this_run": ["service_off", PRIVATE]},
        "service_probe": {"reachable": True, "url": PRIVATE, "error": PRIVATE, "counters": {"status": 2}, "p95_ms": 1000},
        "jobs": [{"error": PRIVATE}], "cohorts": [{"scored": 4, "pending": 2}], "paused": False,
        "unclassified": PRIVATE, "already_redacted": True,
    }


def test_only_validated_fields_leave_and_roundtripping_is_idempotent():
    raw = raw_summary()
    unchanged = copy.deepcopy(raw)
    safe = disclosure.safe_monitoring(raw)
    serialized = json.dumps(safe, allow_nan=False)
    assert raw == unchanged and PRIVATE not in serialized and "2400" not in serialized
    assert disclosure.safe_monitoring(json.loads(serialized)) == safe
    assert safe["source"]["newest_event_boston_time"] == raw["source"]["newest_event_boston_time"]
    assert safe["source"]["snapshot_id"] == "20260615T152000Z"
    assert safe["in_service"]["bundle_id"] == BUNDLE and safe["in_service"]["model_version"] == "counting-v1"
    assert safe["previous_bundle"] is None
    assert safe["alerts"]["open"][0]["severity"] == "warning"
    assert safe["quality_recent_window"]["state"] == disclosure.QUALIFIED
    assert safe["quality_recent_window"]["primary"]["primary_brier"] == "0.20 to 0.21"
    assert safe["drift"]["service_mix_band"] == "15 points or more"
    assert safe["cohorts"] == [] and not safe["jobs"]


@pytest.mark.parametrize("issue", ["pending", "subset", "tiny_numerator", "tiny_complement", "tiny_interval", "unverified",
                                    "missing_horizon", "duplicate", "nonfinite", "forged_band"])
def test_any_recoverable_or_invalid_panel_is_withheld_entirely(issue):
    raw = raw_summary()
    panel = raw["quality_recent_window"]
    row = panel["by_horizon"][0]
    if issue == "pending":
        panel["primary"]["pending"] = 3
    elif issue == "subset":
        panel["requests"] += 5
    elif issue in ("tiny_numerator", "tiny_complement", "tiny_interval"):
        if issue == "tiny_numerator":
            row["observed_share"] = 4 / 2400
        elif issue == "tiny_complement":
            row = panel["by_horizon"][2]
            row["observed_share"] = 2398 / 2400
        else:
            row["observed_share"] = panel["by_horizon"][1]["observed_share"] - 5 / 2400
        row["gap"] = row["mean_forecast"] - row["observed_share"]
    elif issue == "unverified":
        panel.pop("label_availability")
    elif issue == "missing_horizon":
        panel["by_horizon"] = panel["by_horizon"][1:]
    elif issue == "duplicate":
        panel["by_horizon"].append(row)
    elif issue == "nonfinite":
        row["brier"] = np.inf
    elif issue == "forged_band":
        panel["primary"]["primary_brier"] = PRIVATE
    panel["state"] = disclosure.QUALIFIED
    safe = disclosure.safe_monitoring(raw)
    assert safe["quality_recent_window"]["state"] == disclosure.WITHHELD
    assert safe["quality_recent_window"]["by_horizon"] == []
    assert safe["quality_recent_window"]["primary"]["primary_brier"] is None
    assert disclosure.safe_monitoring(json.loads(json.dumps(safe, allow_nan=False))) == safe


def test_no_legacy_breakdown_survives_weekly_projection():
    raw = raw_summary()
    report = {"generated_at_utc": raw["generated_at_utc"], "data_end_boston_time": raw["source"]["newest_event_boston_time"],
              "forecasts": 4, "open_alerts": raw["alerts"]["open"], "observation": raw["observation"],
              "by_service_recent_window": [{PRIVATE: 1}], "by_opening_week_and_kind": [{PRIVATE: 7}], "recent_window": raw["quality_recent_window"]}
    safe = disclosure.safe_weekly_report(report)
    assert safe["forecasts"] is None and not safe["by_service_recent_window"] and not safe["by_opening_week_and_kind"]
    assert safe["recent_window"]["state"] == disclosure.QUALIFIED and PRIVATE not in json.dumps(safe)
    assert disclosure.safe_weekly_report(json.loads(json.dumps(safe, allow_nan=False))) == safe


@pytest.mark.parametrize("x", [None, "private", 8, True, [], {"id": "bad"}, {"quality_recent_window": {"safe": True, "requests": 3}}])
def test_empty_malformed_or_marked_safe_records_cannot_bypass_the_schema(x):
    for project in (disclosure.safe_monitoring, disclosure.safe_weekly_report, disclosure.safe_alert):
        out = project(x)
        assert project(json.loads(json.dumps(out, allow_nan=False))) == out
        assert "private" not in json.dumps(out)


def test_repeated_forecasts_of_one_case_cannot_fake_sample_size():
    frame = labelled()
    frame["match_key"] = PRIVATE
    with pytest.raises(ValueError, match="Ambiguous") as failure:
        scoring.quality_summary(frame, END)
    assert PRIVATE not in str(failure.value)
    with pytest.raises(ValueError, match="Ambiguous"):
        quality.drift_checks(frame, END)
    frame["kind"] = REPLAY
    assert scoring.quality_summary(frame, END)["primary"]["cases"] == 0


def test_inconsistent_statuses_and_future_receipts_are_not_known_negatives():
    f, r = pair(closed=None)
    f["first_seen_at_utc"] = OBSERVED + pd.Timedelta(days=1)
    assert scoring.with_labels(f, r, END, observed_at_utc=OBSERVED).label_7d.isna().all()
    f, r = pair(closed=None)
    r["latest_is_closed"] = True
    assert scoring.with_labels(f, r, END, observed_at_utc=OBSERVED).label_7d.isna().all()


def test_alert_persistence_requires_evidence_at_service_level(tmp_path):
    store = OpsStore(tmp_path)
    fired = quality.evaluate_rules({"service_off": {"value": 0.14, "count": 700, "detail": PRIVATE}})
    quality.update_alerts(store, fired, "a")
    assert quality.update_alerts(store, [], "b", assessed=set())["open"]
    assert not quality.update_alerts(store, [], "c", assessed={"service_off"})["open"]


def test_older_raw_samples_do_not_get_to_claim_they_are_already_projected():
    safe = disclosure.safe_monitoring(raw_summary())
    safe["quality_recent_window"]["by_horizon"][0]["scored"] = 4
    safe["drift"]["requests_last_7_days"] = 3
    safe["observation"]["cases"] = 3
    safe["already_safe"] = True
    repeated = disclosure.safe_monitoring(safe)
    for key in ("quality_recent_window", "observation", "drift"):
        assert repeated[key]["state"] == disclosure.WITHHELD


def test_model_age_is_distinct_from_snapshot_freshness_and_absent_without_fit_date():
    raw = raw_summary()
    raw["in_service"].update(trained_as_of="2026-04-01 08:30:00", model_age_days=75.123456789)
    safe = disclosure.safe_monitoring(raw)
    assert safe["in_service"]["model_age_days"] == 75.123456789
    assert safe["source"]["age_hours"] == 3.5
    assert disclosure.safe_monitoring(json.loads(json.dumps(safe))) == safe
    raw["in_service"]["model_age_days"] = -1
    assert disclosure.safe_monitoring(raw)["in_service"]["model_age_days"] is None
    raw["in_service"].pop("trained_as_of")
    raw["in_service"]["recipe"] = "service_curve_daily"
    assert disclosure.safe_monitoring(raw)["in_service"]["trained_as_of"] is None


def test_latency_and_error_bands_require_both_tails_to_be_safe():
    raw = raw_summary()
    probe = raw["service_probe"]
    probe.update(prediction_requests=219, p95_ms=450, api_requests=300, error_share=9 / 300)
    result = disclosure.safe_monitoring(raw)["service_probe"]
    assert not {"latency_band", "error_band"}.intersection(result)
    probe.update(prediction_requests=220, error_share=11 / 300)
    result = disclosure.safe_monitoring(raw)
    assert result["service_probe"]["latency_band"] == "over 250 ms"
    assert result["service_probe"]["error_band"] == "over 2 percent"
    assert disclosure.safe_monitoring(json.loads(json.dumps(result))) == result


def test_missing_and_future_filing_data_do_not_create_false_coverage():
    raw = raw_summary()
    raw["drift"]["requests_last_7_days"] = 3
    assert disclosure.safe_monitoring(raw)["drift"]["state"] == disclosure.WITHHELD
    cases = pd.DataFrame({"opened_at": [END + pd.Timedelta(days=1)], "service_raw": [PRIVATE], "neighborhood": [None]})
    checks = quality.data_checks(cases, END)
    assert checks["cases_total"] == 0 and checks["missing_service_share"] is None
    assert PRIVATE not in json.dumps(checks)


def test_small_coverage_complement_and_unverified_historical_windows_are_withheld():
    drift = {"requests_last_7_days": 800, "by_status_last_7_days": {"supported": 791, "limited": 9},
             "share_answered_last_7_days": 791 / 800}
    raw = {"drift": drift}
    assert disclosure.safe_monitoring(raw)["drift"]["state"] == disclosure.WITHHELD
    raw["drift"] = {"requests_last_7_days": 900, "by_status_last_7_days": {"supported": 800, PRIVATE: 100},
                    "share_answered_last_7_days": 800 / 900}
    assert disclosure.safe_monitoring(raw)["drift"]["state"] == disclosure.WITHHELD


@pytest.mark.parametrize("bad", [PRIVATE, pd.NaT, None])
def test_clock_validation_errors_do_not_print_invalid_source_values(bad):
    forecast, registry = pair()
    with pytest.raises(ValueError, match="clock") as err:
        scoring.with_labels(forecast, registry, bad)
    assert PRIVATE not in str(err.value)
    if bad is not None:
        with pytest.raises(ValueError, match="clock") as err:
            scoring.with_labels(forecast, registry, END, observed_at_utc=bad)
        assert PRIVATE not in str(err.value)


def test_fallback_or_degradation_cannot_masquerade_as_latest_active_publication():
    raw = raw_summary()
    raw["service_probe"].update(degraded=True, active_publication=True)
    projected = disclosure.safe_monitoring(raw)
    assert projected["service_probe"]["degraded"] is True
    assert projected["service_probe"]["active_publication"] is False
    assert disclosure.safe_monitoring(json.loads(json.dumps(projected))) == projected


def test_invalid_calibration_claim_cannot_reach_a_quality_report():
    raw = raw_summary()
    raw["quality_recent_window"]["by_horizon"][0]["ece"] = 0
    assert disclosure.safe_monitoring(raw)["quality_recent_window"]["state"] == disclosure.WITHHELD
