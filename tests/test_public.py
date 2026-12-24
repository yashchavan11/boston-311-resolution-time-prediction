"""Projection tests use invented dictionaries, independent of data and bundle versions."""

import json

import pytest

from b311.serving import public

PRIVATE = "unused-private-value"
POLICY = {"forecasts_released": True, "released_recipe": "test", "limited_services": {"Held": PRIVATE},
          "longest_horizon_days": 30, "horizon_notes": {"30": PRIVATE}, "basis": PRIVATE}
EXTRA = {"sensitive": PRIVATE, "unreviewed": {PRIVATE: True}}
METADATA = {"model_version": "demo", "bundle_id": "demo+v2", "data_cutoff_boston_time": "2025-04-03T08:30:00"}
RULES = {"support_rule": {"cases_for_a_forecast": 100, **EXTRA}, "horizons_days": [1, 3, 7, 14, 30], "release_policy": POLICY}


def check(data):
    payload = json.dumps(data)
    assert PRIVATE not in payload
    assert all(field not in payload for field in EXTRA)


def test_options_excludes_all_group_statistics_and_operator_free_text():
    entries = [{"name": "Test", "status": state, "recent_cases_closed": EXTRA, "what_happened_so_far": [EXTRA],
                "recent_cases_old_enough": EXTRA, "closure_kinds": EXTRA, "days_of_history": 93, "reason": PRIVATE, **EXTRA}
               for state in ("unsupported", "limited", "supported")]
    result = public.options({"services": entries, "neighborhoods": ["Here"], **RULES, **EXTRA})
    check(result)
    assert all(set(s) == {"name", "status", "horizons"} for s in result["services"])
    assert result["support_rule"] == {"cases_for_a_forecast": 100}
    assert result["release_policy"]["limited_services"] == {"Held": None}
    assert POLICY["limited_services"]["Held"] == PRIVATE


def test_model_excludes_unreviewed_evaluation_and_provenance():
    result = public.model({"recipe": "demo", "description": "Invented", "provenance": {"cases_counted": PRIVATE, **EXTRA},
                           "evaluation": {"summary": PRIVATE, "tables": [EXTRA]}, "enforced_floor": {"limited_services": ["Held"], **EXTRA},
                           **METADATA, **RULES, **EXTRA})
    check(result)
    assert result["evaluation"] == result["provenance"] == {}
    assert result["enforced_floor"]["limited_services"] == ["Held"]


def example(status):
    return {"status": status, "request": {"service": "Example", "asked_at_boston_time": "2025-04-03T19:20:00", **EXTRA},
            "data_age_hours": 12, "data_is_stale": False, "estimate": {
                "closed_within": [{"days": 7, "probability": 0.4, **EXTRA}, {"days": 30, "probability": 0.7, "validation": PRIVATE}],
                "longest_horizon_days": 30, "range_days": {"meaning": PRIVATE, "low": 2.0, "high": None, **EXTRA}, **EXTRA},
            "evidence": EXTRA, "what_happened_so_far": [EXTRA], "closure_kinds": EXTRA, "notes": [PRIVATE],
            "official_311_url": PRIVATE, "open_requests": EXTRA, **METADATA, **EXTRA}


@pytest.mark.parametrize("state", ["supported", "limited", "unsupported", "unavailable"])
def test_prediction_never_reflects_bundle_counts_or_notes(state):
    data = example(state)
    result = public.prediction(data)
    check(result)
    assert result["closure_kinds"] is result["evidence"] is result["what_happened_so_far"] is None
    assert data["evidence"] == EXTRA
    if state == "supported":
        points = result["estimate"]["closed_within"]
        assert points[0] == {"days": 7, "probability": 0.4}
        assert result["notes"] == [points[1]["validation"]]
    else:
        assert result["estimate"] is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, -0.1, 1.1, True, EXTRA])
def test_unknown_numeric_field_type_and_invalid_probabilities_are_rejected_without_logging(value):
    raw = example("supported")
    raw["estimate"]["closed_within"][0]["probability"] = value
    with pytest.raises(ValueError) as exc:
        public.prediction(raw)
    assert PRIVATE not in str(exc.value)


def test_nonmonotone_forecast_refused():
    raw = example("supported")
    raw["estimate"]["closed_within"][0]["probability"] = 0.8
    with pytest.raises(ValueError):
        public.prediction(raw)


@pytest.mark.parametrize("snapshot,allowed", [
    ("20250215T123456Z", True), ("20250230T123456Z", False), ("20250101T236199Z", False),
    ("20250215T123456Z-extra", False), ("", False), (None, False), (EXTRA, False)
])
def test_public_model_retains_only_valid_snapshot_dates_for_staging(snapshot, allowed):
    raw = {"recipe": "demo", "provenance": {"snapshot_id": snapshot, **EXTRA}, **METADATA, **RULES}
    raw["horizons_days"] = [1.0, 3.0, 7.0, 14.0, 30.0]
    result = public.model(raw)
    assert result["provenance"] == ({"snapshot_id": snapshot} if allowed else {})
    assert all(type(day) is int for day in result["horizons_days"])
    assert "validated on development data only" in result["release_policy"]["horizon_notes"]["30"]
    check(result)
