"""Tests for the script that runs the one final evaluation.

They use a small synthetic world and a pretend reserved period. No City
data is read. Three things are tested: that each horizon is scored on its
own calendar cohort, that the pass and fail of the criteria lead to the
decision the plan prescribes, and that a run is on record as finished only
after what it saved has been read back and checked.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311 import holdout
from b311.adapters import adapt_new_system
from b311.config import HORIZON_DAYS
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from tests.test_adapters import write_csv
from tests.worlds import new_rows

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("final_evaluation_under_test", ROOT / "benchmarks" / "new_system" / "final_evaluation.py")
fe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe)

T = pd.Timestamp
# Give the invented seven-day cohort enough examples on both sides of the
# event to compare the saved score without exposing a small complement.
START, END = T("2026-10-08 00:00"), T("2026-10-19 08:30")
CANDIDATE = "curve_daily_time_slot"
HEADER = {"candidate": CANDIDATE, "reference": fe.REFERENCE, "no_skill_baseline": fe.NO_SKILL, "snapshot_id": "synthetic"}
KEY = b"a test key that is long enough to be accepted"


def paths_in(root: Path) -> dict:
    folder = root / "reports" / "final_evaluation"
    return dict(report_dir=folder, forecasts_path=folder / fe.STORED_NAME, log_path=folder / "unlock_log.jsonl", root=root, scratch=root / "scratch")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("evaluation-world")
    cases, _ = adapt_new_system(write_csv(folder / "new.csv", NEW_SYSTEM_COLUMNS, new_rows(start="2026-06-01 10:00:00", days=140)))
    return cases


@pytest.fixture(scope="module")
def finished(world, tmp_path_factory):
    """One whole evaluation of the pretend reserved period, run through to its verified finish."""
    root = tmp_path_factory.mktemp("repository")
    paths = paths_in(root)
    result, report = fe.run_evaluation(world, HEADER, candidate=CANDIDATE, reserved_start=START, data_end=END, salt=KEY, log=lambda _m: None, **paths)
    return root, paths, result, report


class TestCohortsAndScores:
    def test_each_horizon_is_scored_only_on_requests_old_enough_for_it(self, world, finished):
        _, _, _, report = finished
        opened = world.loc[world["opened_at"] >= START, "opened_at"]
        opened = opened[opened < END]
        for h in HORIZON_DAYS:
            assert report["cohorts"][int(h)]["requests"] == int((opened <= END - pd.Timedelta(days=h)).sum()), f"{h}-day cohort"
        counts = [report["cohorts"][int(h)]["requests"] for h in HORIZON_DAYS]
        assert counts[0] > counts[1] > counts[2] > 0 and counts[3] == 0 and counts[4] == 0, "a 7-day cohort is not a 14- or 30-day cohort"

    def test_every_model_is_scored_on_the_same_requests(self, finished):
        _, _, result, _ = finished
        scored = {name: (numbers["requests_scored"], numbers["answered_scored"]) for name, numbers in result["summary"].items()}
        assert len(set(scored.values())) == 1 and set(scored) == {CANDIDATE, fe.REFERENCE, fe.NO_SKILL}
        assert all(np.isfinite(numbers["primary_all_requests"]) for numbers in result["summary"].values())

    def test_knowing_the_service_beats_knowing_nothing(self, finished):
        _, _, result, _ = finished
        assert result["summary"][fe.REFERENCE]["primary_all_requests"] < result["summary"][fe.NO_SKILL]["primary_all_requests"]

    def test_the_primary_score_uses_the_seven_day_cohort(self, finished):
        _, _, result, report = finished
        assert result["summary"][CANDIDATE]["requests_scored"] == report["cohorts"][7]["requests"]

    def test_the_calibration_criterion_is_judged_on_the_seven_day_cohort_at_all_three_horizons(self, finished):
        # The plan: "Answered requests" means supported requests in the 7-day cohort. R3 is stated on answered requests.
        # Judging the 1-day forecast on every request a day old would be a different, larger set of requests.
        _, paths, result, report = finished
        saved = pd.read_parquet(paths["forecasts_path"])
        cohort = result["seven_day_cohort"] & result["answered"]
        assert 0 < cohort.sum() < (result["labels"]["closed_within_1d"].notna().to_numpy() & result["answered"]).sum()
        gaps = [abs(float(saved.loc[cohort, f"{CANDIDATE}__closed_within_{h}d"].mean()) - float(result["labels"].loc[cohort, f"closed_within_{h}d"].mean())) for h in (1, 3, 7)]
        assert report["criteria"][CANDIDATE]["R3"]["value"]["largest_average_gap"] == pytest.approx(max(gaps), abs=5e-5)
        table = result["by_horizon"]
        rows = table[(table["model"] == CANDIDATE) & (table["group"] == fe.COHORT_GROUP)]
        assert sorted(rows["horizon_days"]) == [1, 3, 7] and (rows["scored"] == int(cohort.sum())).all()


def criteria_for(passes=("R1", "R2", "R3", "R4", "R6"), failing_services=(), blocks=False, fourteen=True):
    rules = {name: {"passed": name in passes} for name in ("R1", "R2", "R3", "R4", "R6")}
    rules["R5"] = {"passed": not failing_services, "blocks_release": blocks, "value": {"services_over_limit": list(failing_services)}}
    if fourteen is not None:
        rules["fourteen_day_check"] = {"passed": fourteen}
    return rules


def without_r2(rules):
    return {k: v for k, v in rules.items() if k != "R2"}


class TestWhatFollowsFromEachOutcome:
    """Plan, section 5. Each case is one line of "What follows from each outcome"."""

    def test_candidate_passes_everything(self):
        decision = fe.decide({"cand": criteria_for(), fe.REFERENCE: without_r2(criteria_for())}, "cand")
        assert decision["release"] == "cand" and decision["services_released_as_limited"] == [] and decision["show_14_and_30_day_figures"] is True

    def test_candidate_fails_only_the_comparison_with_the_reference(self):
        decision = fe.decide({"cand": criteria_for(passes=("R1", "R3", "R4", "R6")), fe.REFERENCE: without_r2(criteria_for())}, "cand")
        assert decision["release"] == fe.REFERENCE

    def test_candidate_is_badly_calibrated_and_the_reference_is_not(self):
        decision = fe.decide({"cand": criteria_for(passes=("R1", "R2", "R4", "R6")), fe.REFERENCE: without_r2(criteria_for())}, "cand")
        assert decision["release"] == fe.REFERENCE

    @pytest.mark.parametrize("failed", ["R1", "R3", "R4", "R6"])
    def test_a_criterion_failed_by_both_models_means_no_forecast(self, failed):
        passes = tuple(name for name in ("R1", "R2", "R3", "R4", "R6") if name != failed)
        decision = fe.decide({"cand": criteria_for(passes=passes), fe.REFERENCE: without_r2(criteria_for(passes=passes))}, "cand")
        assert decision["release"] is None and "services_released_as_limited" not in decision

    def test_a_few_failing_services_are_released_as_limited_and_do_not_reject_the_model(self):
        decision = fe.decide({"cand": criteria_for(failing_services=["Illegal Parking"]), fe.REFERENCE: without_r2(criteria_for())}, "cand")
        assert decision["release"] == "cand" and decision["services_released_as_limited"] == ["Illegal Parking"]

    def test_failing_services_that_hold_too_many_requests_block_the_model(self):
        blocked = criteria_for(failing_services=["A", "B"], blocks=True)
        assert fe.decide({"cand": blocked, fe.REFERENCE: without_r2(criteria_for())}, "cand")["release"] == fe.REFERENCE
        assert fe.decide({"cand": blocked, fe.REFERENCE: without_r2(blocked)}, "cand")["release"] is None

    def test_a_failed_fourteen_day_check_hides_the_long_horizons_and_nothing_else(self):
        decision = fe.decide({"cand": criteria_for(fourteen=False), fe.REFERENCE: without_r2(criteria_for())}, "cand")
        assert decision["release"] == "cand" and decision["show_14_and_30_day_figures"] is False

    def test_the_limited_services_are_those_of_the_model_that_is_released(self):
        decision = fe.decide({"cand": criteria_for(passes=("R1", "R3", "R4", "R6"), failing_services=["X"]),
                              fe.REFERENCE: without_r2(criteria_for(failing_services=["Y"]))}, "cand")
        assert decision["release"] == fe.REFERENCE and decision["services_released_as_limited"] == ["Y"]

    def test_when_the_reference_is_the_candidate_there_is_no_comparison_to_pass(self):
        assert fe.decide({fe.REFERENCE: without_r2(criteria_for())}, fe.REFERENCE)["release"] == fe.REFERENCE
        assert fe.decide({fe.REFERENCE: without_r2(criteria_for(passes=("R1", "R4", "R6")))}, fe.REFERENCE)["release"] is None


class TestFinishedMeansSavedAndVerified:
    def test_a_finished_run_is_on_record_and_opens_the_lock(self, finished):
        root, paths, _, report = finished
        state = holdout.evaluation_state(paths["log_path"])
        assert state["state"] == "completed" and state["run_number"] == 1 and report["run_number"] == 1
        record = holdout.verify_completion(paths["log_path"], root)
        assert sorted(record["files"]) == ["reports/final_evaluation/by_horizon.csv", "reports/final_evaluation/by_service.csv",
                                           "reports/final_evaluation/stored_forecasts.parquet", "reports/final_evaluation/summary.json"]
        assert len(record["checks"]) == 4 and record["decision"] == report["decision"]
        assert holdout.is_unlocked(paths["log_path"], root)
        events = [json.loads(line)["event"] for line in paths["log_path"].read_text(encoding="utf-8").splitlines()]
        assert events == ["started", "completed"]

    def test_the_saved_forecasts_cannot_point_back_to_a_case(self, finished):
        _, paths, result, report = finished
        saved = pd.read_parquet(paths["forecasts_path"])
        assert list(saved.columns)[:2] == ["match_key", "status"] and not (fe.IDENTIFYING_COLUMNS & set(saved.columns))
        assert all(column.split("__")[0] in (CANDIDATE, fe.REFERENCE, fe.NO_SKILL) for column in saved.columns[2:])
        assert len(saved.columns) == 2 + 3 * len(HORIZON_DAYS), "every model at every horizon, the 30-day one included"
        assert saved["match_key"].str.fullmatch(r"[0-9a-f]{32}").all() and saved["match_key"].is_unique
        assert len(saved) == report["stored_forecasts"]["rows"] == len(result["stored_forecasts"])

    def test_text_results_have_the_same_bytes_on_every_machine(self, finished):
        _, paths, _, _ = finished
        for name in ("summary.json", "by_horizon.csv", "by_service.csv"):
            assert b"\r\n" not in (paths["report_dir"] / name).read_bytes(), name

    def test_an_edited_forecast_is_caught_by_the_read_back_check_and_by_the_lock(self, finished, tmp_path):
        root, _, result, _ = finished
        copy = tmp_path / "copy"
        shutil.copytree(root, copy)
        paths = paths_in(copy)
        saved = pd.read_parquet(paths["forecasts_path"])
        column = f"{CANDIDATE}__closed_within_7d"
        saved.loc[0, column] = 0.5 if abs(saved.loc[0, column] - 0.5) > 1e-6 else 0.25
        saved.to_parquet(paths["forecasts_path"], index=False)
        with pytest.raises(fe.SavedResultsDoNotMatch):
            fe.verify_saved(result, paths["report_dir"], paths["forecasts_path"])
        assert not holdout.is_unlocked(paths["log_path"], copy)

    def test_a_report_that_does_not_say_what_was_computed_is_caught(self, finished, tmp_path):
        root, _, result, _ = finished
        copy = tmp_path / "copy"
        shutil.copytree(root, copy)
        paths = paths_in(copy)
        summary = paths["report_dir"] / "summary.json"
        report = json.loads(summary.read_text(encoding="utf-8"))
        report["summary"][CANDIDATE]["primary_answered"] = 0.01
        summary.write_text(json.dumps(report, indent=1), encoding="utf-8")
        with pytest.raises(fe.SavedResultsDoNotMatch):
            fe.verify_saved(result, paths["report_dir"], paths["forecasts_path"])
        assert not holdout.is_unlocked(paths["log_path"], copy)

    def test_an_identifying_column_in_the_saved_forecasts_is_refused(self, finished, tmp_path):
        _, _, result, _ = finished
        leaky = dict(result, stored_forecasts=result["stored_forecasts"].assign(opened_at=pd.Timestamp("2026-10-10")))
        paths = paths_in(tmp_path)
        fe.write_report(leaky, paths["report_dir"], paths["forecasts_path"], dict(HEADER, run_number=1))
        with pytest.raises(fe.SavedResultsDoNotMatch) as refusal:
            fe.verify_saved(leaky, paths["report_dir"], paths["forecasts_path"])
        assert "opened_at" in str(refusal.value)


class TestStartedIsNotFinished:
    def test_a_run_that_stops_with_an_error_is_recorded_as_failed_and_leaves_the_lock_shut(self, world, tmp_path, monkeypatch):
        paths = paths_in(tmp_path)

        def broken(*args, **kwargs):
            raise RuntimeError("the disk filled up")
        monkeypatch.setattr(fe, "evaluate", broken)
        with pytest.raises(RuntimeError):
            fe.run_evaluation(world, HEADER, candidate=CANDIDATE, reserved_start=START, data_end=END, salt=KEY, log=lambda _m: None, **paths)
        state = holdout.evaluation_state(paths["log_path"])
        assert state["state"] == "failed" and "disk filled up" in state["record"]["error"]
        assert not holdout.is_unlocked(paths["log_path"], tmp_path)
        # The next attempt needs a written reason, and without one nothing is started.
        with pytest.raises(ValueError):
            fe.run_evaluation(world, HEADER, candidate=CANDIDATE, reserved_start=START, data_end=END, salt=KEY, log=lambda _m: None, **paths)
        assert holdout.evaluation_state(paths["log_path"])["run_number"] == 1

    def test_an_interrupted_run_is_a_failed_run(self, world, tmp_path, monkeypatch):
        paths = paths_in(tmp_path)

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt()
        monkeypatch.setattr(fe, "evaluate", interrupted)
        with pytest.raises(KeyboardInterrupt):
            fe.run_evaluation(world, HEADER, candidate=CANDIDATE, reserved_start=START, data_end=END, salt=KEY, log=lambda _m: None, **paths)
        state = holdout.evaluation_state(paths["log_path"])
        assert state["state"] == "failed" and "KeyboardInterrupt" in state["record"]["error"]

    def test_results_that_fail_the_read_back_check_are_not_recorded_as_finished(self, world, finished, tmp_path, monkeypatch):
        _, _, result, _ = finished
        paths = paths_in(tmp_path)
        monkeypatch.setattr(fe, "evaluate", lambda *args, **kwargs: result)

        def mismatch(*args, **kwargs):
            raise fe.SavedResultsDoNotMatch("scoring the saved forecasts gives another number")
        monkeypatch.setattr(fe, "verify_saved", mismatch)
        with pytest.raises(fe.SavedResultsDoNotMatch):
            fe.run_evaluation(world, HEADER, candidate=CANDIDATE, reserved_start=START, data_end=END, salt=KEY, log=lambda _m: None, **paths)
        assert (paths["report_dir"] / "summary.json").exists(), "the files were written"
        assert holdout.evaluation_state(paths["log_path"])["state"] == "failed" and not holdout.is_unlocked(paths["log_path"], tmp_path)

    def test_a_second_attempt_with_a_reason_runs_to_a_verified_finish(self, world, finished, tmp_path, monkeypatch):
        _, _, result, _ = finished
        paths = paths_in(tmp_path)
        holdout.record_failed(holdout.record_started(HEADER, log_path=paths["log_path"]), RuntimeError("stopped"), log_path=paths["log_path"])
        monkeypatch.setattr(fe, "evaluate", lambda *args, **kwargs: result)     # the scoring itself is tested above; this is about the record
        _, report = fe.run_evaluation(world, HEADER, candidate=CANDIDATE, reserved_start=START, data_end=END, salt=KEY, log=lambda _m: None,
                                      rerun_reason="the first attempt stopped before it wrote a report", **paths)
        events = [(json.loads(line)["event"], json.loads(line)["run_number"]) for line in paths["log_path"].read_text(encoding="utf-8").splitlines()]
        assert events == [("started", 1), ("failed", 1), ("started", 2), ("completed", 2)] and report["run_number"] == 2
        assert holdout.is_unlocked(paths["log_path"], tmp_path)


check_spec = importlib.util.spec_from_file_location("thirty_day_check_under_test", ROOT / "benchmarks" / "new_system" / "thirty_day_check.py")
later = importlib.util.module_from_spec(check_spec)
check_spec.loader.exec_module(later)


class TestTheLaterCheckOnStoredForecasts:
    """The 30-day check scores forecasts stored now against records published later, matched by keyed hash alone."""

    def test_stored_forecasts_matched_by_hash_score_the_same_as_at_the_evaluation(self, world, finished):
        _, paths, result, _ = finished
        stored = pd.read_parquet(paths["forecasts_path"])
        got = later.check(stored, world, KEY, reserved_start=START, data_end=END, horizon=7, models=[CANDIDATE, fe.REFERENCE])
        table = result["by_horizon"]
        expected = table[(table["model"] == CANDIDATE) & (table["horizon_days"] == 7) & (table["group"] == "answered requests")].iloc[0]
        row = got["models"][CANDIDATE]["answered requests"]
        assert row["scored"] == int(expected["scored"]) and row["gap"] == pytest.approx(float(expected["gap"]), abs=1e-12) and row["brier"] == pytest.approx(float(expected["brier"]), abs=1e-12)
        assert got["matched_to_a_case"] == len(stored) and got["no_longer_in_the_city_file"] == 0

    def test_more_requests_can_be_scored_once_more_time_has_passed(self, world, finished):
        _, paths, _, _ = finished
        stored = pd.read_parquet(paths["forecasts_path"])
        then = later.check(stored, world, KEY, reserved_start=START, data_end=END, horizon=7, models=[CANDIDATE])
        after = later.check(stored, world, KEY, reserved_start=START, data_end=END + pd.Timedelta(days=5), horizon=7, models=[CANDIDATE])
        assert after["old_enough"] > then["old_enough"], "requests too young on the day of the evaluation are old enough five days later"
        assert after["stored_forecasts"] == then["stored_forecasts"], "the forecasts themselves are the stored ones, never refitted"

    def test_the_wrong_key_is_noticed_instead_of_scoring_nothing(self, world, finished):
        _, paths, _, _ = finished
        with pytest.raises(RuntimeError) as problem:
            later.check(pd.read_parquet(paths["forecasts_path"]), world, b"another key entirely, long enough", reserved_start=START, data_end=END, horizon=7, models=[CANDIDATE])
        assert "key" in str(problem.value)

    def test_the_real_check_refuses_to_run_before_it_is_due(self):
        source = (ROOT / "benchmarks" / "new_system" / "thirty_day_check.py").read_text(encoding="utf-8")
        assert later.DUE == pd.Timestamp("2027-01-20") and later.LIMIT == 0.05
        guards = (ROOT / "b311" / "followup.py").read_text(encoding="utf-8")
        assert "followup.execute(" in source
        assert "if data_end < DUE" in guards and "already exists" in guards and "utc_to_local(_now()) >= DUE" in guards
        assert "build_cases(" not in source and "rerun-reason" not in source
