"""Checks for the standalone synthetic retraining demonstration.

Discovery runs only the quick tests. In a development checkout, run
python -m tests.test_retraining_rehearsal to include the full comparison.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
import unittest
from unittest import mock

if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="2", OMP_THREAD_LIMIT="2", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

import pandas as pd

from benchmarks.service import retraining_rehearsal as demo


def handoff():
    earlier, today = pd.Timestamp("2026-10-15 08:30"), pd.Timestamp("2026-10-16 08:30")
    history = [
        {"data_cutoff": earlier, "bundle_id": "earlier", "manifest_sha256": "a" * 64},
        {"data_cutoff": today, "bundle_id": "today", "manifest_sha256": "b" * 64},
    ]
    observed = pd.to_datetime(["2026-10-16 15:30"] + ["2026-10-17 15:30"] * 3)
    opened = pd.to_datetime(["2026-10-16 " + stamp for stamp in ("08:29:30", "08:30:00", "11:59:30", "12:00:00")])
    window = pd.DataFrame({
        "opened_at": opened, "bundle_data_cutoff": [earlier, earlier, earlier, today],
        "bundle_id": ["earlier"] * 3 + ["today"], "bundle_manifest_sha256": ["a" * 64] * 3 + ["b" * 64],
        "first_seen_at_utc": observed, "predicted_at_utc": observed + pd.Timedelta(minutes=30),
    })
    return window, history


def comparison():
    window, _ = handoff()
    window["match_key"] = ["first", "next", "held", "unavailable"]
    window["service"] = ["Pothole", "Pothole", demo._HELD, "Invented"]
    window["status"] = [demo.scoring.SUPPORTED, demo.scoring.SUPPORTED, "limited", "unsupported"]
    window["kind"] = [demo.predictions.BEFORE_OUTCOME, demo.predictions.AFTER_OUTCOME] * 2
    window["open_at_first_seen"] = [True, False] * 2
    window["label_status"] = "observed"
    window["closing_curve"] = [[.1], [.2], None, None]
    for column in demo.predictions.PROBABILITY_COLUMNS:
        window[column] = [.1, .2, None, None]
    for column in demo.promotion.LABEL:
        window[column] = [0., 1., 0., 1.]
    expected = window.set_index("match_key")[["service", "opened_at"]].rename(columns={"service": "service_raw"})
    return window, expected.iloc[::-1]


def rejected_report():
    model_names = ("champion_as_logged", "challenger_replayed", "simple_baseline_replayed")
    return {"status": "awaiting_approval", "same_recipe_as_champion": True,
            "recommendation": "reject", "requests_in_window": 3000,
            "gates": {k: k != "P3_not_worse_than_simple_baseline" for k in demo.promotion.GATES},
            "metrics": {name: {"cases": 3000, "could_not_forecast": 0} for name in model_names}}


class FastChecks(unittest.TestCase):
    def test_invented_only_no_argument_or_store_injection(self):
        out = io.StringIO()
        with mock.patch.object(demo, "_rehearse") as trial, redirect_stdout(out):
            for flags in (["--source", "untrusted"], ["--store", "untrusted"], ["--approve"], ["--threshold"]):
                self.assertEqual(demo.main(flags), 2)
            with self.assertRaises(TypeError):
                demo.run(store="untrusted")
            trial.assert_not_called()
        self.assertNotIn("untrusted", out.getvalue())

    def test_failure_and_exit_never_repeat_diagnostics_or_change_the_floor(self):
        before = demo.predictor.FLOOR_FILE

        def failure():
            print("untrusted diagnostic")
            raise SystemExit("untrusted failure")

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(demo, "_rehearse", failure), redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(demo.main([]), 1)
        self.assertNotIn("untrusted", out.getvalue() + err.getvalue())
        self.assertEqual(demo.predictor.FLOOR_FILE, before)

    def test_real_gate_sizes_and_no_fixture_floor_override(self):
        self.assertEqual(demo.pipeline.MIN_WINDOW_REQUESTS, 3000)
        self.assertEqual(demo.scoring.SERVICE_MIN_CASES, 200)
        before = demo.predictor.FLOOR_FILE
        if before is None:  # Shared test runs can deliberately lack the deployment floor.
            with self.assertRaises(RuntimeError):
                demo._policy()
        else:
            policy = demo._policy()
            self.assertEqual(policy["released_recipe"], demo.predictor.load_floor()["released_recipe"])
            self.assertIn(demo._HELD, policy["limited_services"])
            self.assertTrue(policy["horizon_notes"]["30"])
        self.assertEqual(demo.predictor.FLOOR_FILE, before)

    def test_future_events_and_information_past_the_fitting_instant_are_rejected(self):
        bound = pd.Timestamp("2026-10-21 08:30")
        when = demo.cutoff_to_utc(bound)
        frame = pd.DataFrame({"opened_at_utc": [when - pd.Timedelta(days=2)],
                              "closed_at_utc": [when - pd.Timedelta(days=1)], "file_last_event_at": [bound]})
        demo._visible(frame, bound)
        for field, stamp in (("opened_at_utc", when), ("closed_at_utc", when),
                             ("file_last_event_at", bound + pd.Timedelta(seconds=1))):
            changed = frame.copy()
            changed.loc[0, field] = stamp
            with self.assertRaises(RuntimeError):
                demo._visible(changed, bound)

    def test_noon_switch_is_inclusive_and_morning_snapshot_is_exclusive(self):
        window, history = handoff()
        demo._timing(window, history)
        for index, field, value in (
            (3, "bundle_id", "earlier"), (2, "bundle_id", "today"),
            (3, "bundle_manifest_sha256", "a" * 64),
            (2, "bundle_data_cutoff", history[1]["data_cutoff"]),
            (1, "first_seen_at_utc", window.at[0, "first_seen_at_utc"]),
            (3, "predicted_at_utc", window.at[3, "first_seen_at_utc"]),
        ):
            altered = window.copy()
            altered.at[index, field] = value
            with self.assertRaises(RuntimeError):
                demo._timing(altered, history)

    def test_even_a_missing_or_duplicate_unanswered_filing_blocks_the_comparison(self):
        window, expected = comparison()
        answer = demo._coverage(window, expected, {demo._HELD})
        self.assertEqual(list(answer), [True, True, False, False])
        with self.assertRaises(RuntimeError):
            demo._coverage(window.iloc[:-1], expected, {demo._HELD})
        with self.assertRaises(RuntimeError):
            demo._coverage(window, expected.iloc[:-1], {demo._HELD})
        with self.assertRaises(RuntimeError):
            demo._coverage(window, expected, {demo._HELD, "Pothole"})

    def test_disclosure_label_and_alignment_errors_are_not_ignored(self):
        window, expected = comparison()
        for index, key, value in (
            (3, "match_key", "held"), (1, "service", "Other"), (1, "opened_at", window.at[0, "opened_at"]),
            (1, "kind", demo.predictions.REPLAY), (1, "open_at_first_seen", True),
            (0, "label_status", "missing"), (0, "label_7d", None), (1, "closed_within_1d", None),
            (2, "status", "supported"), (2, "closed_within_1d", .3), (3, "closing_curve", [.1]),
        ):
            altered = window.copy()
            altered.at[index, key] = value
            with self.assertRaises(RuntimeError):
                demo._coverage(altered, expected, {demo._HELD})

    def test_partial_comparison_and_false_recommendation_are_rejected(self):
        self.assertEqual(demo._decision(rejected_report(), 3000), ("simple_baseline",))
        for damage in ("fewer", "incomplete", "unpaired", "unknown_gate", "wrong_decision"):
            report = rejected_report()
            if damage == "fewer":
                report["requests_in_window"] = 2999
            elif damage == "incomplete":
                report["metrics"]["challenger_replayed"]["could_not_forecast"] = 1
            elif damage == "unpaired":
                report["metrics"]["simple_baseline_replayed"]["cases"] -= 1
            elif damage == "unknown_gate":
                report["gates"]["custom"] = True
            else:
                report["recommendation"] = "verify_budget"
            with self.assertRaises(RuntimeError):
                demo._decision(report, 3000)


if __name__ == "__main__":
    class FullComparison(unittest.TestCase):
        def test_real_synthetic_writer_and_comparison(self):
            result = demo.run()
            self.assertEqual(result["mode"], "invented_rehearsal")
            self.assertEqual(result["comparison_size"], "passed")
            self.assertEqual(result["handoff"], "verified")
            self.assertEqual(result["incumbent"], "unchanged")
            self.assertEqual(result["holds"], "preserved")
            self.assertEqual(result["writer_coverage"], "verified_including_abstentions")
            self.assertEqual(bool(result["failed_checks"]), result["comparison"] == "rejected")
            if result["failed_checks"] or result["monitoring"] == "critical_open":
                self.assertEqual(result["missing_budget"], "not_exercised")
                self.assertEqual(result["failed_smoke_check"], "not_exercised")
            else:
                self.assertEqual(result["missing_budget"], "refused")
                self.assertEqual(result["failed_smoke_check"], "rolled_back")

    unittest.main()
