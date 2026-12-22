"""Tests for the durable store and the case registry of the monitoring loop."""

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.ops.registry import empty_registry, match_keys, reconcile
from b311.ops.store import Locked, OpsStore, Paused, StoreError
from tests.test_adapters import new_row
from tests.test_target_and_features import cases_from, stamp

T = pd.Timestamp
SALT = b"test-salt"


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class TestStore:
    def test_write_once_refuses_to_change_a_file(self, tmp_path):
        store = OpsStore(tmp_path)
        store.write_once("predictions/a.bin", b"first")
        store.write_once("predictions/a.bin", b"first")                      # the same bytes again: nothing to do
        with pytest.raises(StoreError):
            store.write_once("predictions/a.bin", b"second")
        assert store.path("predictions/a.bin").read_bytes() == b"first"

    def test_atomic_write_leaves_no_temporary_file(self, tmp_path):
        store = OpsStore(tmp_path)
        store.write_json("monitoring/latest.json", {"a": 1})
        store.write_json("monitoring/latest.json", {"a": 2})
        assert store.read_json("monitoring/latest.json") == {"a": 2}
        assert [p.name for p in store.path("monitoring").iterdir()] == ["latest.json"]
        assert store.read_json("monitoring/absent.json", default={"x": 0}) == {"x": 0}

    def test_lock_stops_a_second_run_and_a_dead_one_is_taken_over(self, tmp_path):
        store = OpsStore(tmp_path)
        with store.lock("daily"):
            with pytest.raises(Locked):
                with store.lock("daily"):
                    pass
            with store.lock("weekly"):                                       # another job is not affected
                pass
        with store.lock("daily"):                                            # released on exit
            pass
        store.path("locks", "daily.lock").write_text('{"token": "dead", "taken_at_unix": %f}' % (time.time() - 7200))
        with store.lock("daily", limit_seconds=3600):                        # two hours old: the earlier run died
            pass
        assert not store.path("locks", "daily.lock").exists()

    def test_run_log_records_success_failure_and_how_it_was_started(self, tmp_path):
        store = OpsStore(tmp_path)
        with store.run("daily", trigger="simulation") as run:
            run["steps"].append({"name": "refresh", "ok": True})
        with pytest.raises(ValueError):
            with store.run("daily", trigger="manual"):
                raise ValueError("source unreachable")
        runs = store.runs("daily")
        assert sorted(r["status"] for r in runs) == ["failed", "succeeded"]
        failed = next(r for r in runs if r["status"] == "failed")
        assert failed["error"] == "ValueError: source unreachable" and failed["trigger"] == "manual" and "finished_at_utc" in failed
        assert next(r for r in runs if r["status"] == "succeeded")["trigger"] == "simulation"
        assert not store.path("locks", "daily.lock").exists(), "a failed run releases its lock"

    def test_pause_switch(self, tmp_path):
        store = OpsStore(tmp_path)
        store.pause("investigating a feed problem")
        with pytest.raises(Paused):
            with store.run("daily"):
                raise AssertionError("must not run while paused")
        assert store.runs("daily")[0]["status"] == "paused" and "feed problem" in store.runs("daily")[0]["note"]
        with store.run("send_test_alert", respect_pause=False):              # an operator command still works
            pass
        store.resume()
        with store.run("daily"):
            pass
        assert store.runs("daily")[0]["status"] == "succeeded"

    def test_second_run_of_the_same_job_is_recorded_as_skipped(self, tmp_path):
        store = OpsStore(tmp_path)
        with store.run("daily"):
            with pytest.raises(Locked):
                with store.run("daily"):
                    pass
        assert sorted(r["status"] for r in store.runs("daily")) == ["skipped_locked", "succeeded"]


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def snapshot(tmp_path, name, rows):
    return cases_from(tmp_path, rows, name=f"{name}.csv")


DAY1 = [
    new_row("BCS-00000001", stamp("2026-12-01 09:00:00")),                                         # open
    new_row("BCS-00000002", stamp("2026-12-01 10:00:00"), stamp("2026-12-01 15:00:00")),           # closed before we ever saw it
    new_row("BCS-00000003", stamp("2026-12-01 11:00:00")),
    new_row("BCS-00000004", stamp("2026-12-01 12:00:00")),
]
DAY2 = [
    new_row("BCS-00000001", stamp("2026-12-01 09:00:00"), stamp("2026-12-02 08:00:00")),           # now closed
    new_row("BCS-00000002", stamp("2026-12-01 10:00:00"), stamp("2026-12-01 15:00:00")),
    new_row("BCS-00000003", stamp("2026-12-01 11:00:00"), service_name="Street Light Outage", case_topic="Street Light Outage"),   # re-categorised
    new_row("BCS-00000005", stamp("2026-12-02 07:00:00")),                                         # new; case 4 has vanished
]
DAY3 = [
    new_row("BCS-00000001", stamp("2026-12-01 09:00:00")),                                         # reopened
    new_row("BCS-00000002", stamp("2026-12-01 10:00:00"), stamp("2026-12-03 09:00:00"), closure_reason="Noted"),   # closure rewritten
    new_row("BCS-00000003", stamp("2026-12-01 11:00:00"), service_name="Street Light Outage", case_topic="Street Light Outage"),
    new_row("BCS-00000004", stamp("2026-12-01 12:00:00"), stamp("2026-12-03 10:00:00")),           # back, and closed
    new_row("BCS-00000005", stamp("2026-12-02 07:00:00")),
]
SEEN = [T("2026-12-02 15:00"), T("2026-12-03 15:00"), T("2026-12-04 15:00")]


class TestRegistry:
    def run(self, tmp_path):
        registry, events = None, []
        new_rows = []
        for i, rows in enumerate((DAY1, DAY2, DAY3)):
            registry, event, fresh = reconcile(registry, snapshot(tmp_path, f"d{i}", rows), f"snap{i + 1}", SEEN[i], SALT)
            events.append(event); new_rows.append(fresh)
        return registry, events, new_rows

    def key(self, number):
        return match_keys(pd.Series([f"new_system:BCS-{number:08d}"]), SALT).iloc[0]

    def test_keys_are_stable_and_hide_the_case_number(self):
        keys = match_keys(pd.Series(["new_system:BCS-00000001", "new_system:BCS-00000002", "new_system:BCS-00000001"]), SALT)
        assert keys[0] == keys[2] != keys[1] and len(keys[0]) == 32 and "BCS" not in keys[0] and "00000001" not in keys[0]
        assert match_keys(pd.Series(["new_system:BCS-00000001"]), b"another salt")[0] != keys[0]
        with pytest.raises(ValueError):
            match_keys(pd.Series(["x"]), b"")

    def test_first_sight(self, tmp_path):
        registry, events, new_rows = self.run(tmp_path)
        assert events[0]["new_cases"] == 4 and events[0]["new_cases_already_closed"] == 1 and events[0]["cases_in_registry"] == 4
        assert len(new_rows[0]) == 4 and len(new_rows[1]) == 1 and len(new_rows[2]) == 0
        row = registry.set_index("match_key").loc[self.key(2)]
        assert not row["open_at_first_seen"] and row["first_closure_at"] == T("2026-12-01 15:00:00") and row["first_seen_snapshot"] == "snap1"
        assert registry.set_index("match_key").loc[self.key(1), "open_at_first_seen"]
        assert "case_id" not in registry.columns and not registry.astype(str).apply(lambda c: c.str.contains("BCS-")).any().any()

    def test_the_first_closure_is_kept_when_the_city_changes_its_mind(self, tmp_path):
        registry, events, _ = self.run(tmp_path)
        by = registry.set_index("match_key")
        one = by.loc[self.key(1)]                                # open, closed on day 2, reopened on day 3
        assert one["first_closure_at"] == T("2026-12-02 08:00:00") and one["first_closure_seen_snapshot"] == "snap2"
        assert not one["latest_is_closed"] and one["times_reopened"] == 1
        two = by.loc[self.key(2)]                                # closure time and kind rewritten on day 3
        assert two["first_closure_at"] == T("2026-12-01 15:00:00") and two["first_closure_class"] == "resolved"
        assert two["latest_closed_at"] == T("2026-12-03 09:00:00") and two["latest_closure_class"] == "noted" and two["times_closure_changed"] == 1
        assert events[1]["newly_closed"] == 1 and events[2]["reopened"] == 1 and events[2]["closure_changed"] == 1

    def test_changes_to_details_are_counted_and_first_values_kept(self, tmp_path):
        registry, events, _ = self.run(tmp_path)
        three = registry.set_index("match_key").loc[self.key(3)]
        assert three["service_first"] == "Pothole" and three["latest_service"] == "Street Light Outage" and three["times_details_changed"] == 1
        assert events[1]["details_changed"] == 1 and events[2]["details_changed"] == 0

    def test_disappearing_and_reappearing(self, tmp_path):
        registry, events, _ = self.run(tmp_path)
        assert events[1]["disappeared"] == 1 and events[1]["currently_missing"] == 1
        assert events[2]["reappeared"] == 1 and events[2]["currently_missing"] == 0
        four = registry.set_index("match_key").loc[self.key(4)]
        assert four["times_reappeared"] == 1 and four["missing_since_snapshot"] is None and four["first_closure_at"] == T("2026-12-03 10:00:00")
        assert len(registry) == 5, "a case that vanished stays in the registry"

    def test_same_snapshot_twice_changes_nothing(self, tmp_path):
        registry, _, _ = self.run(tmp_path)
        again, event, fresh = reconcile(registry, snapshot(tmp_path, "again", DAY3), "snap3", SEEN[2], SALT)
        pd.testing.assert_frame_equal(registry, again)
        assert len(fresh) == 0 and event["new_cases"] == event["newly_closed"] == event["reopened"] == event["closure_changed"] == 0

    def test_duplicate_rows_in_one_snapshot_are_counted_once(self, tmp_path):
        registry, event, fresh = reconcile(None, snapshot(tmp_path, "dup", DAY1), "snap1", SEEN[0], SALT)
        doubled = pd.concat([snapshot(tmp_path, "dup2", DAY1)] * 2, ignore_index=True)
        registry2, event2, fresh2 = reconcile(None, doubled, "snap1", SEEN[0], SALT)
        pd.testing.assert_frame_equal(registry, registry2)
        assert event2["duplicate_rows_in_snapshot"] == 4 and len(fresh2) == 4

    def test_survives_a_round_trip_through_storage(self, tmp_path):
        registry, _, _ = self.run(tmp_path)
        registry.to_parquet(tmp_path / "r.parquet", index=False)
        loaded = pd.read_parquet(tmp_path / "r.parquet")
        again, event, _ = reconcile(loaded, snapshot(tmp_path, "rt", DAY3), "snap3", SEEN[2], SALT)
        assert event["new_cases"] == 0 and len(again) == 5
        assert again.set_index("match_key").loc[self.key(1), "first_closure_at"] == T("2026-12-02 08:00:00")
        assert list(empty_registry().columns) == list(registry.columns)
