"""The reserved period stays shut until the final evaluation has logged its start.

These tests exist because the rule was once broken by hand: a trial of the
operator commands built a bundle from the whole file before the final
evaluation had been run (docs/product/DECISIONS.md, incident I1).
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311 import holdout
from b311.config import FINAL_HOLDOUT_START
from b311.holdout import HoldoutLocked, is_unlocked, require_unlocked
from b311.schema import NEW_SYSTEM

DAY = pd.Timedelta(days=1)


def cases_ending(newest: pd.Timestamp) -> pd.DataFrame:
    """The two columns the data cutoff is read from, for a file whose newest event is ``newest``."""
    return pd.DataFrame({
        "source_system": [NEW_SYSTEM, NEW_SYSTEM],
        "opened_at": [newest - 3 * DAY, newest - DAY],
        "closed_at": [newest, pd.NaT],
    })


class TestTheLock:
    def test_data_that_ends_before_the_reserved_period_needs_no_unlock(self, tmp_path):
        log = tmp_path / "unlock_log.jsonl"
        require_unlocked(FINAL_HOLDOUT_START - DAY, "a test", log)
        require_unlocked(FINAL_HOLDOUT_START, "a test", log)   # everything in such a file happened before the reserved start

    def test_data_that_reaches_into_the_reserved_period_is_refused_while_no_evaluation_is_logged(self, tmp_path):
        log = tmp_path / "unlock_log.jsonl"
        assert not is_unlocked(log)
        with pytest.raises(HoldoutLocked) as refusal:
            require_unlocked(FINAL_HOLDOUT_START + pd.Timedelta(minutes=1), "building a bundle", log)
        message = str(refusal.value)
        assert "building a bundle" in message and "23 Nov 2026" in message and "final_evaluation.py" in message

    def test_an_empty_log_file_does_not_unlock(self, tmp_path):
        log = tmp_path / "unlock_log.jsonl"
        log.write_text("\n", encoding="utf-8")
        assert not is_unlocked(log)
        with pytest.raises(HoldoutLocked):
            require_unlocked(FINAL_HOLDOUT_START + DAY, "a test", log)

    def test_once_the_evaluation_has_logged_its_start_later_data_is_allowed(self, tmp_path):
        log = tmp_path / "unlock_log.jsonl"
        log.write_text('{"run_number": 1}\n', encoding="utf-8")
        assert is_unlocked(log)
        require_unlocked(FINAL_HOLDOUT_START + 30 * DAY, "a test", log)

    def test_the_evaluation_script_and_the_lock_read_the_same_log(self):
        source = (Path(__file__).resolve().parents[1] / "benchmarks" / "new_system" / "final_evaluation.py").read_text(encoding="utf-8")
        assert "UNLOCK_LOG" in source, "the script must write the log the lock looks for"
        assert holdout.UNLOCK_LOG.as_posix().endswith("reports/final_evaluation/unlock_log.jsonl")


class FakeSnapshots:
    def __init__(self, *args, **kwargs):
        pass

    def load_manifest(self, snapshot_id=None):
        return {"snapshot_id": "20261222T000000Z-test", "content_hash": "0" * 64,
                "resources": [{"family": "new_system", "retrieved_at_utc": "2026-12-22T17:00:00+00:00"}]}


class TestTheCommandsRespectIt:
    def test_the_operator_commands_refuse_a_file_that_reaches_into_the_reserved_period(self, monkeypatch, tmp_path):
        from b311.ops import cli
        late = cases_ending(FINAL_HOLDOUT_START + 20 * DAY)
        monkeypatch.setattr(cli, "build_cases", lambda *a, **k: (late, {}))
        monkeypatch.setattr(holdout, "UNLOCK_LOG", tmp_path / "unlock_log.jsonl")
        with pytest.raises(HoldoutLocked):
            cli.load_snapshot(FakeSnapshots(), None, ["new_system"])
        (tmp_path / "unlock_log.jsonl").write_text('{"run_number": 1}\n', encoding="utf-8")
        snapshot = cli.load_snapshot(FakeSnapshots(), None, ["new_system"])
        assert snapshot.snapshot_id == "20261222T000000Z-test" and len(snapshot.cases) == 2

    def test_the_operator_commands_accept_a_file_that_ends_before_it(self, monkeypatch, tmp_path):
        from b311.ops import cli
        early = cases_ending(FINAL_HOLDOUT_START - 5 * DAY)
        monkeypatch.setattr(cli, "build_cases", lambda *a, **k: (early, {}))
        monkeypatch.setattr(holdout, "UNLOCK_LOG", tmp_path / "unlock_log.jsonl")
        assert len(cli.load_snapshot(FakeSnapshots(), None, ["new_system"]).cases) == 2

    def test_the_bundle_builder_refuses_before_it_writes_anything(self, monkeypatch, tmp_path):
        from b311 import release
        late = cases_ending(FINAL_HOLDOUT_START + 20 * DAY)
        monkeypatch.setattr(release, "SnapshotStore", FakeSnapshots)
        monkeypatch.setattr(release, "build_cases", lambda *a, **k: (late, {"records_hash": "x", "build_id": "y"}))
        monkeypatch.setattr(holdout, "UNLOCK_LOG", tmp_path / "unlock_log.jsonl")
        out = tmp_path / "bundle"
        with pytest.raises(HoldoutLocked):
            release.main(["--out", str(out)])
        assert not out.exists()
