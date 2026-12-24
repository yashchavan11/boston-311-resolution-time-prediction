"""The reserved period stays shut until the final evaluation has FINISHED and its saved results check out.

Two rules are tested here.

1. A started evaluation is not a finished one. The log line written when an
   evaluation begins does not open the lock. Only a completion record does,
   and only while the report and the saved forecasts it names are still on
   disk, unchanged.
2. The commands that fit, forecast or score real data ask the lock first.

These tests exist because the first rule of the reserved period was once
broken by hand: a trial of the operator commands built a bundle from the
whole file before the final evaluation had been run
(docs/product/DECISIONS.md, incident I1).
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311 import holdout
from b311.config import FINAL_HOLDOUT_START
from b311.holdout import HoldoutLocked, evaluation_state, is_unlocked, record_completed, record_failed, record_started, require_unlocked, verify_completion
from b311.schema import NEW_SYSTEM

DAY = pd.Timedelta(days=1)
LATER = FINAL_HOLDOUT_START + 20 * DAY
FILES = ["reports/final_evaluation/summary.json", "reports/final_evaluation/by_horizon.csv", "reports/final_evaluation/stored_forecasts.parquet"]


def cases_ending(newest: pd.Timestamp) -> pd.DataFrame:
    """The columns the data cutoff is read from, for a file whose newest event is ``newest``."""
    return pd.DataFrame({
        "source_system": [NEW_SYSTEM, NEW_SYSTEM],
        "opened_at": [newest - 3 * DAY, newest - DAY],
        "closed_at": [newest, pd.NaT],
    })


@pytest.fixture
def root(tmp_path, monkeypatch):
    """An empty project folder that the lock treats as the repository."""
    monkeypatch.setattr(holdout, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(holdout, "UNLOCK_LOG", tmp_path / "reports" / "final_evaluation" / "unlock_log.jsonl")
    return tmp_path


def write_results(root: Path) -> None:
    folder = root / "reports" / "final_evaluation"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_bytes(b'{\n "decision": {"release": "some model"}\n}\n')
    (folder / "by_horizon.csv").write_bytes(b"model,horizon_days,brier\nsome model,7,0.1\n")
    (folder / "stored_forecasts.parquet").write_bytes(b"PAR1 not a real table, the lock only compares bytes PAR1")


def finish_an_evaluation(root: Path, reason=None) -> int:
    run = record_started({"candidate": "some model", "snapshot_id": "s"}, rerun_reason=reason)
    write_results(root)
    record_completed(run, FILES, decision={"release": "some model"}, checks=["saved forecasts reproduce the reported score"])
    return run


class TestBeforeTheReservedPeriod:
    def test_data_that_ends_before_the_reserved_period_needs_no_unlock(self, root):
        require_unlocked(FINAL_HOLDOUT_START - DAY, "a test")
        require_unlocked(FINAL_HOLDOUT_START, "a test")   # everything in such a file happened before the reserved start


class TestStartedIsNotFinished:
    def test_nothing_logged_means_locked(self, root):
        assert evaluation_state()["state"] == "not_started" and not is_unlocked()
        with pytest.raises(HoldoutLocked) as refusal:
            require_unlocked(FINAL_HOLDOUT_START + pd.Timedelta(minutes=1), "building a bundle")
        message = str(refusal.value)
        assert "building a bundle" in message and "23 Nov 2026" in message and "final_evaluation.py" in message

    def test_an_empty_log_file_means_locked(self, root):
        holdout.UNLOCK_LOG.parent.mkdir(parents=True)
        holdout.UNLOCK_LOG.write_text("\n", encoding="utf-8")
        assert evaluation_state()["state"] == "not_started" and not is_unlocked()

    def test_an_evaluation_that_only_started_does_not_unlock(self, root):
        run = record_started({"candidate": "some model", "snapshot_id": "s"})
        assert run == 1 and evaluation_state()["state"] == "started"
        assert not is_unlocked()
        with pytest.raises(HoldoutLocked) as refusal:
            require_unlocked(LATER, "the daily job")
        assert "started" in str(refusal.value) and "not finish" in str(refusal.value)

    def test_results_on_disk_without_a_completion_record_do_not_unlock(self, root):
        record_started({"candidate": "some model"})
        write_results(root)                      # the run wrote files and then died before it could verify and record them
        assert not is_unlocked()

    def test_an_evaluation_that_failed_does_not_unlock(self, root):
        run = record_started({"candidate": "some model"})
        record_failed(run, RuntimeError("the disk filled up"))
        state = evaluation_state()
        assert state["state"] == "failed" and "disk filled up" in state["record"]["error"]
        with pytest.raises(HoldoutLocked) as refusal:
            require_unlocked(LATER, "the daily job")
        assert "failed" in str(refusal.value) and "disk filled up" in str(refusal.value)

    def test_completion_cannot_be_recorded_for_files_that_do_not_exist(self, root):
        run = record_started({"candidate": "some model"})
        with pytest.raises(FileNotFoundError):
            record_completed(run, FILES, decision={}, checks=[])
        assert evaluation_state()["state"] == "started"

    def test_completion_cannot_be_recorded_for_a_run_that_never_started(self, root):
        write_results(root)
        with pytest.raises(ValueError):
            record_completed(1, FILES, decision={}, checks=[])
        run = record_started({"candidate": "some model"})
        with pytest.raises(ValueError):
            record_completed(run + 1, FILES, decision={}, checks=[])


class TestFinishedAndVerified:
    def test_a_finished_evaluation_unlocks(self, root):
        run = finish_an_evaluation(root)
        state = evaluation_state()
        assert state["state"] == "completed" and state["run_number"] == run
        record = verify_completion()
        assert sorted(record["files"]) == sorted(FILES) and all(len(digest) == 64 for digest in record["files"].values())
        assert is_unlocked()
        require_unlocked(LATER, "the daily job")

    @pytest.mark.parametrize("name", FILES)
    def test_a_missing_result_file_locks_again(self, root, name):
        finish_an_evaluation(root)
        (root / name).unlink()
        with pytest.raises(HoldoutLocked) as refusal:
            require_unlocked(LATER, "the daily job")
        assert name in str(refusal.value) and "missing" in str(refusal.value)

    @pytest.mark.parametrize("name", FILES)
    def test_a_changed_result_file_locks_again(self, root, name):
        finish_an_evaluation(root)
        path = root / name
        original = path.read_bytes()
        path.write_bytes(original.replace(b"some model", b"another model") if b"some model" in original else original + b"x")
        with pytest.raises(HoldoutLocked) as refusal:
            require_unlocked(LATER, "the daily job")
        assert name in str(refusal.value) and "changed" in str(refusal.value)
        path.write_bytes(original)
        require_unlocked(LATER, "the daily job")

    def test_line_endings_of_text_files_do_not_matter_but_binary_bytes_do(self, root):
        # Git may check a text file out with Windows line endings on one machine and Unix ones on another.
        finish_an_evaluation(root)
        for name in FILES[:2]:
            path = root / name
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        require_unlocked(LATER, "the daily job")
        table = root / FILES[2]
        table.write_bytes(table.read_bytes().replace(b" ", b"\r\n", 1))
        assert not is_unlocked()

    def test_a_second_run_that_has_not_finished_locks_again(self, root):
        finish_an_evaluation(root)
        second = record_started({"candidate": "some model"}, rerun_reason="a defect was found in how ranges were scored")
        assert second == 2 and evaluation_state()["state"] == "started" and not is_unlocked()
        record_failed(second, ValueError("stopped"))
        assert not is_unlocked()
        third = finish_an_evaluation(root, reason="second attempt stopped before it wrote a report")
        assert third == 3 and is_unlocked()

    def test_a_repeat_run_needs_a_written_reason_whatever_became_of_the_first(self, root):
        record_started({"candidate": "some model"})
        with pytest.raises(ValueError):
            record_started({"candidate": "some model"})                       # the first run never finished: still no quiet repeat
        with pytest.raises(ValueError):
            record_started({"candidate": "some model"}, rerun_reason="   ")
        assert record_started({"candidate": "some model"}, rerun_reason="the first run was stopped by a power cut") == 2

    def test_the_log_is_only_ever_appended_to(self, root):
        finish_an_evaluation(root)
        before = holdout.UNLOCK_LOG.read_text(encoding="utf-8")
        run = record_started({"candidate": "some model"}, rerun_reason="checking the log")
        record_failed(run, RuntimeError("x"))
        after = holdout.UNLOCK_LOG.read_text(encoding="utf-8")
        assert after.startswith(before) and len(after.splitlines()) == len(before.splitlines()) + 2
        events = [json.loads(line)["event"] for line in after.splitlines()]
        assert events == ["started", "completed", "started", "failed"]

    def test_the_evaluation_script_uses_the_lock_s_own_records(self):
        source = (Path(__file__).resolve().parents[1] / "benchmarks" / "new_system" / "final_evaluation.py").read_text(encoding="utf-8")
        for name in ("record_started", "record_failed", "record_completed"):
            assert name in source, f"the script must call {name} so that the lock and the script cannot disagree"


class FakeSnapshots:
    def __init__(self, *args, **kwargs):
        pass

    def load_manifest(self, snapshot_id=None):
        from b311.adapters.projected_snapshot import PROJECTION_VERSION
        from b311.raw_schema import NEW_SYSTEM_ARCHIVE_COLUMNS
        return {"snapshot_id": "20261222T000000Z-test", "content_hash": "0" * 64,
                "resources": [{"family": "new_system", "retrieved_at_utc": "2026-12-22T17:00:00+00:00",
                               "projection_version": PROJECTION_VERSION, "columns": list(NEW_SYSTEM_ARCHIVE_COLUMNS),
                               "schema": {"needs_review": False}}]}


def verified_build(until):
    from b311.dataset import mappings_hash, records_hash
    cases = cases_ending(until).assign(case_key=["example-a", "example-b"], service_raw="invented",
                                      neighborhood_raw="example", closure_class=["resolved", "not_closed"])
    return cases, {"snapshot_content_hash": "0" * 64, "clock_checks_enforced": True,
                   "mappings_hash": mappings_hash(), "records_hash": records_hash(cases)}


class TestTheCommandsRespectIt:
    def test_the_operator_commands_refuse_reserved_data_until_the_evaluation_has_finished(self, monkeypatch, root):
        from b311.ops import cli
        monkeypatch.setattr(cli, "build_cases", lambda *a, **k: verified_build(LATER))
        with pytest.raises(HoldoutLocked):
            cli.load_snapshot(FakeSnapshots(), None, ["new_system"])
        record_started({"candidate": "some model"})
        with pytest.raises(HoldoutLocked):
            cli.load_snapshot(FakeSnapshots(), None, ["new_system"])       # started is not finished
        finish_an_evaluation(root, reason="the first attempt did not finish")
        snapshot = cli.load_snapshot(FakeSnapshots(), None, ["new_system"])
        assert snapshot.snapshot_id == "20261222T000000Z-test" and len(snapshot.cases) == 2

    def test_the_operator_commands_accept_a_file_that_ends_before_the_reserved_period(self, monkeypatch, root):
        from b311.ops import cli
        monkeypatch.setattr(cli, "build_cases", lambda *a, **k: verified_build(FINAL_HOLDOUT_START - 5 * DAY))
        assert len(cli.load_snapshot(FakeSnapshots(), None, ["new_system"]).cases) == 2

    def test_completing_the_evaluation_cannot_replace_source_integrity_checks(self, monkeypatch, root):
        from b311.ops import cli
        finish_an_evaluation(root)
        cases, metadata = verified_build(LATER)
        for bad in ({}, dict(metadata, records_hash="changed"), dict(metadata, clock_checks_enforced=False)):
            monkeypatch.setattr(cli, "build_cases", lambda *a, **k: (cases, bad))
            with pytest.raises(cli.SnapshotError):
                cli.load_snapshot(FakeSnapshots(), None, ["new_system"])

    def test_the_bundle_builder_refuses_before_it_writes_anything(self, monkeypatch, root, tmp_path):
        from b311 import release
        monkeypatch.setattr(release, "SnapshotStore", FakeSnapshots)
        monkeypatch.setattr(release, "build_cases", lambda *a, **k: (cases_ending(LATER), {"records_hash": "x", "build_id": "y"}))
        out = tmp_path / "bundle"
        with pytest.raises(HoldoutLocked):
            release.main(["--out", str(out)])
        record_started({"candidate": "some model"})
        with pytest.raises(HoldoutLocked):
            release.main(["--out", str(out)])
        assert not out.exists()
