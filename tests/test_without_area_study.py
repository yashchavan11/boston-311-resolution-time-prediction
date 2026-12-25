"""Synthetic control-flow rehearsal. All inputs, receipts and destinations are simulated."""
from io import StringIO
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.new_modeling import without_area_study as study
from benchmarks.new_modeling.maturity_replay import StudyError

HEAD = "a" * 40
SOURCE = "b" * 64
TIME = "2026-12-25T06:00:00Z"


def deny(*args, **kwargs):
    pytest.fail("Unexpected external access")


@pytest.fixture(autouse=True)
def sealed(monkeypatch):
    monkeypatch.setattr(study, "subprocess", SimpleNamespace(run=deny))
    monkeypatch.setattr(study.data, "load_development", deny)
    monkeypatch.setattr(study.prior, "reference", deny)
    monkeypatch.setattr(study.model, "refit", deny)
    monkeypatch.setattr(study.output, "write", deny)


@pytest.mark.parametrize("damage", ["dirty", "plan", "same", "branch", "none"])
def test_plan_and_source_must_be_distinct_clean_revisions(monkeypatch, damage):
    queried = []

    def git(args, **kwargs):
        assert args[:3] == ["git", "--no-optional-locks", "--no-replace-objects"]
        command, *tail = args[5:]
        queried.append(command)
        if command == "rev-parse" and tail == ["HEAD"]:
            result = study.model.PLAN if damage == "same" else HEAD
        elif command == "rev-parse":
            result = "changed" if damage == "plan" and tail[0].startswith(HEAD) else "fixed"
        elif command == "status":
            result = "uncommitted" if damage == "dirty" else ""
        elif command == "branch":
            result = "other" if damage == "branch" else "research/new-modeling"
        else:
            assert command in ("merge-base", "cat-file")
            result = ""
        return SimpleNamespace(stdout=result)

    monkeypatch.setattr(study, "subprocess", SimpleNamespace(run=git))
    if damage == "none":
        assert study.revision() == HEAD
        assert "merge-base" in queried and queried.count("cat-file") == len(study.MODULES)
    else:
        with pytest.raises(StudyError):
            study.revision()


def test_only_explicit_offline_development_flag_is_accepted(monkeypatch, capsys):
    monkeypatch.setattr(study, "run", deny)
    for args in ([], ["--development", "extra"], ["--input", "untrusted"]):
        assert study.main(args) == 2
    assert "untrusted" not in capsys.readouterr().out


class Memory:
    """Minimal path surface for testing refusal, collisions and ordering without a disk."""
    def __init__(self, name="", entries=None):
        self.name = name
        self.entries = {} if entries is None else entries

    def __truediv__(self, tail):
        return Memory(self.name + "/" + tail, self.entries)

    @property
    def parent(self):
        return Memory(self.name.rsplit("/", 1)[0], self.entries)

    def exists(self):
        return self.name in self.entries

    def is_symlink(self):
        return False

    def resolve(self):
        return self

    def is_relative_to(self, root):
        return self.name.startswith(root.name + "/")

    def mkdir(self, *, parents, exist_ok):
        assert parents and not exist_ok
        self.add(None)

    def add(self, value):
        if self.exists():
            raise FileExistsError
        self.entries[self.name] = value

    def open(self, mode, **kwargs):
        assert mode == "x"
        owner = self

        class File(StringIO):
            def fileno(self):
                return -1

            def close(self):
                if not self.closed:
                    owner.entries[owner.name] = self.getvalue()
                super().close()

        self.add("")
        return File()


@pytest.fixture
def memory(monkeypatch):
    fake = Memory()
    monkeypatch.setattr(study.data, "ROOT", fake)
    monkeypatch.setattr(study, "_stamp", lambda: TIME)
    monkeypatch.setattr(study, "os", SimpleNamespace(fsync=lambda fd: None))
    return fake


@pytest.mark.parametrize("old", ["reports", "outputs"])
def test_a_prior_result_or_an_interrupted_attempt_forbids_restart(monkeypatch, memory, old, capsys):
    (memory / old / study.NAME).add("untouched")
    monkeypatch.setattr(study, "revision", deny)
    before = memory.entries.copy()
    assert study.main(["--development"]) == 1
    assert memory.entries == before and "untouched" not in capsys.readouterr().out


def test_exclusive_receipt_is_immutable_in_memory(memory):
    folder = memory / "synthetic"
    study.receipt(folder, "started", TIME, HEAD, SOURCE)
    original = memory.entries.copy()
    with pytest.raises(FileExistsError):
        study.receipt(folder, "started", TIME, HEAD, "changed")
    assert memory.entries == original
    with pytest.raises(StudyError):
        study.receipt(folder, "unreviewed", TIME, HEAD, SOURCE)


@pytest.mark.parametrize("fail", ["pilot", "control", "fit", "refit", "changed", "stage", "none"])
def test_single_attempt_order_and_sanitized_interruption(monkeypatch, memory, fail, capsys):
    stages = []
    fresh, view, masks, fixed = object(), object(), object(), object()
    simple = {s: {"control": object()} for s in study.model.SCHEDULES}
    estimates = {s: {"fit": object()} for s in study.model.SCHEDULES}

    def mark(key):
        stages.append(key)
        if key == fail:
            raise ValueError("unreviewed failure content")

    def verify(v, pop, methods, source, *, refitted=False):
        assert v is view and pop is masks and source is fixed
        assert ("fit" in methods) is refitted
        mark("refit" if refitted else "control")

    def fit(cases, query, v, methods):
        assert cases is query is fresh and v is view and methods is simple
        mark("fit")
        return estimates, 1.0

    def publish(folder, tables):
        mark("stage")
        folder.add("synthetic")

    monkeypatch.setattr(study, "revision", lambda: HEAD)
    monkeypatch.setattr(study, "identity", lambda: "changed" if fail == "changed" and "refit" in stages else SOURCE)
    monkeypatch.setattr(study.stats, "_verify_configuration", lambda: None)
    monkeypatch.setattr(study.prior, "reference", lambda: fixed)
    monkeypatch.setattr(study.data, "load_development", lambda: fresh)
    monkeypatch.setattr(study.stats, "pilot", lambda _: mark("pilot"))
    monkeypatch.setattr(study.m5, "five_minutes", lambda x: x)
    monkeypatch.setattr(study, "prepare", lambda _: view)
    monkeypatch.setattr(study.stats, "populations", lambda _: masks)
    monkeypatch.setattr(study.stats, "_check_cohorts", lambda *_: mark("cohorts"))
    monkeypatch.setattr(study.model, "controls", lambda *_: simple)
    monkeypatch.setattr(study.prior, "verify", verify)
    monkeypatch.setattr(study.model, "refit", fit)
    monkeypatch.setattr(study.measure, "evaluate", lambda *_: {})
    monkeypatch.setattr(study, "provenance", Mock(return_value=None))
    monkeypatch.setattr(study, "_publish", publish)
    monkeypatch.setattr(study.common, "say", print)
    assert study.main(["--development"]) == (0 if fail == "none" else 1)
    receipts = [json.loads(body) for path, body in memory.entries.items() if path.endswith(".json")]
    expected = ["started"] + ([] if fail in ("pilot", "control") else ["controls_verified"])
    if fail == "none":
        expected.append("completed")
        assert stages == ["pilot", "cohorts", "control", "fit", "refit", "stage"]
    if fail in ("pilot", "control"):
        assert "fit" not in stages
    if fail not in ("stage", "none"):
        assert "stage" not in stages
    assert [entry["stage"] for entry in receipts] == expected
    before, calls = memory.entries.copy(), stages.copy()
    assert study.main(["--development"]) == 1
    assert memory.entries == before and stages == calls
    assert "unreviewed failure" not in capsys.readouterr().out
