"""Review a fixed categorical result from generated histories only."""
import hashlib
import json
from pathlib import Path

from benchmarks.new_modeling import landmark_rehearsal as simulation

ROOT = Path(__file__).resolve().parents[1]
FILES = {"docs/product/landmark_rehearsal_plan.md", "benchmarks/new_modeling/lifecycle.py",
         "benchmarks/new_modeling/landmark_rehearsal.py"}
EXPECTED = {"null": "stop", "weak": "stop", "strong": "detected", "shuffled_controls": "stop", "real_study": "locked"}


def unique(pairs):
    assert len(pairs) == len(dict(pairs))
    return dict(pairs)


def test_invented_receipt_has_exact_reviewed_classes_and_files():
    folder = ROOT / "reports" / "landmark_rehearsal"
    assert {p.name for p in folder.iterdir()} == {"checks.json"}
    record = json.loads((folder / "checks.json").read_bytes(), object_pairs_hook=unique)
    assert set(record) == {"scope", "plan", "implementation", "observation_guard", "sha256_lf", "checks"}
    assert record["scope"] == "invented_only" and record["checks"] == EXPECTED
    assert record["plan"] == simulation.PLAN == "c8b7ffb402cda0855b438b9861a32fb08f4a29cc"
    assert record["implementation"] == "ddbefce4563e51aa44d14c0c26e45fafe7ce7948"
    assert record["observation_guard"] == "0399c9b7751019bba6b52f0d01105140d6f842cc"
    assert set(record["sha256_lf"]) == FILES
    for name in FILES:
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == record["sha256_lf"][name]


def test_reproduce_in_memory_without_an_input_path(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("No file-backed records or results enter the simulation")
    monkeypatch.setattr(simulation.lc, "read_copy", forbidden)
    monkeypatch.setattr(simulation.lc, "registered_evaluation_is_done", forbidden)
    assert simulation.main([]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out, object_pairs_hook=unique) == {"scope": "invented_only", **EXPECTED}
    assert not output.err
