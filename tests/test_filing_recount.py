"""Test renewal with generated inputs. No source feed, credentials or user files."""
import json
from datetime import timedelta
from pathlib import Path
import shutil
import subprocess

import pytest

from benchmarks.service import filing_trial as base, filing_recount as daily


@pytest.fixture(scope="module")
def days():
    return daily.generate()


def test_later_release_uses_frozen_model_and_the_existing_display_rules(days):
    a, b = days
    assert base.digest(a) == base.EXPECTED
    assert base.digest(b) == daily.EXPECTED
    prior, latest = (json.loads(g)["services"] for g in days)
    assert len(prior) == len(latest) == 23
    assert all(k == "x" for k in latest[base.reader.HELD])
    assert sum(any(k != "x" for k in row) for row in latest.values()) == 22
    assert any(latest[k] != prior[k] for k in prior)
    view = daily.verify_next(a, b)
    with pytest.raises(ValueError):
        daily.verify_next(a, b, now=view.end)
    with pytest.raises(ValueError):
        daily.verify_next(a, b, now=view.start - timedelta(microseconds=1))


def test_missing_readback_never_advances_the_receipt(days):
    a, b = days
    for target in ("before", "marker"):
        sink = base.Memory(target)
        with pytest.raises(ValueError):
            daily.publish_next(sink, a, b)
        assert "published.json" not in sink.values
        sink.fault = "never"
        daily.publish_next(sink, a, b)
        assert sink.values["grid.json"] == b


def test_competing_or_partial_commit_is_refused_without_writes(days):
    a, b = days
    for corrupted in ({"published.json": b"{}"}, {"grid.json": a}):
        sink = base.Memory()
        sink.values.update(corrupted)
        with pytest.raises(ValueError):
            daily.publish_next(sink, a, b)
        assert sink.values == corrupted
    sink = base.Memory("after")
    daily.publish_next(sink, a, b)
    saved = sink.values.copy()
    daily.publish_next(sink, a, b)
    assert sink.values == saved
    del sink.values["grid.json"]
    with pytest.raises(ValueError):
        daily.publish_next(sink, a, b)
    assert "grid.json" not in sink.values


def test_wrong_predecessor_or_reversed_source_timeline(days):
    a, b = days
    for predecessor, successor in ((b, a), (a + b" ", b), (a, a), (a, b + b" ")):
        target = base.Memory()
        with pytest.raises(ValueError):
            daily.publish_next(target, predecessor, successor)
        assert not target.values


@pytest.mark.skipif(not shutil.which("node"), reason="Node checks the reader contract")
def test_renewal_bytes_follow_the_same_browser_clock(days):
    tool = Path(__file__).parent / "js" / "filing_trial.cjs"
    result = subprocess.run(["node", str(tool)], input=days[1], capture_output=True, timeout=60)
    assert result.returncode == 0 and result.stdout.strip() == b"verified"
