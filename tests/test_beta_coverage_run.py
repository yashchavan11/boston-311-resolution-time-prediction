"""D4 end-to-end controls on a wholly invented population with known answers."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from benchmarks.resident_display import beta_coverage as d4, beta_coverage_certificate as proof
from benchmarks.resident_display import beta_coverage_run as runner, beta_coverage_source as code
from benchmarks.resident_display import bounds as b, reference, replay
from tests.test_time_exposure import invented

_WRITE_ONCE = runner._write_once


def deny(*args, **kwargs):
    pytest.fail("Unexpected use of protected input or persistent output")


@pytest.fixture(autouse=True)
def sealed(monkeypatch):
    monkeypatch.setattr(replay.source, "load_development", deny)
    monkeypatch.setattr(replay, "_read_cache", deny)
    monkeypatch.setattr(replay, "inputs", deny)
    monkeypatch.setattr(code, "previous", deny)
    monkeypatch.setattr(runner, "_write_once", deny)


def world():
    services = ["Improper Trash Storage", "Needle Pickup", reference.EXTRA, *(["Pothole"] * 4),
                reference.WITHHELD, "Unlisted"]
    # Only the service which changes form between the two display policies
    # fails the new publication guard. The history precedes all scored rows.
    rows = []
    for service in sorted(set(services)):
        for i in range(120):
            qualifies = service != reference.EXTRA and i % 2 == 0
            rows.append(("2026-07-01 09:00", 6, RESOLVED if qualifies else TRANSFERRED, service, None))
    for service in services:
        for i in range(250):
            hours = (12. if i % 2 == 0 else None) if service == "Pothole" else (.25, .75, 1.5, 2.5, 5.)[i % 5]
            rows.append(("2026-08-03 12:01", hours, NOT_CLOSED if hours is None else RESOLVED, service, None))
    frame = invented(rows)
    view = replay.prepare(frame)
    cases = replay.cohort(frame, view)
    curves = np.full((len(view.rows), len(replay.EDGES)), .5)
    curves[250:500] = .8
    for i, code_value in enumerate((2, 3, 6, 7)):
        curves[750 + i*250:1000 + i*250] = np.where(replay.EDGES < 7, .1, code_value / 10)
    return frame, view, cases, curves


def test_full_invented_guard_with_independently_known_earlier_display_groups(monkeypatch):
    target, feasible = code.check_sources(), proof.preflight()
    frame, view, cases, curve = world()
    five = replay.render(target.display, cases, curve)
    six = replay.render(target.display, cases, curve, mechanical=True)
    # Genuine D1/D2 signatures must *reject* a generated history.
    with pytest.raises(reference.GuardError):
        runner.protected(cases, five, six)
    # The independent synthetic margins below are consequences of the
    # fixture construction, not reconstructions of any historical table.
    with monkeypatch.context() as fake:
        for name, value in dict(ALL=2250, INITIAL=2250, RECENT=0, RECENT_D=0, RECENT_F=0, RECENT_N=0,
                                TRASH=250, FAST=250, FAST_RATE=.4,
                                TRASH_RATES={"within_factor_two": .4, "late_after_three_times": .2, "by_stated": .4},
                                PHRASES={k: (250, .5) for k in (2, 3, 6, 7)}).items():
            fake.setattr(b, name, value)
        prior = b.prior(cases, five, six)
        packets = list(b.classify(cases, five, six, *prior))
        assert all(not packet.sealed for packet in packets)
        assert set.union(*(set(p.possible) for p in packets)) == set("DXFGN")
        assert b.coverage(packets, cases) and b.duration_bands(packets, cases, five, six)
        check = d4.ServiceGuard(frame, view, cases, target)
        band = d4.assess(cases, five, six, packets, check, feasible)
        assert band == b.Range(10, 15)
        assert band.lo < 100 * 250 / 2250 < band.hi
    raw = runner.serialize(band, feasible)
    runner.validate(raw, feasible)
    assert set(json.loads(raw)) == {"status", "lower_pp", "upper_pp"}


def test_published_checks_disagreeing_with_synthetic_controls_stop_before_any_attempt(monkeypatch):
    monkeypatch.setattr(code, "PLAN_BLOB", "0" * 40)
    assert runner.main([]) == 1


def test_preflight_has_no_source_or_output_access(monkeypatch, capsys):
    monkeypatch.setattr(runner, "execute", deny)
    assert runner.main([]) == 0
    assert runner.main(["--development"]) == 2
    assert runner.main(["--other", "unreviewed detail"]) == 2
    assert "unreviewed detail" not in capsys.readouterr().out


@pytest.mark.parametrize("old", ["AUDIT", "DEST"])
def test_existing_attempt_or_result_cannot_be_replayed(monkeypatch, old, capsys):
    monkeypatch.setattr(runner, old, code.ROOT)
    monkeypatch.setattr(code, "check_sources", deny)
    assert runner.main(["--development", "--ui-repo", "untrusted"]) == 1
    assert capsys.readouterr().out == "D4 withheld. No details are available.\n"


def test_verification_failure_never_selects_an_alternate_band_or_leaks_diagnostics(monkeypatch, capsys):
    def fail():
        raise RuntimeError("synthetic sensitive detail")
    monkeypatch.setattr(code, "check_sources", lambda: object())
    monkeypatch.setattr(proof, "preflight", fail)
    monkeypatch.setattr(runner, "execute", deny)
    assert runner.main([]) == 1
    assert capsys.readouterr().out == "D4 withheld. No details are available.\n"


def test_writer_requires_exclusive_creation_and_syncs_only_a_completed_payload(monkeypatch):
    class Sink(io.BytesIO):
        def fileno(self):
            return -1

    class Destination:
        opened = False

        def open(self, mode):
            assert mode == "xb"
            if self.opened:
                raise FileExistsError
            self.opened = True
            return Sink()

    flushed = []
    monkeypatch.setattr(runner, "os", SimpleNamespace(fsync=flushed.append))
    destination = Destination()
    _WRITE_ONCE(destination, b"invented")
    with pytest.raises(FileExistsError):
        _WRITE_ONCE(destination, b"changed")
    assert flushed == [-1]


@pytest.mark.parametrize("outcome", ["certified", "withheld", "interrupted"])
def test_private_attempt_order_and_public_field_boundary_in_memory(monkeypatch, outcome, capsys):
    files, created = {}, set()

    class VirtualPath:
        def __init__(self, name):
            self.name = name

        def __truediv__(self, name):
            return VirtualPath(self.name + "/" + name)

        def mkdir(self, *, parents=False, exist_ok):
            assert not exist_ok and self.name not in created
            created.add(self.name)

        def read_bytes(self):
            return files[self.name]

    def write(path, body):
        assert path.name not in files
        files[path.name] = body

    def admit():
        reference.require(not created, "Existing attempt")

    def measure(*_):
        assert set(files) == {"private/started.json"}
        if outcome == "interrupted":
            raise RuntimeError("synthetic diagnostics")
        return b.Range(0, 5) if outcome == "certified" else None

    monkeypatch.setattr(runner, "_admissible", admit)
    monkeypatch.setattr(runner, "_write_once", write)
    monkeypatch.setattr(runner, "AUDIT", VirtualPath("private"))
    monkeypatch.setattr(runner, "DEST", VirtualPath("public"))
    monkeypatch.setattr(code, "check_sources", lambda: object())
    monkeypatch.setattr(code, "previous", lambda *_: object())
    monkeypatch.setattr(code, "revision", lambda: ("a"*40, "b"*64))
    monkeypatch.setattr(runner, "_measurement", measure)
    args = ["--development", "--ui-repo", "synthetic"]
    assert runner.main(args) == int(outcome == "interrupted")
    if outcome == "interrupted":
        assert list(files) == ["private/started.json"]
    else:
        assert list(files) == ["private/started.json", "public/coverage.json", "private/completed.json"]
        row = json.loads(files["public/coverage.json"])
        assert row == ({"status": "bounded", "lower_pp": 0, "upper_pp": 5}
                       if outcome == "certified" else {"status": "withheld"})
    previous = files.copy()
    assert runner.main(args) == 1 and files == previous
    assert "synthetic diagnostics" not in capsys.readouterr().out
