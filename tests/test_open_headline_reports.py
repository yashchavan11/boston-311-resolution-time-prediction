"""Verify the published O2 envelopes without reading any observation or forecast."""
import csv
from decimal import Decimal
import hashlib
import io
import json

import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

from benchmarks.open_headline import run, measure, certificate

PIN = "af2a5374a83f5dbca653122cdf7e3d3d9f8f6b1f"


def read():
    public = (run.DEST / "bounds.csv").read_bytes().replace(b"\r\n", b"\n")
    decode = {v: k for k, v in run.SCALES.items()}
    rows = csv.DictReader(io.StringIO(public.decode()))
    assert tuple(rows.fieldnames) == tuple(run.FIELDS)
    metrics = {}
    for row in rows:
        key = row["measurement"], decode[row["unit"]]
        assert key not in metrics
        factor = 100 if key[1] == "absolute" else 1
        values = [Decimal(row[c]) * factor for c in list(run.FIELDS)[2:8]]
        assert all(v.is_finite() and v == int(v) for v in values)
        env = measure.Envelope(*map(int, values))
        assert row["judgment"] == measure.band_judgment(key[0], env)
        metrics[key] = env
    return public, metrics


def test_original_sources_contract_and_receipt():
    assert {p.name for p in run.DEST.iterdir()} == {"bounds.csv", "provenance.json"}
    written = (run.DEST / "provenance.json").read_bytes().replace(b"\r\n", b"\n")
    record = json.loads(written)
    assert record["implementation"] == PIN and record["protocol"] == run.PLAN
    assert record["contract"] == "0.4.2" and record["age_elapsed_hours"] == 72
    assert record["cutoff_exclusive"] == "2026-11-23"
    assert run.metadata(record) == written
    assert run.source_check()[1] == record["sources_sha256"]
    table, metrics = read()
    assert hashlib.sha256(table).hexdigest() == record["bounds_sha256"]
    assert run.report(metrics) == table


def test_published_joint_constraints_allow_an_integer_box_without_any_private_input():
    _, metrics = read()
    a, b = certificate.linear_constraints(metrics)
    radius = 11
    # Independent mixed-integer feasibility check. The production proof
    # proposes a real center and rounds it before exact verification.
    bound = b - radius * np.abs(a).sum(axis=1)
    lo = np.full(a.shape[1], radius)
    hi = np.full(a.shape[1], certificate.MATURE_N - radius)
    x = milp(np.zeros(a.shape[1]), integrality=np.ones(a.shape[1]),
             bounds=Bounds(lo, hi), constraints=LinearConstraint(a, -np.inf, bound))
    assert x.success
    center = np.rint(x.x).astype(np.int64)
    assert np.all(center >= lo) and np.all(center <= hi)
    for coefficients, rhs in zip(a, b):
        worst = center + radius * np.sign(coefficients)
        assert int(coefficients @ worst) <= rhs


def test_no_headline_or_model_superiority_is_identified():
    _, metrics = read()
    for band, edge in (("usual", 50), ("longer", 20), ("much_longer", 20)):
        item = metrics[band, "rate"]
        assert item.low < edge < item.high
        assert measure.band_judgment(band, item) == "unresolved"
    for q in ("primary", "common_current", "common_earlier"):
        for unit in ("absolute", "relative"):
            item = metrics[q, unit]
            assert item.low < 0 < item.high
            assert item.week_low < 0 < item.week_high and item.fortnight_low < 0 < item.fortnight_high
            assert measure.band_judgment(q, item) == "unresolved"
