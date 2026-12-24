"""Verify D1/D2 from public source and released aggregates only.

The second certificate uses a separate integer feasibility problem and checks
every corner against the cohort definitions directly. The feasibility witness
is hypothetical. No individual data or estimates are inputs to these tests.
"""
from __future__ import annotations

import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from benchmarks.resident_display import bounds, certificate, d2, disclosure

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "resident_display"
MODULES = ROOT / "benchmarks" / "resident_display"
PRIOR = "4af24359acb906eac4d0a4be272a1329824543e7"
EXTENSION = "6267da501fa692010d041fef5d93a0857a86fb38"


def checked(ok):
    # Never print a solver solution or individual values on failure.
    if not bool(ok):
        raise AssertionError("Aggregate disclosure certificate failed")


def content(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def fingerprint(folder, names, prefix=""):
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update((prefix + name).encode() + b"\0" + content(folder / name) + b"\0")
    return digest.hexdigest()


def read(folder, name, header):
    table = csv.DictReader(io.StringIO(content(folder / (name + ".csv")).decode()))
    checked(list(header) == table.fieldnames)
    rows = list(table)
    checked(all(set(row) == set(header) for row in rows))
    return rows


def test_public_receipts_and_frozen_implementations():
    for folder, tables, modules, expected in (
        (REPORTS, disclosure.TABLES, d2.D1_FILES, PRIOR),
        (REPORTS / "d2", certificate.FIELDS, d2.MODULES, EXTENSION),
    ):
        metadata = json.loads(content(folder / "provenance.json"))
        checked(metadata["implementation"] == expected)
        checked(metadata["payload_sha256"] == fingerprint(folder, [key + ".csv" for key in tables]))
        checked(metadata["script_sha256"] == fingerprint(MODULES, modules, "benchmarks/resident_display/"))
        for name, fields in tables.items():
            read(folder, name, fields)
    meta = json.loads(content(REPORTS / "d2" / "provenance.json"))
    checked(d2.metadata(meta) == content(REPORTS / "d2" / "provenance.json"))


def published(name):
    return read(REPORTS, name, disclosure.TABLES[name])


def public_numerator(row, field):
    # Only previously printed, directly checkable binary shares.
    n = int(row["scored"])
    value = Decimal(row[field])
    k = round(value * n)
    checked(min(k, n - k) >= 11 and abs(value - Decimal(k) / n) <= Decimal("0.000000005"))
    return k


def public_bands():
    groups = []
    for name, header in certificate.FIELDS.items():
        rows = read(REPORTS / "d2", name, header)
        dataset = [(*(row[key] for key in header[:-2]), bounds.Range(int(row["lower_pct"]), int(row["upper_pct"])))
                   for row in rows]
        groups.append(dataset)
    coverage, duration = groups
    checked(len(coverage) == 21 and len(duration) == 6)
    checked(certificate.certified(coverage, duration))
    return coverage, duration


def test_all_public_constraints_admit_a_nontrivial_integer_box():
    coverage, duration = public_bands()
    a, b = certificate.constraints(coverage, duration)
    radius, columns = 11, len(certificate.VARIABLES)
    # Integer center; leave extra slack in nonconstant inequalities to avoid
    # relying on exact equality with a displayed grid edge.
    width = np.abs(a).sum(axis=1)
    solution = milp(c=np.ones(columns), integrality=np.ones(columns), bounds=Bounds(12, 57700),
                    constraints=LinearConstraint(a, ub=b - radius * width - (width > 0).astype(int)))
    checked(solution.success)
    center = np.rint(solution.x).astype(np.int64)

    # Enumerate every corner. This independently checks the implementation's
    # model of the simultaneous public constraints, including the 28-day
    # overlap. All linear extrema on the box occur at corners.
    row = np.arange(1 << columns, dtype=np.int64)
    data = {name: center[i] + radius * (2 * ((row >> i) & 1) - 1) for i, name in enumerate(certificate.VARIABLES)}
    d, x, f, g, xr = (data[k] for k in ("d", "x", "f", "g", "xr"))
    unserved = 45827 - d - x - f - g
    recent, = published("coverage")
    r_d, r_f, r_n = (int(recent[k]) for k in ("duration", "frequency", "no_number"))
    checked(r_d + r_f + r_n == 12364)
    shared = 0
    for key, mature, final in (("d", d, r_d - xr), ("x", x, xr), ("f", f, r_f), ("n", unserved, r_n)):
        overlap = data["overlap_" + key]
        checked(np.all((overlap >= 0) & (overlap <= mature) & (overlap <= final)))
        shared += overlap
    checked(np.all((shared <= 5333 + 2717) & (12364 - shared <= 50385 - 45827 + 63012 - 62977)))
    checked(np.all(f >= sum(int(item["scored"]) for item in published("phrases"))))
    for pop, policy, kind, band in coverage:
        if pop == "last_28_days_after_restriction":
            checked(policy == "five")
            count, n = {"duration": r_d - xr, "frequency": r_f + xr, "no_number": r_n}[kind], 12364
        else:
            n = {"all_mature": 57721, "initial_support": 45827, "after_restriction": 45827 - g}[pop]
            issued = d + f + x
            count = {"duration": d if policy == "five" else d + x,
                     "frequency": f + x if policy == "five" else f, "no_number": n - issued}[kind]
        checked(np.all((band.lo * n < count * 100) & (count * 100 < band.hi * n)))
        checked(np.all((count >= 11) & (n - count >= 11)))

    trash, = published("duration")
    fast, = published("under_hour")
    fast_yes = public_numerator(fast, "strictly_under_hour")
    prior_hits = public_numerator(trash, "within_factor_two") + fast_yes
    prior_late = public_numerator(trash, "late_after_three_times")
    prior_by = public_numerator(trash, "by_stated") + fast_yes
    prior_n = int(trash["scored"]) + int(fast["scored"])
    for suffix, maximum in (("5", d), ("x", x)):
        q, hit, late, by = (data[k + suffix] for k in ("q", "hit", "late", "by"))
        checked(np.all(q <= maximum))
        if suffix == "5":
            q, hit, late, by = q - prior_n, hit - prior_hits, late - prior_late, by - prior_by
        checked(np.all((q >= 0) & (hit >= 0) & (by >= 0) & (late >= 0) & (hit + late <= q) & (by + late <= q)))
    for policy, metric, band in duration:
        key = {"within_factor_two": "hit", "late_after_three_times": "late", "by_stated": "by"}[metric]
        n = data["q5"] + (data["qx"] if policy == "six" else 0)
        count = data[key + "5"] + (data[key + "x"] if policy == "six" else 0)
        checked(np.all((band.lo * n < count * 100) & (count * 100 < band.hi * n)))
        checked(np.all((count >= 11) & (n - count >= 11)))


def test_report_only_supports_descriptive_thresholds():
    _, duration = public_bands()
    for _, metric, band in duration:
        if metric == "within_factor_two":
            checked(band.lo >= 50)
        if metric == "by_stated":
            checked(band.lo >= 40 and band.hi <= 60)
        if metric == "late_after_three_times":
            checked(band.hi <= 20)
