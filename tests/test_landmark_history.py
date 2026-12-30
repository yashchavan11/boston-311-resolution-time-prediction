"""Synthetic independent prefix, calendar and disclosure checks."""
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.landmark_history import (
    DAY, HOUR, MINUTE, DEADLINES, Filings, Questions, earlier_counts, evidence,
    family, local_pressure, nearest, shrink,
)


def sample():
    rng = np.random.default_rng(91)
    opened = np.sort(rng.integers(0, 55 * 24, 600, dtype=np.int64)) * HOUR
    duration = rng.choice([0, 4 * MINUTE, HOUR, 2 * HOUR, 2 * DAY, 14 * DAY, 90 * DAY], len(opened))
    service = rng.integers(1, 6, len(opened))
    return Filings(opened, opened + duration, rng.random(len(opened)) < .7, service, service // 3,
                   opened // DAY % 7, opened // HOUR % 6, rng.integers(0, 5, len(opened)))


def questions(h, later):
    rng = np.random.default_rng(4)
    times = ([HOUR, 80 * MINUTE, 9 * HOUR, 25 * HOUR, 75 * HOUR, 30 * DAY] if later
             else [0, 2 * MINUTE, 5 * MINUTE, 30 * MINUTE])
    age = rng.choice(times, len(h.opened))
    rows = np.flatnonzero((age == 0) | (h.stopped > h.opened + age))
    return Questions(rows, h.opened[rows] + age[rows] - HOUR, age[rows], later)


@pytest.mark.parametrize("later", [False, True])
def test_counts_equal_an_independent_scan(later):
    h = sample()
    q = questions(h, later)
    counts = earlier_counts(h, q)
    rates = shrink(counts)
    pressure = local_pressure(h, q)
    duration = h.stopped - h.opened
    for i, row in enumerate(q.source):
        lag = nearest(q.age[i]) if later else q.age[i]
        limit = q.cutoff[i] - 7 * DAY - (lag if later else 0)
        include = (h.opened < limit) & ((duration > lag) | (lag == 0))
        yes = h.event[:, None] & (duration[:, None] <= DEADLINES + (lag if later else 0))
        svc = h.service == h.service[row]
        loc = (h.area == h.area[row]) & (h.area > 0)
        for name, eligible in (
            ("city", include),
            ("family", include & (h.family == h.family[row])),
            ("service", include & svc),
            ("recent", include & svc & (h.opened >= limit - 28 * DAY)),
            ("area", include & loc),
            ("local", include & svc & loc),
            ("weekday", include & svc & (h.weekday == h.weekday[row])),
            ("shift", include & svc & (h.shift == h.shift[row])),
        ):
            expected = [eligible.sum(), *yes[eligible].sum(0)]
            np.testing.assert_array_equal(counts[name][i], expected)
            assert np.all(np.diff(rates[name][i]) >= 0)
        if h.area[row] == 0:
            np.testing.assert_array_equal(rates["local"][i], rates["service"][i])
        for k, mask in enumerate((loc, loc & svc)):
            opened = mask & (h.opened < q.cutoff[i])
            nums = [(opened & (h.stopped >= q.cutoff[i])).sum()]
            nums.extend((opened & (h.opened >= q.cutoff[i] - d * DAY)).sum() for d in (1, 7, 28))
            np.testing.assert_allclose(pressure[i, 4*k:4*k+4], np.log1p(nums))


@pytest.mark.parametrize("later", [False, True])
@pytest.mark.parametrize("pooled", [False, True])
def test_support_is_a_lower_bound_at_every_deadline(later, pooled):
    h = sample()
    q = questions(h, later)
    total, positive, negative = evidence(h, q, by_family=pooled)
    values = h.family if pooled else h.service
    for i, src in enumerate(q.source):
        age = q.age[i]
        origin = h.opened + (age if later else 0)
        risk = ((h.stopped > h.opened + age) | (age == 0)) & (values == values[src])
        risk &= (origin + 7 * DAY < q.cutoff[i])
        y = (h.stopped[:, None] <= origin[:, None] + DEADLINES) & h.event[:, None]
        assert total[i] <= risk.sum()
        assert (positive[i] <= y[risk].sum(0)).all()
        assert (negative[i] <= (~y[risk]).sum(0)).all()


def test_exact_expiry_and_competing_exits_survive_as_negatives():
    ticks = np.array([0, 0, 0, 0, 3 * DAY, 11 * DAY], dtype=np.int64)
    group = np.ones(len(ticks), np.int64)
    h = Filings(ticks, ticks + [5 * MINUTE, HOUR, DAY, 70 * DAY, DAY, DAY],
                np.array([True, False, True, True, True, True]), *([group] * 5))
    q = Questions(np.array([5]), np.array([10 * DAY]), np.array([5 * MINUTE]), False)
    # Filed at t=3d is immature by strict inequality. The exact five-minute exit is gone.
    np.testing.assert_array_equal(earlier_counts(h, q)["service"], [[3, 1, 1, 1]])
    moved = replace(h, stopped=ticks + [5 * MINUTE, HOUR, DAY, 18 * DAY, 20 * DAY, 2 * DAY])
    np.testing.assert_array_equal(earlier_counts(moved, q)["service"], [[3, 1, 1, 1]])
    np.testing.assert_array_equal(local_pressure(moved, q), local_pressure(
        replace(moved, stopped=ticks + [5 * MINUTE, HOUR, DAY, 21 * DAY, 26 * DAY, 7 * DAY]), q))


def test_bad_clock_and_ineligible_question_rejected():
    h = sample()
    q = questions(h, True)
    with pytest.raises(ValueError):
        earlier_counts(h, replace(q, cutoff=h.opened[q.source] + q.age))
    with pytest.raises(ValueError):
        evidence(h, replace(q, age=np.full_like(q.age, 31 * DAY)))
    with pytest.raises(ValueError):
        earlier_counts(replace(h, opened=h.opened[::-1]), q)
    with pytest.raises(ValueError):
        evidence(h, replace(q, source=np.full_like(q.source, -1)))
    assert family("Street Light Outage") == family("Traffic Signal Request")
    assert family("Pothole") != family("Traffic Signal Request")
    assert family("Other") == 0
    assert nearest(2 * HOUR) == HOUR


@pytest.mark.parametrize("label,group", [
    ("Street Cleaning", 4), ("STREET SIGN", 5), ("Street Sweeping", 4),
    ("An unrelated street report", 0), ("Traffic Signal Request", 2),
    ("Street Light Other", 2), ("Illegally Blocked Sidewalk", 1),
    ("Abandoned Vehicles", 5), ("Tree or Stump Removal", 3),
    ("Fallen Tree or Branches", 3), ("Broken Park Equipment", 3),
    ("Park Groundskeeping", 3), ("Illegal Parking", 5), ("Treehouse", 0),
    ("Pruning Request", 3), ("Missing / Knocked Down Sign", 5),
    ("New / Modified Sign Request", 5), ("Install  New Signal", 2),
    ("Dead Animal General", 7), ("Utility Contractor Complaints", 6),
])
def test_label_boundaries_and_ambiguous_services(label, group):
    assert family(label) == group
