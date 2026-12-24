"""M5. Matched filing forecasts at five-minute serving steps, with or without location."""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from b311.clock import local_to_utc
from b311.features import information_cutoff
from b311.target import CLOSED
from benchmarks.new_modeling import clock_blend as cb, common, maturity as stats, maturity_data as data
from benchmarks.new_modeling import publication_fit as train, time_exposure as exposure
from benchmarks.new_modeling.maturity_replay import (EDGES, HOUR, METHODS, _counts, _hazards,
                                                     eligible_from, predict, require)

PLAN = "a3e6ce2dfc474bf7f13b8655a9d68a9c4817a89d"
WITH = "neighborhood"
WITHOUT = "unspecified"
SIMPLE = {
    WITH: (*METHODS, "smooth", "smooth_odds"),
    WITHOUT: ("service", "service_recent", "slot", "day_part", "smooth"),
}
RADIUS = 90
STEP = 5


def phrase_midpoint(p):
    """Match the literal share-word thresholds, with explicit extreme midpoints."""
    p = np.asarray(p, dtype=float)
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), "Invalid probability")
    return np.where(p <= .05, .025, np.where(p >= .95, .975, np.floor(10*p + .5) / 10))


def triangular(train_time, train_group, y, query_time, query_group):
    """Return weighted total and positives. Clock groups never wrap across midnight."""
    require(len(train_time) == len(train_group) == len(y) and len(query_time) == len(query_group)
            and (train_time >= 0).all() and (train_time < 1440).all()
            and (query_time >= 0).all() and (query_time < 1440).all(), "Invalid filing clock")
    # Leave a whole day of empty space between groups. Prefix sums keep each
    # query logarithmic in the number of historical filings.
    coordinate = train_group * 2880 + train_time
    order = np.argsort(coordinate)
    coordinate = coordinate[order]
    query = query_group * 2880 + query_time
    left, middle, right = np.searchsorted(coordinate, [query - RADIUS, query, query + RADIUS])
    t, z = train_time[order], y[order]
    totals = np.vstack([np.zeros(4), np.cumsum(np.column_stack([np.ones(len(t)), z, t, z*t]), axis=0)])
    lo, hi = totals[middle] - totals[left], totals[right] - totals[middle]
    a = (RADIUS - query_time[:, None]) * lo[:, :2] + lo[:, 2:]
    b = (RADIUS + query_time[:, None]) * hi[:, :2] - hi[:, 2:]
    return np.maximum((a + b) / RADIUS, 0.0).T


def _rate(y, label, train_idx, ask, base, strength):
    n = np.bincount(label[train_idx], minlength=label.max()+1)
    k = np.bincount(label[train_idx], weights=y, minlength=len(n))
    return (k[label[ask]] + strength * base) / (n[label[ask]] + strength)


def smooth_day(view, groups, minutes, query, morning, ask):
    """Binary fractions use horizon maturity independently of exit timing."""
    result = np.zeros((3, len(ask), 4))
    kind, area = view.groups["day_kind"], groups.area
    joint = kind * len(groups.parent) + area
    for j, h in enumerate(cb.Q_HOURS):
        edge = view.opened + h * HOUR
        old = np.flatnonzero(edge < morning)
        require(len(old) > 0, "No fully observed history")
        y = ((view.state[old] == CLOSED) & (view.stopped[old] <= edge[old])).astype(float)
        base = _rate(y, view.groups["service"], old, ask, y.mean(), 20)
        n, k = triangular(minutes[old], kind[old], y, query[ask], kind[ask])
        clock = (k + 20 * base) / (n + 20)
        local = _rate(y, area, old, ask, base, 50)
        n2, k2 = triangular(minutes[old], joint[old], y, query[ask], joint[ask])
        # The odds adjustment has no direct cell estimate. It carries the
        # smoothed area difference onto the finer service clock.
        finite_logit = lambda x: logit(np.clip(x, 1e-8, 1 - 1e-8))
        result[0, :, j] = clock
        result[1, :, j] = (k2 + 25 * (local + clock)) / (n2 + 50)
        result[2, :, j] = expit(finite_logit(clock) + finite_logit(local) - finite_logit(base))
    return [cb.isotonic(p) for p in result]


def empty_areas(groups, service):
    """A separate query-only empty cell per service yields the service prior exactly."""
    first = groups.first + np.arange(len(groups.first))
    expanded = exposure.Groups(groups.area + service + 1,
                               np.insert(groups.parent, groups.first, np.arange(len(first))), first)
    require(np.array_equal(expanded.parent[expanded.area], service)
            and not np.isin(expanded.area, first).any(), "Service and area alignment failed")
    return expanded


def part_curve(view):
    """Same counts as the finer comparator, stopping before the geographic split."""
    schedule = view.schedule()
    remaining = np.ones(len(view.rows))
    total = np.zeros(len(view.rows))
    out = np.full((len(view.rows), 4), np.nan)
    start = 0
    for end in EDGES:
        entry = eligible_from(view, schedule, start, end, False)
        if end > 168 * HOUR:
            break
        hazard = _hazards(_counts(entry, np.zeros(len(view.opened), dtype=int), view.rows, schedule))
        for key, strength in (("service", 20), ("day_kind", 50), ("day_kind_part", 50)):
            hazard = _hazards(_counts(entry, view.groups[key], view.rows, schedule), hazard, strength)
        total += remaining * hazard[:, 0]
        remaining *= np.maximum(0.0, 1.0 - hazard.sum(axis=1))
        if end // HOUR in cb.Q_HOURS:
            out[:, cb.Q_HOURS.index(end // HOUR)] = total
        start = end
    cb.check_curves(out)
    return out


def five_minutes(cases):
    query = cases.copy()
    query["opened_at"] = query.opened_at.dt.floor(f"{STEP}min")
    query["opened_at_utc"] = local_to_utc(query.opened_at)
    require(information_cutoff(cases.opened_at).equals(information_cutoff(query.opened_at))
            and (query.opened_at_utc <= cases.opened_at_utc).all(), "Step changes filing information")
    return query


def count_models(cases, view, query):
    schedule = view.schedule()
    service = view.groups["service"]
    group = exposure.Groups.from_cases(cases, view)
    cells = empty_areas(group, service)
    minutes = ((cases.opened_at - cases.opened_at.dt.normalize()).dt.total_seconds() / 60).to_numpy()
    step = (query.opened_at.dt.hour * 60 + query.opened_at.dt.minute).to_numpy()
    as_utc = pd.DatetimeIndex(query.opened_at_utc).as_unit("ns").asi8
    calendar = exposure.Calendar.between(int(as_utc.min()), int(view.opened.max() + exposure.LIMIT))
    history = exposure.RiskHistory(cells, calendar)
    known = {key: curve[:, :4] for key, curve in predict(view, mature=False).items()}
    absent = {key: known[key] for key in ("service", "slot", "service_recent")}
    absent["day_part"] = part_curve(view)
    for methods in (known, absent):
        for model in ("smooth", "exposure_clock"):
            methods[model] = np.full((len(view.rows), 4), np.nan)
    known["smooth_odds"] = np.full((len(view.rows), 4), np.nan)
    exact_m4 = np.full((len(view.rows), 4), np.nan)
    for ix, cutoff in enumerate(schedule.mornings):
        history.advance(view, cutoff)
        _, rates = history.fit()
        matching = np.flatnonzero(schedule.index == ix)
        for j in range(0, len(matching), exposure.BATCH):
            chosen = matching[j:j + exposure.BATCH]
            idx = view.rows[chosen]
            current = service[idx]
            for times, cell, out in ((as_utc[idx], cells.first[current], absent["exposure_clock"]),
                                     (as_utc[idx], cells.area[idx], known["exposure_clock"]),
                                     (view.opened[idx], cells.area[idx], exact_m4)):
                out[chosen] = exposure.integrate(rates, times, current, cell, calendar)[:, :, 0]
        ask = view.rows[matching]
        absent["smooth"][matching], known["smooth"][matching], known["smooth_odds"][matching] = smooth_day(
            view, group, minutes, step, cutoff, ask)
    for curve in [*known.values(), *absent.values(), exact_m4]:
        cb.check_curves(curve)
    return {WITH: known, WITHOUT: absent}, exact_m4


def tree_models(cases, view, query, output):
    """Re-fit once and use the same model for exact control, rounded step and omitted area."""
    table = train.state(cases, data.END)
    old = train.load_legacy(train.training_cutoff(stats.FOLDS[-1].train_cutoff))
    x = train.observed_features(cases, table)
    rounded = {WITH: train.observed_features(query, table),
               WITHOUT: train.observed_features(query.assign(neighborhood=None), table)}
    original = np.full((len(view.rows), 4), np.nan)
    for method in output.values():
        method["incumbent"] = np.full_like(original, np.nan)
    elapsed = 0.0
    for i, fold in enumerate(stats.FOLDS):
        ask = ((view.dates >= fold.train_cutoff) & (view.dates < fold.test_end)).to_numpy()
        until = train.training_cutoff(fold.train_cutoff)
        start = time.perf_counter()
        model = train.fit(cases, old, x, until)
        elapsed += time.perf_counter() - start
        idx = view.rows[ask]
        original[ask] = train.four_horizons(model, x.iloc[idx])
        cb.check_curves(original[ask])
        for mode, features in rounded.items():
            tree = train.four_horizons(model, features.iloc[idx])
            combined = .5 * (tree + output[mode]["slot"][ask])
            cb.check_curves(combined)
            output[mode]["incumbent"][ask] = combined
        del model
        gc.collect()
        common.say(f"M5 verified fold {i+1} of {len(stats.FOLDS)}.")
    cb.check_curves(original)
    return original, elapsed
