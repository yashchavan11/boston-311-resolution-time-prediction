"""M7. Average the incumbent over earlier opening areas when no area is supplied.

No loss, future category, visitor interaction or forecast enters the weights.
Only the development runner supplies projected historical inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import time

import numpy as np
import pandas as pd

from b311.features import UNKNOWN, calendar_features, information_cutoff
from b311.models import time_slot
from benchmarks.new_modeling import clock_blend as cb, common, maturity as stats, maturity_data as data
from benchmarks.new_modeling import optional_area as m5, publication_fit as train, time_exposure as exposure
from benchmarks.new_modeling.maturity_replay import predict, require

PLAN = "06d448ea438e81aeb7b600bc9f69495068915a4a"
LOOKBACK = 56
PRIOR = 50
BATCH = 4096
DEFAULT = "omitted"
MIX = "service_slot_mix"
LAG = "earlier_mix"
POOL = "pooled_mix"
MIXTURES = (MIX, LAG, POOL)
SIMPLE = m5.SIMPLE[m5.WITHOUT]
MODELS = (*SIMPLE, DEFAULT, *MIXTURES)


def openings(cases):
    """Project only the three permitted fields. Materialize no full-table category codes."""
    data = cases[["opened_at", "service_raw", "neighborhood"]].reset_index(drop=True)
    dates = data["opened_at"]
    require(not dates.empty and dates.dt.tz is None and dates.is_monotonic_increasing and dates.notna().all(),
            "Opening clock is incomplete")
    return pd.DataFrame({"opened": dates, "service": data.service_raw.astype(object).fillna(UNKNOWN),
                         "slot": time_slot(calendar_features(dates)),
                         "area": data.neighborhood.astype(object).fillna(UNKNOWN)})


@dataclass(frozen=True)
class Distribution:
    overall: pd.Series
    service: pd.DataFrame
    both: pd.DataFrame


def before(history, cutoff):
    """One Boston-calendar window. Neither boundary is ambiguous at 08:30."""
    cutoff = pd.Timestamp(cutoff)
    require(cutoff.tz is None and cutoff == cutoff.normalize() + pd.Timedelta(hours=8, minutes=30),
            "Use the scheduled publication cutoff")
    require(list(history) == ["opened", "service", "slot", "area"] and history.opened.is_monotonic_increasing,
            "Unrecognized history")
    bounds = history.opened.searchsorted([cutoff - pd.Timedelta(days=LOOKBACK), cutoff], side="left")
    earlier = history.iloc[bounds[0]:bounds[1]]
    require(len(earlier) > 0 and earlier.opened.lt(cutoff).all() and not earlier.isna().any().any(),
            "Earlier opening mix unavailable")
    overall = earlier.area.value_counts(sort=False).sort_index().astype(float)
    def rows(keys):
        return earlier.groupby([*keys, "area"], observed=True).size().unstack("area", fill_value=0).astype(float)
    return Distribution(overall / overall.sum(), rows(["service"]), rows(["service", "slot"]))


def conditioned(distribution, queries, areas):
    """One distribution per service and slot. A new service receives the pooled prior."""
    pooled = distribution.overall.reindex(areas, fill_value=0).to_numpy()
    service = distribution.service.reindex(index=queries.service, columns=areas, fill_value=0).to_numpy()
    count = service.sum(axis=1, keepdims=True)
    local = np.divide(service, count, out=np.broadcast_to(pooled, service.shape).copy(), where=count > 0)
    slot = pd.MultiIndex.from_frame(queries[["service", "slot"]])
    both = distribution.both.reindex(index=slot, columns=areas, fill_value=0).to_numpy()
    return (both + PRIOR * local) / (both.sum(axis=1, keepdims=True) + PRIOR)


def weights(history, cutoff, queries):
    require(list(queries) == ["service", "slot"] and not queries.empty and not queries.isna().any().any(),
            "Only service and filing slot are available for the prior")
    daily = before(history, cutoff)
    older = before(history, cutoff - pd.Timedelta(days=1))
    areas = daily.overall.index.union(older.overall.index).sort_values()
    require(0 < len(areas) <= BATCH, "Area expansion exceeds the fixed memory budget")
    direct = conditioned(daily, queries, areas)
    lagged = conditioned(older, queries, areas)
    pooled = np.broadcast_to(daily.overall.reindex(areas, fill_value=0).to_numpy(), direct.shape)
    w = np.stack([direct, lagged, pooled], axis=1)
    require(np.isfinite(w).all() and (w >= 0).all() and np.max(abs(w.sum(axis=2)-1)) < 1e-12,
            "Area mass does not sum to one")
    return areas.to_numpy(dtype=object), w


def integrate(curves, mass):
    """A common nonnegative vector across all four horizons preserves coherence."""
    curves, mass = np.asarray(curves, dtype=float), np.asarray(mass, dtype=float)
    require(curves.ndim == mass.ndim == 3 and curves.shape[2] == 4 and curves.shape[0] > 0
            and curves.shape[:2] == (mass.shape[0], mass.shape[2]) and mass.shape[1] > 0
            and curves.shape[1] > 0 and np.isfinite(mass).all() and (mass >= 0).all()
            and np.max(abs(mass.sum(axis=2)-1)) < 1e-12, "Invalid mixture weights")
    cb.check_curves(curves.reshape(-1, 4))
    out = mass @ curves
    require(np.max(out) <= 1 + 1e-12, "Mixture exceeds one")
    out = np.minimum(out, 1.)
    cb.check_curves(out.reshape(-1, 4))
    return out


def counts(cases, query, view):
    """Same no-area controls as M5. No need to refit its alternative exposure model."""
    controls = {k: p[:, :4] for k, p in predict(view, mature=False).items() if k in SIMPLE}
    controls["day_part"] = m5.part_curve(view)
    smooth = np.full((len(view.rows), 4), np.nan)
    calendar = view.schedule()
    group = exposure.Groups.from_cases(cases, view)
    minute = ((cases.opened_at - cases.opened_at.dt.normalize()).dt.total_seconds() / 60).to_numpy()
    step = (query.opened_at.dt.hour * 60 + query.opened_at.dt.minute).to_numpy()
    for day, cutoff in enumerate(calendar.mornings):
        chosen = np.flatnonzero(calendar.index == day)
        smooth[chosen] = m5.smooth_day(view, group, minute, step, cutoff, view.rows[chosen])[0]
    controls["smooth"] = smooth
    require(set(controls) == set(SIMPLE), "Missing simple control")
    for curve in controls.values():
        cb.check_curves(curve)
    return controls

def _expand(chosen, table, areas):
    """Build query-only features with the unselected area replaced before lookup."""
    n = len(chosen)
    cross = pd.DataFrame({"opened_at": np.repeat(chosen.opened.to_numpy(), len(areas)),
                          "service_raw": np.repeat(chosen.service.to_numpy(), len(areas)),
                          "neighborhood": np.tile(areas, n)})
    return train.observed_features(cross, table)


def _literal(history, cutoff, when, service, slot, table, forecast):
    """Audit one first-fold query by counting and summing directly, without groupby or the weight matrix."""
    from collections import Counter
    answers = []
    for age, backoff in ((0, False), (1, False), (0, True)):
        end = cutoff - pd.Timedelta(days=age)
        use = history.loc[history.opened.ge(end - pd.Timedelta(days=LOOKBACK)) & history.opened.lt(end)]
        pooled, same, local = Counter(), Counter(), Counter()
        for r in use.itertuples(index=False):
            pooled[r.area] += 1
            if r.service == service and not backoff:
                same[r.area] += 1
                if r.slot == slot:
                    local[r.area] += 1
        parent = same or pooled
        total = sum(parent.values())
        denominator = sum(local.values()) + PRIOR
        query = pd.DataFrame({"opened_at": when, "service_raw": service, "neighborhood": sorted(pooled)})
        curves = forecast(train.observed_features(query, table))
        answers.append(sum((local[area] + PRIOR * parent[area] / total) * curve / denominator
                           for area, curve in zip(query.neighborhood, curves)))
    return np.asarray(answers)


def mix_fold(history, query, table, forecast, *, audit=False):
    """Pool only identical service, calendar step and publication to avoid redundant tree work."""
    require(list(query) == ["service", "opened", "slot", "cutoff"] and not query.empty
            and not query.isna().any().any()
            and information_cutoff(query.opened).equals(query.cutoff)
            and np.array_equal(time_slot(calendar_features(query.opened)), query.slot.to_numpy()),
            "Misaligned filing queries")
    result = np.full((len(query), len(MIXTURES), 4), np.nan)
    checked_days = 0
    query = query.reset_index(drop=True)
    for cutoff, day in query.groupby("cutoff", sort=True, observed=True):
        # The original area is absent from this key and every model query.
        unique = day.drop_duplicates(["service", "opened"]).reset_index(drop=True)
        key = ["service", "opened"]
        inverse = pd.MultiIndex.from_frame(unique[key]).get_indexer(pd.MultiIndex.from_frame(day[key]))
        require((inverse >= 0).all(), "Lost filing during expansion")
        areas, w = weights(history, cutoff, unique[["service", "slot"]])
        assembled = np.empty_like(result[:len(unique)])
        size = max(1, BATCH // len(areas))
        for start in range(0, len(unique), size):
            section = slice(start, min(start + size, len(unique)))
            part = unique.iloc[section]
            curves = forecast(_expand(part, table, areas))
            require(curves.shape == (len(part) * len(areas), 4), "Unexpected area prediction shape")
            assembled[section] = integrate(curves.reshape(len(part), len(areas), 4), w[section])
        if audit and checked_days < 2:
            for ix in sorted({0, len(unique)//2, len(unique)-1}):
                point = unique.iloc[ix]
                check = _literal(history, cutoff, point.opened, point.service, point.slot, table, forecast)
                require(np.allclose(check, assembled[ix], rtol=0, atol=1e-10), "Independent mixture pilot failed")
            checked_days += 1
        result[day.index.to_numpy()] = assembled[inverse]
    cb.check_curves(result.reshape(-1, 4))
    return result


def filing_queries(cases, query, view):
    require(len(cases) == len(query) == len(view.opened) and
            np.array_equal(pd.DatetimeIndex(cases.opened_at_utc).as_unit("ns").asi8, view.opened)
            and np.array_equal(cases.service_raw.astype(object).fillna(UNKNOWN), query.service_raw.astype(object).fillna(UNKNOWN))
            and np.array_equal(pd.factorize(cases.service_raw.astype(object).fillna(UNKNOWN), sort=True)[0],
                               view.groups["service"])
            and np.array_equal(cases.opened_at.dt.floor("5min"), query.opened_at),
            "Wrong population, service or filing clock")
    values = query.iloc[view.rows].reset_index(drop=True)
    require(np.array_equal(values.opened_at, view.dates.dt.floor("5min")), "Unexpected clock alignment")
    return pd.DataFrame({"service": values.service_raw.astype(object).fillna(UNKNOWN),
                         "opened": values.opened_at, "slot": time_slot(calendar_features(values.opened_at)),
                         "cutoff": view.cutoffs.reset_index(drop=True)})


def pilot(cases, query, view):
    queries = filing_queries(cases, query, view)
    history = openings(cases)
    for cutoff, day in queries.groupby("cutoff", observed=True):
        areas, w = weights(history, cutoff, day[["service", "slot"]])
        require(w.shape == (len(day), 3, len(areas)), "Pilot dimensions changed")
    cb.check_curves(m5.part_curve(view))


def refit(cases, query, view, controls):
    """No tree parameters or geographic weights are tuned on development outcomes."""
    history = openings(cases)
    questions = filing_queries(cases, query, view)
    table = train.state(cases, data.END)
    legacy = train.load_legacy(train.training_cutoff(stats.FOLDS[-1].train_cutoff))
    exact = train.observed_features(cases, table)
    absent = train.observed_features(query.assign(neighborhood=None), table)
    result = {k: np.full((len(view.rows), 4), np.nan) for k in (DEFAULT, *MIXTURES)}
    elapsed = 0.
    touched = np.zeros(len(view.rows), dtype=bool)
    for i, fold in enumerate(stats.FOLDS):
        take = ((view.dates >= fold.train_cutoff) & (view.dates < fold.test_end)).to_numpy()
        until = train.training_cutoff(fold.train_cutoff)
        require(take.any() and not touched[take].any() and (questions.cutoff[take] >= until).all(),
                "A fold is empty, repeated or trained beyond the filing information")
        start = time.perf_counter()
        model = train.fit(cases, legacy, exact, until)
        elapsed += time.perf_counter() - start
        def forecast(features):
            return train.four_horizons(model, features)
        slot = controls["slot"][take]
        blank = forecast(absent.iloc[view.rows[take]])
        result[DEFAULT][take] = .5 * (slot + blank)
        averages = mix_fold(history, questions[take], table, forecast, audit=(i == 0))
        for j, name in enumerate(MIXTURES):
            result[name][take] = .5 * (slot + averages[:, j])
        del model, blank, averages
        touched[take] = True
        gc.collect()
        common.say(f"M7 completed fold {i+1} of {len(stats.FOLDS)}. No scores released.")
    require(touched.all(), "No forecast for one or more filings")
    for curve in result.values():
        cb.check_curves(curve)
    return result, elapsed
