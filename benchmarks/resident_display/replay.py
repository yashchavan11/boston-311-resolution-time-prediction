"""D1 in-memory replay. Individual requests and forecasts are never exported."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from b311.config import HORIZON_DAYS, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.evaluate import quantile_days
from b311.features import support_status, support_table
from b311.target import BIN_EDGES_DAYS, CLOSED, median_days
from benchmarks.new_modeling import clock_blend as cache
from benchmarks.new_modeling import maturity_data as source
from benchmarks.new_modeling.maturity import FOLDS, _check_cohorts, populations
from benchmarks.new_modeling.maturity_replay import HOUR, Study, prepare
from .reference import EXTRA, WITHHELD, Reference, require

CACHE_SHA = "80e140bb20c261ef01bdeda4b7df53b01ca6b00c66c6d83be5021887f6e46274"
HORIZONS = (1, 3, 7, 14, 30)
EDGES = np.asarray(BIN_EDGES_DAYS)
INDICES = np.array([BIN_EDGES_DAYS.index(day) for day in HORIZONS])
NO_NUMBER, DURATION, FREQUENCY = range(3)
# Word values used to measure only the displayed frequency, never the raw forecast.
VALUES = np.array([0.025] + [i / 10 for i in range(1, 10)] + [0.975])


def full_curves(table: pd.DataFrame, view: Study) -> dict[str, np.ndarray]:
    """Retain the full grid only after the original positions and folds pass."""
    short = cache.aligned_cache(table, view)
    needed = {key: np.stack(table.loc[table.model == model].sort_values("row").cif).astype(float)
              for key, model in cache.ORIGINAL.items()}
    for key, p in needed.items():
        require(p.shape == (len(view.rows), len(EDGES)) and np.isfinite(p).all()
                and ((p >= 0) & (p <= 1)).all() and (np.diff(p, axis=1) >= 0).all(),
                "Invalid full development curve")
        require(np.array_equal(short[key], p[:, [BIN_EDGES_DAYS.index(h / 24) for h in cache.Q_HOURS]]),
                "Forecast positions changed")
    require(np.allclose((needed["slot"] + needed["trees"]) * 0.5, needed["incumbent"], rtol=0, atol=1e-7),
            "Full curve identity failed")
    return {k: needed[k] for k in ("incumbent", "service", "slot")}


def _read_cache(view: Study) -> dict[str, np.ndarray]:
    """Use exactly clock_blend's approved file, model filter and column projection."""
    require(cache.CACHE_SHA == CACHE_SHA, "Forecast pin mismatch")
    path = source.DEFAULT_DATA.parent / "outputs/experiments/e4_strategies/predictions.parquet"
    stamp = path.stat()
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == CACHE_SHA, "Development cache mismatch")
    data = ds.dataset(path, format="parquet")
    selected = data.to_table(columns=["model", "row", "fold", "cif"], use_threads=False,
                             filter=ds.field("model").isin(list(cache.ORIGINAL.values())))
    after = path.stat()
    require((stamp.st_size, stamp.st_mtime_ns, stamp.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino),
            "Development cache changed")
    return full_curves(selected.replace_schema_metadata(None).to_pandas(ignore_metadata=True, use_threads=False), view)


@dataclass(frozen=True)
class Cases:
    names: np.ndarray
    status: np.ndarray
    offered: np.ndarray
    closed_hours: np.ndarray
    observed_hours: np.ndarray
    recent: np.ndarray
    week: np.ndarray

    @property
    def mature(self):
        return self.observed_hours > 168

    @property
    def supported(self):
        return self.status == "supported"

    @property
    def allowed(self):
        return self.supported & (self.names != WITHHELD)


def cohort(frame: pd.DataFrame, view: Study) -> Cases:
    require(tuple(HORIZON_DAYS) == HORIZONS and len(FOLDS) == 8 and FOLDS[0].train_cutoff == pd.Timestamp("2026-08-03")
            and FOLDS[-1].test_end == source.END, "Unexpected study configuration")
    service = frame["service_raw"].iloc[view.rows].astype("object").fillna("unknown").reset_index(drop=True)
    history = support_table(frame, pd.DatetimeIndex(view.cutoffs.unique()))
    support = history.reindex(pd.MultiIndex.from_arrays([view.cutoffs, service])).fillna(0)
    status = support_status(support, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES)
    offered = support[[f"n_{h}d" for h in HORIZONS]].to_numpy() >= SUPPORT_FULL_CASES
    opened, ended = view.opened[view.rows], view.stopped[view.rows]
    closed = np.where(view.state[view.rows] == CLOSED, (ended - opened) / HOUR, np.inf)
    cases = Cases(service.to_numpy(), status.to_numpy(), offered, closed,
                  (source.END_UTC.value - opened) / HOUR, opened > source.END_UTC.value - 28 * 24 * HOUR,
                  ((view.dates.dt.normalize() - FOLDS[0].train_cutoff).dt.days // 7).to_numpy(dtype=int))
    require(np.array_equal(cases.supported, view.supported) and np.array_equal(cases.allowed, view.allowed)
            and np.array_equal(cases.mature, np.isfinite(view.labels[:, 3]))
            and np.array_equal(cases.allowed & offered[:, -1], view.offered_month)
            and offered[cases.allowed, :3].all(), "Eligibility mismatch")
    for column, h in enumerate((8, 24, 72, 168, 720)):
        full = cases.observed_hours > h
        require(np.array_equal(cases.closed_hours[full] <= h, view.labels[full, column]), "Endpoint mismatch")
    return cases


def inputs():
    frame = source.load_development()
    view = prepare(frame)
    _check_cohorts(view, populations(view))
    return cohort(frame, view), _read_cache(view)


@dataclass(frozen=True)
class Shown:
    mode: np.ndarray
    hours: np.ndarray
    under_hour: np.ndarray
    days: np.ndarray
    phrase: np.ndarray
    low: np.ndarray
    high: np.ndarray


def durations(curves: np.ndarray, offered: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Use the predictor's interpolation up to each service's last offered horizon."""
    longest = np.max(np.where(offered, np.asarray(HORIZONS), 0), axis=1)
    result = np.full((len(curves), 3), np.nan)
    for h, column in zip(HORIZONS, INDICES):
        mask = allowed & (longest == h)
        if mask.any():
            piece, edges = curves[mask, :column + 1], EDGES[:column + 1]
            result[mask] = np.column_stack((median_days(piece, edges),
                                            quantile_days(piece, 0.1, edges), quantile_days(piece, 0.9, edges)))
    return result


def _optional(number):
    return None if np.isnan(number) else float(number)


def render(ref: Reference, cases: Cases, curves: np.ndarray, *, mechanical: bool = False) -> Shown:
    """Call the reviewed renderer, including fallback, before any API rounding."""
    ui = ref.display
    policy = ref.mechanical() if mechanical else ref.policy
    n = len(cases.names)
    require(curves.shape == (n, len(EDGES)) and cases.offered.shape == (n, len(HORIZONS)), "Unexpected render shape")
    allowed = cases.allowed
    levels = durations(curves, cases.offered, allowed)
    choices = {name: ref.form(policy, name) for name in set(cases.names)}
    codes = {ui.share_words(code / 10)[0]: code for code in range(11)}
    result = Shown(np.zeros(n, int), np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, int),
                   np.full(n, -1, int), np.full(n, np.nan), np.full(n, np.nan))
    units = {"hour": 1, "day": 24, "week": 168, "month": 720}
    for i, name in enumerate(cases.names):
        estimate = None
        held = name == WITHHELD and cases.status[i] == "supported"
        if allowed[i]:
            estimate = {
                "closed_within": [
                    {"days": day, "probability": float(curves[i, column]),
                     **({"validation": "Independent check pending"} if day == 30 else {})}
                    for day, column, keep in zip(HORIZONS, INDICES, cases.offered[i]) if keep
                ],
                "typical_days": _optional(levels[i, 0]),
                "range_days": {"low": _optional(levels[i, 1]), "high": _optional(levels[i, 2])},
            }
        answer = ui.new_request_answer(estimate, "limited" if held else cases.status[i],
                                       held_back=held, show=choices[name])
        shown, stated = answer["shown"], answer["stated"]
        require((shown is None or stated is None)
                and (answer["kind"] == "new_request") == (shown is not None or stated is not None),
                "Inconsistent primary answer")
        if shown is not None:
            result.mode[i] = DURATION
            result.hours[i] = max(1, shown["count"]) * units[shown["unit"]]
            result.under_hour[i] = shown["unit"] == "hour" and shown["count"] == 0
        elif stated is not None:
            result.mode[i] = FREQUENCY
            result.days[i] = stated["within_days"]
            result.phrase[i] = codes[stated["text"]]
            result.low[i], result.high[i] = stated["low_share"], stated["high_share"]
    require(not np.any((result.mode != NO_NUMBER) & ~allowed), "Number for a restricted request")
    require(np.isin(result.hours[result.mode == DURATION] % 1, [0]).all()
            and np.isin(result.days[result.mode == FREQUENCY], (1, 3, 7)).all(), "Unrecognized display unit")
    return result


def all_displays(ref: Reference, cases: Cases, curves: dict):
    shown = {name: render(ref, cases, grid) for name, grid in curves.items()}
    six = render(ref, cases, curves["incumbent"], mechanical=True)
    changed = shown["incumbent"].mode != six.mode
    require(np.all((cases.names[changed] == EXTRA) & (shown["incumbent"].mode[changed] == FREQUENCY)
                   & (six.mode[changed] == DURATION)), "Unexpected policy difference")
    return shown, six
