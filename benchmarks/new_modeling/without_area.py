"""M8. One joint tree ablation for the no-neighborhood filing path.

Both fits use the same observed histories, outcomes and service/slot half.
No case design, curve, fitted learner or service-level diagnostics are saved.
"""
from __future__ import annotations

from dataclasses import replace
import gc
import time

import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.features import CALENDAR_FEATURES, UNKNOWN, feature_names, information_cutoff
from b311.models import HazardGBM
from b311.pooled import LEGACY_FLAG
from b311.target import outcome_frame
from benchmarks.new_modeling import area_mixture as m7, clock_blend as cb, common
from benchmarks.new_modeling import maturity as stats, maturity_data as data
from benchmarks.new_modeling import publication_fit as train
from benchmarks.new_modeling.maturity_replay import require
from benchmarks.new_modeling.publication_replay import SCHEDULES

PLAN = "924d726dec3517698a47309bd8f5c7383ca5a0cf"
SCHEDULED, DELAYED = SCHEDULES
SIMPLE, DEFAULT = m7.SIMPLE, m7.DEFAULT
CANDIDATE = "without_area"
ARMS = (DEFAULT, CANDIDATE)
METHODS = (*SIMPLE, *ARMS)
THREADS, ROUNDS, SEED, FITS = 10, 400, 42, 16
FEATURES = tuple(feature_names())
AREA = tuple(c for c in FEATURES if c == "neighborhood" or c.startswith("nbhd_"))
RETAINED = tuple(c for c in FEATURES if c not in AREA)


def reduced(frame):
    """Rebuild the allowlist after concatenation, so neither source can reintroduce area."""
    columns = tuple(frame.columns)
    require(frame.columns.is_unique and columns in (FEATURES, (*FEATURES, LEGACY_FLAG))
            and "neighborhood" in AREA and len(AREA) > 1
            and all(c in ("service", *CALENDAR_FEATURES) or c.startswith(("svc_", "all_")) for c in RETAINED),
            "Unrecognized tree design")
    keep = (*RETAINED, LEGACY_FLAG) if LEGACY_FLAG in frame else RETAINED
    return frame.loc[:, list(keep)]


def align(cases, query, view):
    questions = m7.filing_queries(cases, query, view)
    expected = np.flatnonzero(cases.opened_at.ge(stats.FOLDS[0].train_cutoff)
                              & cases.opened_at.lt(stats.FOLDS[-1].test_end))
    require(np.array_equal(expected, view.rows)
            and np.array_equal(cases.opened_at.iloc[expected], view.dates)
            and information_cutoff(questions.opened).equals(questions.cutoff),
            "Unmatched filing population or publication")


def controls(cases, query, view):
    """Keep eligibility and filing times fixed, shifting only the available publication."""
    align(cases, query, view)
    lagged = replace(view, cutoffs=view.cutoffs - pd.Timedelta(days=1))
    prior, expected = lagged.schedule(), view.schedule(1)
    require(np.array_equal(prior.mornings, expected.mornings) and np.array_equal(prior.index, expected.index),
            "Delayed control schedule changed")
    return {SCHEDULED: m7.counts(cases, query, view), DELAYED: m7.counts(cases, query, lagged)}


def joined(current, legacy, features, until):
    """M3's joint design assembled once for each pair, prior to any column removal."""
    require(until < data.END and len(current) == len(features) and tuple(features.columns) == FEATURES,
            "Unexpected training input")
    now = as_of(current, until).reset_index(drop=True)
    require(len(now) > 0 and now.opened_at.equals(current.opened_at.iloc[:len(now)].reset_index(drop=True))
            and now.opened_at.lt(until).all() and now.closed_at.dropna().lt(until).all(),
            "Training cutoff or order mismatch")
    old_x, old_y = train.legacy_inputs(legacy, now, until)
    require(len(old_x) > 0 and len(old_x) == len(old_y) and old_x.index.equals(old_y.index)
            and tuple(old_x.columns) == FEATURES, "Legacy training alignment failed")
    x = pd.concat([features.iloc[:len(now)].assign(**{LEGACY_FLAG: 0.0}),
                   old_x.assign(**{LEGACY_FLAG: 1.0})], ignore_index=True)
    y = pd.concat([outcome_frame(now, until), old_y], ignore_index=True)
    require(len(x) == len(y) and x.index.equals(y.index) and y.follow_up_days.ge(0).all()
            and np.isfinite(y.to_numpy()).all(), "Invalid training outcomes")
    return x, y


def queries(query, table):
    """Never send a reported neighborhood into either query, even on the delayed clock."""
    blank = query.loc[:, ["service_raw", "opened_at"]].assign(neighborhood=None)
    x = {name: train.observed_features(blank, table, i) for i, name in enumerate(SCHEDULES)}
    require(all(tuple(f.columns) == FEATURES and f.neighborhood.eq(UNKNOWN).all() for f in x.values()),
            "A query included a selected neighborhood")
    return x


def _fit(x, y):
    # Same parameterization as publication_fit.fit. This is the only fit call.
    return HazardGBM(n_rounds=ROUNDS, seed=SEED, params={
        "num_threads": THREADS, "deterministic": True, "force_col_wise": True,
    }).fit(x, y)


def refit(cases, query, view, simple):
    """Eight expanding-window fits per arm, reused across both prediction schedules."""
    align(cases, query, view)
    require((train.GBM_ROUNDS, train.SEED) == (ROUNDS, SEED) and len(stats.FOLDS) * len(ARMS) == FITS
            and set(simple) == set(SCHEDULES) and all(set(panel) == set(SIMPLE) for panel in simple.values()),
            "Unapproved training budget or comparison")
    legacy = train.load_legacy(train.training_cutoff(stats.FOLDS[-1].train_cutoff))
    table = train.state(cases, data.END)
    exact = train.observed_features(cases, table)
    blank = queries(query, table)
    curves = {s: {name: np.full((len(view.rows), 4), np.nan) for name in ARMS} for s in SCHEDULES}
    touched = np.zeros(len(view.rows), dtype=bool)
    seconds, fits = 0., 0
    for i, fold in enumerate(stats.FOLDS):
        take = ((view.dates >= fold.train_cutoff) & (view.dates < fold.test_end)).to_numpy()
        until = train.training_cutoff(fold.train_cutoff)
        require(take.any() and not touched[take].any() and view.cutoffs[take].ge(until).all()
                and view.dates[take].gt(until).all(), "Overlapping or mistimed training window")
        idx = view.rows[take]
        x, y = joined(cases, legacy, exact, until)
        for name in ARMS:
            design = x if name == DEFAULT else reduced(x)
            require(fits < FITS, "Tree fit budget exhausted")
            start = time.perf_counter()
            tree = _fit(design, y)
            seconds += time.perf_counter() - start
            fits += 1
            require(tuple(tree.feature_columns) == tuple(design.columns)
                    and set(tree.categories) == ({"service", "neighborhood"} if name == DEFAULT else {"service"}),
                    "Unexpected learner inputs")
            for schedule in SCHEDULES:
                ask = blank[schedule].iloc[idx]
                if name == CANDIDATE:
                    ask = reduced(ask)
                require(tuple(design.columns) == (*ask.columns, LEGACY_FLAG), "Fit and query design mismatch")
                forecast = train.four_horizons(tree, ask)
                cb.check_curves(forecast)
                curves[schedule][name][take] = .5 * (simple[schedule]["slot"][take] + forecast)
            del tree, design
            gc.collect()
        del x, y
        touched[take] = True
        common.say(f"M8 finished paired window {i+1} of {len(stats.FOLDS)}.")
    require(fits == FITS and touched.all(), "Missing paired fit or filing")
    for methods in curves.values():
        for curve in methods.values():
            cb.check_curves(curve)
    return curves, seconds
