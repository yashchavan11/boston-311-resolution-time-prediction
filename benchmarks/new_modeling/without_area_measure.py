"""M8. Paired comparisons and a closed aggregate schema for fixed, shared cohorts."""
from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pandas as pd

from benchmarks.new_modeling import area_mixture_study as prior, clock_blend as cb, maturity as stats
from benchmarks.new_modeling import optional_area as m5, publication_replay as m3, without_area as model
from benchmarks.new_modeling.maturity_replay import require
from benchmarks.request_signals import report_fields as rule
from benchmarks.request_signals.report_fields import KEY, OTHER, Table

SCHEDULES = model.SCHEDULES
QUESTIONS = cb.QUESTIONS
PANELS = list(product(SCHEDULES, QUESTIONS, stats.POPS))
INDEX = ["schedule", "question", "population"]
TABLES = {k: Table({"schedule": KEY, **prior.TABLES[k].fields}) for k in ("scores", "calibration", "paired")}
TABLES["decision"] = Table({"question": KEY, "best_simple": KEY, "delayed_simple": KEY, "joint_folds": OTHER,
                            "ambition": KEY, "screen": KEY})


def _safe_change(a, b):
    changed = np.count_nonzero(np.abs(a - b) > 1e-14)
    return changed == 0 or changed >= rule.SMALL


def disclosure(view, masks, methods):
    """Check the supported group and the recoverable remainder before any release.

    Repeated controls, both schedules and both tree fits can be subtracted.
    Withhold all verbal measures together if a worded contrast is unsafe.
    A sparse probability contrast stops the entire write.
    """
    require(set(methods) == set(SCHEDULES), "Missing clock")
    forecasts = []
    for panel in methods.values():
        require(set(panel) == set(model.METHODS), "Wrong model panel")
        for p in panel.values():
            require(p.shape == (len(view.rows), 4), "Misaligned forecast")
            cb.check_curves(p)
            forecasts.append(p)
    verbal = True
    for question, cols in QUESTIONS.items():
        all_cases, initial = (masks[question, pop] for pop in ("all", "initial_support"))
        expected = np.isfinite(view.labels[:, cols]).all(axis=1)
        require(all_cases.dtype == initial.dtype == view.supported.dtype == bool
                and np.array_equal(all_cases, expected) and np.array_equal(initial, expected & view.supported),
                "Changed evaluation membership")
        for use in (initial, all_cases & ~initial):
            truth = view.labels[use][:, cols]
            stats.protect_outcomes(truth)
            if len(cols) > 1:
                stats.protect_outcomes(np.diff(truth, axis=1))
            p = [values[use][:, cols] for values in forecasts]
            losses = [stats._loss(x, truth) for x in p]
            words = [stats._loss(m5.phrase_midpoint(x), truth) for x in p]
            for a, b in combinations(range(len(p)), 2):
                require(_safe_change(losses[a], losses[b])
                        and all(_safe_change(u, v) for u, v in zip(p[a].T, p[b].T)),
                        "Sparse aggregate contrast")
                if not _safe_change(words[a], words[b]):
                    verbal = False
    return verbal


def evaluate(view, masks, methods):
    publish_words = disclosure(view, masks, methods)
    scores, calibration, paired, joint = [], [], [], {}
    service = view.groups["service"][view.rows]
    for schedule, q, pop in PANELS:
        mask, cols = masks[q, pop], QUESTIONS[q]
        truth, dates = view.labels[mask][:, cols], view.dates[mask]
        stats.protect_outcomes(truth)
        folds = stats.blocks_for(dates, 14)
        require(set(folds) == set(range(8)) and min(np.bincount(folds)) >= rule.SMALL, "Unsafe fold support")
        base = dict(schedule=schedule, question=q, population=pop, requests=len(truth))
        losses, words = {}, {}
        for name in model.METHODS:
            p = methods[schedule][name][mask][:, cols]
            losses[name] = stats._loss(p, truth)
            words[name] = stats._loss(m5.phrase_midpoint(p), truth).mean() if publish_words else np.nan
            scores.append(dict(**base, method=name, brier=losses[name].mean(), worded_brier=words[name]))
            for j, col in enumerate(cols):
                gap, ece = stats.calibration(p[:, j], truth[:, j])
                calibration.append(dict(**base, method=name, hours=cb.Q_HOURS[col], gap=gap, ece=ece))
        best = min(model.SIMPLE, key=lambda k: losses[k].mean())
        chosen = losses[model.CANDIDATE]
        wins = []
        for name in (best, model.DEFAULT):
            control = losses[name]
            change = stats.comparison(control, chosen)
            guard = m3.service_guard(service[mask], truth, chosen, control)
            wins.append(np.bincount(folds, weights=chosen-control) < 0)
            for days in (7, 14):
                paired.append(dict(**base, control=name, block_days=days, service_check=guard,
                                   folds_better=int(wins[-1].sum()), difference=change["difference"],
                                   relative_pct=change["relative_pct"],
                                   worded_difference=words[model.CANDIDATE]-words[name],
                                   **stats.intervals(control, chosen, stats.blocks_for(dates, days))))
        if schedule == model.SCHEDULED and pop == "initial_support":
            joint[q] = prior._joint_folds(wins)
    frames = {"scores": pd.DataFrame(scores), "calibration": pd.DataFrame(calibration), "paired": pd.DataFrame(paired)}
    frames["decision"] = decisions(frames, joint)
    return frames


def _panel(frame, schedule, question, population):
    return frame[(frame.schedule == schedule) & (frame.question == question) & (frame.population == population)]


def _winner(table):
    return min(model.SIMPLE, key=lambda k: table.loc[k, "brier"])


def decisions(tables, joint):
    """Use the same decision function on unrounded and serialized results."""
    result = []
    for q in QUESTIONS:
        schedule = model.SCHEDULED
        initial = (schedule, q, "initial_support")
        now = _panel(tables["scores"], *initial).set_index("method")
        delayed = _panel(tables["scores"], model.DELAYED, q, "initial_support").set_index("method")
        best = _winner(now)
        screen, ambition = "descriptive", "secondary"
        if q == "primary":
            ambition = "met" if now.loc[model.CANDIDATE, "brier"] <= .95 * now.loc[best, "brier"] else "missed"
            trials = _panel(tables["paired"], *initial)
            all_cases = _panel(tables["paired"], schedule, q, "all")
            stale = _panel(tables["paired"], model.DELAYED, q, "initial_support")
            stale_all = _panel(tables["paired"], model.DELAYED, q, "all")
            require(all(len(t) == 4 for t in (trials, all_cases, stale, stale_all)), "Incomplete decision inputs")
            errors = _panel(tables["calibration"], *initial).pivot(index="hours", columns="method", values="ece")
            qualifies = (
                joint[q] >= 6 and trials.relative_pct.le(-1.).all() and trials.difference_high.lt(0).all()
                and trials.worded_difference.notna().all() and trials.worded_difference.lt(0).all()
                and trials.service_check.eq("clear").all()
                and all_cases.difference.le(0).all() and all_cases.service_check.eq("clear").all()
                and stale.difference.lt(0).all() and stale_all.difference.le(0).all()
                and all((errors[model.CANDIDATE] - errors[opponent]).le(.01).all()
                        for opponent in (model.DEFAULT, best))
            )
            screen = "research_only" if qualifies else "stop"
        result.append(dict(question=q, best_simple=best, delayed_simple=_winner(delayed),
                           joint_folds=joint[q], ambition=ambition, screen=screen))
    return pd.DataFrame(result)


def validate(tables):
    """Require the closed panel, denominators, repeated contrasts and exact decision logic."""
    require(set(tables) == set(TABLES), "Unexpected measurement tables")
    choices = {"schedule": set(SCHEDULES), "question": set(QUESTIONS), "population": set(stats.POPS),
               "method": set(model.METHODS), "control": {*model.SIMPLE, model.DEFAULT}, "block_days": {7, 14},
               "service_check": {"clear", "incomplete", "regression"}, "hours": set(cb.Q_HOURS),
               "best_simple": set(model.SIMPLE), "delayed_simple": set(model.SIMPLE),
               "ambition": {"met", "missed", "secondary"}, "screen": {"stop", "research_only", "descriptive"}}
    integers = {"requests", "block_days", "blocks", "folds_better", "joint_folds", "hours"}
    row_keys = {"scores": [*INDEX, "method"], "calibration": [*INDEX, "method", "hours"],
                "paired": [*INDEX, "control", "block_days"], "decision": ["question"]}
    sizes = {"scores": 56, "calibration": 112, "paired": 32, "decision": 2}
    for name, frame in tables.items():
        require(len(frame) == sizes[name] and frame.columns.is_unique and set(frame) == set(TABLES[name].fields)
                and not frame.duplicated(row_keys[name]).any(), "Unexpected measurement cells")
        for column, series in frame.items():
            if column not in {"worded_brier", "worded_difference"}:
                require(not series.isna().any(), "Missing field")
            if column in choices:
                require(series.isin(choices[column]).all(), "Unapproved group")
            else:
                require(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
                        and np.isfinite(series.dropna()).all(), "Invalid numeric measurement")
                if column in integers:
                    require(pd.api.types.is_integer_dtype(series), "Invalid count or setting")
        if "requests" in frame:
            require(all(r.requests == prior.COUNTS[r.question, r.population] >= rule.SMALL
                        for r in frame.itertuples()), "Unapproved denominator")
        require(not rule.check(name, frame, TABLES), "Unsafe measurement")

    scores, cal, pairs = (tables[k] for k in ("scores", "calibration", "paired"))
    hidden = scores.worded_brier.isna().all()
    require(scores.worded_brier.isna().eq(hidden).all() and pairs.worded_difference.isna().eq(hidden).all()
            and scores.brier.between(0, 1).all() and scores.worded_brier.dropna().between(0, 1).all()
            and cal.ece.between(0, 1).all() and (cal.gap.abs() <= cal.ece+1e-9).all(),
            "Invalid loss, calibration or partial suppression")
    decision = tables["decision"].set_index("question").sort_index()
    joint = decision.joint_folds.to_dict()
    for schedule, q, pop in PANELS:
        panel = _panel(scores, schedule, q, pop).set_index("method")
        metrics = _panel(cal, schedule, q, pop)
        tests = _panel(pairs, schedule, q, pop)
        require(set(panel.index) == set(model.METHODS) and set(zip(metrics.method, metrics.hours)) ==
                set(product(model.METHODS, [cb.Q_HOURS[i] for i in QUESTIONS[q]])), "Missing loss or calibration")
        opponents = (_winner(panel), model.DEFAULT)
        require(set(zip(tests.control, tests.block_days)) == set(product(opponents, (7, 14))),
                "Incorrect control or block length")
        chosen = panel.loc[model.CANDIDATE]
        for row in tests.itertuples():
            base = panel.loc[row.control]
            require(row.blocks == prior.expected_blocks(q, row.block_days) and 0 <= row.folds_better <= 8
                    and -1 <= row.difference_low <= row.difference_high <= 1
                    and -100 <= row.relative_low_pct <= row.relative_high_pct and base.brier > 0
                    and abs(row.difference - (chosen.brier - base.brier)) <= 2e-9
                    and abs(row.relative_pct - 100*(chosen.brier / base.brier - 1)) <= 2e-6
                    and (hidden or abs(row.worded_difference - (chosen.worded_brier - base.worded_brier)) <= 2e-9),
                    "Incoherent paired measurement")
        repeated = ["folds_better", "service_check", "difference", "relative_pct", "worded_difference"]
        require(tests.groupby("control")[repeated].nunique(dropna=False).eq(1).all().all(),
                "Block length changed the underlying contrast")
        if schedule == model.SCHEDULED and pop == "initial_support":
            wins = tests.loc[tests.block_days == 7, "folds_better"]
            require(max(0, int(wins.sum()) - 8) <= joint[q] <= int(wins.min()), "Inconsistent joint wins")
    expected = decisions(tables, joint).set_index("question").sort_index()
    require(expected.equals(decision), "Decision disagrees with released evidence")
