"""Fixed comparisons from the D1 pre-analysis plan. No data access in this module."""
from __future__ import annotations

import numpy as np
from scipy.stats import t

from .disclosure import Disclosure, DURATIONS, MINIMUM, MIN_PHRASE, PHRASES, split
from .reference import EXTRA, Reference, require
from .replay import Cases, Shown, DURATION, FREQUENCY, NO_NUMBER, HORIZONS, INDICES, VALUES


def prior_memberships(cases: Cases, six: Shown):
    """Previously used maturity windows, eligible folds and legacy policy window.

    Use the design definitions only. No prior report is opened.
    """
    for hours in (4, 8, 24, 72, 168, 336, 720):
        mask = cases.observed_hours > hours
        yield mask
        yield mask & cases.supported
    for fold in range(8):
        yield cases.mature & cases.supported & (cases.week // 2 == fold)
    recent = cases.recent & cases.allowed
    yield recent
    for mode in (DURATION, FREQUENCY, NO_NUMBER):
        yield recent & (six.mode == mode)


def add_coverage(report: Disclosure, group, population, policy, shown):
    masks = tuple(group & (shown.mode == k) for k in (DURATION, FREQUENCY, NO_NUMBER))
    row = dict(population=population, policy=policy, eligible=int(group.sum()),
               duration=int(masks[0].sum()), frequency=int(masks[1].sum()), no_number=int(masks[2].sum()))
    return report.add("coverage", row, group, partitions=masks)


def duration_events(closed, stated):
    """Hours throughout. Hand-offs and open requests have infinite closure time."""
    return {"by_stated": closed <= stated,
            "within_factor_two": (closed > stated / 2) & (closed <= 2 * stated),
            "late_after_three_times": closed > 3 * stated}


def full_duration(cases: Cases, answer: Shown):
    return (cases.mature & cases.allowed & (answer.mode == DURATION)
            & (cases.observed_hours > 3 * answer.hours))


def add_duration(report, cases, answer, category, selected):
    mask = full_duration(cases, answer) & selected
    if mask.sum() < MINIMUM:
        return
    outcomes = duration_events(cases.closed_hours, answer.hours)
    row = dict(category=category, scored=int(mask.sum()), **{key: float(event[mask].mean()) for key, event in outcomes.items()})
    report.add("duration", row, mask, outcomes=tuple(outcomes.values()))


def cluster_interval(deltas, blocks):
    """Paired request-weighted mean with a small-sample cluster correction."""
    require(len(deltas) == len(blocks) and np.isfinite(deltas).all(), "Invalid time-block comparison")
    _, index = np.unique(blocks, return_inverse=True)
    sizes = np.bincount(index)
    if len(sizes) < 2 or min(sizes) < MINIMUM:
        return None
    g = len(sizes)
    center = float(np.mean(deltas))
    scores = np.bincount(index, weights=deltas - center)
    error = float(np.sqrt(g / (g - 1) * scores.dot(scores)) / len(deltas))
    width = float(t.ppf(0.975, g - 1)) * error
    return center - width, center + width


def add_pair(report, cases, name, metric, mask, left, right, *, outcomes):
    if mask.sum() < MINIMUM:
        return
    a, b = left[mask].astype(float), right[mask].astype(float)
    delta = a - b
    if not all(split(k, len(delta)) for k in ((delta > 0).sum(), (delta < 0).sum(), (delta == 0).sum())):
        return
    week = cases.week[mask]
    weekly, biweekly = cluster_interval(delta, week), cluster_interval(delta, week // 2)
    if weekly is None or biweekly is None:
        return
    # Use loss for the relative change even when the table's absolute measure is a hit rate.
    hits = metric == "within_factor_two"
    loss_a, loss_b = (1 - a, 1 - b) if hits else (a, b)
    if loss_b.mean() <= 0:
        return
    change = float(100 * (loss_a.mean() - loss_b.mean()) / loss_b.mean())
    directions = np.bincount(week // 2, weights=loss_a - loss_b)
    better, worse = np.any(directions < -1e-10), np.any(directions > 1e-10)
    sign = "mixed" if better and worse else "incumbent" if better else "baseline" if worse else "tied"
    row = dict(metric=metric, baseline=name, scored=int(mask.sum()), incumbent=float(a.mean()), comparator=float(b.mean()),
               difference=float(delta.mean()), relative_loss_pct=change, week_low=weekly[0], week_high=weekly[1],
               fortnight_low=biweekly[0], fortnight_high=biweekly[1], fold_direction=sign)
    report.add("paired", row, mask, outcomes=outcomes)


def word_score(ref: Reference, curves, days, truth, mask):
    """Ask every comparator about the incumbent's deadline; use identical words."""
    code = {word: index for index, word in enumerate(PHRASES)}
    words = np.full(len(days), np.nan)
    for day, col in zip(HORIZONS[:3], INDICES[:3]):
        take = mask & (days == day)
        words[take] = [VALUES[code[ref.display.share_words(p)[0]]] for p in curves[take, col]]
    require(np.isfinite(words[mask]).all(), "Unknown worded deadline")
    return (words - truth.astype(float)) ** 2


def pairs(report, ref: Reference, cases: Cases, answers, curves):
    base = answers["incumbent"]
    group = cases.mature & cases.allowed & (base.mode == FREQUENCY)
    closed_in_time = cases.closed_hours <= 24 * base.days
    actual = (VALUES[base.phrase[group]] - closed_in_time[group]) ** 2
    predicted = word_score(ref, curves["incumbent"], base.days, closed_in_time, group)
    require(np.array_equal(actual, predicted[group]), "Printed probability mismatch")
    for name in ("service", "slot"):
        other = word_score(ref, curves[name], base.days, closed_in_time, group)
        add_pair(report, cases, name, "worded_brier", group, predicted, other, outcomes=(closed_in_time,))

    common = np.logical_and.reduce([full_duration(cases, answer) for answer in answers.values()])
    left = duration_events(cases.closed_hours, base.hours)
    actual_days = np.minimum(cases.closed_hours / 24, 7)
    loss = np.abs(np.minimum(base.hours / 24, 7) - actual_days)
    for name in ("service", "slot"):
        right = duration_events(cases.closed_hours, answers[name].hours)
        other = np.abs(np.minimum(answers[name].hours / 24, 7) - actual_days)
        add_pair(report, cases, name, "capped_mae_days", common, loss, other, outcomes=(cases.closed_hours <= 168,))
        for key in ("within_factor_two", "late_after_three_times"):
            add_pair(report, cases, name, key, common, left[key], right[key], outcomes=(left[key], right[key]))


def add_phrases(report, ref: Reference, cases, shown):
    available = cases.mature & cases.allowed & (shown.mode == FREQUENCY)
    judged = np.zeros(len(available), bool)
    for day in (1, 3, 7):
        closed = cases.closed_hours <= 24 * day
        for code, phrase in enumerate(PHRASES):
            group = available & (shown.days == day) & (shown.phrase == code)
            if group.sum() < MIN_PHRASE:
                continue
            word, low, high = ref.display.share_words(float(VALUES[code]))
            require(word == phrase and np.allclose(shown.low[group], low, rtol=0, atol=1e-12)
                    and np.allclose(shown.high[group], high, rtol=0, atol=1e-12), "Wording boundary drift")
            observed = float(closed[group].mean())
            stated = float(VALUES[code])
            same = ref.display.share_words(observed)[0] == phrase
            row = dict(days=day, phrase=phrase, scored=int(group.sum()), lower=round(low, 4), upper=round(high, 4),
                       word_value=stated, observed=observed, observed_minus_word=observed - stated,
                       same_words="yes" if same else "no")
            if report.add("phrases", row, group, outcomes=(closed,)):
                judged |= group
    row = dict(category="five", eligible=int(available.sum()), judged=int(judged.sum()))
    report.add("phrase_coverage", row, available, partitions=(judged,))


def measurements(ref: Reference, cases: Cases, answers: dict, six: Shown, curves: dict):
    require(set(ref.policy["typical_duration"]) == set(DURATIONS), "Unknown duration list")
    report = Disclosure(len(cases.names), prior_memberships(cases, six))
    displayed = answers["incumbent"]
    populations = {
        "all_mature": cases.mature,
        "initial_support": cases.mature & cases.supported,
        "after_restriction": cases.mature & cases.allowed,
        "last_28_days_after_restriction": cases.recent & cases.allowed,
    }
    for name, mask in populations.items():
        add_coverage(report, mask, name, "five", displayed)
        if name in ("after_restriction", "last_28_days_after_restriction"):
            add_coverage(report, mask, name, "six", six)
    add_duration(report, cases, displayed, "five", cases.allowed)
    add_duration(report, cases, six, "six", cases.allowed)
    under = full_duration(cases, displayed) & displayed.under_hour
    if under.sum() >= MINIMUM:
        hit = cases.closed_hours < 1
        row = dict(category="five", scored=int(under.sum()), strictly_under_hour=float(hit[under].mean()))
        report.add("under_hour", row, under, outcomes=(hit,))
    pairs(report, ref, cases, answers, curves)
    add_phrases(report, ref, cases, displayed)
    for name in (*DURATIONS, EXTRA):
        add_duration(report, cases, six if name == EXTRA else displayed, name, cases.names == name)
    return report
