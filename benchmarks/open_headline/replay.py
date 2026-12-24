"""O2 fixes each service's three-day headline before its validation filings arrive."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from b311.asof import as_of, cutoff_to_utc
from b311.config import SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES, SUPPORT_WINDOW_DAYS
from b311.features import information_cutoff, support_status, support_table
from benchmarks.open_landmarks import maturity_data as source
from benchmarks.request_signals import open_method, open_screens

BOSTON = "America/New_York"
START = pd.Timestamp("2026-08-03 12:00")
STOP = pd.Timestamp("2026-11-09 12:00")
AGE = pd.Timedelta(hours=72)
EARLIER = 4
WEEKS = 14
DAYS = WEEKS * 7
NOONS = pd.date_range(START, STOP, freq="D")
WITHHELD = "Illegal Graffiti"
ABSTAIN, UNUSUAL, LONGER, USUAL = range(4)
HEADLINES = {
    UNUSUAL: "This has been open much longer than usual.",
    LONGER: "This is taking longer than usual.",
    USUAL: "This is a usual wait for this kind of request.",
}
# Tenths of a unit of threshold loss, by [decision, Y]. A refusal has no loss.
COST = np.array([[-1, -1], [0, 13], [2, 5], [7, 0]], dtype=np.int16)


class StudyGuard(ValueError):
    """A fixed error category; never carry source values to diagnostics."""


def require(condition, stage):
    if not condition:
        raise StudyGuard(stage)


def headline(share):
    require(np.isfinite(share) and 0 <= share <= 1, "Invalid survival probability")
    return USUAL if share > 0.5 else LONGER if share > 0.2 else UNUSUAL


def loss(decisions, outcomes):
    decisions, outcomes = np.asarray(decisions), np.asarray(outcomes)
    require(decisions.shape == outcomes.shape and np.issubdtype(decisions.dtype, np.integer)
            and np.isin(decisions, list(HEADLINES)).all() and outcomes.dtype == bool, "Unscored or invalid decision")
    return COST[decisions, outcomes.astype(int)] / 10.0


def calendar():
    """Wall clock for the assumed publication schedule. UTC for elapsed age."""
    require(len(NOONS) == DAYS + 1 and NOONS[0].weekday() == 0 and STOP + AGE < source.END, "Unexpected window")
    all_noons = pd.date_range(START - pd.DateOffset(days=EARLIER), STOP, inclusive="left", freq="D")
    morning = information_cutoff(pd.Series(all_noons))
    require(np.array_equal(morning.to_numpy(), (all_noons.normalize() + pd.Timedelta(hours=8, minutes=30)).to_numpy()),
            "Unexpected publication clock")
    return dict(zip(morning, all_noons))


def instants(noon):
    require(noon.tzinfo is None and noon - noon.normalize() == pd.Timedelta(hours=12), "Expected a Boston noon")
    known = noon.tz_localize(BOSTON)
    filed = (known.tz_convert("UTC") - AGE).tz_convert(BOSTON)
    return filed.to_pydatetime(), known.to_pydatetime()


def enrollment(cases):
    """Select by filing time only. Out-of-window positions remain explicit for disclosure."""
    opened = pd.DatetimeIndex(cases["opened_at_utc"])
    edges = NOONS.tz_localize(BOSTON).tz_convert("UTC")
    index = np.asarray(edges.searchsorted(opened, side="right") - 1, dtype=int)
    index[(index < 0) | (index >= DAYS)] = -1
    inside = index >= 0
    # Verify the UTC assignment against an independent local-calendar calculation.
    day = ((cases["opened_at"] - START) // pd.Timedelta(days=1)).to_numpy(dtype=int)
    require(np.array_equal(np.where((day >= 0) & (day < DAYS), day, -1), index), "Mismatched filing clocks")
    require(((opened[inside] + AGE) < source.END_UTC).all(), "Incomplete follow-up")
    return index


def still_open(cases):
    """Both recognized closures and competing exits end the original wait, inclusively."""
    return (cases["closed_at_utc"].isna() | (cases["closed_at_utc"] > cases["opened_at_utc"] + AGE)).to_numpy(dtype=bool)


def known_history(cases, morning):
    history = as_of(cases, morning).reset_index(drop=True)
    require(len(history) and history.opened_at.lt(morning).all() and history.closed_at.dropna().lt(morning).all()
            and history.opened_at_utc.lt(cutoff_to_utc(morning)).all()
            and history.closed_at_utc.dropna().lt(cutoff_to_utc(morning)).all(), "Invalid publication boundary")
    return history


def recent_counts(history, morning):
    """Unweighted fraction still open among fully watched filings in the same service."""
    end = cutoff_to_utc(morning) - AGE
    start = end - pd.Timedelta(days=56)
    prior = history.loc[(history.opened_at_utc >= start) & (history.opened_at_utc < end)]
    require((prior.opened_at_utc + AGE < cutoff_to_utc(morning)).all(), "Incomplete simple denominator")
    column = prior.service_raw.astype("object").fillna("unknown")
    return pd.DataFrame({"issue": column, "still": still_open(prior)}).groupby("issue")["still"].agg(["sum", "size"])


def service_catalog(history, morning, noon, method):
    """Build for all services independently of any future row or label."""
    require(cutoff_to_utc(noon) - cutoff_to_utc(morning) == pd.Timedelta(hours=3, minutes=30)
            and method.counted_to == morning.strftime("%Y-%m-%d %H:%M"), "Wrong status clock")
    require((SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES, SUPPORT_WINDOW_DAYS) == (100, 30, 30, 56),
            "Support constants changed")
    support = support_table(history, [morning])
    status = support_status(support, 100, 30, month_old_cases=30)
    required = {name for (_, name), decision in status.items() if decision == "supported" and name != WITHHELD}
    require(set(method.types) == required and not method.validated, "Service eligibility drift")
    plain = recent_counts(history, morning)
    filed, known = instants(noon)
    answers = {}
    for name in sorted(required - {"", "unknown"}):
        require(name in plain.index and int(plain.at[name, "size"]) >= 11, "Inadequate comparator support")
        fraction = float(plain.at[name, "sum"]) / float(plain.at[name, "size"])
        reading = method.read(name, filed, known)
        screen = method.screen(name, filed, known)
        reviewed = headline(reading.still_open)
        rule = 6 if reviewed == UNUSUAL else 7 if reading.stayed_open < 100 else 8 if reading.days_on_record < 42 else 9
        require(reading.age == 3.0 and screen["version"] == "0.4.2" and screen["rule"] == rule
                and screen["primary"] == HEADLINES[reviewed] and screen["status"] == "Open for 3 days",
                "Reviewed screen did not reproduce")
        answers[name] = reviewed, headline(fraction)
    return answers


@dataclass(frozen=True)
class Windows:
    day: np.ndarray
    y: np.ndarray
    reviewed: np.ndarray
    baseline: np.ndarray
    early_reviewed: np.ndarray
    early_baseline: np.ndarray

    @property
    def week(self):
        return self.day // 7

    def validate(self):
        require(self.day.ndim == 1 and np.issubdtype(self.day.dtype, np.integer)
                and np.all((self.day >= -1) & (self.day < DAYS))
                and self.y.dtype == bool and self.y.shape == self.day.shape, "Invalid outcome alignment")
        for a, b in ((self.reviewed, self.baseline), (self.early_reviewed, self.early_baseline)):
            for decisions in (a, b):
                require(decisions.shape == self.day.shape and np.issubdtype(decisions.dtype, np.integer)
                        and np.isin(decisions, range(4)).all() and not np.any(decisions[self.day < 0]), "Invalid headline")
            require(np.array_equal(a == ABSTAIN, b == ABSTAIN), "Unequal support")


def assign(cases, catalog, *, positions=None):
    day = enrollment(cases)
    expected = np.flatnonzero(day >= 0)
    selected = expected if positions is None else np.asarray(positions)
    require(np.array_equal(expected, selected) and len(np.unique(selected)) == len(selected), "Selected or repeated filings")
    require(len(expected) > 0, "No complete filing windows")
    services = cases["service_raw"].astype("object").fillna("unknown").to_numpy()
    result = np.zeros((len(cases), 4), dtype=np.int8)
    for i in selected:
        current = NOONS[day[i]]
        earlier = current - pd.DateOffset(days=EARLIER)
        require(current.tz_localize(BOSTON) <= cases["opened_at_utc"].iloc[i]
                and earlier < current, "Future service assessment")
        for offset, key in ((0, current), (2, earlier)):
            pair = catalog[key].get(services[i], (ABSTAIN, ABSTAIN))
            require(services[i] not in ("", "unknown", WITHHELD) or pair == (ABSTAIN, ABSTAIN),
                    "Invalid service restriction")
            result[i, offset:offset + 2] = pair
    observed = Windows(day, still_open(cases), *result.T)
    observed.validate()
    return observed


def replay(cases, prior):
    """Share a verified daily build with the disclosure pass, never its scores."""
    source.validate_development(cases)
    schedule = calendar()
    catalog = {}
    for morning in sorted(set(schedule) | set(prior.mornings())):
        history = known_history(cases, morning)
        method = open_method.OpenMethod(open_method.build(history, morning))
        require(not method.has(WITHHELD) and not method.validated
                and open_screens.VERSION == "0.4.2", "Unapproved method")
        if morning in schedule:
            catalog[schedule[morning]] = service_catalog(history, morning, schedule[morning], method)
        prior.observe(morning, method)
    require(len(catalog) == DAYS + EARLIER, "Missing comparison catalog")
    return assign(cases, catalog)
