"""O1. Reconstruct one manual already-open question per allocated filing.

Only the reviewed, unchanged product method builds and displays numbers. The
checks below read its literal words. Dates and services stay inside this module
and no per-request object is written. The method is purely experimental.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.features import information_cutoff
from b311.target import EVENT_CLASSES
from benchmarks.open_landmarks import maturity_data as data
from benchmarks.request_signals import open_method, open_screens

PLAN = "e6c555763fdb6d642491ac18db4c36ce4b4954c3"
REFERENCE = "f44cf1a7ee85b9b3b6b723ee8ca6339ad642ec4d"
PINNED = {
    "docs/product/open_landmarks_plan.md": "2fa677725cb7f00b48daa361d790a0ccca31dd57a2246c6246eb2061466e4e95",
    "benchmarks/open_landmarks/maturity_data.py": "98b50ba7c82bf5b9b4f3fa84aa6701ad31574206f439d2622f126ca83dae3cfe",
    "benchmarks/request_signals/open_method.py": "23c1d9a15e25927bdb507fed4f5b034e684fbe1f07e6e4b05ec81babe3bea37d",
    "benchmarks/request_signals/open_screens.py": "7be9e1dd64f6c5c80bb8c9fcb747bf7671f629da569da7e083fb5dec4d8c1efb",
    "b311/release_floor.json": "178c034dc0fcc1489627a5380298bc627e24320bf1fc435df17c3a3d1f723d05",
}
FIRST = pd.Timestamp("2026-08-03")
STOP = pd.Timestamp("2026-11-02")
SEED = 20261224
SCHEDULE = (12, 48, 168, 168, 336, 336)
AGES = {"12 hours": (12,), "2 days": (48,), "7 or 14 days": (168, 336)}
LONG = "7 or 14 days"
MIN_PEERS = 100
DAY_NS = 86_400_000_000_000
WEEK_NS = 7 * DAY_NS
HOUR_NS = DAY_NS // 24
USUAL, LONGER, UNUSUAL = 1, 2, 3
HEADLINES = {
    USUAL: "This is a usual wait for this kind of request.",
    LONGER: "This is taking longer than usual.",
    UNUSUAL: "This has been open much longer than usual.",
}


class CheckFailed(RuntimeError):
    """Only fixed diagnostic categories, never an input or request count."""


def require(condition: bool, stage: str) -> None:
    if not condition:
        raise CheckFailed(stage)


def verify_pins() -> None:
    for name, expected in PINNED.items():
        actual = hashlib.sha256((data.ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        require(actual == expected, "pinned study dependency")
    require(open_screens.VERSION == "0.4.2" and open_method.METHOD == "open-counting-rescaled-1"
            and not open_method.OpenMethod.validated, "contract version")


def phrase(tenth: int) -> str:
    """Literal wording, checked independently of the production formatter."""
    require(0 <= tenth <= 9, "weekly wording range")
    lead = "Very few" if not tenth else f"About {tenth} in 10"
    return lead + " similar requests that were still open this long were closed within the next week."


def rounded(chance: float) -> int:
    require(math.isfinite(chance) and 0 <= chance <= 1, "unrounded estimate")
    return 0 if chance < 0.05 else math.floor(10.0 * chance + 0.5)


def value(tenths: np.ndarray) -> np.ndarray:
    """A scoring convention only. No hidden midpoint is displayed for 'Very few'."""
    require(np.isin(tenths, np.arange(11)).all(), "unrecognized estimate")
    return np.where(tenths == 0, 0.025, tenths / 10.0)


def _primary(still: float) -> int:
    return USUAL if still > 0.5 else LONGER if still > 0.2 else UNUSUAL


@dataclass(frozen=True)
class Answer:
    rule: int
    primary: int = 0
    week: float = np.nan
    wording: int = -1
    nearest: int = -1
    pause: bool = False


def checked_answer(method: open_method.OpenMethod, service: str, filed, known, age_hours: int) -> Answer:
    """Check every field used in the resident answer. Return only numeric codes."""
    require(age_hours in SCHEDULE, "landmark age")
    got = method.screen(service, filed, known)
    expected_status = "Open for less than a day" if age_hours < 24 else f"Open for {age_hours // 24} days"
    require(got["version"] == "0.4.2" and got["status"] == expected_status
            and got["next_action"] == "Track your request with Boston 311", "status or action")
    if not method.has(service):
        require(got["rule"] == 3 and got["screen"] == open_screens.NO_ESTIMATE_FOR_TYPE and got["details"] == []
                and all(got[key] is None for key in ("primary", "weekly", "explanation")), "unsupported answer")
        return Answer(3)

    one = method.read(service, filed, known)
    require(abs(one.age * 24 - age_hours) <= 1e-8 and service != "Illegal Graffiti", "elapsed time or restriction")
    primary = _primary(one.still_open)
    rule = 6 if primary == UNUSUAL else 7 if one.stayed_open < 100 else 8 if one.days_on_record < 42 else 9
    screen = {6: open_screens.UNUSUAL, 7: open_screens.PRIMARY_ONLY,
              8: open_screens.PRIMARY_ONLY, 9: open_screens.ESTIMATE}[rule]
    require(got["rule"] == rule and got["screen"] == screen and got["primary"] == HEADLINES[primary],
            "headline or abstention")
    require(got["explanation"] == (open_screens.UNUSUAL_WHY if rule == 6 else None), "explanation")
    details = [open_screens.closed_by_now_sentence(one.closed_by_now)]
    if rule in (7, 8):
        details.append(open_screens.WHY_NO_ESTIMATE[rule])
    elif rule == 9:
        details.append(open_screens.NOT_A_PROMISE)
    details.append(open_screens.CLOSED_MEANS)
    require(got["details"] == details, "optional details")
    nearest = rounded(one.week)
    if rule != 9:
        require(got["weekly"] is None, "number on abstention")
        return Answer(rule, primary, one.week)

    ceiling = 9 if age_hours < 24 else 6 if age_hours <= 72 else 3
    wording = min(ceiling, nearest)
    require(got["weekly"] == phrase(wording), "literal weekly wording")
    pause = age_hours > 72 and wording < nearest
    if pause:
        # A pure abstention comparison. The exact same headline and next action must remain.
        alternative = method.screen(service, filed, known, estimate_paused=True)
        require(alternative["weekly"] is None and open_screens.NOT_A_PROMISE not in alternative["details"]
                and all(got[k] == alternative[k] for k in ("primary", "status", "next_action")), "pause behavior")
    return Answer(rule, primary, one.week, wording, nearest, pause)


@dataclass(frozen=True)
class Questions:
    """Private in-memory alignment for one query per filing, including already ended filings."""

    ages: np.ndarray
    weeks: np.ndarray
    filed: pd.Series
    known: pd.Series
    morning: pd.Series
    services: np.ndarray
    stopped_ns: np.ndarray
    still: np.ndarray
    outcome: np.ndarray


def questions(cases: pd.DataFrame) -> Questions:
    data.validate_development(cases)
    opened = cases["opened_at"]
    take = (opened >= FIRST) & (opened < STOP)
    cohort = cases.loc[take].reset_index(drop=True)
    require(len(cohort) > 0, "empty filing window")
    # Age assignment sees only the length of the chronologically ordered filing sample.
    rng = np.random.Generator(np.random.PCG64(SEED))
    ages = np.asarray(SCHEDULE)[rng.integers(0, len(SCHEDULE), size=len(cohort))]
    weeks = ((cohort["opened_at"].dt.normalize() - FIRST).dt.days // 7).to_numpy(dtype="int64")
    filed = cohort["opened_at_utc"]
    known = filed + pd.to_timedelta(ages, unit="h")
    local = known.dt.tz_convert("America/New_York").dt.tz_localize(None)
    morning = information_cutoff(local)
    known_ns = pd.DatetimeIndex(known).as_unit("ns").asi8
    require((known_ns + WEEK_NS < data.END_UTC.value).all() and (local > morning).all(), "incomplete follow-up")
    services = cohort["service_raw"].astype("object").fillna("unknown").to_numpy()
    stopped_ns = pd.DatetimeIndex(cohort["closed_at_utc"].fillna(data.END_UTC)).as_unit("ns").asi8
    still = stopped_ns > known_ns
    event = cohort["closure_class"].isin(EVENT_CLASSES).to_numpy()
    outcome = still & event & (stopped_ns <= known_ns + WEEK_NS)
    return Questions(ages, weeks, filed, known, morning, services, stopped_ns, still, outcome)


def peers(q: Questions) -> np.ndarray:
    """Evaluation only. Hold the focal filing out of its same-week, same-service peer share.

    A peer contributes its status at the focal age, regardless of its own
    assigned question. Repeated use of peers stays within one bootstrap block.
    """
    code = pd.factorize(pd.MultiIndex.from_arrays([q.weeks, q.services]), sort=True)[0]
    others = np.bincount(code)[code] - 1
    start = pd.DatetimeIndex(q.filed).as_unit("ns").asi8
    category = np.zeros(len(q.ages), dtype="int8")
    for age in sorted(set(SCHEDULE)):
        open_at_age = q.stopped_ns > start + age * HOUR_NS
        include = (q.ages == age) & q.still & (others >= MIN_PEERS)
        remaining = np.bincount(code, weights=open_at_age.astype("int64"))[code] - open_at_age.astype(int)
        category[include] = np.where(2 * remaining[include] > others[include], USUAL,
                                     np.where(5 * remaining[include] > others[include], LONGER, UNUSUAL))
    return category


@dataclass(frozen=True)
class Observations:
    """In-memory status and scores. No identifiers, place, service, timestamp or resident input."""

    ages: np.ndarray
    weeks: np.ndarray
    still: np.ndarray
    outcome: np.ndarray
    rule: np.ndarray
    primary: np.ndarray
    peer: np.ndarray
    raw: np.ndarray
    wording: np.ndarray
    nearest: np.ndarray
    paused: np.ndarray

    def validate(self) -> None:
        n = len(self.ages)
        require(n > 0 and all(array.shape == (n,) and not array.dtype.hasobject for array in vars(self).values())
                and all(a.dtype == bool for a in (self.still, self.outcome, self.paused)), "misaligned arrays")
        require(np.isin(self.ages, SCHEDULE).all() and np.isin(self.weeks, np.arange(13)).all(), "filing design")
        require(np.isin(self.rule, [0, 3, 6, 7, 8, 9]).all() and np.array_equal(self.rule > 0, self.still)
                and not (self.outcome & ~self.still).any(), "screen coverage")
        supported = self.rule >= 6
        shown = self.rule == 9
        require(np.array_equal(np.isfinite(self.raw), supported) and (self.raw[supported] >= 0).all()
                and (self.raw[supported] <= 1).all() and np.array_equal(self.primary > 0, supported),
                "unsupported probability or headline")
        require(np.array_equal(self.wording >= 0, shown) and np.array_equal(self.nearest >= 0, shown)
                and np.array_equal(self.paused, shown & (self.ages > 72) & (self.nearest > self.wording)),
                "disclosed answer mismatch")
        expected = np.where(self.raw[shown] < 0.05, 0, np.floor(10 * self.raw[shown] + 0.5))
        ceiling = np.where(self.ages[shown] < 24, 9, np.where(self.ages[shown] <= 72, 6, 3))
        require(np.array_equal(expected, self.nearest[shown])
                and np.array_equal(np.minimum(expected, ceiling), self.wording[shown])
                and np.isin(self.primary, [0, USUAL, LONGER, UNUSUAL]).all()
                and np.isin(self.peer, [0, USUAL, LONGER, UNUSUAL]).all(), "reader probability mismatch")


def replay(cases: pd.DataFrame, progress=None) -> Observations:
    q = questions(cases)
    n = len(q.ages)
    rule = np.zeros(n, dtype="int8")
    primary = np.zeros(n, dtype="int8")
    raw = np.full(n, np.nan)
    wording = np.full(n, -1, dtype="int8")
    nearest = np.full(n, -1, dtype="int8")
    paused = np.zeros(n, dtype=bool)
    for step, morning in enumerate(sorted(q.morning[q.still].unique())):
        # This explicit projection, in addition to the method's own as_of,
        # ensures the builder never receives a future opening or exit.
        history = as_of(cases, pd.Timestamp(morning)).reset_index(drop=True)
        require(history["opened_at"].lt(morning).all() and history["closed_at"].dropna().lt(morning).all(),
                "publication boundary")
        method = open_method.OpenMethod(open_method.build(history, pd.Timestamp(morning)))
        require(not method.validated and not method.has("Illegal Graffiti"), "unsupported method")
        active = np.flatnonzero(q.still & (q.morning == morning).to_numpy())
        require((rule[active] == 0).all(), "duplicate query")
        for i in active:
            got = checked_answer(method, q.services[i], q.filed.iloc[i].to_pydatetime(warn=False),
                                 q.known.iloc[i].to_pydatetime(warn=False), int(q.ages[i]))
            rule[i], primary[i], raw[i] = got.rule, got.primary, got.week
            wording[i], nearest[i], paused[i] = got.wording, got.nearest, got.pause
        if progress is not None and step in (0, 35, 70):
            progress()
    observed = Observations(q.ages, q.weeks, q.still, q.outcome, rule, primary, peers(q), raw, wording, nearest, paused)
    observed.validate()
    return observed
