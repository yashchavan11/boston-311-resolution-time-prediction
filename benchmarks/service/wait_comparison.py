"""Reproduce the two historical comparisons on invented single-service histories.

The counts exposed here are for generated examples only. This module reads
no service records, publication flags, model files or credentials.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from math import sqrt
from typing import Iterable
from zoneinfo import ZoneInfo

DAY = timedelta(days=1)
WEEK = 7 * DAY
BOSTON = ZoneInfo("America/New_York")
UTC = timezone.utc
Z95 = 1.95996398454
CUTOFF = datetime(2027, 9, 6, 16, tzinfo=UTC)  # An invented Monday, after the research calendar.


def utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("An observation needs a known time zone")
    return value.astimezone(UTC)


def current_day(filed: datetime, checked: datetime, now: datetime) -> int | None:
    """Whole elapsed days for this observation. Never reuse it in the next band."""
    filed, checked, now = map(utc, (filed, checked, now))
    age = (checked - filed) // DAY
    if 7 <= age < 30 and checked <= now < min(checked + timedelta(seconds=90), filed + (age + 1) * DAY):
        return age
    return None


def wilson(successes: int, total: int) -> tuple[float, float]:
    """Central 95% Wilson score bounds. The count checks always reject empty samples."""
    if type(successes) is not int or type(total) is not int or not 0 <= successes <= total:
        raise ValueError("Expected counts between zero and the sample size")
    total = max(1, total)
    p = successes / total
    middle = p + Z95 ** 2 / (2 * total)
    radius = Z95 * sqrt(p * (1 - p) / total + Z95 ** 2 / (4 * total ** 2))
    scale = 1 + Z95 ** 2 / total
    return (middle - radius) / scale, (middle + radius) / scale


@dataclass(frozen=True)
class Report:
    """One invented opening and optional recorded exit from the original queue."""

    opened: datetime
    exited: datetime | None = None
    competing: bool = False

    def __post_init__(self):
        start = utc(self.opened)
        if type(self.competing) is not bool or (self.competing and self.exited is None):
            raise ValueError("A competing exit needs a time")
        if self.exited is not None and utc(self.exited) < start:
            raise ValueError("The exit cannot precede filing")


@dataclass(frozen=True)
class SimilarWait:
    at_start: int
    through_band: int
    still_open: int
    known_exits: int
    competing_exits: int
    weeks: int
    lower: float
    weakest_week_removed: float

    @property
    def passes(self) -> bool:
        return (self.through_band >= 100 and self.still_open >= 11 and self.known_exits >= 11
                and self.weeks >= 4 and self.lower > .60 and self.weakest_week_removed > .55)


@dataclass(frozen=True)
class LongerWait:
    total: int
    at_start: int
    through_band: int
    weeks: int
    upper: float
    highest_week_removed: float
    recent: int
    recent_at_start: int
    recent_through_band: int

    @property
    def passes(self) -> bool:
        return (self.total >= 100 and self.through_band >= 11 and self.total - self.at_start >= 11
                and self.weeks >= 6 and self.upper < .20 and self.highest_week_removed < .25
                and self.recent >= 100 and self.recent_through_band >= 11
                and self.recent - self.recent_at_start >= 11 and self.recent_at_start < .25 * self.recent)


@dataclass(frozen=True)
class Evidence:
    day: int
    available: bool
    similar: SimilarWait
    longer: LongerWait

    def answer(self, reply: str, band: int | None) -> str:
        """Apply only to an already verified, uninterrupted open example in a current day band."""
        if band != self.day:
            return "outside this band"
        if reply == "ready":
            return "numerical forecast"
        if reply == "limited" and self.available:
            if self.similar.passes:
                return "still open a week later"
            if self.longer.passes:
                return "longer than usual"
        return "guidance only"


def _week_counts(weeks: Iterable[int]) -> int:
    return sum(count >= 11 for count in Counter(weeks).values())


def _remove_week(total: Counter, yes: Counter) -> list[float]:
    n, k = sum(total.values()), sum(yes.values())
    return [(k - yes[w]) / max(n - total[w], 1) for w in total]


def compare(history: Iterable[Report], cutoff: datetime, day: int, *, full_history: bool) -> Evidence:
    """One service. Only records knowable strictly before cutoff contribute."""
    if type(day) is not int or not 7 <= day < 30 or type(full_history) is not bool:
        raise ValueError("Use a day from 7 through 29 and an explicit completeness decision")
    cutoff = utc(cutoff)
    low, high = day * DAY, (day + 1) * DAY
    rows = sorted((row for row in history if utc(row.opened) < cutoff), key=lambda row: utc(row.opened))
    available = False
    if full_history and len(rows) >= 20:
        after_twentieth = rows[19].opened.astimezone(BOSTON).date() + DAY
        since = utc(datetime.combine(after_twentieth, time.min, tzinfo=BOSTON))
        available = since + 42 * DAY <= cutoff

    # Every duration uses UTC. The week grouping alone uses local filing dates.
    mature = []
    for report in rows:
        start = utc(report.opened)
        if start + high >= cutoff:
            continue
        end = cutoff if report.exited is None else min(cutoff, utc(report.exited))
        local = start.astimezone(BOSTON).date()
        monday = local.toordinal() - local.weekday()
        mature.append((monday, end - start, report.competing, start + high))

    # For any age in [low, high), the largest denominator occurs at low.
    # Count only those certainly open a week beyond even the far edge.
    week_later = [r for r in mature if r[3] + WEEK < cutoff]
    risk = Counter(w for w, t, _, _ in week_later if t > low)
    narrow = [w for w, t, _, _ in week_later if t > high]
    stay = Counter(w for w, t, _, _ in week_later if t > high + WEEK)
    exits = [competing for _, t, competing, _ in week_later if high < t <= low + WEEK]
    n, k = sum(risk.values()), sum(stay.values())
    first = SimilarWait(n, len(narrow), k, len(exits), sum(exits), _week_counts(narrow),
                        wilson(k, n)[0], min(_remove_week(risk, stay), default=1.0))

    # Now start from every mature filing. Recent means the upper edge of
    # the age band was reached during the past 56 elapsed days.
    all_weeks = Counter(w for w, _, _, _ in mature)
    reached = Counter(w for w, t, _, _ in mature if t > low)
    n, k = len(mature), sum(reached.values())
    recent = [t for _, t, _, known in mature if known >= cutoff - 56 * DAY]
    second = LongerWait(n, k, sum(t > high for _, t, _, _ in mature), _week_counts(all_weeks.elements()),
                        wilson(k, n)[1], max(_remove_week(all_weeks, reached), default=0.0),
                        len(recent), sum(t > low for t in recent), sum(t > high for t in recent))
    return Evidence(day, available, first, second)


def invented(weeks: Iterable[tuple[int, int, int, int]], *, oldest: int = 56) -> list[Report]:
    """Weekly counts in order of early exits, day-ten closures, transfers and still open."""
    rows = []
    for week, counts in enumerate(weeks):
        if len(counts) != 4 or any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("Expected four nonnegative weekly counts")
        filed = CUTOFF - oldest * DAY + week * WEEK
        for count, age, competing in zip(counts, (2, 10, 11, None), (False, False, True, False)):
            rows.extend(Report(filed, None if age is None else filed + age * DAY, competing) for _ in range(count))
    return rows


def examples():
    """Two neighboring samples on each side of a strict Wilson threshold."""
    from b311.resident_lab.deadlines import select

    first = [(0, 4, 3, 18)] * 2 + [(0, 5, 3, 17)] * 2
    second = [(15, 0, 0, 2)] * 4 + [(14, 0, 0, 2)] * 2
    # Assume upstream model checks passed. A 35% weekly estimate rounds
    # to four tenths, above the allowed late-wait maximum of three tenths.
    def offer(p):
        return select((0., 0., p), (False, False, True), 7 * 86400)

    if offer(.35) is not None or offer(.25).tenth != 3:
        raise RuntimeError("Review the numerical display policy")
    print("Invented examples only. At day 7 the weekly 35% forecast is withheld.")
    for similar, groups, expected in [
        (True, first, "still open a week later"),
        (True, [(0, 5, 3, 17), *first[1:]], "guidance only"),
        (False, second, "longer than usual"),
        (False, [(14, 0, 0, 3), *second[1:]], "guidance only"),
    ]:
        result = compare(invented(groups), CUTOFF, 7, full_history=True)
        outcome = result.answer("limited", 7)
        if outcome != expected or result.answer("ready", 7) != "numerical forecast":
            raise RuntimeError("The generated comparison changed")
        a, b = result.similar, result.longer
        if similar:
            comparison = f"Still open another week | {a.still_open}/{a.at_start} | lower {a.lower:.2%}"
        else:
            comparison = f"Reached day 7 | {b.at_start}/{b.total} | upper {b.upper:.2%}"
        print(f"{comparison} | {outcome}")


if __name__ == "__main__":
    from pathlib import Path
    import sys

    if len(sys.argv) != 1:
        raise SystemExit("This example only uses generated observations and takes no input.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    examples()
