"""The words a page shows for a duration, copied from the resident product so that what is scored is what is shown.

Source: ``b311/serving/display.py`` on the branch ``product/already-open`` at commit 5702b1f. That module says of itself
that evaluation code should score exactly what it would have shown. It is not on this branch, so the pieces needed here
are copied without change: the constant, the class and the functions below are character for character those of the
source. ``tests/test_new_modeling_displayed.py`` compares the two whenever the product's branch has been fetched.

If the product changes its wording or its steps, copy again and rerun ``displayed_duration.py``: an evaluation of words
the page no longer shows validates nothing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

SOURCE_BRANCH, SOURCE_COMMIT, SOURCE_FILE = "product/already-open", "5702b1f", "b311/serving/display.py"
COPIED = ("HOUR", "Shown", "_half_up", "_checked", "shown_duration", "span_phrase", "in_ten", "capital")

HOUR = 1.0 / 24.0


@dataclass(frozen=True)
class Shown:
    """A duration as it is displayed, with the range of true values that this display stands for.

    ``low_days`` and ``high_days`` say which underlying values produce this
    text (low included, high excluded). An evaluation can then ask of a
    displayed figure both "how far off was it" and "was the outcome inside
    what the words stand for".
    """

    phrase: str      # "about 5 days", or "5 more days" where an open request is given a number of days
    plain: str       # "5 days", for use inside a range
    unit: str        # "hour", "day", "week" or "month"
    count: int       # 0 stands for "less than one"
    low_days: float
    high_days: float

    def as_dict(self) -> Dict[str, Any]:
        return {"text": self.phrase, "unit": self.unit, "count": self.count, "low_days": round(self.low_days, 4), "high_days": round(self.high_days, 4)}


def _half_up(value: float) -> int:
    """Round to the nearest whole number, halves upward. Python's own ``round`` sends 2.5 to 2."""
    return int(math.floor(value + 0.5))


def _checked(days: Any) -> float:
    if days is None or isinstance(days, bool) or not math.isfinite(float(days)) or float(days) < 0:
        raise ValueError("a duration to show must be a finite number of days, zero or more")
    return float(days)


def shown_duration(days: float) -> Shown:
    """The words for how long a new request takes, given in days.

    The steps get coarser as the duration grows, because the estimate does:
    hours within the first day, whole days up to two weeks, then weeks, then
    months. "About 11 days" claims a precision that "about 3 weeks" does not.
    """
    days = _checked(days)
    # Every comparison is made in days, against the same numbers that are reported as the step's ends. Converting to
    # hours first would put a value that sits exactly on a step's end on the wrong side of it by a rounding error.
    if days < HOUR:
        return Shown("under an hour", "under an hour", "hour", 0, 0.0, HOUR)
    if days < 1.5 * HOUR:
        return Shown("about an hour", "an hour", "hour", 1, HOUR, 1.5 * HOUR)
    if days < 19.5 * HOUR:
        n = _half_up(days * 24.0)
        n += 1 if days >= (n + 0.5) * HOUR else -1 if days < (n - 0.5) * HOUR else 0
        return Shown(f"about {n} hours", f"{n} hours", "hour", n, (n - 0.5) * HOUR, (n + 0.5) * HOUR)
    if days < 1.5:
        return Shown("about a day", "a day", "day", 1, 19.5 * HOUR, 1.5)
    if days < 13.5:
        n = _half_up(days)
        return Shown(f"about {n} days", f"{n} days", "day", n, n - 0.5, n + 0.5)
    if days < 17.5:
        return Shown("about 2 weeks", "2 weeks", "week", 2, 13.5, 17.5)
    if days < 24.5:
        return Shown("about 3 weeks", "3 weeks", "week", 3, 17.5, 24.5)
    if days < 45.0:
        return Shown("about a month", "a month", "month", 1, 24.5, 45.0)
    n = max(2, _half_up(days / 30.0))
    return Shown(f"about {n} months", f"{n} months", "month", n, max(45.0, (n - 0.5) * 30.0), (n + 0.5) * 30.0)


def span_phrase(low: Shown, high: Shown) -> str:
    """Words for "between low and high", as short as the two allow."""
    if low.plain == high.plain:
        return f"in {high.phrase}"
    if low.count == 0:                                   # "under an hour to 12 days" says no more than "within 12 days"
        return f"within {high.plain}"
    if low.unit == high.unit and low.count >= 1 and high.count > 1:
        return f"in {low.count} to {high.count} {high.unit}s"
    return f"in {low.plain} to {high.plain}"


def in_ten(share: float) -> str:
    """A share in everyday words: "about 3 in 10"."""
    if share >= 0.95:
        return "almost all"
    if share <= 0.05:
        return "very few"
    n = min(9, max(1, _half_up(share * 10)))
    return "about half" if n == 5 else f"about {n} in 10"


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]
