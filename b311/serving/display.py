"""What a resident reads.

A forecast is a curve: the chance of closure by each day. A resident needs
an answer that can be read in seconds. This module is the only place that
turns the one into the other, for the questions the product answers:

* a request that has not been made yet   -> ``new_request_answer``
* a request that is still open           -> ``b311.serving.open_contract`` (its rules come from the research and change with it)
* a request the City has closed          -> ``closed_request_answer``
* a question that cannot be answered     -> ``no_estimate_answer``
* a reference number that was not found  -> ``lookup_miss_answer``

The shape of every answer
-------------------------
The owner decided the shape on 24 December 2026, and every builder returns
it, so the page has one way to draw an answer::

    {"kind": ..., "status_line": ..., "headline": ..., "sentences": [...],
     "steps": ..., "caveats": [...], "details": [...], "tone": ...,
     "shown": ..., "stated": ...}

``status_line``  how long the request has been open, or ``None``
``headline``     the one primary answer
``sentences``    what stands under it: one estimate where the evidence
                 supports one, or one short explanation. Often nothing
``steps``        for a wait that is unusually long: how to reach the City,
                 in the City's own words. Otherwise ``None``
``caveats``      shown small under the estimate. Used for one thing: saying
                 that a figure comes from a method not yet validated
``details``      everything else. The page keeps it folded under "More
                 details": comparisons in numbers, monthly figures, what
                 the estimate is, what closed means, where the data is from
``tone``         one of ``TONES``. It picks a colour and nothing else
``shown``        a displayed duration, described for evaluation (``Shown``)
``stated``       a displayed share, described for evaluation

The page adds the issue type above, and one button below that leads to the
City. Nothing else is on the default screen.

Why this lives in Python and not in the page's script
-----------------------------------------------------
What a resident experiences is the displayed, rounded line. So that line is
the thing to check against outcomes. Evaluation code can import
``shown_duration``, ``share_words`` and the builders below and score
exactly what would have been shown. If the rounding lived in the page,
evaluation would need a second copy of it and the two could drift apart.

Rules that hold for every answer
--------------------------------
* One primary answer. No second chance, range, count or model fact beside
  it. Those go under ``details``.
* A new request gets a duration only for issue types where that line, word
  for word, has been checked against what happened, and one share in words
  for issue types where that sentence has been. The two lists are in
  ``display_checks.json``. Every other issue type gets no number.
* No calendar date is produced for something that has not happened yet. A
  date reads as a promise, and nothing here is one.
* "Closed" is the City's record of a request, not a repair. An answer about
  a closed request says so on the default screen.
* No text repeats anything a visitor typed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from b311 import open_screens

HOUR = 1.0 / 24.0

# Tones. They choose a colour on the page and nothing else.
NEUTRAL, USUAL, LONGER, MUCH_LONGER, CLOSED, NONE = "neutral", "usual", "longer", "much_longer", "closed", "none"
TONES = (NEUTRAL, USUAL, LONGER, MUCH_LONGER, CLOSED, NONE)

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

# How the City recorded a closing, for "More details" on the screen of a closed request. The classes are b311.closure's.
# This project's reading of the City's record is not sure enough to lead the screen with it, so it stays behind the fold.
CLOSURE_WORDS = {
    "resolved": "The City's record marks it resolved.",
    "noted": "The City's record marks it noted. Noted means it was acknowledged, with no work recorded.",
    "transferred": "The City's record says it was passed to another team or system. It may continue under a different number.",
    "referred": "The City's record says it was referred to another agency.",
    "duplicate": "The City's record marks it a duplicate of another request.",
    "invalid": "The City's record marks it not valid.",
    "scheduled_automation": "The City's record says it was closed through its scheduling system.",
    "unclassified": "The City's record gives no reason for closing it.",
}


# ---------------------------------------------------------------------------
# Durations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Shown:
    """A duration as it is displayed, with the range of true values that this display stands for.

    ``low_days`` and ``high_days`` say which underlying values produce this
    text (low included, high excluded). An evaluation can then ask of a
    displayed figure both "how far off was it" and "was the outcome inside
    what the words stand for".
    """

    phrase: str      # "about 5 days"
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


# ---------------------------------------------------------------------------
# Shares
# ---------------------------------------------------------------------------

def share_words(share: float) -> Tuple[str, float, float]:
    """A share in everyday words, with the range of shares those words stand for: ("about 3 in 10", 0.25, 0.35).

    Under one in twenty is "very few" and at least nineteen in twenty is
    "almost all". Between them the share is said to the nearest tenth, and
    never as less than 1 in 10 or more than 9 in 10.
    """
    share = float(share)
    if not 0.0 <= share <= 1.0:
        raise ValueError("a share to show must lie between 0 and 1")
    if share < 0.05:
        return "very few", 0.0, 0.05
    if share >= 0.95:
        return "almost all", 0.95, 1.0
    n = min(9, max(1, _half_up(share * 10)))
    return f"about {n} in 10", max(0.05, (n - 0.5) / 10.0), min(0.95, (n + 0.5) / 10.0)


def stated_share(share: float, days: int, words: Optional[Tuple[str, float, float]] = None) -> Dict[str, Any]:
    """A displayed share, described for evaluation: which days it speaks of and which shares its words stand for."""
    text, low, high = words or share_words(share)
    return {"text": text, "within_days": int(days), "low_share": round(low, 4), "high_share": round(high, 4)}


def percent(share: float) -> str:
    return f"{_half_up(share * 100)}%"


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def elapsed_phrase(age_days: float) -> str:
    """How long, in whole units: "5 hours", "1 day", "9 days"."""
    if age_days < HOUR:
        return "less than an hour"
    if age_days < 1.0:
        n = max(1, _half_up(age_days * 24.0))
        return "1 hour" if n == 1 else f"{n} hours"
    n = max(1, _half_up(age_days))
    return "1 day" if n == 1 else f"{n:,} days"


def days_label(days: int) -> str:
    return f"Within {int(days)} day{'s' if int(days) != 1 else ''}"


def horizon_words(days: int) -> str:
    """A horizon as a resident would say it: "a week", not "7 days"."""
    return {1: "a day", 7: "a week", 14: "2 weeks", 30: "a month"}.get(int(days), f"{int(days)} days")


# ---------------------------------------------------------------------------
# Dates, written without relying on the machine's locale
# ---------------------------------------------------------------------------

def day_text(moment: Any) -> str:
    """"Monday, December 14"."""
    return f"{WEEKDAYS[moment.weekday()]}, {MONTHS[moment.month - 1]} {moment.day}"


def calendar_day(moment: Any, now: Any = None) -> str:
    """"December 14", with the year when it is not this year."""
    year = f", {moment.year}" if now is not None and moment.year != now.year else ""
    return f"{MONTHS[moment.month - 1]} {moment.day}{year}"


def short_day(moment: Any) -> str:
    return f"{MONTHS[moment.month - 1][:3]} {moment.day}"


def moment_text(moment: Any) -> str:
    """"Dec 23, 8:31 AM"."""
    hour = moment.hour % 12 or 12
    return f"{short_day(moment)}, {hour}:{moment.minute:02d} {'AM' if moment.hour < 12 else 'PM'}"


# ---------------------------------------------------------------------------
# The shape every builder returns
# ---------------------------------------------------------------------------

def _answer(kind: str, headline: str, tone: str = NEUTRAL, sentences: Sequence[Optional[str]] = (), caveats: Sequence[Optional[str]] = (),
            details: Sequence[Optional[Dict[str, Any]]] = (), shown: Optional[Shown] = None, *, status_line: Optional[str] = None,
            steps: Optional[Dict[str, Any]] = None, stated: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if tone not in TONES:
        raise ValueError(f"unknown tone {tone!r}")
    return {"kind": kind, "status_line": status_line, "headline": headline, "tone": tone, "sentences": [s for s in sentences if s], "steps": steps,
            "caveats": [c for c in caveats if c], "details": [d for d in details if d], "shown": shown.as_dict() if shown is not None else None,
            "stated": stated}


def text(words: Optional[str]) -> Optional[Dict[str, Any]]:
    """One plain sentence or two for "More details"."""
    return {"type": "text", "text": words} if words else None


def chances_block(title: str, rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    rows = [r for r in rows if r.get("share") is not None]
    return {"type": "chances", "title": title, "rows": rows} if rows else None


def facts_block(title: str, rows: Sequence[Sequence[Any]]) -> Optional[Dict[str, Any]]:
    kept = [[str(label), str(value)] for label, value in rows if value not in (None, "")]
    return {"type": "facts", "title": title, "rows": kept} if kept else None


# The last thing under "More details": the way to the page that says how the estimates are made. The page knows its address.
METHOD_LINK = {"type": "link", "label": "How these estimates are made", "page": "methodology"}

WHAT_CLOSED_MEANS = text("Closed means the City recorded the request as closed. It does not always mean the problem is fixed, and a request can be "
                         "closed with no work recorded.")
NOT_A_PROMISE = "It is not a promise by the City."


# ---------------------------------------------------------------------------
# A request that has not been made yet
# ---------------------------------------------------------------------------

# What a new request of an issue type may be shown. The two lists behind these are b311/serving/display_checks.json.
DURATION, SHARE, NO_NUMBER = "duration", "share", "no_number"
SHARE_DAYS, SHARE_FROM = (1, 3, 7), 0.65        # the sentence is asked of a day, 3 days or a week: the shortest by which this share is closed, else the week
TYPICAL_MEANS = "Half of requests like this are closed sooner, and half take longer."
ABOUT_NEW = f"This estimate comes from the City's public records of past requests of this type. {NOT_A_PROMISE}"


def closure_kinds_text(kinds: Optional[Dict[str, Any]]) -> Optional[str]:
    """What "closed" has meant for an issue type, from the counts the bundle carries."""
    if not kinds or not kinds.get("closed_cases"):
        return None
    parts = []
    if kinds.get("resolved", 0) >= 0.005:
        parts.append(f"{percent(kinds['resolved'])} were marked resolved")
    if kinds.get("noted", 0) >= 0.005:
        parts.append(f"{percent(kinds['noted'])} were marked noted, which means acknowledged with no work recorded")
    if kinds.get("transferred", 0) >= 0.005:
        parts.append(f"{percent(kinds['transferred'])} were passed to another team, which this estimate does not count as closed")
    if kinds.get("not_stated", 0) >= 0.005:
        parts.append(f"{percent(kinds['not_stated'])} gave no reason")
    if not parts:
        return None
    return f"Of {int(kinds['closed_cases']):,} recent requests of this type that the City closed: " + "; ".join(parts) + "."


def _whole(evidence: Optional[Dict[str, Any]], key: str) -> Optional[str]:
    value = (evidence or {}).get(key)
    return None if value is None else f"{int(value):,}"


def new_request_answer(estimate: Optional[Dict[str, Any]], status: str, *, held_back: bool = False, counts: Optional[Sequence[Dict[str, Any]]] = None,
                       closure_kinds: Optional[Dict[str, Any]] = None, evidence: Optional[Dict[str, Any]] = None, show: str = NO_NUMBER,
                       data_note: Optional[str] = None) -> Dict[str, Any]:
    """The answer for "I am about to report this". ``estimate`` is the predictor's own estimate block, or ``None``.

    ``show`` says what the check of the displayed words allows for the issue
    type, and there is one primary answer, never two:

    * ``DURATION``: the typical duration, "About 16 hours", with one line that
      says what it is. Where a request has no such duration, or where it
      rests on a figure that has not had its final check, the sentence
      instead.
    * ``SHARE``: "About 6 in 10 requests like this are closed within a week."
      Asked of the shortest of a day, 3 days and a week by which at least 65
      in 100 are closed, and of the week where none reaches that.
    * ``NO_NUMBER``: one sentence saying that no estimate is shown. The
      safe answer for an issue type nobody has checked, and the default.

    A single duration describes most of the requests told it for few issue
    types only, all of them closed within a day as a rule. For the slower
    ones it fits one request in four, although it is right as a middle.

    Under either stands the sentence that closed does not always mean done:
    read quickly, "about 16 hours" sounds like a repair in 16 hours. Every
    other figure goes under "More details".
    """
    if show not in (DURATION, SHARE, NO_NUMBER):
        raise ValueError(f"unknown kind of answer {show!r}")
    based_on = facts_block("What this is based on", [
        ("Requests of this type on record", _whole(evidence, "cases_on_record")),
        ("In the City's new system since", (evidence or {}).get("on_record_since")),
        ("Opened in the last 28 days", _whole(evidence, "opened_last_28_days")),
        ("Open right now", _whole(evidence, "open_now")),
    ])
    kinds = text(closure_kinds_text(closure_kinds))
    if estimate is None:
        if status == "limited":
            rows = [(f"Marked closed within {int(c['days'])} day{'s' if int(c['days']) != 1 else ''}",
                     f"{int(c['closed']):,} of {int(c['of']):,} recent requests old enough to tell") for c in (counts or [])]
            return no_estimate_answer("held_back" if held_back else "too_new", details=[
                facts_block("What has happened to recent requests", rows),
                text("These are counts from the City's records, not a forecast. Each line looks at a different set of requests.") if rows else None,
                kinds, based_on, WHAT_CLOSED_MEANS, METHOD_LINK])
        return no_estimate_answer("data_too_old_new" if status == "unavailable" else "too_few", details=[kinds, based_on, METHOD_LINK])

    points = sorted(estimate["closed_within"], key=lambda p: p["days"])
    typical = estimate.get("typical_days")
    low, high = (estimate.get("range_days") or {}).get("low"), (estimate.get("range_days") or {}).get("high")
    noted = {int(p["days"]) for p in points if p.get("validation")}                 # horizons whose figure has not had its final check
    asked_of = {int(p["days"]): float(p["probability"]) for p in points if int(p["days"]) in SHARE_DAYS and int(p["days"]) not in noted}
    share_days = next((days for days in sorted(asked_of) if asked_of[days] >= SHARE_FROM), SHARE_DAYS[-1])
    resting_on = next((int(p["days"]) for p in points if float(p["probability"]) >= 0.5), None)
    has_duration = show == DURATION and typical is not None and resting_on is not None and resting_on not in noted
    if show == NO_NUMBER or not (has_duration or share_days in asked_of):
        return no_estimate_answer("not_checked", details=[kinds, based_on, WHAT_CLOSED_MEANS, text(data_note), METHOD_LINK])

    chances = chances_block("Share marked closed, by time since reporting", [
        {"label": days_label(p["days"]), "share": float(p["probability"]), "text": percent(float(p["probability"])), "note": p.get("validation")} for p in points])
    tail = [chances, kinds, based_on, text(data_note), METHOD_LINK]
    if has_duration:
        shown = shown_duration(float(typical))
        spread = f"Most are closed {span_phrase(shown_duration(float(low)), shown_duration(float(high)))}." if low is not None and high is not None else None
        return _answer("new_request", capital(shown.phrase), NEUTRAL, [TYPICAL_MEANS, open_screens.CLOSED_MEANS], (), [text(ABOUT_NEW), text(spread), *tail], shown)
    words = share_words(asked_of[share_days])
    headline = f"{capital(words[0])} requests like this are closed within {horizon_words(share_days)}."
    return _answer("new_request", headline, NEUTRAL, [open_screens.CLOSED_MEANS], (), [text(ABOUT_NEW), *tail], stated=stated_share(asked_of[share_days], share_days, words))


# ---------------------------------------------------------------------------
# No estimate, and why
# ---------------------------------------------------------------------------

NO_ESTIMATE = {
    "too_new": "This type of request is too new in the City's system for us to estimate.",
    "held_back": "We do not show estimates for this type of request, because they missed their last accuracy check.",
    "too_few": "There are too few recent requests of this type for a reliable estimate.",
    "not_checked": "There are too few recent requests of this type to check an estimate, so none is shown.",
    # The contract's own sentence for a request that is already open, and the same thing said of a request not yet made.
    "data_too_old": open_screens.STALE_DATA,
    "data_too_old_new": "Our copy of the City's records is out of date, so we cannot give an estimate right now.",
    "not_switched_on": "Estimates for requests that are already open are not switched on here yet.",
}


def no_estimate_answer(reason: str, *, details: Sequence[Optional[Dict[str, Any]]] = (), status_line: Optional[str] = None) -> Dict[str, Any]:
    """One sentence that says no estimate is given and why. It is the primary answer, and nothing stands under it."""
    answer = _answer("no_estimate", NO_ESTIMATE[reason], NONE, (), (), details, status_line=status_line)
    answer["reason"] = reason
    return answer


# ---------------------------------------------------------------------------
# A request the City has closed, and a number that was not found
# ---------------------------------------------------------------------------

CLOSED_MEANS = open_screens.CLOSED_MEANS
STILL_THERE = "If the problem is still there, you can report it to Boston 311 again."


def closed_request_answer(closure_class: str, open_days: Optional[float], closed_at: Any, now: Any, *, record_lines: Sequence[str] = (),
                          records_as_of: Optional[str] = None) -> Dict[str, Any]:
    """The answer for a request whose record is closed. A past event, so a date is right here.

    The default screen says that the City's records show it closed, and that
    closed is not the same as done. How the City recorded the closing is this
    project's reading of the record, and goes under "More details".
    ``records_as_of`` is given when the City's file is older than usual: the
    sentence then says which day's records it speaks for, because a closed
    request can be opened again.
    """
    records = f"The City's records of {records_as_of} show" if records_as_of else "The City's records show"
    headline = f"{records} this request as closed on {calendar_day(closed_at, now)}."          # the contract's sentence, with the day of an older file added
    how = CLOSURE_WORDS.get(closure_class, CLOSURE_WORDS["unclassified"])
    lasted = f"It was open for {elapsed_phrase(open_days)}." if open_days is not None else None
    return _answer("closed_request", headline, CLOSED, [CLOSED_MEANS], (), [text(how), text(lasted), *[text(line) for line in record_lines], text(STILL_THERE)])


NOT_FOUND = ("We could not find this request in the City's latest file.", "New requests take about a day to appear there, and some never do.")
LOOKUP_MISS = {
    # The contract's two sentences for a request a lookup cannot find. A number newer than the file gets the same words.
    "not_found": NOT_FOUND,
    "not_listed_yet": NOT_FOUND,
    "legacy_reference": ("This looks like a number from the City's previous 311 system, which we cannot look up.",
                         "If the request is still open, it may have a new number that starts with BCS."),
    # Nothing about the request itself is repeated here: the City may have withdrawn the record on purpose.
    "no_longer_listed": ("This request is no longer in the City's file.",
                         "It was listed until {last_listed}. We do not know why it is no longer listed, so please check with Boston 311."),
    "check_number": ("Please check the number.",
                     "It is far higher than the newest requests in the City's file, so it may be mistyped. Your number is in the confirmation Boston 311 sent you."),
    "example": ("That is the example number, not a request.",
                "Your own number is in the confirmation Boston 311 sent you."),
    # Only the index of invented requests gives this one: a number that could be real is not looked up at all.
    "samples_only": ("This copy of the site looks up invented sample requests only.", "Choose one of the sample numbers to see how it works."),
}
MISS_IS_NOT_ABSENCE = "Not finding a request here does not mean it does not exist."


def lookup_miss_answer(kind: str, *, details: Sequence[Optional[str]] = (), **words: str) -> Dict[str, Any]:
    headline, sentence = LOOKUP_MISS[kind]
    answer = _answer("lookup_miss", headline, NONE, [sentence.format(**words)], (), [text(line) for line in details])
    answer["reason"] = kind
    return answer
