"""What a resident reads.

A forecast is a curve: the chance of closure by each day. A resident needs
one line that can be read in seconds. This module is the only place that
turns the one into the other, for the questions the product answers:

* a request that has not been made yet   -> ``new_request_answer``
* a request that is still open           -> ``open_request_answer``
* a request the City has closed          -> ``closed_request_answer``
* a question that cannot be answered     -> ``no_estimate_answer``
* a reference number that was not found  -> ``lookup_miss_answer``

Why this lives in Python and not in the page's script
-----------------------------------------------------
What a resident experiences is the displayed, rounded line. So that line is
the thing to check against outcomes. Evaluation code can import
``shown_duration``, ``shown_remaining`` and the builders below and score
exactly what would have been shown. If the rounding lived in the page,
evaluation would need a second copy of it and the two could drift apart.

Rules that hold for every answer
--------------------------------
* One main line. Chances, ranges, counts and model facts go under
  ``details``, which the page keeps folded.
* A duration is shown only where the curve itself names one: it reaches one
  half inside the range that was checked. Otherwise the answer says what the
  curve does support ("more than a month"), or that nothing can be said.
* No calendar date is produced for something that has not happened yet. A
  date reads as a promise, and nothing here is one.
* "Closed" is the City's record of a request, not a repair. The wording
  says "mark ... closed". A request that is handed to another team is
  neither closed nor still open, so "not marked closed" is used where both
  kinds are meant.
* No text repeats anything a visitor typed.

Every builder returns the same shape, so the page has one way to draw an
answer::

    {"kind": ..., "headline": ..., "tone": ..., "assessment": ...,
     "sentences": [...], "caveats": [...], "details": [...], "shown": ...}

``tone`` is one of ``TONES`` and only picks a colour. ``assessment`` is the
short label that goes with it, or ``None``. ``shown`` describes a displayed
duration for evaluation (see ``Shown``), or is ``None``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

HOUR = 1.0 / 24.0

# Tones. They choose a colour on the page and nothing else.
NEUTRAL, USUAL, LONGER, MUCH_LONGER, CLOSED, NONE = "neutral", "usual", "longer", "much_longer", "closed", "none"
TONES = (NEUTRAL, USUAL, LONGER, MUCH_LONGER, CLOSED, NONE)

# How long a request has waited, compared with requests like it. These two lines are provisional: they are the
# simplest rule the closing curve supports, and the work that owns the remaining-time method may replace them.
#   at least half of similar requests are still open at this age   -> within the usual wait
#   fewer than one in ten are still open at this age               -> much longer than usual
USUAL_OPEN_SHARE = 0.5
RARE_OPEN_SHARE = 0.1
LONG_WAIT_DAYS = 14.0          # from this age on, "within the usual wait" is worded as "a long wait is usual here"

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

PREVIEW_CAVEAT = "Preview estimate: the method behind it is not validated yet."

# How each kind of closure is put to a resident. The classes are b311.closure's.
CLOSURE_WORDS = {
    "resolved": "The City marked this request resolved{after}.",
    "noted": "The City marked this request noted{after}. Noted means it was acknowledged, with no work recorded.",
    "transferred": "The City closed this record{after} and passed the request to another team or system. It may continue under a different number.",
    "referred": "The City closed this request{after} and referred it to another agency.",
    "duplicate": "The City closed this request{after} as a duplicate of another one.",
    "invalid": "The City closed this request{after} as not valid.",
    "scheduled_automation": "The City closed this request{after} through its scheduling system.",
    "unclassified": "The City closed this request{after} without stating a reason.",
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

    phrase: str      # "about 5 days", or "about 5 more days" from ``shown_remaining``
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


def shown_remaining(days: float) -> Shown:
    """The words for how much longer an open request takes, given in days.

    Coarser than ``shown_duration`` below a day and a half. How much longer
    is counted from the moment of asking, and the City's records are up to
    a day old by then, so a number of hours would claim more than is known.
    """
    days = _checked(days)
    if days < 0.5:
        return Shown("less than a day", "less than a day", "day", 0, 0.0, 0.5)
    if days < 1.5:
        return Shown("about another day", "a day", "day", 1, 0.5, 1.5)
    if days < 13.5:
        n = _half_up(days)
        return Shown(f"about {n} more days", f"{n} days", "day", n, n - 0.5, n + 0.5)
    if days < 17.5:
        return Shown("about 2 more weeks", "2 weeks", "week", 2, 13.5, 17.5)
    if days < 24.5:
        return Shown("about 3 more weeks", "3 weeks", "week", 3, 17.5, 24.5)
    if days < 45.0:
        return Shown("about another month", "a month", "month", 1, 24.5, 45.0)
    n = max(2, _half_up(days / 30.0))
    return Shown(f"about {n} more months", f"{n} months", "month", n, max(45.0, (n - 0.5) * 30.0), (n + 0.5) * 30.0)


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


def requests_like_this(share: float) -> str:
    """The same share as the subject of a sentence: "about 3 in 10 requests like this", "about half of requests like this"."""
    words = in_ten(share)
    return f"{words} of requests like this" if words == "about half" else f"{words} requests like this"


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


def days_label(days: int, more: bool = False) -> str:
    return f"Within {int(days)}{' more' if more else ''} day{'s' if int(days) != 1 else ''}"


# ---------------------------------------------------------------------------
# Dates, written without relying on the machine's locale
# ---------------------------------------------------------------------------

def day_text(moment: Any) -> str:
    """"Monday, December 14"."""
    return f"{WEEKDAYS[moment.weekday()]}, {MONTHS[moment.month - 1]} {moment.day}"


def short_day(moment: Any) -> str:
    return f"{MONTHS[moment.month - 1][:3]} {moment.day}"


def moment_text(moment: Any) -> str:
    """"Dec 23, 8:31 AM"."""
    hour = moment.hour % 12 or 12
    return f"{short_day(moment)}, {hour}:{moment.minute:02d} {'AM' if moment.hour < 12 else 'PM'}"


# ---------------------------------------------------------------------------
# The shape every builder returns
# ---------------------------------------------------------------------------

def _answer(kind: str, headline: str, tone: str = NEUTRAL, assessment: Optional[str] = None, sentences: Sequence[Optional[str]] = (),
            caveats: Sequence[Optional[str]] = (), details: Sequence[Optional[Dict[str, Any]]] = (), shown: Optional[Shown] = None) -> Dict[str, Any]:
    if tone not in TONES:
        raise ValueError(f"unknown tone {tone!r}")
    return {"kind": kind, "headline": headline, "tone": tone, "assessment": assessment, "sentences": [s for s in sentences if s],
            "caveats": [c for c in caveats if c], "details": [d for d in details if d], "shown": shown.as_dict() if shown is not None else None}


def chances_block(title: str, rows: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    rows = [r for r in rows if r.get("share") is not None]
    return {"type": "chances", "title": title, "rows": rows} if rows else None


def facts_block(title: str, rows: Sequence[Sequence[Any]]) -> Optional[Dict[str, Any]]:
    kept = [[str(label), str(value)] for label, value in rows if value not in (None, "")]
    return {"type": "facts", "title": title, "rows": kept} if kept else None


def text_block(title: str, text: Optional[str]) -> Optional[Dict[str, Any]]:
    return {"type": "text", "title": title, "text": text} if text else None


WHAT_CLOSED_MEANS = text_block(
    "What closed means",
    "Closed means the City recorded the request as closed. It is not a promise that the problem is fixed by then, and a "
    "request can be closed without any work being recorded.")


# ---------------------------------------------------------------------------
# A request that has not been made yet
# ---------------------------------------------------------------------------

def _unchecked_caveat(days: int) -> str:
    return f"Less certain: the {days}-day figure has not had its final check yet."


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
                       closure_kinds: Optional[Dict[str, Any]] = None, evidence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The answer for "I am about to report this". ``estimate`` is the predictor's own estimate block, or ``None``.

    With a typical duration the headline is that duration. Without one,
    fewer than half of similar requests are marked closed inside the longest
    horizon the product releases, and the headline says so. Both readings
    come straight from the closing curve. Nothing is extrapolated past its
    last point.
    """
    based_on = facts_block("What this is based on", [
        ("Requests of this type on record", _whole(evidence, "cases_on_record")),
        ("In the City's new system since", (evidence or {}).get("on_record_since")),
        ("Opened in the last 28 days", _whole(evidence, "opened_last_28_days")),
        ("Open right now", _whole(evidence, "open_now")),
    ])
    kinds = text_block("What closed has meant for this type", closure_kinds_text(closure_kinds))
    if estimate is None:
        if status == "limited":
            rows = [(f"Marked closed within {int(c['days'])} day{'s' if int(c['days']) != 1 else ''}",
                     f"{int(c['closed']):,} of {int(c['of']):,} recent requests old enough to tell") for c in (counts or [])]
            return no_estimate_answer("held_back" if held_back else "too_new", details=[
                facts_block("What has happened to recent requests", rows),
                text_block("About these counts", "These are counts from the City's records, not a forecast. Each line looks at a different set of requests.") if rows else None,
                kinds, based_on, WHAT_CLOSED_MEANS])
        return no_estimate_answer("data_too_old" if status == "unavailable" else "too_few", details=[kinds, based_on])

    points = sorted(estimate["closed_within"], key=lambda p: p["days"])
    longest = int(estimate["longest_horizon_days"])
    typical = estimate.get("typical_days")
    low, high = (estimate.get("range_days") or {}).get("low"), (estimate.get("range_days") or {}).get("high")
    noted = {int(p["days"]): p["validation"] for p in points if p.get("validation")}
    last_share = float(points[-1]["probability"])

    chances = chances_block("Chance the City has marked it closed", [
        {"label": days_label(p["days"]), "share": float(p["probability"]), "text": percent(float(p["probability"])), "note": p.get("validation")} for p in points])
    details = [chances, kinds, based_on, WHAT_CLOSED_MEANS]

    if typical is None:
        headline = "More than a month" if longest >= 28 else f"More than {longest} days"
        sentences = [f"Most requests like this are not marked closed within {longest} days.", f"{capital(in_ten(last_share))} are."]
        return _answer("new_request", headline, NEUTRAL, None, sentences, [_unchecked_caveat(longest) if longest in noted else None], details)

    shown = shown_duration(float(typical))
    sentences = ["That is the typical time for the City to mark a request like this closed."]
    if low is not None and high is not None:
        sentences.append(f"Most are closed {span_phrase(shown_duration(float(low)), shown_duration(float(high)))}.")
    else:
        sentences.append(f"{capital(in_ten(1.0 - last_share))} are not marked closed within {longest} days.")
    # The typical time rests on the first horizon by which half are closed. If that figure has not had its final check, say so.
    resting_on = next((int(p["days"]) for p in points if float(p["probability"]) >= 0.5), longest)
    return _answer("new_request", capital(shown.phrase), NEUTRAL, None, sentences, [_unchecked_caveat(resting_on) if resting_on in noted else None], details, shown)


# ---------------------------------------------------------------------------
# No estimate, and why
# ---------------------------------------------------------------------------

NO_ESTIMATE = {
    "too_new": ("No estimate yet", "This type of request is too new in the City's system for an estimate."),
    "held_back": ("No estimate for this type", "Estimates for this type of request missed their last accuracy check, so none is shown."),
    "too_few": ("Not enough information", "There are too few recent requests of this type to give a reliable estimate."),
    "data_too_old": ("No estimate right now", "The City's records have not updated for several days, so estimates are paused."),
    "reopened": ("No estimate for reopened requests", "The City closed this request and then opened it again. We can't estimate reopened requests yet."),
    "not_switched_on": ("No estimate yet", "Estimates for requests that are already open are not switched on yet."),
}


def no_estimate_answer(reason: str, *, details: Sequence[Optional[Dict[str, Any]]] = ()) -> Dict[str, Any]:
    headline, sentence = NO_ESTIMATE[reason]
    answer = _answer("no_estimate", headline, NONE, None, [sentence], (), details)
    answer["reason"] = reason
    return answer


# ---------------------------------------------------------------------------
# A request that is still open
# ---------------------------------------------------------------------------

def waiting_tone(open_share: Optional[float]) -> str:
    """How this wait compares with requests like it, from the share of them still open at the same age."""
    if open_share is None:
        return NEUTRAL
    if open_share >= USUAL_OPEN_SHARE:
        return USUAL
    if open_share >= RARE_OPEN_SHARE:
        return LONGER
    return MUCH_LONGER


def open_request_answer(*, age_days: float, open_share: Optional[float], median_more_days: Optional[float], chance_within_more: Dict[int, float],
                        window_days: int, covered: bool, method: Dict[str, Any], typical_new_days: Optional[float] = None,
                        closed_since_update: Optional[float] = None, updated_text: Optional[str] = None, opening: Optional[str] = None) -> Dict[str, Any]:
    """The answer for "my request is still open".

    age_days             how long the request has been open, as of now
    opening              the sentence that says how long it has been open. Left out, it is written from ``age_days``.
                         A request described by its day alone passes its own, since its hour is not known
    open_share           of requests like it, the share still open at that age
    median_more_days     the further time by which half of those still open are closed, when that lies within ``window_days``
    chance_within_more   {further days: chance of being marked closed by then, given it is still open}
    covered              False when the request is older than the method was checked for: then no further time is given
    method               {"id", "validated", "label"}: which method made the numbers, and whether it has been validated
    closed_since_update  for a request read from the City's records: the chance it was marked closed between the
                         City's last update and now. ``None`` when the resident says it is open now
    updated_text         when the City's records were last updated, in words

    The headline is the further time when the method names one. When it does
    not, the headline is what the curve still supports: "probably more than
    a month" inside the covered range, or the plain comparison with similar
    requests outside it. The comparison ("longer than usual") always comes
    from ``open_share``, which is a count of what similar requests did and
    not a forecast.

    The City's file is a day old at best. For a quick kind of request it can
    be more likely than not that the request was closed after the file was
    written. Then the honest headline is that, and not a number of hours.
    """
    tone = waiting_tone(open_share)
    if tone == USUAL:
        assessment = "A long wait is usual here" if age_days >= LONG_WAIT_DAYS else "Within the usual wait"
        comparison = f"{capital(requests_like_this(open_share))} are still open at this point."
    elif tone == LONGER:
        assessment = "Longer than usual"
        comparison = f"Only {requests_like_this(open_share)} are still open at this point."
    elif tone == MUCH_LONGER:
        assessment = "Much longer than usual"
        comparison = ("Fewer than 1 in 10" if open_share > 0.05 else "Very few") + " requests like this are still open at this point."
    else:
        assessment, comparison = None, None
    opening = opening or f"Open for {elapsed_phrase(age_days)}."

    validated = bool(method.get("validated"))
    rows = [{"label": days_label(d, more=True), "share": float(p), "text": percent(float(p)), "note": None} for d, p in sorted(chance_within_more.items())]
    details = [
        chances_block("Chance the City marks it closed, given it is still open", rows) if covered else None,
        facts_block("For comparison", [("Typical time for a new request of this type", shown_duration(typical_new_days).phrase if typical_new_days is not None else None),
                                       ("Requests like this still open at this point", percent(open_share) if open_share is not None else None)]),
        text_block("About this estimate", None if validated else
                   "This comes from a preview method that has not been validated yet. It counts how earlier requests of this type, still open at the same age, went on to be closed."),
        WHAT_CLOSED_MEANS,
    ]
    preview = None if validated else PREVIEW_CAVEAT

    if not covered:
        headline = assessment or "Too long open to estimate"
        sentences = [opening, comparison, "We can't estimate how much longer for a request that has been open this long."]
        return _with_method(_answer("open_request", headline, tone, None, sentences, (), details), method)
    if closed_since_update is not None and closed_since_update >= 0.5:
        sentences = [f"It was still open when the City's records were last updated ({updated_text})." if updated_text else "It was still open when the City's records were last updated.",
                     "Most requests like this that were open at that point have been marked closed since."]
        return _with_method(_answer("open_request", "Probably closed by now", NEUTRAL, None, sentences, [preview], details), method)
    if median_more_days is not None:
        shown = shown_remaining(float(median_more_days))
        return _with_method(_answer("open_request", capital(shown.phrase), tone, assessment, [opening, comparison], [preview], details, shown), method)
    within_window = chance_within_more.get(window_days)
    headline = "Probably more than a month" if window_days >= 28 else f"Probably more than {window_days} days"
    sentences = [opening, comparison]
    if within_window is not None:
        sentences.append(f"Of those still open now, {in_ten(float(within_window))} are marked closed within the next {window_days} days.")
    return _with_method(_answer("open_request", headline, tone, assessment, sentences, [preview], details), method)


def _with_method(answer: Dict[str, Any], method: Dict[str, Any]) -> Dict[str, Any]:
    answer["method"] = {"id": method.get("id"), "validated": bool(method.get("validated")), "label": method.get("label")}
    return answer


# ---------------------------------------------------------------------------
# A request the City has closed, and a number that was not found
# ---------------------------------------------------------------------------

def closed_request_answer(closure_class: str, open_days: Optional[float], closed_at: Any, now: Any) -> Dict[str, Any]:
    """The answer for a request whose record is closed. A past event, so a date is right here."""
    days_ago = (now.normalize() - closed_at.normalize()).days
    if days_ago == 0:
        headline = "Closed today"
    elif days_ago == 1:
        headline = "Closed yesterday"
    else:
        headline = f"Closed on {short_day(closed_at)}" + (f", {closed_at.year}" if closed_at.year != now.year else "")
    after = f" after {elapsed_phrase(open_days)}" if open_days is not None else ""
    sentence = CLOSURE_WORDS.get(closure_class, CLOSURE_WORDS["unclassified"]).format(after=after)
    return _answer("closed_request", headline, CLOSED, None, [sentence], (), [WHAT_CLOSED_MEANS])


LOOKUP_MISS = {
    "not_found": ("We couldn't find that number",
                  ["It is not in the City's public records as of {updated}.",
                   "That does not mean the request does not exist. Some requests never appear in the City's public file."]),
    "not_listed_yet": ("Not in the City's records yet",
                       ["This number is newer than the City's latest public update ({updated}).",
                        "New requests usually show up within about a day."]),
    "legacy_reference": ("This looks like an older request number",
                         ["Numbers like this come from the City's previous 311 system, which we can't look up.",
                          "If the request is still open, it may have been given a new number that starts with BCS."]),
    "no_longer_listed": ("No longer in the City's public records",
                         ["This request was listed until {last_listed}, and it was {last_status} then.",
                          "We don't know why it is no longer listed."]),
    # Only the index of invented requests gives this one: a number that could be real is not looked up at all.
    "samples_only": ("Real numbers are not looked up yet",
                     ["This preview knows only invented sample requests.",
                      "You can try a sample number, or tell us what you reported."]),
}


def lookup_miss_answer(kind: str, **words: str) -> Dict[str, Any]:
    headline, sentences = LOOKUP_MISS[kind]
    answer = _answer("lookup_miss", headline, NONE, None, [s.format(**words) for s in sentences])
    answer["reason"] = kind
    return answer
