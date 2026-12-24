"""What may be shown to a resident whose request is already open: the contract, in one place.

This file is the product's copy of ``docs/product/open_request_contract.md``
on the branch ``research/request-signals`` (version 0.1, 24 December 2026,
read at commit baa7301). The research that owns the remaining-time method
wrote that contract and will change it. When it does, this file is the one
to edit: the thresholds, the order of the rules and every sentence a
resident reads about an open request are here and nowhere else.

The contract in short
---------------------
The rules are tried in order and the first that applies decides.

1. The City's file shows the request closed      -> say so and when. No estimate.
2. The City's file is older than the limit        -> no estimate. Say the data is out of date.
3. The issue type gets no forecast                -> no number. The product's existing message.
4. Reported less than an hour ago                 -> the answer for a new request.
5. Open for more than 30 days                     -> no number. How unusual the wait is may be said.
6. Fewer than 300 earlier requests of the type
   had stayed open this long                      -> no number. Say that too few have waited this long.
7. At most one in five of the type is still open
   after this long                                -> no number. Say how unusual the wait is.
8. Otherwise                                      -> the estimate: line A or line B, with line C beside it.

Line A   a number of further days, when half of the requests still open
         are closed within 30 more days. Always "about".
Line B   "Most requests like this are still open a month from now."
Line C   how unusual the wait is, from the share of the issue type still
         open at this age. A description of past requests, not a forecast.

Rules 1 to 3 are decided before any curve is read, by the code that knows
the request's status and the state of the data (``b311.serving.lookup``).
Rules 4 to 8 are decided in ``answer`` below.

Why rules 6 and 7 exist: on development requests the counting method was
within about a point where the wait was ordinary and the history long. For
the most unusual waits it said about twice too much (13.6% forecast to
close within a week, 6.6% did), and 4 to 7 points too much where few
requests had waited as long. Someone who has waited unusually long is the
one most likely to act on a number, so that is where a wrong one does most
harm. The contract calls both rules cautious on purpose and expects them to
change.

What this file does not do: it does not decide which method makes the
numbers. Any method that provides what ``b311.serving.remaining`` asks for
is worded by the same rules. The method in use today is a stand-in.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from b311.serving import display
from b311.serving.display import LONGER, MUCH_LONGER, NEUTRAL, NONE, USUAL, Shown

VERSION = "0.1"

# ---- thresholds (section 4 of the contract) --------------------------------------------------------------------
MIN_AGE_DAYS = 1.0 / 24.0          # rule 4: younger than this is answered as a new request
MAX_AGE_DAYS = 30.0                # rule 5: nothing was checked beyond 30 days
MIN_STAYED_OPEN = 300.0            # rule 6: earlier requests of the type that had stayed open this long
NO_NUMBER_OPEN_SHARE = 0.2         # rule 7: at most one in five of the type still open -> no number
WINDOW_DAYS = 30                   # a "half are closed within" figure may reach this far ahead, and no further
CHANCE_DAYS = (1, 3, 7)            # further days whose chances may be listed behind the fold

# ---- how unusual the wait is (section 5, line C): share of the issue type still open at this age -----------------
USUAL_ABOVE = 0.5                  # more than half still open            -> a usual wait
MOST_CLOSED_ABOVE = 0.2            # a fifth to a half                    -> longer than most requests of this kind
UNUSUAL_BELOW = 0.05               # fewer than one in twenty             -> open unusually long

# ---- sentences ---------------------------------------------------------------------------------------------------
COMMITMENT = "An estimate from past requests, not a commitment by the City."
STAND_IN = "Preview: the method behind this has not been validated yet."
HALF = "Half of the requests like this were closed within this time. The other half took longer."
LINE_B = "Most requests like this are still open a month from now."
TOO_OLD = "Nothing in our estimates was checked on requests open for more than 30 days, so no further time is given."
TOO_FEW = "Too few requests of this kind have waited this long to estimate from."
TOO_UNUSUAL = "For a wait this unusual, our estimates of how much longer were too far off to show."
TOO_NEW = "This request is too new to compare with others, so this is the estimate for a new request of the same type."

RULES = {1: "closed in the City's file", 2: "the City's file is too old", 3: "the issue type gets no forecast", 4: "reported less than an hour ago",
         5: "open for more than 30 days", 6: "too few earlier requests waited this long", 7: "at most one in five still open this long", 8: "the estimate"}


def shown_more(days: float) -> Shown:
    """Line A's words for a number of further days (section 5 of the contract). Always "about"."""
    days = display._checked(days)
    if days < 1.5:
        return Shown("about 1 more day", "1 day", "day", 1, 0.0, 1.5)
    if days < 10.5:
        n = display._half_up(days)
        return Shown(f"about {n} more days", f"{n} days", "day", n, n - 0.5, n + 0.5)
    if days < 17.5:
        return Shown("about 2 more weeks", "2 weeks", "week", 2, 10.5, 17.5)
    if days < 24.5:
        return Shown("about 3 more weeks", "3 weeks", "week", 3, 17.5, 24.5)
    return Shown("about a month more", "a month", "month", 1, 24.5, float(WINDOW_DAYS) + 1e-9)


def wait_line(open_share: float, closed_share: float) -> Dict[str, Any]:
    """Line C: how this wait compares with requests of the same type.

    ``open_share`` is the share of the issue type still open at this age,
    and ``closed_share`` the share the City had marked closed by then. The
    two do not add up to one where requests are handed to another team, so
    "closed by now" is said from the closed share itself.
    """
    if open_share > USUAL_ABOVE:
        return {"band": 1, "tone": USUAL, "label": "A usual wait", "lines": ["This is a usual wait for this kind of request."]}
    if open_share > MOST_CLOSED_ABOVE:
        return {"band": 2, "tone": LONGER, "label": "Longer than most",
                "lines": ["This is taking longer than most requests of this kind.", f"{display.capital(display.in_ten(closed_share))} are closed by now."]}
    if open_share >= UNUSUAL_BELOW:
        return {"band": 3, "tone": LONGER, "label": "Longer than most",
                "lines": ["This is taking longer than most comparable requests.", f"{display.capital(display.in_ten(closed_share))} are closed by now."]}
    return {"band": 4, "tone": MUCH_LONGER, "label": "Unusually long",
            "lines": ["This request has been open unusually long.", "Fewer than 1 in 20 of this kind are still open after this long."]}


def tag(answer: Dict[str, Any], rule: int, line: Optional[str] = None) -> Dict[str, Any]:
    """Mark an answer with the rule that decided it and the line shown, so that answers can be counted and checked later."""
    answer["contract"] = {"version": VERSION, "rule": int(rule), "line": line}
    return answer


def answer(*, age_days: float, opening: str, open_share: float, closed_share: float, stayed_open: Optional[float],
           median_more_days: Optional[float], chances: Dict[int, float], chance_within_window: Optional[float], method: Dict[str, Any],
           new_request_answer: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rules 4 to 8 for one open request, and the words that go with the rule that applies.

    age_days              how long the request has been open, in days
    opening               the sentence that says so ("Open for 9 days.")
    open_share            of the issue type, the share still open at this age (the issue type's own curve)
    closed_share          of the issue type, the share marked closed by this age
    stayed_open           how many earlier requests of the type had stayed open this long, or ``None`` if not known
    median_more_days      further days by which half of those still open are closed, if within ``WINDOW_DAYS``
    chances               {1, 3, 7: chance of being marked closed within that many more days, given still open}
    chance_within_window  the same for ``WINDOW_DAYS`` more days
    method                {"id", "validated", "label"} of the method that made the numbers
    new_request_answer    the product's answer for a new request of this type, used by rule 4
    """
    validated = bool(method.get("validated"))
    about = display.text_block("About this estimate", (
        "It counts how earlier requests of this type went on after they had been open this long. It was checked on past requests only."
        + ("" if validated else " The method in use is a stand-in and has not been validated yet.")))

    def with_method(built: Dict[str, Any], rule: int, line: Optional[str]) -> Dict[str, Any]:
        built["method"] = {"id": method.get("id"), "validated": validated, "label": method.get("label")}
        return tag(built, rule, line)

    if age_days < MIN_AGE_DAYS:                                                              # rule 4
        if new_request_answer is None:
            return with_method(display.no_estimate_answer("too_new_to_compare"), 4, None)
        built = dict(new_request_answer)
        built["sentences"] = [TOO_NEW] + list(new_request_answer.get("sentences", []))[:1]
        return with_method(built, 4, None)

    compared = wait_line(open_share, closed_share)
    share_block = display.facts_block("How this wait compares", [
        ("Requests of this type still open after this long", display.percent(open_share)),
        ("Earlier requests of this type that waited this long", None if stayed_open is None else ("fewer than 11" if stayed_open < 11 else f"about {int(round(stayed_open, -1)):,}")),
    ])

    def only_the_comparison(rule: int, why: str) -> Dict[str, Any]:
        lines = compared["lines"]
        built = display._answer("open_request", lines[0], compared["tone"], None, [" ".join([opening, *lines[1:]]), why], (), [share_block, display.WHAT_CLOSED_MEANS])
        return with_method(built, rule, "C")

    if age_days > MAX_AGE_DAYS:                                                              # rule 5
        return only_the_comparison(5, TOO_OLD)
    if stayed_open is not None and stayed_open < MIN_STAYED_OPEN:                            # rule 6
        built = display._answer("open_request", "Not enough history to estimate", NONE, None, [opening, TOO_FEW], (), [share_block, display.WHAT_CLOSED_MEANS])
        return with_method(built, 6, None)
    if open_share <= NO_NUMBER_OPEN_SHARE:                                                   # rule 7
        return only_the_comparison(7, TOO_UNUSUAL)

    # Rule 8: the estimate. Line A when the curve names a middle within the window, line B when it does not.
    rows = [{"label": display.days_label(d, more=True), "share": float(p), "text": display.percent(float(p)), "note": None}
            for d, p in sorted(chances.items()) if int(d) in CHANCE_DAYS]
    details = [display.chances_block("Chance the City marks it closed, given it is still open", rows), share_block, about, display.WHAT_CLOSED_MEANS]
    caveats = [COMMITMENT if validated else f"{COMMITMENT} {STAND_IN}"]
    comparison = " ".join([opening, *compared["lines"]])              # one paragraph: how long, and how that compares
    if median_more_days is not None:
        shown = shown_more(float(median_more_days))
        built = display._answer("open_request", display.capital(shown.phrase), compared["tone"], compared["label"], [comparison, HALF], caveats, details, shown)
        return with_method(built, 8, "A")
    sentences = [comparison]
    if chance_within_window is not None:
        sentences.append(f"{display.capital(display.in_ten(float(chance_within_window)))} are closed within a month.")
    built = display._answer("open_request", LINE_B, compared["tone"] if compared["tone"] != USUAL else NEUTRAL, compared["label"], sentences, caveats, details)
    return with_method(built, 8, "B")
