"""The public target: what exactly is being predicted.

The question
------------
"If I report this issue in my neighborhood now, when is the City likely to
close the case?"

Definition
----------
Prediction instant
    The moment the case is opened.
Event
    The City records the case as closed, and the closure is not a hand-off.
    Closure kinds ``resolved``, ``noted`` and ``unclassified`` count.
    ("Noted" means acknowledged without recorded work. It is a real
    closure but not a repair, so the product reports how often a service
    is closed that way.)
Competing event
    The case is closed as ``transferred``, ``duplicate``, ``invalid``,
    ``referred`` or by ``scheduled_automation``. The request left this
    case record without the event happening, and what happened to it
    afterwards cannot be followed. Such a case is never counted as closed
    and is never dropped: for every horizon its answer is "no".
Still open
    The case has been open for some time and we stopped watching. We know
    it lasted at least that long, nothing more (a censored observation).
Horizon
    "Closed within h days", for h in ``config.HORIZON_DAYS``.
Eligibility
    Every case with a known service. Nothing about the outcome is used to
    decide whether a case counts.
Reopened cases
    The City publishes only the latest state, so an earlier closure of a
    reopened case can be missing from the available record. A later
    snapshot can show an open status again. The historical closing time
    may therefore differ from the first recorded closure.

Two ways to learn from this
---------------------------
Fixed horizon
    For one h, keep the cases watched for at least h days. Each has a
    plain yes/no answer. Simple, but a case opened yesterday teaches
    nothing about the 7-day question.
Time to event
    Cut time into intervals. For every interval a case was open at the
    start and watched to the end, record what happened in it: stayed
    open, closed, or left by a competing event. A case opened yesterday
    still contributes its first day. ``person_periods`` builds that table.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from b311.closure import AUTOMATED, DUPLICATE, INVALID, NOTED, REFERRED, RESOLVED, TRANSFERRED, UNCLASSIFIED
from b311.config import HORIZON_DAYS

EVENT_CLASSES = frozenset({RESOLVED, NOTED, UNCLASSIFIED})
COMPETING_CLASSES = frozenset({TRANSFERRED, DUPLICATE, INVALID, REFERRED, AUTOMATED})

# Outcome codes
STILL_OPEN = 0
CLOSED = 1
COMPETING = 2

# Interval edges in days. Finer where most closures happen (the first day),
# coarser later. Every reporting horizon is an edge.
BIN_EDGES_DAYS = (
    1 / 24, 2 / 24, 4 / 24, 8 / 24, 12 / 24, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
    10.0, 14.0, 21.0, 30.0, 45.0, 60.0, 90.0,
)
assert all(float(h) in BIN_EDGES_DAYS for h in HORIZON_DAYS)


def outcome_frame(view: pd.DataFrame, observed_until: pd.Series | pd.Timestamp) -> pd.DataFrame:
    """Time watched and what ended it, for each case.

    ``observed_until`` is when observation stopped: one Boston wall-clock
    moment for all cases, or one per case. The cutoff is exclusive: a
    closure counts only if it was recorded strictly before it, whatever
    the table's ``is_closed`` flag says (see ``b311.asof``).

    Returns
    -------
    time_days        open to closure if the closure was observed, else open
                     to the end of observation
    state            ``CLOSED``, ``COMPETING`` or ``STILL_OPEN``, as observed
    follow_up_days   open to the end of observation, whatever happened: how
                     long the case *could* be watched. Whether a case counts
                     for a horizon depends on this alone, never on its outcome.
    """
    from b311.asof import observation_end_utc, observed_days

    watched = observed_days(view, observed_until)
    seen = watched["event"].to_numpy(dtype=bool)
    kind = view["closure_class"].astype(str)
    state = np.full(len(view), STILL_OPEN, dtype="int8")
    state[seen & kind.isin(EVENT_CLASSES).to_numpy()] = CLOSED
    state[seen & kind.isin(COMPETING_CLASSES).to_numpy()] = COMPETING
    end_utc = observation_end_utc(view, observed_until)
    follow_up = (end_utc - view["opened_at_utc"]).dt.total_seconds() / 86400.0
    return pd.DataFrame({"time_days": watched["duration_days"].to_numpy(), "state": state,
                         "follow_up_days": follow_up.clip(lower=0.0).to_numpy()}, index=view.index)


def horizon_labels(outcomes: pd.DataFrame, horizons: Iterable[float] = HORIZON_DAYS) -> pd.DataFrame:
    """Yes/no answer to "closed within h days", for cases that could be watched that long.

    A case counts for horizon h only if at least h days passed between its
    opening and the end of observation. That rule looks at the calendar
    alone. Then:

    * closed within h days                   -> 1
    * anything else (still open at h days,
      closed later, or left by a competing
      event)                                 -> 0

    Why the rule must ignore the outcome: among cases opened three days
    ago, the ones that already closed have a known answer to the 7-day
    question ("yes") and the rest do not. Keeping just the known ones
    would fill the sample with fast cases and make the City look quicker
    than it is. So the whole three-day-old cohort is left out together.
    """
    time = outcomes["time_days"].to_numpy()
    state = outcomes["state"].to_numpy()
    follow_up = outcomes["follow_up_days"].to_numpy()
    out = {}
    for h in horizons:
        label = np.where((state == CLOSED) & (time <= h), 1.0, 0.0)
        label[follow_up < h] = np.nan
        out[f"closed_within_{int(h)}d"] = label
    return pd.DataFrame(out, index=outcomes.index)


def person_periods(outcomes: pd.DataFrame, edges: Sequence[float] = BIN_EDGES_DAYS) -> pd.DataFrame:
    """One row per case and interval the case entered and was watched through.

    Columns: ``row`` (position of the case in ``outcomes``), ``bin`` (index
    of the interval) and ``outcome`` (``STILL_OPEN`` through the interval,
    ``CLOSED`` in it, or ``COMPETING`` in it).

    A case still open when observation stopped part-way through an
    interval contributes nothing for that interval: we cannot say whether
    it would have closed before the interval ended.
    """
    time = outcomes["time_days"].to_numpy(dtype="float64")
    state = outcomes["state"].to_numpy()
    edges = np.asarray(edges, dtype="float64")
    starts = np.concatenate([[0.0], edges[:-1]])
    rows, bins, labels = [], [], []
    index = np.arange(len(outcomes))
    for j, (start, end) in enumerate(zip(starts, edges)):
        at_risk = time > start if j > 0 else np.ones(len(time), dtype=bool)
        ended = state != STILL_OPEN
        ended_here = at_risk & ended & (time <= end)
        # A case that closes exactly at the edge ended in this interval. A case still
        # open when watching stopped exactly at the edge got through the whole interval.
        survived = at_risk & ((ended & (time > end)) | (~ended & (time >= end)))
        # Still open and watching stopped inside the interval: neither, so it is left out.
        keep = ended_here | survived
        label = np.where(ended_here, state, STILL_OPEN)
        rows.append(index[keep]); bins.append(np.full(int(keep.sum()), j, dtype="int16")); labels.append(label[keep].astype("int8"))
    return pd.DataFrame({"row": np.concatenate(rows), "bin": np.concatenate(bins), "outcome": np.concatenate(labels)})


def cumulative_incidence(hazard_closed: np.ndarray, hazard_competing: np.ndarray) -> np.ndarray:
    """Turn per-interval chances into "closed by the end of interval j".

    ``hazard_closed[i, j]`` is the chance that case i closes in interval j
    given it was still open at its start; ``hazard_competing`` likewise for
    leaving by a competing event. The chance of still being open after j
    intervals is the product of the chances of getting through each one.
    The chance of having closed by then adds up, interval by interval,
    (chance of reaching the interval) x (chance of closing in it).
    """
    hazard_closed = np.asarray(hazard_closed, dtype="float64")
    hazard_competing = np.asarray(hazard_competing, dtype="float64")
    stay = np.clip(1.0 - hazard_closed - hazard_competing, 0.0, 1.0)
    reach = np.cumprod(stay, axis=1)
    reach_start = np.concatenate([np.ones((stay.shape[0], 1)), reach[:, :-1]], axis=1)
    return np.cumsum(reach_start * hazard_closed, axis=1)


def horizon_columns(cif: np.ndarray, edges: Sequence[float] = BIN_EDGES_DAYS, horizons: Iterable[float] = HORIZON_DAYS) -> pd.DataFrame:
    """Pick the reporting horizons out of a cumulative-incidence matrix."""
    edges = list(edges)
    return pd.DataFrame({f"closed_within_{int(h)}d": cif[:, edges.index(float(h))] for h in horizons})


def median_days(cif: np.ndarray, edges: Sequence[float] = BIN_EDGES_DAYS) -> np.ndarray:
    """Typical time to closure: the time by which half are expected to be closed.

    Found by locating the interval in which the cumulative chance crosses
    one half and interpolating in a straight line inside it. Missing when
    fewer than half are expected to close within the last edge. In that
    case no honest "typical duration" exists and a horizon probability
    must be shown instead.
    """
    cif = np.asarray(cif, dtype="float64")
    edges = np.asarray(edges, dtype="float64")
    starts = np.concatenate([[0.0], edges[:-1]])
    reached = cif >= 0.5
    j = reached.argmax(axis=1)
    rows = np.arange(cif.shape[0])
    upper = cif[rows, j]
    lower = np.where(j > 0, cif[rows, np.maximum(j - 1, 0)], 0.0)
    span = np.where(upper > lower, upper - lower, 1.0)
    fraction = np.clip((0.5 - lower) / span, 0.0, 1.0)
    value = starts[j] + fraction * (edges[j] - starts[j])
    return np.where(reached.any(axis=1), value, np.nan)
