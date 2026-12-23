"""How busy and how quick was this service just now? Workload numbers with an honest clock.

A resident's forecast cannot know how many officers or crews are on duty.
What can be known is what the same service did with the requests just
before this one: how many arrived, how many were closed, and how quickly.
These are proxies for workload and capacity, nothing more.

Everything here turns on one question: *as of when?* A number computed
from events up to the request's own minute would be available only to a
service that watches the City's system live. The City's daily file gives
the state as of 08:30, and only from noon. So every feature takes a
``known_at`` moment per request and uses nothing recorded at or after it:

    live feed            known_at = filing time minus a few minutes
    the City's file      known_at = the 08:30 cutoff the product already uses
    a missed publication known_at = a day earlier still

The same function serves all three, so the value of fresher information
is measured by changing one argument.

For a request of service s with ``known_at`` = k:

``pace_4h``, ``pace_8h``, ``pace_1d``
    of the cases of s opened in the 24 hours ending h before k, the share
    closed within h. Every such case had been watched for h by k, so the
    share uses only outcomes already recorded. Missing with fewer than
    ``min_cases`` such cases.
``arrivals_4h``, ``arrivals_24h``
    cases of s opened in the 4 and 24 hours before k.
``closures_4h``, ``closures_24h``
    closures of s recorded in the 4 and 24 hours before k, of cases of any age.
``open_recent``
    cases of s opened in the 7 days before k and not closed by k.
``arrivals_ratio``
    arrivals in the 24 hours before k divided by the average of the same
    24 hours one, two, three and four weeks earlier: above 1 means busier
    than usual for this day of the week.
``cleared_ratio``
    closures in the 24 hours before k divided by arrivals in the same 24 hours.

A closure counts only if it is the event the product forecasts (resolved
or noted, not a hand-off), the same definition as everywhere else.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from b311.experiments import Prepared
from b311.target import CLOSED
from benchmarks.next_model.tracking import utc_ns

HOUR_NS = 3_600_000_000_000
DAY_NS = 24 * HOUR_NS
PACE_HORIZONS = {"pace_4h": 4, "pace_8h": 8, "pace_1d": 24}
FEATURES = ["pace_4h", "pace_8h", "pace_1d", "arrivals_4h", "arrivals_24h", "closures_4h", "closures_24h", "open_recent", "arrivals_ratio",
            "cleared_ratio"]


def _between(sorted_times: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """How many of ``sorted_times`` lie in [start, end)."""
    return np.searchsorted(sorted_times, end, side="left") - np.searchsorted(sorted_times, start, side="left")


def pace_features(prep: Prepared, rows: np.ndarray, known_at_ns: np.ndarray, min_cases: int = 5,
                  group: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Workload numbers for the requests at positions ``rows``, each from what was recorded strictly before its ``known_at``.

    ``known_at_ns`` is one UTC instant per request in nanoseconds. ``group`` replaces the service as the unit
    the numbers are counted over (for example service and area); it is one integer code per development case.
    """
    cases = prep.cases
    opened = utc_ns(cases["opened_at_utc"])
    state = prep.outcomes["state"].to_numpy()
    duration_ns = np.rint(prep.outcomes["time_days"].to_numpy(dtype="float64") * DAY_NS).astype("int64")
    is_event = state == CLOSED
    closed = np.where(is_event, np.maximum(utc_ns(cases["closed_at_utc"]), opened), np.iinfo("int64").max)
    if group is None:
        service = cases["service_raw"].astype("object").fillna("unknown")
        codes = pd.Categorical(service).codes.astype("int64")
    else:
        codes = np.asarray(group, dtype="int64")
    known = np.asarray(known_at_ns, dtype="int64")
    rows = np.asarray(rows)
    out = {name: np.full(len(rows), np.nan) for name in FEATURES}
    request_group = codes[rows]
    for g in np.unique(request_group):
        here = np.flatnonzero(request_group == g)
        k = known[here]
        members = np.flatnonzero(codes == g)
        order = np.argsort(opened[members], kind="stable")
        o = opened[members][order]
        c = closed[members][order]
        d = np.where(is_event[members][order], duration_ns[members][order], np.iinfo("int64").max)
        c_sorted = np.sort(c[c < np.iinfo("int64").max])
        for name, hours in PACE_HORIZONS.items():
            h = hours * HOUR_NS
            quick = np.concatenate([[0], np.cumsum((d <= h).astype("int64"))])           # cases closed within h, in opening order
            end = k - h
            start = end - DAY_NS
            lo = np.searchsorted(o, start, side="left"); hi = np.searchsorted(o, end, side="left")
            n = hi - lo
            with np.errstate(invalid="ignore", divide="ignore"):
                out[name][here] = np.where(n >= min_cases, (quick[hi] - quick[lo]) / np.maximum(n, 1), np.nan)
        out["arrivals_4h"][here] = _between(o, k - 4 * HOUR_NS, k)
        out["arrivals_24h"][here] = _between(o, k - DAY_NS, k)
        out["closures_4h"][here] = _between(c_sorted, k - 4 * HOUR_NS, k)
        out["closures_24h"][here] = _between(c_sorted, k - DAY_NS, k)
        # open and recent: opened in the last 7 days and not closed strictly before k
        opened_recent = _between(o, k - 7 * DAY_NS, k)
        # closures before k among cases opened in that window: count pairs with opening in the window and closure < k.
        # Sorting by opening time, cases opened in the window are a slice; closures among them are counted with a merge.
        closed_recent = np.zeros(len(here), dtype="int64")
        lo = np.searchsorted(o, k - 7 * DAY_NS, side="left"); hi = np.searchsorted(o, k, side="left")
        for i in range(len(here)):                                                            # slices are short (a week of one service)
            closed_recent[i] = int((c[lo[i]:hi[i]] < k[i]).sum())
        out["open_recent"][here] = opened_recent - closed_recent
        usual = np.mean([_between(o, k - DAY_NS - w * 7 * DAY_NS, k - w * 7 * DAY_NS) for w in (1, 2, 3, 4)], axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["arrivals_ratio"][here] = np.where(usual >= 1.0, out["arrivals_24h"][here] / np.maximum(usual, 1e-9), np.nan)
            out["cleared_ratio"][here] = np.where(out["arrivals_24h"][here] >= min_cases,
                                                  out["closures_24h"][here] / np.maximum(out["arrivals_24h"][here], 1e-9), np.nan)
    return pd.DataFrame(out)


def known_at_live(prep: Prepared, rows: np.ndarray, delay_minutes: float = 15.0) -> np.ndarray:
    """A live feed: everything recorded up to ``delay_minutes`` before the request was filed."""
    opened = utc_ns(prep.cases["opened_at_utc"])[np.asarray(rows)]
    return opened - int(round(delay_minutes * 60 * 1e9))


def known_at_city_file(prep: Prepared, rows: np.ndarray, extra_days: int = 0) -> np.ndarray:
    """The City's daily file: the 08:30 cutoff the product uses for this request, or that many days earlier after missed publications."""
    from b311.features import information_cutoff
    from benchmarks.next_model.tracking import cutoffs_ns
    cutoff = pd.Series(information_cutoff(prep.cases["opened_at"].iloc[np.asarray(rows)]) - pd.Timedelta(days=extra_days)).reset_index(drop=True)
    unique = pd.DatetimeIndex(sorted(cutoff.unique()))
    as_ns = pd.Series(cutoffs_ns(unique), index=unique)                 # Boston wall-clock cutoffs converted by the project's own rule
    return cutoff.map(as_ns).to_numpy(dtype="int64")
