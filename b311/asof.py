"""Reconstruct what was knowable at a past moment.

The City publishes only the current state of each case. To evaluate a
forecast honestly we need the state as it stood when the forecast would
have been made. ``as_of`` rebuilds that view from a later snapshot:

* a case opened after the cutoff did not exist yet, so it is removed;
* a closure recorded after the cutoff had not happened yet, so the case is
  shown as still open, with its closure time and closure class hidden.

Example. Cutoff 9 am Tuesday. A pothole reported Monday at 4 pm and closed
Wednesday appears in the view as an open case that has waited 17 hours.
The Wednesday closure is invisible. A request filed Tuesday at 4 pm is not
in the view at all.

One rule for every cutoff
-------------------------
**A cutoff is exclusive.** An event is visible at a cutoff only if it
happened strictly before it. An event exactly at the cutoff is not yet
known. The rule is applied in three places, always the same way:

``as_of``           the moment a view of the whole table is taken
``observed_days``   the moment observation of each case stopped, which may
                    be earlier than the view (a file that stopped
                    recording, a training cutoff, a horizon)
``outcome_frame``   (in ``b311.target``) built on ``observed_days``

``observed_days`` does not trust the ``is_closed`` flag of the table it is
given. A closure counts as observed only if its own time is strictly
before that case's ``observed_until``.

All comparisons are made on the UTC timeline. Cutoffs are given as Boston
wall-clock times and converted with the same rule as the data
(``b311.clock.local_to_utc``). A publication delay is therefore real
elapsed time: 24 hours means 24 hours, also across a clock change.

Assumption (cannot be checked from final snapshots): the fields a case had
at the cutoff are the ones it has now. Comparing the March 2026 and
December 2026 files for 2.5 million cases found no change of request type,
about 0.03% genuine department changes and 4 cases reopened, so the
assumption is close for type and weaker for department and team. Those
two fields are therefore not used as prediction inputs.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from b311.clock import local_to_utc, utc_to_local
from b311.closure import NOT_CLOSED


def cutoff_to_utc(moment) -> pd.Timestamp:
    """One Boston wall-clock cutoff as a UTC instant, by the same rule the data use."""
    stamp = pd.Timestamp(moment)
    if stamp.tzinfo is not None:
        return stamp.tz_convert("UTC")
    return local_to_utc(pd.Series([stamp]).astype("datetime64[ns]")).iloc[0]


def as_of(
    cases: pd.DataFrame,
    cutoff: pd.Timestamp,
    publication_lag: Optional[pd.Timedelta] = None,
) -> pd.DataFrame:
    """Return the cases and outcomes that were visible at ``cutoff``.

    ``cutoff`` is Boston wall-clock time (naive), like ``opened_at``.
    With ``publication_lag`` set, an event is visible only once it is
    strictly older than the lag, measured in real elapsed time.
    """
    cutoff_utc = cutoff_to_utc(cutoff)
    visible_until_utc = cutoff_utc - publication_lag if publication_lag is not None else cutoff_utc
    visible_until = utc_to_local(visible_until_utc)

    view = cases[cases["opened_at_utc"] < visible_until_utc].copy()
    hidden = view["is_closed"].astype(bool) & ~(view["closed_at_utc"] < visible_until_utc)
    if hidden.any():
        view.loc[hidden, "is_closed"] = False
        view.loc[hidden, "closed_at"] = pd.NaT
        view.loc[hidden, "closed_at_utc"] = pd.NaT
        if isinstance(view["closure_class"].dtype, pd.CategoricalDtype):
            if NOT_CLOSED not in view["closure_class"].cat.categories:
                view["closure_class"] = view["closure_class"].cat.add_categories([NOT_CLOSED])
        view.loc[hidden, "closure_class"] = NOT_CLOSED
        if "linked_new_case_id" in view.columns:
            view.loc[hidden, "linked_new_case_id"] = pd.NA

    # Three more columns describe the *final* state of a case and would give
    # the future away if they were left as published:
    #
    # status_raw    'Closed' on a case whose closure is hidden above. The
    #               exact open status at the cutoff is unknowable, so every
    #               row gets the two-value status the view itself implies.
    # date_problem  says a faulty closure was eventually recorded.
    # file_last_event_at  the file kept recording after the cutoff.
    if "status_raw" in view.columns:
        status = pd.Series("Open", index=view.index, dtype="object")
        status[view["is_closed"].astype(bool)] = "Closed"
        view["status_raw"] = pd.Categorical(status, categories=["Closed", "Open"])
    if "date_problem" in view.columns:
        if isinstance(view["date_problem"].dtype, pd.CategoricalDtype):
            view["date_problem"] = pd.Categorical(["none"] * len(view), categories=view["date_problem"].cat.categories)
        else:
            view["date_problem"] = "none"
    if "file_last_event_at" in view.columns:
        view["file_last_event_at"] = view["file_last_event_at"].clip(upper=visible_until)
    view.attrs["as_of"] = str(pd.Timestamp(cutoff))
    view.attrs["visible_until"] = str(visible_until)
    return view


def observation_end_utc(view: pd.DataFrame, observed_until: pd.Series | pd.Timestamp) -> pd.Series:
    """Per-case end of observation as UTC instants, aligned with ``view``."""
    if isinstance(observed_until, pd.Series):
        local = pd.to_datetime(observed_until.reindex(view.index)).astype("datetime64[ns]")
        return local_to_utc(local)
    return pd.Series(cutoff_to_utc(observed_until), index=view.index)


def observed_days(view: pd.DataFrame, observed_until: pd.Series | pd.Timestamp) -> pd.DataFrame:
    """Duration and event indicator for time-to-closure analysis.

    ``observed_until`` is when observation of each case stopped (Boston
    wall-clock): one moment for all cases, or one per case.

    * A closure strictly before that moment was observed: ``event`` is 1
      and ``duration_days`` is open to close.
    * Anything else was not: ``event`` is 0 and ``duration_days`` is how
      long the case had been open when observation stopped. That is the
      meaning of a censored observation: the case lasted *at least* that
      long. This includes a closure the table shows but that was recorded
      at or after ``observed_until``.

    Elapsed time is measured on the UTC timeline, so a case spanning a
    daylight-saving change is not off by an hour. A case opened after its
    own ``observed_until`` has a duration of zero.
    """
    end_utc = observation_end_utc(view, observed_until)
    seen = view["is_closed"].astype(bool) & (view["closed_at_utc"] < end_utc)
    stop_utc = view["closed_at_utc"].where(seen, end_utc)
    duration = (stop_utc - view["opened_at_utc"]).dt.total_seconds() / 86400.0
    return pd.DataFrame({"duration_days": duration.clip(lower=0.0), "event": seen.astype(int)}, index=view.index)
