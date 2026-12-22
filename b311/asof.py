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

Assumption (cannot be checked from final snapshots): the fields a case had
at the cutoff are the ones it has now. Comparing the March 2026 and
December 2026 files for 2.5 million cases found no change of request type,
about 0.1% genuine department changes and 4 cases reopened, so the
assumption is close for type and weaker for department and team. Those
two fields are therefore not used as prediction inputs.

Publication delay: the City's file is refreshed once a day. A live
forecast made at time t can only use events the City had published by
then. ``publication_lag`` shifts the cutoff for *other* cases' events
accordingly.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED


def as_of(
    cases: pd.DataFrame,
    cutoff: pd.Timestamp,
    publication_lag: Optional[pd.Timedelta] = None,
) -> pd.DataFrame:
    """Return the cases and outcomes that were visible at ``cutoff``.

    ``cutoff`` is Boston wall-clock time (naive), like ``opened_at``.
    With ``publication_lag`` set, events are visible only once they are
    older than the lag (opened or closed at or before ``cutoff - lag``).
    """
    cutoff = pd.Timestamp(cutoff)
    visible_until = cutoff - publication_lag if publication_lag is not None else cutoff
    view = cases[cases["opened_at"] < visible_until].copy()
    hidden = view["is_closed"].astype(bool) & (view["closed_at"] >= visible_until)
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
    view.attrs["as_of"] = str(cutoff)
    view.attrs["visible_until"] = str(visible_until)
    return view


def observed_days(view: pd.DataFrame, observed_until: pd.Series | pd.Timestamp) -> pd.DataFrame:
    """Duration and event indicator for time-to-closure analysis.

    For a closed case: ``duration_days`` is open to close and ``event`` is 1.
    For an open case: ``duration_days`` is how long it had been open when
    observation stopped and ``event`` is 0. That is the meaning of a
    censored observation: we know the case lasted *at least* that long.

    ``observed_until`` is when observation of each case stopped (Boston
    wall-clock): the cutoff of the view, or earlier for a source file that
    stopped recording before then.
    """
    closed = view["is_closed"].astype(bool)
    if isinstance(observed_until, pd.Series):
        end = pd.to_datetime(observed_until.reindex(view.index))
    else:
        end = pd.Series(pd.Timestamp(observed_until), index=view.index)
    # Elapsed time is measured on the UTC timeline so that a case spanning a
    # daylight-saving change is not off by an hour.
    stop_utc = view["closed_at_utc"].where(closed, local_to_utc(end.astype("datetime64[ns]")))
    duration = (stop_utc - view["opened_at_utc"]).dt.total_seconds() / 86400.0
    return pd.DataFrame({"duration_days": duration.clip(lower=0.0), "event": closed.astype(int)}, index=view.index)
