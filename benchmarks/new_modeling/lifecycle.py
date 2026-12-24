"""The life of a request across daily copies of the City's file: what changed, and between which two moments.

The City's file shows each request as it stands today. When a request moves to another team, the old team is gone. Only by keeping
every day's copy can a change be seen, and then only as "between yesterday's copy and today's". This module turns a series of copies
into that knowledge, and never into more than that:

    changes(copies)       one row for every change of a tracked field, with the last copy that showed the old value and the first that
                          showed the new one. The change happened between the two. After a missed day the gap is two days wide.
    as_known(copies, at)  what could be known about each request from the copies published by a moment: how often each field has changed,
                          and how long ago at least and at most. Later copies cannot alter it. A test checks that.

Outcomes are locked
-------------------
The registered study asks what becomes of requests filed from 28 December 2026 to 21 February 2027, and is evaluated once, on 2 March
2027. Until then nobody on this project reads whether those requests were closed. So ``read_copy`` leaves out every column that would
say so. They can be asked for only by naming the folder of the finished evaluation, and only if its own run-once log says that the one
run of the protocol was completed and every result file is still intact. A rehearsal does not open the lock. What is left (service,
department, team, target, whether a case is in the file at all) is enough to check that the collection works and to count how often
things change.

When each idea can be tested, from the rates measured between the copies of 22 and 23 December 2026, is written by this script to
reports/new_modeling/lifecycle/when_testable.csv. The plan is in docs/product/new_modeling_research.md, section 6.

Run:  python benchmarks/new_modeling/lifecycle.py
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from benchmarks.new_modeling.common import REPORTS, say, show, write

FOLDER = REPORTS / "lifecycle"
CITY_FILE_CHANGES = ROOT / "reports" / "request_signals" / "city_file_changes"          # counted by the request-signals research
TRACKED = {"service_name": "service", "assigned_department": "department", "assigned_team": "team", "target_close_date": "target"}
OUTCOMES = ("case_status", "close_date", "closure_reason", "on_time")
FIRST_COPY, EVALUATED_ON = pd.Timestamp("2026-12-22"), pd.Timestamp("2027-03-02")
THE_ONE_RUN = "the one run of the protocol"         # what the registered evaluation calls itself in its log (request_signals/prospective/run.py)


class OutcomesAreLocked(RuntimeError):
    """An outcome column was asked for before the registered evaluation is on record."""


@dataclass(frozen=True)
class Copy:
    """One day's copy: when it was published, and one row per case (index ``case_id``) with the tracked fields as text."""

    published: pd.Timestamp
    cases: pd.DataFrame


def registered_evaluation_is_done(evaluation: Optional[Path]) -> None:
    """Return quietly if ``evaluation`` is the folder of the registered evaluation, completed and intact. Raise ``OutcomesAreLocked`` otherwise."""
    from b311.holdout import HoldoutLocked
    from benchmarks.request_signals.prospective.evaluate import Log
    if evaluation is None:
        raise OutcomesAreLocked("outcome columns of the daily copies can be read only once the registered evaluation of 2 March 2027 is on record: name its result folder")
    log = Log(Path(evaluation))
    try:
        log.verified()
    except (HoldoutLocked, OSError, ValueError) as error:
        raise OutcomesAreLocked(f"the registered evaluation is not on record as completed: {error}") from None
    entries = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not any(entry.get("kind") == THE_ONE_RUN for entry in entries) or any("rehearsal" in str(entry.get("kind", "")) for entry in entries):
        raise OutcomesAreLocked("the log in that folder is of a rehearsal and not of the one run of the protocol")


def read_copy(path: Path, published: pd.Timestamp, outcomes: bool = False, evaluation: Optional[Path] = None) -> Copy:
    """Read the tracked columns of a stored copy. With ``outcomes`` also the ones that say how a case ended, once that is allowed."""
    if outcomes:
        registered_evaluation_is_done(evaluation)
    columns = ["case_id"] + list(TRACKED) + (list(OUTCOMES) if outcomes else [])
    table = pd.read_csv(path, usecols=columns, dtype="string").drop_duplicates("case_id").set_index("case_id")
    return Copy(pd.Timestamp(published), table.fillna("").apply(lambda column: column.str.strip()).rename(columns=TRACKED))


def _in_order(copies: Sequence[Copy]) -> List[Copy]:
    ordered = sorted(copies, key=lambda copy: copy.published)
    if any(a.published == b.published for a, b in zip(ordered, ordered[1:])):
        raise ValueError("two copies carry the same moment of publication")
    return ordered


def changes(copies: Sequence[Copy], fields: Sequence[str] = tuple(TRACKED.values())) -> pd.DataFrame:
    """Every change of a tracked field, and every time a case left the file or came back (field "in the file").

    ``after`` is the last copy that showed the old value and ``by`` the first that showed the new one: the change happened after the one
    and by the other. A value that goes away while a case is missing and is different on its return counts from the last copy it was in.
    """
    found: List[pd.DataFrame] = []
    last_value: Dict[str, pd.Series] = {field: pd.Series(dtype="object") for field in fields}
    last_seen, present = pd.Series(dtype="datetime64[ns]"), pd.Index([])
    for number, copy in enumerate(_in_order(copies)):
        here = copy.cases.index
        if number:
            for case, was, now in ((present.difference(here), "yes", "no"), (here.difference(present).intersection(last_seen.index), "no", "yes")):
                if len(case):
                    after = last_seen.reindex(case).to_numpy() if now == "no" else np.full(len(case), previous, dtype="datetime64[ns]")
                    found.append(pd.DataFrame({"case_id": case, "field": "in the file", "old": was, "new": now, "after": after, "by": copy.published}))
            for field in fields:
                known = here.intersection(last_value[field].index)
                old, new = last_value[field].reindex(known), copy.cases[field].reindex(known)
                moved = known[(old.to_numpy() != new.to_numpy())]
                if len(moved):
                    found.append(pd.DataFrame({"case_id": moved, "field": field, "old": old.reindex(moved).to_numpy(), "new": new.reindex(moved).to_numpy(),
                                               "after": last_seen.reindex(moved).to_numpy(), "by": copy.published}))
        for field in fields:
            last_value[field] = copy.cases[field].astype("object").combine_first(last_value[field]) if number else copy.cases[field].astype("object")
        seen_now = pd.Series(copy.published, index=here)
        last_seen = seen_now.combine_first(last_seen) if number else seen_now
        present, previous = here, copy.published
    columns = ["case_id", "field", "old", "new", "after", "by"]
    return pd.concat(found, ignore_index=True)[columns] if found else pd.DataFrame(columns=columns)


def as_known(copies: Sequence[Copy], at: pd.Timestamp, fields: Sequence[str] = tuple(TRACKED.values())) -> pd.DataFrame:
    """What the copies published by ``at`` say about each case in the latest of them.

    Per field: ``{field}_changes`` how often it was seen to change, and ``days_since_{field}_change_at_least`` and ``..._at_most``.
    Where no change was ever seen both are missing, and ``days_watched`` says for how long nothing was seen.
    """
    at = pd.Timestamp(at)
    known = [copy for copy in _in_order(copies) if copy.published <= at]
    if not known:
        raise ValueError("no copy had been published by then")
    latest = known[-1]
    first_seen = pd.Series(dtype="datetime64[ns]")
    for copy in known:
        first_seen = first_seen.combine_first(pd.Series(copy.published, index=copy.cases.index)) if len(first_seen) else pd.Series(copy.published, index=copy.cases.index)
    out = pd.DataFrame(index=latest.cases.index)
    day = pd.Timedelta(days=1)
    out["days_watched"] = ((at - first_seen.reindex(out.index)) / day).to_numpy()
    log = changes(known, fields)
    for field in tuple(fields) + ("in the file",):
        name = field.replace(" ", "_")
        mine = log[log["field"] == field].sort_values("by")
        out[f"{name}_changes"] = mine.groupby("case_id").size().reindex(out.index).fillna(0).astype("int64")
        last = mine.drop_duplicates("case_id", keep="last").set_index("case_id")
        out[f"days_since_{name}_change_at_least"] = ((at - last["by"].reindex(out.index).astype("datetime64[ns]")) / day).to_numpy()
        out[f"days_since_{name}_change_at_most"] = ((at - last["after"].reindex(out.index).astype("datetime64[ns]")) / day).to_numpy()
    return out


# ---------------------------------------------------------------------------
# When can each idea be tested?
# ---------------------------------------------------------------------------

def requests_needed(share: float, difference: float, power_z: float = 0.84, sure_z: float = 1.96) -> int:
    """How many changed requests show a difference from ``share`` of this size four times in five, against a much larger unchanged group."""
    other = share + difference
    return int(np.ceil((sure_z * np.sqrt(share * (1 - share)) + power_z * np.sqrt(other * (1 - other))) ** 2 / difference ** 2))


def daily_range(count: int) -> tuple:
    """A 95% range for the daily rate behind one day's count."""
    from scipy.stats import chi2
    return (0.0 if count == 0 else float(chi2.ppf(0.025, 2 * count) / 2), float(chi2.ppf(0.975, 2 * (count + 1)) / 2))


def main() -> int:
    by_day = pd.read_csv(CITY_FILE_CHANGES / "by_day.csv").iloc[0]
    needed = requests_needed(0.16, 0.05)                                                    # of requests still open, about 16% are closed within a week
    rows = []
    for what, column, idea in (
        ("moved to another team", "changed_assigned_team", "its wait differs from that of a request of the same kind and age that was not moved"),
        ("target revised", "changed_target_close_date", "a new target says something about when it will be closed"),
        ("gone from the file", "cases_gone", "it comes back, or it is lost to every count"),
        ("opened again", "closed_then_open", "it is closed for good more slowly than others")):
        value = pd.to_numeric(by_day[column], errors="coerce")
        low, high = daily_range(int(value))
        enough = lambda rate: (FIRST_COPY + pd.Timedelta(days=int(np.ceil(needed / rate)))) if rate > 0 else None
        early, late = enough(high), enough(low)
        allowed = EVALUATED_ON if what != "gone from the file" else FIRST_COPY
        rows.append({"what_happens_to_a_request": what, "idea": idea, "seen_in_one_day": int(value), "per_day_from": round(low, 1), "per_day_to": round(high, 1), "needed": needed,
                     "enough_by_at_the_earliest": early.strftime("%d %B %Y"), "enough_by_at_the_latest": late.strftime("%d %B %Y") if late is not None and late < pd.Timestamp("2028-01-01") else "not foreseeable",
                     "outcomes_may_be_read_from": allowed.strftime("%d %B %Y") if what != "gone from the file" else "needs no outcome"})
    table = write(pd.DataFrame(rows), FOLDER, "when_testable")
    show(table, view_of="lifecycle/when_testable.csv", title=f"WHEN EACH IDEA CAN BE TESTED: {needed} such requests show a difference of 5 points from 16% closed within a week")
    say(f"\ntable in {FOLDER.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
