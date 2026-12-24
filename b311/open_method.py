"""The remaining-time method for requests that are already open: count its numbers from the City's file, and read them.

Written for the resident product, to stand where its stand-in stands. It
needs numpy, pandas, the product's own package (``b311``) and
``open_screens.py``, which holds the rules and the words. A product copies
the two files. Nothing is trained.

    numbers = build(cases, morning)                       # once a day, from the table the daily job already has
    method = OpenMethod(numbers)
    method.screen("Pothole", filed_at, known_open_at)     # exactly what the contract shows

``known_open_at`` is the moment the request is known to be open: now, when
the resident says so, and the time of the City's file, when a lookup says so.

What is counted (section 3 of docs/product/open_request_contract.md)
-------------------------------------------------------------------
* For every issue type, and for every issue type and weekday of filing, the
  share of requests closed, and handed to another queue, by each of twenty
  ages. Counted on what had ended by the morning. Recent weeks count more (a
  request 28 days old counts half), pulled toward the whole history as if 200
  requests of it were added. A weekday is pulled toward its issue type (50
  requests), and an issue type toward all types together (20).
* Two ratios: over the eight weeks whose answers are known a day before the
  morning, how many open requests were closed within a week, over how many the
  curves of their own mornings had said. One for requests open a day or more,
  one for less than a day.
* How many requests of the issue type were filed at least 0, 1, ... 31 days
  ago, and since when it has been on record (the day of its twentieth request).

The numbers are private
-----------------------
They hold curves for cells with few requests in them, from which single
requests could be guessed. They belong in the product's private bundle, never
in a public repository, a public release or a log. What a page shows from them
is limited by the rules of the contract.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from b311.asof import as_of, cutoff_to_utc
from b311.config import SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES
from b311.features import daily_cutoffs, information_cutoff, support_status, support_table
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING, STILL_OPEN, outcome_frame

try:                                       # beside this file, wherever a product puts the two
    from . import open_screens
except ImportError:                        # run or imported without a package
    import open_screens                    # type: ignore

FORMAT = 1
METHOD = "open-counting-rescaled-1"        # changes whenever the numbers could
NEW_SYSTEM = "new_system"
EDGES = [float(e) for e in BIN_EDGES_DAYS]
DAY_NS = 86_400_000_000_000
EDGES_NS = np.array([int(round(e * 24)) * 3_600_000_000_000 for e in EDGES], dtype="int64")       # every edge is a whole number of hours
NEVER = np.iinfo("int64").max

HALF_LIFE_DAYS = 28.0                      # a request this old counts half in the recent curve
RECENT_PRIOR, WEEKDAY_PRIOR, TYPE_PRIOR = 200.0, 50.0, 20.0
A_DAY_OR_MORE = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 21.0, 30.0)
LESS_THAN_A_DAY = (1 / 24, 3 / 24, 6 / 24, 12 / 24, 18 / 24)
RATIO_WEEKS, RATIO_MIN, RATIO_LIMITS = 8, 200, (0.5, 1.5)
ON_RECORD_FROM = 20                        # an issue type is on record from the day of its twentieth request
WITHOUT_ESTIMATE = ("Illegal Graffiti",)   # answered with counts only, by the product's own evaluation


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

def _curves(chance_closed: np.ndarray, chance_left: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-interval chances to the shares closed and handed off by the end of each interval."""
    open_after = np.cumprod(np.clip(1.0 - chance_closed - chance_left, 0.0, 1.0), axis=-1)
    open_before = np.concatenate([np.ones(open_after.shape[:-1] + (1,)), open_after[..., :-1]], axis=-1)
    return np.cumsum(open_before * chance_closed, axis=-1), np.cumsum(open_before * chance_left, axis=-1)


class _Counter:
    """Every request of the current system once, so that the curves of any past morning can be counted from it.

    A request is at risk in an interval only once it has come through the interval, or ended in it, before the
    morning. What ended later is not yet known then, so counting an old morning from today's file gives what the
    file of that morning would have given.
    """

    def __init__(self, opened_ns: np.ndarray, ended_ns: np.ndarray, state: np.ndarray, type_code: np.ndarray, n_types: int, weekday: np.ndarray):
        self.opened = np.asarray(opened_ns, dtype="int64")
        self.state = np.asarray(state)
        ended = self.state != STILL_OPEN
        self.end = np.where(ended, np.maximum(np.asarray(ended_ns, dtype="int64"), self.opened), NEVER)       # closed before it was opened: a faulty record that lasted no time
        self.time = np.where(ended, self.end - self.opened, NEVER)
        self.n_types = int(n_types)
        self.cell = np.asarray(type_code, dtype="int64") * 7 + np.asarray(weekday, dtype="int64")
        # The interval a request ended in: the first whose end is not before it.
        self.ended_in = np.where(ended, np.searchsorted(EDGES_NS, self.time, side="left"), len(EDGES_NS))

    def _counts(self, morning_ns: int, weights: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        shape = (self.n_types, 7, len(EDGES_NS))
        survived, closed, left = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        known = self.end < morning_ns
        for j, edge in enumerate(EDGES_NS):
            through = (self.opened <= morning_ns - edge) & (self.ended_in > j)
            for target, mask in ((survived, through), (closed, known & (self.ended_in == j) & (self.state == CLOSED)), (left, known & (self.ended_in == j) & (self.state == COMPETING))):
                target[:, :, j] = np.bincount(self.cell[mask], weights=None if weights is None else weights[mask], minlength=self.n_types * 7).reshape(self.n_types, 7)
        return survived + closed + left, closed, left

    def chances(self, morning_ns: int) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """The per-interval chances of closing and of being handed off as of a morning: by type, by type and weekday, and all together."""
        whole = self._counts(morning_ns, None)
        recent = self._counts(morning_ns, np.power(2.0, (self.opened - morning_ns) / DAY_NS / HALF_LIFE_DAYS))

        def pulled(counts: Sequence[np.ndarray], prior: float, toward: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
            risk, closed, left = counts
            return (closed + prior * toward[0]) / (risk + prior), (left + prior * toward[1]) / (risk + prior)

        def summed(counts: Sequence[np.ndarray], axes) -> List[np.ndarray]:
            return [part.sum(axis=axes) for part in counts]

        risk, closed, left = summed(whole, (0, 1))
        all_types = (np.where(risk > 0, closed / np.maximum(risk, 1e-12), 0.0), np.where(risk > 0, left / np.maximum(risk, 1e-12), 0.0))
        by_type = pulled(summed(whole, 1), TYPE_PRIOR, all_types)
        by_weekday = pulled(whole, WEEKDAY_PRIOR, tuple(np.repeat(part[:, None, :], 7, axis=1) for part in by_type))
        return {"type": pulled(summed(recent, 1), RECENT_PRIOR, by_type), "weekday": pulled(recent, RECENT_PRIOR, by_weekday),
                "all": pulled(summed(recent, (0, 1)), RECENT_PRIOR, all_types)}


def _week_from(closed: np.ndarray, left: np.ndarray, age: float) -> np.ndarray:
    """For many curves at once: of requests still open at ``age``, the share closed within a week. Missing where nothing is left open."""
    def at(t: float) -> Tuple[np.ndarray, np.ndarray]:
        still = 1.0 - closed - left
        k = int(np.searchsorted(EDGES, t, side="right"))
        start = EDGES[k - 1] if k else 0.0
        c0, s0 = (closed[..., k - 1], still[..., k - 1]) if k else (np.zeros(closed.shape[:-1]), np.ones(closed.shape[:-1]))
        share = (t - start) / (EDGES[k] - start)
        if share <= 0:
            return c0, np.clip(s0, 0.0, 1.0)
        before, after = np.clip(s0, 1e-12, 1.0), np.clip(still[..., k], 1e-12, 1.0)
        now, fall = before * (after / before) ** share, before - after
        part = np.where(fall > 1e-12, (before - now) / np.where(fall > 1e-12, fall, 1.0), share)
        return c0 + (closed[..., k] - c0) * part, np.clip(now, 0.0, 1.0)
    (closed_now, open_now), (closed_then, _) = at(age), at(age + open_screens.WEEK)
    return np.where(open_now >= 1e-6, np.clip((closed_then - closed_now) / np.maximum(open_now, 1e-12), 0.0, 1.0), np.nan)


def _ratio(counter: _Counter, view: pd.DataFrame, outcomes: pd.DataFrame, supported_at_filing: np.ndarray, type_code: np.ndarray, weekday: np.ndarray,
           morning: pd.Timestamp, ages: Sequence[float], memory: Dict[pd.Timestamp, Dict]) -> Tuple[float, int]:
    """What happened over what had been said for the next week, on requests seen open at ``ages`` whose answer was known a day before the morning."""
    opened = pd.to_datetime(view["opened_at"]).reset_index(drop=True)
    time_days, state, follow = (outcomes[c].to_numpy() for c in ("time_days", "state", "follow_up_days"))
    known_by = morning - pd.Timedelta(days=1.0 + open_screens.WEEK)
    said, happened, seen = 0.0, 0.0, 0
    for age in ages:
        asked = opened + pd.Timedelta(days=age)
        still = np.where(state == STILL_OPEN, follow >= age, time_days > age)
        use = still & supported_at_filing & (asked <= known_by).to_numpy() & (asked > known_by - pd.Timedelta(weeks=RATIO_WEEKS)).to_numpy() & (follow >= age + open_screens.WEEK)
        rows = np.flatnonzero(use)
        if len(rows) == 0:
            continue
        mornings = information_cutoff(asked.iloc[rows]).to_numpy()
        for one in np.unique(mornings):
            stamp = pd.Timestamp(one)
            if stamp not in memory:
                chances = counter.chances(cutoff_to_utc(stamp).as_unit("ns").value)
                memory[stamp] = {name: _curves(*chances[name]) for name in ("weekday", "all")}
            mine = rows[mornings == one]
            chance = _week_from(*memory[stamp]["weekday"], age)[type_code[mine], weekday[mine]]
            fallback = float(np.nan_to_num(_week_from(*memory[stamp]["all"], age)))
            said += float(np.where(np.isnan(chance), fallback, chance).sum())
            happened += float(((state[mine] == CLOSED) & (time_days[mine] <= age + open_screens.WEEK)).sum())
            seen += len(mine)
    if seen < RATIO_MIN or said <= 0:
        return 1.0, seen
    return float(np.clip(happened / said, *RATIO_LIMITS)), seen


def build(cases: pd.DataFrame, morning: pd.Timestamp, types: Optional[Iterable[str]] = None, without_estimate: Iterable[str] = WITHOUT_ESTIMATE) -> Dict[str, Any]:
    """The numbers of one morning, ready for JSON.

    ``cases``    the table of ``b311.dataset.build_cases``. Only what the City's file held before ``morning`` is used
    ``morning``  the cutoff the daily job counts to, Boston wall-clock time (08:30 of the day)
    ``types``    the issue types the product gives a forecast for. Left out, the release's own support rule decides
    """
    morning = pd.Timestamp(morning)
    view = as_of(cases[cases["source_system"] == NEW_SYSTEM], morning).reset_index(drop=True)
    outcomes = outcome_frame(view, morning)
    opened = pd.to_datetime(view["opened_at"]).reset_index(drop=True)
    names = view["service_raw"].astype("object").fillna("unknown").reset_index(drop=True)
    labels = sorted(names.unique())
    type_code = names.map({name: i for i, name in enumerate(labels)}).to_numpy(dtype="int64")
    weekday = opened.dt.dayofweek.to_numpy(dtype="int64")

    def ns(column: str) -> np.ndarray:
        return pd.DatetimeIndex(pd.to_datetime(view[column], utc=True)).as_unit("ns").asi8

    opened_ns, morning_ns = ns("opened_at_utc"), cutoff_to_utc(morning).as_unit("ns").value
    counter = _Counter(opened_ns, ns("closed_at_utc"), outcomes["state"].to_numpy(), type_code, len(labels), weekday)

    support = support_table(view.assign(service_raw=names.to_numpy()), daily_cutoffs(opened.min(), morning))
    at_filing = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(opened), names])).fillna(0.0)
    supported_at_filing = support_status(at_filing, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=0).to_numpy() == "supported"
    if types is None:
        now = support_table(view.assign(service_raw=names.to_numpy()), [morning])
        status = support_status(now, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES)
        types = [name for (_, name), one in status.items() if one == "supported"]
    kept = sorted((set(types) & set(labels)) - set(without_estimate))

    memory: Dict[pd.Timestamp, Dict] = {}
    more, seen_more = _ratio(counter, view, outcomes, supported_at_filing, type_code, weekday, morning, A_DAY_OR_MORE, memory)
    less, seen_less = _ratio(counter, view, outcomes, supported_at_filing, type_code, weekday, morning, LESS_THAN_A_DAY, memory)

    chances = counter.chances(morning_ns)
    by_type, by_weekday, all_types = (_curves(*chances[name]) for name in ("type", "weekday", "all"))

    def curve(pair: Tuple[np.ndarray, np.ndarray], *where: int) -> Dict[str, List[float]]:
        return {"closed": [round(float(v), 9) for v in pair[0][where]], "handed_off": [round(float(v), 9) for v in pair[1][where]]}

    out: Dict[str, Any] = {}
    for name in kept:
        i = labels.index(name)
        filed = np.sort(opened_ns[type_code == i])
        days = pd.Series(opened[type_code == i]).sort_values(kind="stable")
        out[name] = {"curve": curve(by_type, i), "weekday": [curve(by_weekday, i, d) for d in range(7)],
                     "filed_at_least_days_ago": [int(np.searchsorted(filed, morning_ns - d * DAY_NS, side="right")) for d in range(32)],
                     "on_record_since": None if len(days) < ON_RECORD_FROM else str(days.iloc[ON_RECORD_FROM - 1].date())}
    return {"format": FORMAT, "method": METHOD, "contract": open_screens.VERSION, "counted_to": morning.strftime("%Y-%m-%d %H:%M"), "edges_days": EDGES,
            "ratio": {"less_than_a_day": round(less, 9), "a_day_or_more": round(more, 9)}, "ratio_seen": {"less_than_a_day": seen_less, "a_day_or_more": seen_more},
            "all_types": curve(all_types), "types": out}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

BOSTON = ZoneInfo("America/New_York")


def _boston(moment: datetime) -> datetime:
    """A moment on the Boston clock. One without a time zone is taken as Boston wall-clock time."""
    return moment.replace(tzinfo=BOSTON) if moment.tzinfo is None else moment.astimezone(BOSTON)


class Reading(NamedTuple):
    """Everything the rules and the words need for one request."""

    age: float                    # days from filing to the moment the request is known to be open
    still_open: float             # of the issue type, the share still open at this age
    closed_by_now: float          # of the issue type, the share closed by this age
    stayed_open: float            # earlier requests of the issue type that had stayed open this long
    days_on_record: float         # how long the issue type has been in the City's current system
    week: Optional[float]         # of similar requests still open at this age, the share closed within a week, times the ratio


class OpenMethod:
    """Reads the numbers of ``build`` and gives the screens of the contract."""

    id = METHOD
    validated = False             # nothing here has been checked on requests that did not exist when it was chosen
    label = "Counted from earlier requests of the same kind, filed on the same weekday, that were still open after this long."

    def __init__(self, numbers: Dict[str, Any]):
        if numbers.get("format") != FORMAT or numbers.get("method") != METHOD:
            raise ValueError("these numbers were built for another version of the method")
        if numbers.get("contract") != open_screens.VERSION:
            raise ValueError("these numbers were built for another version of the contract")
        self.edges = [float(e) for e in numbers["edges_days"]]
        self.ratios = numbers["ratio"]
        self.counted_to = numbers["counted_to"]
        self.types = numbers["types"]
        self._all = numbers["all_types"]
        for name, entry in list(self.types.items()) + [("all types", {"curve": self._all, "weekday": []})]:
            for one in [entry["curve"], *entry["weekday"]]:
                self._check(name, one)
        for name, ratio in self.ratios.items():
            if not RATIO_LIMITS[0] <= float(ratio) <= RATIO_LIMITS[1]:
                raise ValueError(f"the ratio for {name} is outside its limits")

    def _check(self, name: str, curve: Dict[str, List[float]]) -> None:
        closed, left = np.asarray(curve["closed"], dtype="float64"), np.asarray(curve["handed_off"], dtype="float64")
        if closed.shape != (len(self.edges),) or left.shape != closed.shape or not (np.isfinite(closed).all() and np.isfinite(left).all()):
            raise ValueError(f"a curve of {name} is incomplete")
        if (np.diff(closed) < -1e-9).any() or (np.diff(left) < -1e-9).any() or closed[0] < 0 or left[0] < 0 or closed[-1] + left[-1] > 1 + 1e-6:
            raise ValueError(f"a curve of {name} is not a share that only grows")

    def has(self, service: str) -> bool:
        """Whether this issue type can get an estimate at all. If not, rule 3 of the contract applies."""
        return service in self.types

    def shares(self, service: str, weekday: Optional[int] = None) -> Dict[str, List[float]]:
        """One curve from filing on: ages in days, and the shares still open, closed and handed off ("left") by each.
        The issue type's own curve, or that of a weekday of filing (0 is Monday). For a caller that reads curves itself."""
        entry = self.types[service]
        one = entry["curve"] if weekday is None else entry["weekday"][weekday]
        return {"edges": [0.0, *self.edges], "open": [1.0, *(1.0 - c - x for c, x in zip(one["closed"], one["handed_off"]))], "closed": [0.0, *one["closed"]],
                "left": [0.0, *one["handed_off"]]}

    def ratio(self, age: float) -> float:
        return float(self.ratios["less_than_a_day" if age < 1.0 else "a_day_or_more"])

    def read(self, service: str, filed_at: datetime, known_open_at: datetime) -> Reading:
        entry, filed, moment = self.types[service], _boston(filed_at), _boston(known_open_at)
        age = (moment.astimezone(timezone.utc) - filed.astimezone(timezone.utc)).total_seconds() / 86400.0       # elapsed time, whatever the clocks did
        if age < 0:
            raise ValueError("the request was filed after the moment it is said to be open")
        closed_by_now, still_open = open_screens.shares_at(self.edges, entry["curve"]["closed"], entry["curve"]["handed_off"], age)
        filed_so_long_ago = float(np.interp(age, np.arange(len(entry["filed_at_least_days_ago"])), entry["filed_at_least_days_ago"]))
        since = entry["on_record_since"]
        on_record = 0.0 if since is None else (moment.replace(tzinfo=None) - datetime.fromisoformat(since)).total_seconds() / 86400.0 - 1.0       # from the end of that day
        day = entry["weekday"][filed.weekday()]
        chance = open_screens.chance_closed_within(self.edges, day["closed"], day["handed_off"], age, open_screens.WEEK)
        if chance is None:                                                   # by this curve nothing is left open at this age
            chance = open_screens.chance_closed_within(self.edges, self._all["closed"], self._all["handed_off"], age, open_screens.WEEK) or 0.0
        return Reading(age, still_open, closed_by_now, filed_so_long_ago * still_open, max(on_record, 0.0), min(max(chance * self.ratio(age), 0.0), 1.0))

    def screen(self, service: str, filed_at: datetime, known_open_at: datetime, **situation: Any) -> Dict[str, Any]:
        """What the contract shows for one request. ``situation`` is passed on to ``open_screens.screen``: ``closed``, ``closed_on``,
        ``out_of_date``, ``reopened``, ``may_compare``, ``estimate_paused``, ``as_of``."""
        if not self.has(service):
            age = (_boston(known_open_at).astimezone(timezone.utc) - _boston(filed_at).astimezone(timezone.utc)).total_seconds() / 86400.0
            return open_screens.screen(age, 1.0, 0.0, 0.0, 0.0, None, **{**situation, "type_has_estimate": False})
        one = self.read(service, filed_at, known_open_at)
        return open_screens.screen(one.age, one.still_open, one.stayed_open, one.days_on_record, one.closed_by_now, one.week, **situation)
