"""Disconnected status rehearsal. No HTTP boundary, transport, resident input or model."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Callable, Protocol

from b311.resident_lab.domain import BOSTON, UTC, check_date, date_field

# These cannot be canonical City identifiers. Never broaden this draft's input.
LABELS = ("fiction-A", "fiction-B")
MAX_ATTEMPTS = 24  # One entire invented exercise, across workers and clock boundaries.
MAX_STORE_AGE = 30
MAX_RESPONSE_AGE = 90
DEADLINE = 12


def _require(condition):
    if not condition:
        raise ValueError("Unavailable")


def _utc(second: int) -> datetime:
    _require(type(second) is int and second > 0)
    return datetime.fromtimestamp(second, UTC)


@dataclass(frozen=True, slots=True, repr=False)
class Sample:
    """An invented minimal projection. No untrusted response documents enter this module."""
    label: str
    opened: int
    updated: int | None
    status: str
    public: bool
    blocked: bool
    transferred: bool = False
    reopened: bool = False


@dataclass(frozen=True, slots=True, repr=False)
class Reply:
    code: int
    sample: Sample | None = None
    issued: int | None = None
    age: int = 0
    retry_after: int | None = None  # already interpreted delay in seconds


@dataclass(frozen=True, slots=True)
class Result:
    status: str
    as_of_utc: str | None


UNAVAILABLE = Result("unavailable", None)


@dataclass(frozen=True, slots=True)
class Ledger:
    """Only integer clock ticks and aggregate controls. No automatic bootstrap."""
    last: int
    attempts: tuple[int, ...]
    pending: bool
    paused_until: int
    stopped: bool


@dataclass(frozen=True, slots=True)
class Witness:
    """Trusted store time, independent health heartbeat and committed version watermark."""
    now: int
    verified: int
    version: int


class Store(Protocol):
    def transact(self, update: Callable[[Ledger, Witness], Ledger]) -> Ledger:
        """Run update once under serializable isolation. Return the committed row only."""


def _valid(row, witness, now):
    _require(type(row) is Ledger and type(witness) is Witness)
    _utc(now)
    _utc(witness.now)
    _utc(witness.verified)
    _utc(row.last)
    _require(0 <= witness.now - now <= 2 and 0 <= witness.now - witness.verified <= MAX_STORE_AGE)
    _require(row.last <= witness.now)
    _require(type(row.pending) is bool and type(row.stopped) is bool)
    _require(type(row.paused_until) is int and row.paused_until >= 0)
    ticks = row.attempts
    _require(type(ticks) is tuple and len(ticks) <= MAX_ATTEMPTS)
    _require(type(witness.version) is int and witness.version == 2 * len(ticks) - int(row.pending))
    _require(all(type(t) is int and 0 < t <= row.last for t in ticks))
    for stride, span in ((1, 3), (4, 60), (20, 3600)):
        _require(all(b - a >= span for a, b in zip(ticks, ticks[stride:])))
    if row.pending:
        _require(ticks and ticks[-1] == row.last and row.paused_until <= row.last and not row.stopped)


def _commit(store, now, prior=None, *, pause=0, stop=False):
    """Only this closure crosses the transaction boundary. Never replay inside it."""
    expected = receipt = None

    def edit(row, witness):
        nonlocal expected, receipt
        _require(expected is None)
        _valid(row, witness, now)
        stamp = witness.now
        if prior is None:
            _require(not row.stopped and not row.pending and stamp >= row.paused_until)
            expected = replace(row, last=stamp, attempts=row.attempts + (stamp,), pending=True)
        else:
            _require(row.pending and row == prior)
            expected = replace(row, last=stamp, pending=False, stopped=stop, paused_until=stamp + pause)
        receipt = replace(witness, version=witness.version + 1)
        _valid(expected, receipt, now)
        return expected

    committed = store.transact(edit)
    _valid(committed, receipt, now)
    _require(committed == expected)
    return expected


def _project(reply, label, day, received, finished):
    _require(reply.code == 200 and reply.retry_after is None)
    _utc(reply.issued)
    _require(type(reply.age) is int and 0 <= reply.age <= MAX_RESPONSE_AGE)
    _require(reply.issued <= received)
    observed = min(reply.issued, received - reply.age)
    _require(0 <= finished - observed <= MAX_RESPONSE_AGE)
    item = reply.sample
    _require(type(item) is Sample and item.public is True and item.blocked is False)
    _require(type(item.label) is str and item.label == label)
    actual = _utc(item.opened).astimezone(BOSTON).date()
    check_date(actual, _utc(observed))
    _require(actual == day and item.opened <= observed)
    if item.updated is not None:
        _utc(item.updated)
        _require(item.opened <= item.updated <= observed)
    _require(type(item.transferred) is bool and type(item.reopened) is bool)
    _require(type(item.status) is str and item.status in ("open", "closed", "transferred", "reopened"))
    transferred = item.transferred or item.status == "transferred"
    reopened = item.reopened or item.status == "reopened"
    _require(not (reopened and (transferred or item.status == "closed")))
    status = "transferred" if transferred else "reopened" if reopened else item.status
    return Result(status, _utc(observed).strftime("%Y-%m-%dT%H:%MZ"))


def rehearse(action: dict, reply: Reply, *, store: Store, clock: Callable[[], int]) -> Result:
    """Consume one simulated response only after committing one shared debit.

    The clock supplies UTC seconds. Neither it nor the store comes from the action.
    An unsettled debit blocks further work. Never retry an ambiguous transaction.
    """
    try:
        _require(type(action) is dict and set(action) == {"action", "permission", "label", "filed"})
        _require(type(action["action"]) is str and action["action"] == "check_status")
        _require(action["permission"] is True)
        label = action["label"]
        _require(type(label) is str and label in LABELS)
        start = clock()
        day = date_field(action["filed"], _utc(start))
        debit = _commit(store, start)
        # No transport hook. A real exchange and its authorization are outside this draft.
        _require(type(reply) is Reply and type(reply.code) is int)
        end = clock()
        _require(type(end) is int and end >= start)
        pause = 0
        stop = reply.code in (401, 403, 451)
        if reply.code == 429 or reply.retry_after is not None:
            wait = reply.retry_after
            if wait is None:
                pause = 900
            elif type(wait) is int and 0 <= wait <= 86400:
                pause = max(60, wait)
            else:
                stop = True
        settled = _commit(store, end, debit, pause=pause, stop=stop)
        finished = clock()
        _require(type(finished) is int and settled.last <= finished <= start + DEADLINE)
        return _project(reply, label, day, end, finished)
    except Exception:
        return UNAVAILABLE
