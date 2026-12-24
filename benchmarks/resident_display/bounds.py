"""D2. Quantize only sums of entire protected blocks, with the rest unresolved."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .disclosure import MINIMUM, _refine
from .measure import duration_events, full_duration, prior_memberships
from .reference import require
from .replay import Cases, Shown, DURATION, FREQUENCY, NO_NUMBER


# These totals are already public. They are constraints, never unknown cells
# to be reconstructed. They also permit synthetic checks of the final bands.
ALL, INITIAL, RECENT = 57_721, 45_827, 12_364
RECENT_D, RECENT_F, RECENT_N = 3460, 7945, 959
PHRASES = {2: (2219, 0.19468229), 3: (1224, 0.31290850), 6: (2241, 0.62472111), 7: (765, 0.71764706)}
TRASH = 2985
TRASH_RATES = {"by_stated": 0.49212730, "within_factor_two": 0.51725293, "late_after_three_times": 0.13768844}
FAST, FAST_RATE = 647, 0.48995363
CRITERIA = ("within_factor_two", "late_after_three_times", "by_stated")
# Mutually exclusive choices in the supported population.
# D: always duration. X: duration under six only. F: always frequency.
# G: held back by the restriction. N: no number after the restriction.
CATEGORIES = frozenset("DXFGN")


@dataclass(frozen=True)
class Range:
    lo: int
    hi: int

    def __post_init__(self):
        require(type(self.lo) is type(self.hi) is int and self.lo <= self.hi, "Invalid range")

    def __add__(self, other):
        return Range(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Range(self.lo - other.hi, self.hi - other.lo)

    def count(self, total):
        """All whole counts compatible with a public percentage band."""
        return Range((self.lo * total + 99) // 100, self.hi * total // 100)


def fixed(n):
    return Range(n, n)


def percent(part, total, step=1):
    """Round strictly outward, including at exact lattice boundaries."""
    require(0 <= part.lo <= part.hi and total.lo > 0 and step in (1, 2), "Invalid percentage inputs")
    lo = (100 * part.lo - 1) // (total.hi * step) * step
    hi = (100 * part.hi // (total.lo * step) + 1) * step
    return Range(max(0, lo), min(100, hi))


def safe(part, total):
    return total.lo >= 200 and part.lo >= MINIMUM and total.lo - part.hi >= MINIMUM


def _verify_rate(group, event, n, rate):
    require(int(group.sum()) == n and round(float(event[group].mean()), 8) == rate, "Released D1 group changed")


def prior(cases: Cases, five: Shown, six: Shown):
    """Form only the prior memberships specified by the extension."""
    supported = cases.mature & cases.supported
    recent = cases.recent & cases.allowed
    require(cases.mature.sum() == ALL and supported.sum() == INITIAL and recent.sum() == RECENT
            and tuple(int((recent & (six.mode == k)).sum()) for k in (DURATION, FREQUENCY, NO_NUMBER))
            == (RECENT_D, RECENT_F, RECENT_N), "Released cohort totals changed")

    groups = list(prior_memberships(cases, six))
    complete = full_duration(cases, five)
    trash = complete & (cases.names == "Improper Trash Storage")
    fast = complete & five.under_hour
    groups.extend((trash, fast))
    for key, event in duration_events(cases.closed_hours, five.hours).items():
        _verify_rate(trash, event, TRASH, TRASH_RATES[key])
        groups.append(trash & event)
    _verify_rate(fast, cases.closed_hours < 1, FAST, FAST_RATE)
    groups.append(fast & (cases.closed_hours < 1))
    prior_frequency = np.zeros(len(supported), bool)
    for code, (n, rate) in PHRASES.items():
        group = supported & (five.mode == FREQUENCY) & (five.days == 7) & (five.phrase == code)
        _verify_rate(group, cases.closed_hours <= 168, n, rate)
        groups.extend((group, group & (cases.closed_hours <= 168)))
        prior_frequency |= group
    # Initial support at seven days and recent six-service eligibility
    # are already represented in the input partition.
    return groups, trash | fast, prior_frequency


def make_blocks(n, masks):
    index = np.zeros(n, dtype=np.int64)
    for mask in masks:
        index = _refine(index, mask, existing=True)
    order = np.argsort(index, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(index[order])) + 1)


def split_block(block, decision):
    """Return yes/no children, or None for a completely opaque parent."""
    if len(block) < MINIMUM:
        return None
    flag = decision(block)
    require(isinstance(flag, np.ndarray) and flag.dtype == bool and flag.shape == block.shape, "Invalid block split")
    yes, no = block[flag], block[~flag]
    if any(0 < len(child) < MINIMUM for child in (yes, no)):
        return None
    require(len(yes) + len(no) == len(block), "Invalid split size")
    return yes, no


@dataclass(frozen=True)
class Block:
    rows: np.ndarray
    possible: frozenset[str]
    sealed: bool


def labels(rows, possible, order, decisions):
    """No branch is revisited once a decision on it is sealed."""
    require(possible and possible <= CATEGORIES, "Unknown policy states")
    if len(rows) < MINIMUM:
        yield Block(rows, possible, True)
        return
    for key in order:
        if len(possible) == 1:
            break
        if key not in possible:
            continue
        split = split_block(rows, decisions[key])
        if split is None:
            yield Block(rows, possible, True)
            return
        yes, no = split
        if len(yes):
            yield Block(yes, frozenset((key,)), False)
        if not len(no):
            return
        rows, possible = no, possible - {key}
    require(len(possible) == 1, "Incomplete coverage rules")
    yield Block(rows, possible, False)


def classify(cases, five, six, groups, prior_duration, prior_frequency):
    supported = cases.mature & cases.supported
    recent = cases.recent & cases.allowed
    eligible = cases.allowed
    decisions = {"G": lambda r: ~eligible[r],
                 "D": lambda r: five.mode[r] == DURATION,
                 "X": lambda r: (six.mode[r] == DURATION) & (five.mode[r] == FREQUENCY),
                 "F": lambda r: six.mode[r] == FREQUENCY}
    known_recent = {DURATION: frozenset("DX"), FREQUENCY: frozenset("F"), NO_NUMBER: frozenset("N")}
    for rows in make_blocks(len(supported), groups):
        first = rows[0]
        if not (supported[first] or recent[first]):
            continue
        # These restrictions follow solely from prior cohort definitions.
        possible = known_recent[six.mode[first]] if recent[first] else CATEGORIES
        if prior_duration[first]:
            possible &= frozenset("D")
        if prior_frequency[first]:
            possible &= frozenset("XF")
        order = "X" if recent[first] else "GDXF"
        yield from labels(rows, possible, order, decisions)


def count(blocks, universe, category):
    """Only an outer interval is computed for ambiguous blocks."""
    guaranteed = possible = 0
    for block in blocks:
        if universe[block.rows[0]]:
            if block.possible <= {category}:
                guaranteed += len(block.rows)
            if category in block.possible:
                possible += len(block.rows)
    return Range(guaranteed, possible)


def coverage(blocks, cases):
    supported = cases.mature & cases.supported
    recent = cases.recent & cases.allowed
    raw = {key: count(blocks, supported, key) for key in sorted(CATEGORIES)}
    transfer = count(blocks, recent, "X")
    rows = []
    if all(safe(band, fixed(INITIAL)) for band in raw.values()):
        # Quantize each disjoint primitive once, then expand all ratios
        # from that common box. No second look at actual contributions.
        b = {key: percent(band, fixed(INITIAL)).count(INITIAL) for key, band in raw.items()}
        totals = {"all_mature": fixed(ALL), "initial_support": fixed(INITIAL),
                  "after_restriction": fixed(INITIAL) - b["G"]}
        for pop, total in totals.items():
            for policy in ("five", "six"):
                durations = b["D"] if policy == "five" else b["D"] + b["X"]
                frequencies = b["F"] + b["X"] if policy == "five" else b["F"]
                none = b["N"] if pop == "after_restriction" else b["N"] + b["G"] + fixed(total.lo - INITIAL)
                for kind, part in (("duration", durations), ("frequency", frequencies), ("no_number", none)):
                    rows.append((pop, policy, kind, percent(part, total)))
    if safe(transfer, fixed(RECENT_D)):
        moved = percent(transfer, fixed(RECENT)).count(RECENT)
        for kind, part in (("duration", fixed(RECENT_D) - moved), ("frequency", fixed(RECENT_F) + moved),
                           ("no_number", fixed(RECENT_N))):
            rows.append(("last_28_days_after_restriction", "five", kind, percent(part, fixed(RECENT))))
    return rows


def _outcome(cases, shown, rows, question):
    d = shown.hours[rows]
    if question == "mature":
        return cases.observed_hours[rows] > 3 * d
    return duration_events(cases.closed_hours[rows], d)[question]


def scored_blocks(cases, shown, rows, questions):
    """Retain earlier safe decisions and propagate all remaining possibilities."""
    if not questions:
        yield len(rows), ()
        return
    question, rest = questions[0], questions[1:]
    split = split_block(rows, lambda r: _outcome(cases, shown, r, question))
    if split is None:
        yield len(rows), (None,) * len(questions)
        return
    yes, no = split
    for child, flag in ((yes, True), (no, False)):
        if not len(child) or (question == "mature" and not flag):
            continue
        for size, flags in scored_blocks(cases, shown, child, rest):
            yield size, (flag, *flags)


def duration_bands(blocks, cases, five, six):
    totals = {policy: {criterion: [0, 0, 0] for criterion in CRITERIA} for policy in ("five", "six")}
    supported = cases.mature & cases.supported
    for packet in blocks:
        if not supported[packet.rows[0]] or not packet.possible & {"D", "X"}:
            continue
        policies = ("five", "six") if "D" in packet.possible else ("six",)
        if packet.sealed:
            for policy in policies:
                for counts in totals[policy].values():
                    counts[2] += len(packet.rows)
            continue
        shown = five if "D" in packet.possible else six
        for size, flags in scored_blocks(cases, shown, packet.rows, ("mature", *CRITERIA)):
            for policy in policies:
                for criterion, answer in zip(CRITERIA, flags[1:]):
                    totals[policy][criterion][2 if answer is None else 0 if answer else 1] += size
    rows = []
    for policy, metrics in totals.items():
        for criterion, (yes, no, uncertain) in metrics.items():
            if yes >= MINIMUM and no >= MINIMUM and yes + no >= 200:
                band = percent(Range(yes, yes + uncertain), fixed(yes + no + uncertain), step=2)
                rows.append((policy, criterion, band))
    return rows
