"""O2 disclosure only: memberships and outcomes printed by earlier studies.

No earlier score, raw forecast, headline comparison, peer judgment, uncapped
wording or pause arm is reconstructed. The O2 benchmark never receives these
masks as features or as eligibility criteria.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from b311.features import information_cutoff, support_status, support_table
from b311.target import EVENT_CLASSES
from benchmarks.open_landmarks import maturity_data as source
from .replay import BOSTON, START, require

FIRST = START.normalize()
END = pd.Timestamp("2026-11-02")
AGES = np.asarray([12, 48, 168, 168, 336, 336])
# Public screen sizes and phrases from docs/product/open_landmarks_results.md.
PREVIOUS = {12: (3862, 639, 54, 91, 3078), 48: (1820, 484, 301, 13, 1022), 168: (5234, 1248, 1053, 114, 2819)}
RELEASED = {
    (12, "About 9 in 10"): (1553, 88.9),
    (168, "Very few"): (1041, 1.8),
    (168, "About 1 in 10"): (1200, 11.7),
}
ENDING = " similar requests that were still open this long were closed within the next week."


class EarlierMasks:
    def __init__(self, cases):
        self.n = len(cases)
        self.positions = np.flatnonzero(((cases.opened_at >= FIRST) & (cases.opened_at < END)).to_numpy())
        require(len(self.positions) == 48416, "Prior projection mismatch")
        subset = cases.iloc[self.positions].reset_index(drop=True)
        rng = np.random.Generator(np.random.PCG64(20261224))
        ages = AGES[rng.integers(0, len(AGES), size=len(subset))]
        self.age = np.minimum(ages, 168)
        self.service = subset.service_raw.astype("object").fillna("unknown").to_numpy()
        self.filed = subset.opened_at_utc
        self.known = self.filed + pd.to_timedelta(ages, unit="h")
        self.morning = information_cutoff(self.known.dt.tz_convert(BOSTON).dt.tz_localize(None))
        stop = subset.closed_at_utc.fillna(source.END_UTC)
        self.still = (stop > self.known).to_numpy(dtype=bool)
        self.week = self.still & subset.closure_class.isin(EVENT_CLASSES).to_numpy(dtype=bool) & (
            stop <= self.known + pd.Timedelta(days=7)).to_numpy(dtype=bool)
        self.rule = np.zeros(len(subset), dtype=np.int8)
        self.published = {key: np.zeros(len(subset), bool) for key in RELEASED}

    def mornings(self):
        return self.morning[self.still].unique()

    def observe(self, morning, method):
        active = self.still & (self.morning == morning).to_numpy()
        require(not self.rule[active].any(), "Duplicate prior registration")
        for i in np.flatnonzero(active):
            screen = method.screen(self.service[i], self.filed.iloc[i].to_pydatetime(warn=False),
                                   self.known.iloc[i].to_pydatetime(warn=False))
            # Retain only already published screen categories. Rules 7 and 8
            # were a single released limited-history class.
            rule = screen["rule"]
            require(rule in (3, 6, 7, 8, 9), "Unrecognized prior screen")
            self.rule[i] = 7 if rule == 8 else rule
            if rule == 9:
                for key, mask in self.published.items():
                    if self.age[i] == key[0] and screen["weekly"] == key[1] + ENDING:
                        mask[i] = True

    def masks(self):
        def expand(mask):
            full = np.zeros(self.n, bool)
            full[self.positions] = mask
            return full

        require(np.array_equal(self.rule > 0, self.still), "Incomplete prior registration")
        for age, expected in PREVIOUS.items():
            group = self.age == age
            stages = [group & self.still] + [group & (self.rule == k) for k in (3, 6, 7, 9)]
            require(tuple(int(m.sum()) for m in stages) == expected, "Earlier coverage mismatch")
            # Include the outcome split for each previously scored weekly
            # group and the separately reported unusual long waits.
            for mask in (group, *stages, stages[-1] & self.week):
                yield expand(mask)
            if age == 168:
                yield expand(stages[2] & self.week)
        for key, (n, percent) in RELEASED.items():
            mask = self.published[key]
            require(mask.sum() == n and abs(self.week[mask].mean() * 100 - percent) <= 0.0500001,
                    "Earlier published group mismatch")
            yield expand(mask)
            yield expand(mask & self.week)


def temporal_masks(cases):
    """Prior all-filing and initial support groups, calculated from openings only."""
    opened = cases.opened_at
    active = opened.ge(FIRST).to_numpy()
    morning = information_cutoff(opened)
    service = cases.service_raw.astype("object").fillna("unknown")
    support = support_table(cases, pd.DatetimeIndex(morning.unique()))
    table = support.reindex(pd.MultiIndex.from_arrays([morning, service])).fillna(0)
    prior = support_status(table, 100, 30, month_old_cases=30).to_numpy() == "supported"
    yield active
    for hours in (4, 8, 24, 72, 168, 336, 720):
        mature = active & ((cases.opened_at_utc + pd.Timedelta(hours=hours)) < source.END_UTC).to_numpy()
        yield mature
        yield mature & prior
        if hours == 168:
            folds = ((opened - FIRST) // pd.Timedelta(days=14)).to_numpy()
            for fold in range(8):
                yield mature & prior & (folds == fold)
