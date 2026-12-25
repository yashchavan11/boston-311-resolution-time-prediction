"""Use legacy-system history alongside new-system data, carefully.

Whether old data helps is an open question that the experiments answer on
identical new-system test cases. This module only makes sure that, if
legacy cases are used, they are used honestly:

Mapping
    A legacy request type enters only if the mapping table gives it a
    new-system service with high or medium confidence. The case then
    carries the new service name.
No transfers as closures
    The shared closure classes already keep transfers, duplicates and
    invalid cases out of the event (see b311.target).
Observation ends when recording became unreliable
    A legacy case is watched only until the earliest of:
    * the training cutoff;
    * the date its service started in the new system (after that, cases
      left in the legacy system were often never closed there);
    * the first month in which its request type stopped having closures
      recorded normally (rule below);
    * the last event in its yearly file.
    Cases opened after that point are left out.
Reliability rule (fixed before looking at any model result)
    For each legacy request type, take the share of cases not closed
    within 60 days of opening, month by month. The baseline is the median
    over 2021-2023. Recording is called unreliable from the first of three
    consecutive months, from January 2024 on, in which the share exceeds
    both twice the baseline and the baseline plus 10 points. Months with
    fewer than 30 cases are skipped.
Separate state
    State features of a legacy case are computed from legacy data, those
    of a new-system case from new-system data, because that is all the
    live service will have. A flag tells the model which system a row
    came from; live requests always carry the new-system value.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.features import build_features, build_state, daily_cutoffs
from b311.target import outcome_frame

MAPPINGS_DIR = Path(__file__).resolve().parent / "mappings"
LEGACY_FLAG = "from_legacy_system"


def service_start_dates(new_cases: pd.DataFrame, visible_until: pd.Timestamp) -> Dict[str, pd.Timestamp]:
    """Monday of the first week with 10 or more new-system cases, per service, as visible at a moment."""
    seen = new_cases[new_cases["opened_at"] < visible_until]
    starts: Dict[str, pd.Timestamp] = {}
    for service, group in seen.groupby(seen["service_raw"].astype("object")):
        weekly = group.set_index("opened_at").resample("W-SUN")["case_id"].size()
        steady = weekly[weekly >= 10]
        if len(steady):
            starts[service] = max(steady.index[0] - pd.Timedelta(days=6), group["opened_at"].min().normalize())
    return starts


def unreliable_from(legacy: pd.DataFrame, min_cases: int = 30) -> Dict[str, pd.Timestamp]:
    """First month from which a legacy request type's closures stop being recorded normally."""
    frame = legacy[legacy["opened_at"] >= "2021-01-01"]
    days = (frame["closed_at"] - frame["opened_at"]).dt.total_seconds() / 86400.0
    not_closed = ~(frame["is_closed"].astype(bool) & (days <= 60))
    table = pd.DataFrame({"type": frame["service_raw"].astype("object").to_numpy(),
                          "month": frame["opened_at"].dt.to_period("M").to_numpy(), "not_closed": not_closed.to_numpy()})
    monthly = table.groupby(["type", "month"]).agg(n=("not_closed", "size"), share=("not_closed", "mean")).reset_index()
    monthly = monthly[monthly["n"] >= min_cases]
    out: Dict[str, pd.Timestamp] = {}
    for name, group in monthly.groupby("type"):
        group = group.set_index("month").sort_index()
        base = group.loc[(group.index >= pd.Period("2021-01")) & (group.index <= pd.Period("2023-12")), "share"]
        if len(base) < 6:
            continue
        baseline = float(base.median())
        threshold = max(2 * baseline, baseline + 0.10)
        recent = group[group.index >= pd.Period("2024-01")]
        over = (recent["share"] > threshold).to_numpy()
        for i in range(len(over) - 2):
            if over[i] and over[i + 1] and over[i + 2]:
                out[name] = recent.index[i].start_time
                break
    return out


@dataclass
class LegacyHistory:
    """Mapped legacy cases with their features and the point up to which each can be trusted."""

    cases: pd.DataFrame          # mapped legacy cases (service_raw holds the new service name)
    features: pd.DataFrame       # same columns as new-system features, plus the legacy flag
    trusted_until: pd.Series     # per case: recording was reliable up to here (before any training cutoff)
    excluded: Dict[str, int]


def prepare_legacy(cases: pd.DataFrame, new_cases: pd.DataFrame, development_end: pd.Timestamp,
                   start: str = "2023-01-01", confidences: Sequence[str] = ("high", "medium")) -> LegacyHistory:
    mapping = pd.read_csv(MAPPINGS_DIR / "service_legacy_to_new.csv", dtype=str, keep_default_na=False)
    mapping = mapping[mapping["confidence"].isin(list(confidences))]
    lookup = dict(zip(mapping["legacy_type"], mapping["new_service"]))

    legacy_all = as_of(cases[cases["source_system"] == "legacy"], development_end)
    broken = unreliable_from(legacy_all)
    starts = service_start_dates(new_cases, development_end)

    legacy = legacy_all[legacy_all["opened_at"] >= pd.Timestamp(start) - pd.Timedelta(days=120)].copy()
    legacy_type = legacy["service_raw"].astype("object")
    mapped = legacy_type.map(lookup)
    excluded = {"no_mapping": int(mapped.isna().sum())}
    legacy = legacy[mapped.notna().to_numpy()].copy()
    legacy_type = legacy_type[mapped.notna().to_numpy()]
    legacy["service_raw"] = mapped[mapped.notna()].to_numpy()

    # Each of the three can be entirely missing (no service started yet, no type flagged). A column of
    # missing values is not a column of dates until it is made one, and the row-wise minimum needs dates.
    migration = pd.to_datetime(legacy["service_raw"].map(starts))
    unreliable = pd.to_datetime(legacy_type.map(broken))
    file_end = pd.to_datetime(legacy["file_last_event_at"])
    trusted = pd.concat([migration, unreliable, file_end], axis=1).min(axis=1)

    # State is computed from every mapped legacy case (arrivals count whatever happened later).
    legacy = legacy.reset_index(drop=True); trusted = trusted.reset_index(drop=True)
    cutoffs = daily_cutoffs(legacy["opened_at"].min(), development_end)
    state = build_state(legacy, cutoffs, valid_until=development_end)
    requests = pd.DataFrame({"service": legacy["service_raw"].astype("object"), "neighborhood": legacy["neighborhood"].astype("object"),
                             "opened_at": legacy["opened_at"]})
    features = build_features(requests, state)
    features[LEGACY_FLAG] = 1.0

    keep = (legacy["opened_at"] >= pd.Timestamp(start)) & (legacy["opened_at"] < trusted)
    excluded["opened_after_recording_became_unreliable_or_before_start"] = int((~keep).sum())
    return LegacyHistory(legacy[keep.to_numpy()].reset_index(drop=True), features[keep.to_numpy()].reset_index(drop=True),
                         trusted[keep.to_numpy()].reset_index(drop=True), excluded)


def legacy_training_rows(history: LegacyHistory, train_cutoff: pd.Timestamp, window_days: Optional[int] = None):
    """Legacy rows and their outcomes as they could be known at a training cutoff."""
    opened = history.cases["opened_at"]
    mask = opened < train_cutoff
    if window_days is not None:
        mask &= opened >= train_cutoff - pd.Timedelta(days=window_days)
    then = as_of(history.cases[mask], train_cutoff)
    watch_until = history.trusted_until[mask.to_numpy()].clip(upper=train_cutoff)
    watch_until.index = then.index
    # outcome_frame applies the per-case cutoff itself: a closure recorded at or
    # after the point up to which a case can be trusted is not counted.
    outcomes = outcome_frame(then, watch_until).reset_index(drop=True)
    return history.features[mask.to_numpy()].reset_index(drop=True), outcomes
