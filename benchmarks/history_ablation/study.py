"""Shared code of the historical-data ablation study.

The question
------------
The release configuration trains its trees on new-system cases plus mapped
legacy cases opened since January 2023. That is 568,271 of the 3,494,678
legacy cases in the development snapshot. Are the other 2.9 million holding
predictive information that is being left unused?

What this module holds
----------------------
* read-only access to the development data, cut at the start of the
  reserved period before anything else sees it;
* the accounting of which legacy records can be used, and the first reason
  each of the others cannot;
* two recording checks for the years the existing reliability rule does
  not look at (it compares 2024 onwards with a 2021-2023 baseline);
* the selection of legacy training rows for a history window, with every
  outcome as it could be known at the training date;
* priors and seasonal patterns taken from the older years only;
* a memory-lean way of fitting the release model's trees on a few million
  cases, checked against the release code on identical inputs.

The safeguards of ``b311.pooled`` are used as they are: the mapping table,
the hand-off rule (a transfer is never a closure), the point up to which a
legacy case can be trusted, and the exclusive cutoff of ``b311.asof``.

Nothing here reads a case opened on or after the start of the reserved
period, or a closure recorded on or after it. ``assert_development_only``
stops the run if such a row is ever found in a table.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b311.asof import as_of
from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START, HORIZON_DAYS
from b311.dataset import build_cases, build_id
from b311.features import CATEGORICAL_FEATURES, feature_names
from b311.holdout import HoldoutLocked
from b311.models import DEFAULT_GBM, OTHER, HazardGBM
from b311.pooled import LEGACY_FLAG, MAPPINGS_DIR, LegacyHistory, prepare_legacy, service_start_dates, unreliable_from
from b311.snapshot import SnapshotStore
from b311.target import CLOSED, outcome_frame, person_periods

STUDY = "history_ablation"
REPORTS = ROOT / "reports" / STUDY
OUTPUTS = ROOT / "outputs" / STUDY            # per-case forecasts and caches: outside Git

EARLIEST = pd.Timestamp("2011-01-01")         # the legacy files start in July 2011
RELEASE_START = pd.Timestamp("2023-01-01")    # the window of the release configuration (default of b311.pooled.prepare_legacy)
FIRST_TRAINING_CUTOFF = pd.Timestamp("2026-08-03")   # the earliest fold; fixed tables are built as of this date so that every fold may use them

# ---------------------------------------------------------------------------
# Recording checks for the years before 2023
# ---------------------------------------------------------------------------
# The existing rule (b311.pooled.unreliable_from) asks one question: from
# 2024 on, did a request type stop having closures recorded? It takes
# 2021-2023 as normal. It says nothing about earlier years. Two things were
# different then, and both change what "closed" means in the data.
#
# Unreadable closure kind
#     The kind of a legacy closure (resolved, noted, duplicate, invalid,
#     ...) is read from the fixed opening of the closure note. Where the
#     note does not follow a known layout the kind is "unclassified", and an
#     unclassified closure counts as the event. For Inspectional Services
#     request types 85% to 100% of closures before 2021 are unclassified, so
#     their duplicates and invalid cases cannot be told from real closures.
# Instant closures
#     A case closed within a minute of being opened was not waited on by
#     anyone: a crew logged work it had already done. From 2021 on this is
#     under 1% of mapped legacy cases and 0.2% of new-system cases. For
#     pothole requests it was 14% to 34% of every year from 2014 to 2020.
#
# A request type's cases from one calendar year are left out of "reliable
# history" when either share is above the limit in that year. A year with
# too few cases to judge is judged together with the type's other years of
# the same recording era, and passes when even that is too little to judge.
# The limits were set from these recording shares alone, before any model
# was fitted on the older years.
MAX_UNREADABLE_SHARE = 0.10
MAX_INSTANT_SHARE = 0.10
INSTANT_SECONDS = 60.0
RECORDING_MIN_CASES = 100         # a type-year with at least this many cases is judged on its own
RECORDING_MIN_POOLED = 30         # below this even the pooled era is too small to judge: the cases stay in
RECORDING_ERAS = ((2011, 2014), (2015, 2020), (2021, 2022))   # before timestamped closure notes; before the 2021 change in closure notes; after

REASONS = {
    "eligible": "usable under the existing safeguards",
    "no_counterpart": "request type has no new-system service in the mapping table",
    "low_confidence_match": "request type is matched to a new-system service with low confidence only",
    "after_migration": "opened on or after the day its service started in the new system",
    "after_recording_broke": "opened on or after the month closures stopped being recorded normally for its request type",
    "after_file_end": "opened after the last event of its yearly file",
}


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

def data_root() -> Path:
    """The folder that holds ``snapshots/`` and ``normalized/``.

    The raw snapshots are large, immutable and kept outside Git, so a
    second working copy of the repository does not have its own. The
    order of search is: ``B311_DATA_ROOT``, this working copy, the main
    working copy of the same repository.
    """
    candidates: List[Path] = []
    if os.environ.get("B311_DATA_ROOT"):
        candidates.append(Path(os.environ["B311_DATA_ROOT"]))
    candidates.append(ROOT / "data")
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        candidates.append(Path(common).parent / "data")
    except Exception:
        pass
    for candidate in candidates:
        if (candidate / "snapshots").is_dir():
            return candidate
    raise FileNotFoundError("no data folder with snapshots was found; set B311_DATA_ROOT to the folder that holds snapshots/")


def assert_development_only(frame: pd.DataFrame, what: str = "a table") -> None:
    """Stop if a table holds anything from the reserved period: a case opened in it or a closure recorded in it."""
    opened_late = int((frame["opened_at"] >= FINAL_HOLDOUT_START).sum())
    closed_late = int((frame["closed_at"] >= FINAL_HOLDOUT_START).sum()) if "closed_at" in frame.columns else 0
    if opened_late or closed_late:
        raise HoldoutLocked(f"{what} holds {opened_late} cases opened and {closed_late} closures recorded on or after {FINAL_HOLDOUT_START:%d %b %Y}, "
                            "the period reserved for the final evaluation. This study works on development data only.")


@dataclass
class Development:
    """Both systems as they stood at the start of the reserved period. Nothing later is kept in memory."""

    cases: pd.DataFrame
    inconsistent_dates: pd.Series      # per row of ``cases``: the published record has a close time before its open time
    build: Dict
    manifest: Dict


def load_development() -> Development:
    """Read the pinned development snapshot and cut it at the start of the reserved period.

    The cached normalised table is read where it lies and never rewritten.
    If it is missing, it is rebuilt from the raw snapshot into this study's
    own output folder, not into a data folder the study does not own.
    """
    root = data_root()
    store = SnapshotStore(root / "snapshots")
    manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    out_root = root / "normalized"
    if not (out_root / build_id(manifest) / "cases.parquet").exists():
        out_root = OUTPUTS / "normalized"
    cases, build = build_cases(store, DEVELOPMENT_SNAPSHOT, out_root=out_root, log=lambda _m: None)
    flagged = cases["date_problem"].astype(str) == "closed_before_opened"
    view = as_of(cases, FINAL_HOLDOUT_START)
    bad = flagged.reindex(view.index).reset_index(drop=True)
    view = view.reset_index(drop=True)
    assert_development_only(view, "the development table")
    return Development(view, bad, build, manifest)


# ---------------------------------------------------------------------------
# Which legacy records can be used, and why not
# ---------------------------------------------------------------------------

def account_legacy(legacy: pd.DataFrame, new_cases: pd.DataFrame, development_end: pd.Timestamp = FINAL_HOLDOUT_START) -> pd.DataFrame:
    """For every legacy case: its mapped service, the point up to which it can be trusted, and the first reason it cannot be used.

    The rules are those of ``b311.pooled.prepare_legacy`` and nothing
    else. A test checks that the cases this function calls eligible from
    2023 on are exactly the cases that function returns.

    ``legacy`` and ``new_cases`` must already be as-of views at ``development_end``.
    """
    mapping = pd.read_csv(MAPPINGS_DIR / "service_legacy_to_new.csv", dtype=str, keep_default_na=False)
    confidence = dict(zip(mapping["legacy_type"], mapping["confidence"]))
    usable = mapping[mapping["confidence"].isin(["high", "medium"])]
    lookup = dict(zip(usable["legacy_type"], usable["new_service"]))
    broken = unreliable_from(legacy)
    starts = service_start_dates(new_cases, development_end)

    legacy_type = legacy["service_raw"].astype("object")
    service = legacy_type.map(lookup)
    limits = pd.DataFrame({"after_migration": service.map(starts), "after_recording_broke": legacy_type.map(broken),
                           "after_file_end": legacy["file_last_event_at"]}, index=legacy.index)
    for column in limits.columns:
        limits[column] = pd.to_datetime(limits[column])
    trusted = limits.min(axis=1)
    binding = limits.idxmin(axis=1)
    opened = legacy["opened_at"]
    level = legacy_type.map(confidence)

    reason = pd.Series("eligible", index=legacy.index, dtype="object")
    late = opened >= trusted
    reason[late] = binding[late]
    reason[level == "low"] = "low_confidence_match"
    reason[level.isna()] = "no_counterpart"
    return pd.DataFrame({"case_key": legacy["case_key"].astype("object"), "year": opened.dt.year.astype(int), "opened_at": opened,
                         "legacy_type": legacy_type, "service": service, "trusted_until": trusted, "reason": reason}, index=legacy.index)


def _era_of(year: np.ndarray) -> np.ndarray:
    era = np.full(len(year), -1, dtype=int)
    for i, (first, last) in enumerate(RECORDING_ERAS):
        era[(year >= first) & (year <= last)] = i
    return era


def recording_checks(legacy_then: pd.DataFrame, account: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Judge every (request type, year) before 2023 on how its closures were recorded.

    ``legacy_then`` is the legacy table as visible at the first training
    date, so that a closure recorded later cannot change a verdict that
    every fold relies on. Only cases the existing safeguards accept are
    judged, since the others are out whatever the verdict.

    Returns the table of verdicts and, for every row of ``account``, whether
    its type-year passes. Rows from 2023 on, and rows the existing
    safeguards already leave out, are returned as passing: they are not
    this check's business.
    """
    usable = (account["reason"] == "eligible") & (account["opened_at"] < RELEASE_START)
    rows = account.index[usable]
    then = legacy_then.loc[rows]
    closed = then["is_closed"].astype(bool).to_numpy()
    seconds = (then["closed_at_utc"] - then["opened_at_utc"]).dt.total_seconds().to_numpy()
    frame = pd.DataFrame({
        "legacy_type": account.loc[rows, "legacy_type"].to_numpy(), "year": account.loc[rows, "year"].to_numpy(),
        "cases": 1, "closures": closed.astype(int),
        "unreadable": (closed & (then["closure_class"].astype(str).to_numpy() == "unclassified")).astype(int),
        "instant": (closed & (seconds <= INSTANT_SECONDS)).astype(int),
    })
    table = frame.groupby(["legacy_type", "year"], sort=True)[["cases", "closures", "unreadable", "instant"]].sum().reset_index()
    table["era"] = _era_of(table["year"].to_numpy())
    pooled = table.groupby(["legacy_type", "era"])[["cases", "closures", "unreadable", "instant"]].transform("sum")
    own = table["cases"] >= RECORDING_MIN_CASES
    era_ok = ~own & (pooled["cases"] >= RECORDING_MIN_POOLED)
    table["judged_on"] = np.where(own, "its own year", np.where(era_ok, "its recording era", "too few cases to judge"))
    counts = ["cases", "closures", "unreadable", "instant"]
    basis = pd.DataFrame(np.where(own.to_numpy()[:, None], table[counts].to_numpy(), pooled[counts].to_numpy()), columns=counts, index=table.index)
    table["unreadable_share"] = basis["unreadable"] / basis["closures"].clip(lower=1)
    table["instant_share"] = basis["instant"] / basis["cases"].clip(lower=1)
    judged = own | era_ok
    # The kind of closure can only be judged where there are closures to read.
    table["fails_unreadable"] = judged & (basis["closures"] >= RECORDING_MIN_POOLED) & (table["unreadable_share"] > MAX_UNREADABLE_SHARE)
    table["fails_instant"] = judged & (table["instant_share"] > MAX_INSTANT_SHARE)
    table["passes"] = ~(table["fails_unreadable"] | table["fails_instant"])

    verdict = dict(zip(zip(table["legacy_type"], table["year"]), table["passes"]))
    keys = list(zip(account.loc[rows, "legacy_type"], account.loc[rows, "year"]))
    passes = pd.Series(True, index=account.index)
    if len(rows):
        passes.loc[rows] = np.array([verdict[k] for k in keys], dtype=bool)
    return table, passes


def eligibility_by_year(account: pd.DataFrame, inconsistent_dates: pd.Series, passes: pd.Series) -> pd.DataFrame:
    """Counts by opening year: every reason for leaving a record out, and what is left."""
    table = pd.crosstab(account["year"], account["reason"]).reindex(columns=list(REASONS), fill_value=0)
    table.insert(0, "legacy_cases", account.groupby("year").size())
    eligible = account["reason"] == "eligible"
    older = account["opened_at"] < RELEASE_START
    bad = eligible & older & inconsistent_dates.reindex(account.index).fillna(False).astype(bool)
    failed = eligible & older & ~bad & ~passes
    table["eligible_but_inconsistent_dates"] = bad.groupby(account["year"]).sum().astype(int)
    table["eligible_but_fails_recording_check"] = failed.groupby(account["year"]).sum().astype(int)
    table["reliable"] = (eligible & ~bad & ~failed).groupby(account["year"]).sum().astype(int)
    table["share_eligible_pct"] = (100.0 * table["eligible"] / table["legacy_cases"]).round(1)
    table["share_reliable_pct"] = (100.0 * table["reliable"] / table["legacy_cases"]).round(1)
    return table.reset_index()


# ---------------------------------------------------------------------------
# Legacy history prepared once, for every window
# ---------------------------------------------------------------------------

SLIM_COLUMNS = ["case_key", "source_system", "opened_at", "opened_at_utc", "closed_at", "closed_at_utc", "is_closed", "closure_class",
                "service_raw", "neighborhood", "file_last_event_at"]


@dataclass
class LegacyFull:
    """Every mapped legacy case the existing safeguards accept, back to 2011.

    ``history.features`` uses the state of the legacy system counted over
    the whole history, so a case has the same inputs whatever window it is
    used in. The only thing a window changes is which rows are trained on.
    ``release_features`` holds, for the cases from 2023 on, the inputs
    exactly as the release configuration computes them (state counted from
    September 2022 only), so that configuration can be re-run unchanged.
    """

    history: LegacyHistory
    meta: pd.DataFrame                       # aligned with history.cases: legacy_type, year, inconsistent_dates, passes_recording_checks
    release_features: Optional[pd.DataFrame] = None
    release_rows: Optional[np.ndarray] = None   # positions in history.cases of the cases release_features describes


def prepare_legacy_full(dev: Development, new_cases: pd.DataFrame, with_release_state: bool = True, log=print) -> Tuple[LegacyFull, pd.DataFrame, pd.DataFrame]:
    """Build the legacy history for all windows. Returns it with the per-case account and the table of recording verdicts."""
    legacy = dev.cases[dev.cases["source_system"] == "legacy"]
    account = account_legacy(legacy, new_cases)
    verdicts, passes = recording_checks(as_of(legacy, FIRST_TRAINING_CUTOFF), account)
    started = time.time()
    history = prepare_legacy(dev.cases, new_cases, FINAL_HOLDOUT_START, start=str(EARLIEST.date()))
    log(f"  legacy history from {EARLIEST.year}: {len(history.cases):,} cases prepared in {time.time() - started:.0f}s")
    keys = history.cases["case_key"].astype("object")
    by_key = account.set_index("case_key")
    if not (by_key.loc[keys, "reason"] == "eligible").all() or len(keys) != int((account["reason"] == "eligible").sum()):
        raise AssertionError("the account of eligible legacy cases does not match b311.pooled.prepare_legacy")
    bad = pd.Series(dev.inconsistent_dates.reindex(legacy.index).to_numpy(), index=account["case_key"].to_numpy())
    meta = pd.DataFrame({
        "legacy_type": by_key.loc[keys, "legacy_type"].to_numpy(), "year": by_key.loc[keys, "year"].to_numpy(),
        "inconsistent_dates": bad.loc[keys].fillna(False).to_numpy(dtype=bool),
        "passes_recording_checks": pd.Series(passes.to_numpy(), index=account["case_key"].to_numpy()).loc[keys].to_numpy(dtype=bool),
    })
    slim = LegacyHistory(history.cases[SLIM_COLUMNS].reset_index(drop=True), history.features.reset_index(drop=True),
                         history.trusted_until.reset_index(drop=True), history.excluded)
    full = LegacyFull(slim, meta)
    if with_release_state:
        release = prepare_legacy(dev.cases, new_cases, FINAL_HOLDOUT_START)
        positions = np.flatnonzero((slim.cases["opened_at"] >= RELEASE_START).to_numpy())
        if list(release.cases["case_key"].astype("object")) != list(slim.cases["case_key"].astype("object").iloc[positions]):
            raise AssertionError("the cases from 2023 on differ between the full history and the release configuration")
        full.release_features = release.features.reset_index(drop=True)
        full.release_rows = positions
    assert_development_only(slim.cases, "the legacy history")
    return full, account, verdicts


def legacy_rows(full: LegacyFull, train_cutoff: pd.Timestamp, start: pd.Timestamp = RELEASE_START, reliable_only: bool = False,
                end: Optional[pd.Timestamp] = None) -> Tuple[np.ndarray, pd.DataFrame]:
    """Legacy training rows of one history window, with outcomes as they could be known at a training date.

    Returns the positions of the rows in ``full.history`` and their
    outcomes. It is ``b311.pooled.legacy_training_rows`` with a fixed start
    date in place of a trailing number of days, and two additions for the
    years before 2023, which the release configuration never reads:

    * a record whose published close time is earlier than its open time
      is left out (the adapter treats it as never closed, which is wrong
      in a way that cannot be repaired);
    * with ``reliable_only``, a request type's cases from a year that
      fails a recording check are left out.

    ``end`` keeps only cases opened before it (used to take the older years alone).
    """
    cases = full.history.cases
    opened = cases["opened_at"]
    mask = np.array((opened < train_cutoff) & (opened >= start), dtype=bool)      # a fresh array: pandas hands out read-only views
    if end is not None:
        mask &= (opened < end).to_numpy()
    older = (opened < RELEASE_START).to_numpy()
    mask &= ~(older & full.meta["inconsistent_dates"].to_numpy())
    if reliable_only:
        mask &= ~(older & ~full.meta["passes_recording_checks"].to_numpy())
    then = as_of(cases[mask], train_cutoff)
    if len(then) != int(mask.sum()):
        raise AssertionError("the as-of view dropped a case that was opened before the training date")
    watch_until = full.history.trusted_until[mask].clip(upper=train_cutoff)
    watch_until.index = then.index
    # outcome_frame applies the per-case cutoff itself: a closure recorded at or after
    # the point up to which a case can be trusted is not counted.
    outcomes = outcome_frame(then, watch_until).reset_index(drop=True)
    return np.flatnonzero(mask), outcomes


def age_weights(opened: pd.Series, cutoff: pd.Timestamp, half_life_days: float) -> np.ndarray:
    """Weight of each case: 1 for a case opened at the training date, one half for each half-life of age."""
    age = (cutoff - opened).dt.total_seconds().to_numpy() / 86400.0
    return np.power(0.5, np.clip(age, 0.0, None) / float(half_life_days))


# ---------------------------------------------------------------------------
# Priors and seasonal patterns from the older years only
# ---------------------------------------------------------------------------

PRIOR_HORIZONS = HORIZON_DAYS
SEASON_HORIZONS = (1, 7, 30)
PRIOR_SHRINKAGE = 20.0       # a service's long-run share is pulled toward the all-services share as if 20 typical cases were added
SEASON_SHRINKAGE = 50.0      # a month's share is pulled toward what the service's own years would predict, as if 50 such cases were added


def prior_feature_names() -> List[str]:
    return ([f"old_rate_{int(h)}d" for h in PRIOR_HORIZONS] + ["old_log_cases"]
            + [f"old_season_{int(h)}d" for h in SEASON_HORIZONS] + ["old_season_volume"])


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-3, 1.0 - 1e-3)
    return np.log(p / (1.0 - p))


def older_block_tables(services: np.ndarray, opened: pd.Series, outcomes: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Long-run closing shares per service, and how each calendar month differs from a service's own year.

    Inputs are the cases of the older years (before 2023) with outcomes
    that are all long settled. Two tables come back.

    Per service
        ``old_rate_{h}d``: share closed within h days, pulled toward the
        all-services share. ``old_log_cases``: log10 of the number of
        cases behind it, so a model can tell a share built on 30 cases
        from one built on 30,000.
    Per service and calendar month
        ``old_season_{h}d``: how much more or less likely closure within
        h days was in that month than the same service's whole year would
        predict, on the log-odds scale. Each year is compared with itself,
        so a service that got slower over a decade does not show up as a
        seasonal pattern. Zero means no seasonal difference.
        ``old_season_volume``: the month's share of the service's yearly
        requests, times 12. One is an average month.
    """
    time_days = outcomes["time_days"].to_numpy(dtype="float64")
    closed = outcomes["state"].to_numpy() == CLOSED
    frame = pd.DataFrame({"service": np.asarray(services, dtype=object), "year": opened.dt.year.to_numpy(), "month": opened.dt.month.to_numpy(), "n": 1.0})
    for h in PRIOR_HORIZONS:
        frame[f"k{int(h)}"] = (closed & (time_days <= h)).astype("float64")
    k_columns = [f"k{int(h)}" for h in PRIOR_HORIZONS]

    per_service = frame.groupby("service")[["n"] + k_columns].sum()
    overall = frame[["n"] + k_columns].sum()
    by_service = pd.DataFrame(index=per_service.index)
    for h in PRIOR_HORIZONS:
        prior = overall[f"k{int(h)}"] / overall["n"]
        by_service[f"old_rate_{int(h)}d"] = (per_service[f"k{int(h)}"] + PRIOR_SHRINKAGE * prior) / (per_service["n"] + PRIOR_SHRINKAGE)
    by_service["old_log_cases"] = np.log10(1.0 + per_service["n"])

    # Each year is compared with itself: what a month "should" have closed is that year's own share times the month's cases.
    yearly = frame.groupby(["service", "year"])[["n"] + k_columns].sum()
    monthly = frame.groupby(["service", "year", "month"])[["n"] + k_columns].sum().reset_index()
    year_rate = yearly[k_columns].div(yearly["n"], axis=0)
    e_columns = [f"e{int(h)}" for h in PRIOR_HORIZONS]
    monthly[e_columns] = year_rate.reindex(pd.MultiIndex.from_frame(monthly[["service", "year"]])).to_numpy() * monthly[["n"]].to_numpy()
    grid = pd.MultiIndex.from_product([per_service.index, range(1, 13)], names=["service", "month"])
    sums = monthly.groupby(["service", "month"])[["n"] + k_columns + e_columns].sum().reindex(grid, fill_value=0.0)
    n = sums["n"].to_numpy()
    by_month = pd.DataFrame(index=grid)
    for h in SEASON_HORIZONS:
        observed = sums[f"k{int(h)}"].to_numpy(); expect = sums[f"e{int(h)}"].to_numpy()
        base = expect / np.maximum(n, 1e-12)
        shrunk = (observed + SEASON_SHRINKAGE * base) / (n + SEASON_SHRINKAGE)
        # A month the older years never saw for this service has no known difference: zero.
        by_month[f"old_season_{int(h)}d"] = np.where(n > 0, _logit(shrunk) - _logit(base), 0.0)
    total = per_service["n"].reindex(grid.get_level_values("service")).to_numpy()
    by_month["old_season_volume"] = 12.0 * (n + 1.0) / (total + 12.0)
    return by_service, by_month


def prior_features(services: np.ndarray, opened: pd.Series, by_service: pd.DataFrame, by_month: pd.DataFrame) -> pd.DataFrame:
    """Look the older-years tables up for requests. A service the older years never saw gets missing values in every column."""
    services = pd.Series(np.asarray(services, dtype=object))
    months = pd.Series(pd.to_datetime(opened).dt.month.to_numpy())
    first = by_service.reindex(services).reset_index(drop=True)
    second = by_month.reindex(pd.MultiIndex.from_arrays([services, months])).reset_index(drop=True)
    return pd.concat([first, second], axis=1)[prior_feature_names()]


def service_calendar(full: "LegacyFull", first: str = "2015-01-01", last: str = "2023-01-01") -> pd.DataFrame:
    """How each mapped service's legacy requests spread over the calendar, from opening dates alone.

    ``busiest_three_months_share``: the largest share of a year's requests
    that falls in three consecutive calendar months (0.25 would be no
    seasonality at all). ``december_to_march_share``: the share opened in
    the four winter months (0.33 would be no seasonality).
    """
    opened = full.history.cases["opened_at"]
    mask = ((opened >= first) & (opened < last)).to_numpy()
    frame = pd.DataFrame({"service": full.history.features["service"].astype("object").to_numpy()[mask], "month": opened.dt.month.to_numpy()[mask]})
    table = frame.groupby(["service", "month"]).size().unstack("month").reindex(columns=range(1, 13)).fillna(0.0)
    share = table.div(table.sum(axis=1), axis=0).to_numpy()
    wrapped = np.concatenate([share, share[:, :2]], axis=1)
    three = np.stack([wrapped[:, j:j + 3].sum(axis=1) for j in range(12)], axis=1)
    return pd.DataFrame({"service": table.index.to_numpy(), "legacy_cases_2015_2022": table.sum(axis=1).to_numpy().astype(int),
                         "busiest_three_months_share": three.max(axis=1), "busiest_three_months_start": three.argmax(axis=1) + 1,
                         "december_to_march_share": share[:, [11, 0, 1, 2]].sum(axis=1)}).sort_values("busiest_three_months_share", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Fitting the release model's trees on several million cases
# ---------------------------------------------------------------------------
# b311.models.HazardGBM builds its training table as a pandas frame with one
# row per case and interval, and LightGBM then copies that frame into an
# array. For the release window (0.6 million cases, 4.2 million rows) that
# peaks at 6.6 GB. For 2.1 million cases it would be about 20 GB on a 31 GB
# machine shared with the main build. ``fit_trees`` builds the same table
# once, as one array, and hands it to LightGBM without a copy: 4.9 GB for
# the release window.
#
# Same rows in the same order, same category codes, same numbers, same
# settings. benchmarks/history_ablation/check_fit.py compares the two on a
# real fold (identical forecasts), and tests/test_history_ablation.py on
# small data.
#
# Why 8-byte numbers and not 4-byte ones, which would halve the memory
# again: measured on the first fold, 4-byte inputs move 38% of the 7-day
# forecasts by more than a point. Nothing is wrong with either model. A
# share such as 0.8437 rounds differently, a bin boundary moves by a hair,
# a few rows change side and four hundred rounds of boosting amplify it,
# much as a different random seed would. The study keeps 8-byte numbers so
# that its release-window model is the release model, not a cousin of it.
#
# Two settings are added: ``deterministic`` and ``force_row_wise``. Left
# alone, LightGBM picks its histogram method by a speed test at start-up,
# and the pick can change with the load on the machine. Measured on the
# same fold, every combination of method, thread count and setting gave
# identical forecasts, so the settings change no number here. They are a
# guarantee instead of an observation, and row-wise was as fast as the
# automatic choice (58 against 57 seconds on 16 threads).

STUDY_SETTINGS = dict(deterministic=True, force_row_wise=True)
BUILD_LOCK = OUTPUTS / "table_build.lock"


class build_lock:
    """Let one process at a time build a training table.

    The table is the moment of peak memory (several GB for a few seconds).
    Two fits may train side by side, but must not build side by side. The
    lock is a folder: creating a folder either succeeds or fails, on every
    file system, with nothing in between.
    """

    def __init__(self, path: Path = BUILD_LOCK, stale_after_seconds: float = 1800.0, poll_seconds: float = 2.0):
        self.path, self.stale_after, self.poll = Path(path), stale_after_seconds, poll_seconds

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                self.path.mkdir()
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_after:
                        self.path.rmdir()         # left behind by a process that died while building
                        continue
                except OSError:
                    pass
                time.sleep(self.poll)

    def __exit__(self, *_exc):
        try:
            self.path.rmdir()
        except OSError:
            pass
        return False


@dataclass
class Inputs:
    """Model inputs of a set of cases: text for the two categorical columns, one number matrix for the rest."""

    categorical: Dict[str, np.ndarray]
    numeric: np.ndarray
    numeric_columns: List[str]
    extra: Optional[np.ndarray] = None          # further numeric columns (priors from the older years), aligned with the rows
    extra_columns: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.numeric)


def to_inputs(features: pd.DataFrame, dtype=np.float64, extra: Optional[pd.DataFrame] = None) -> Inputs:
    numeric_columns = [c for c in feature_names() if c not in CATEGORICAL_FEATURES]
    categorical = {c: features[c].astype("object").to_numpy() for c in CATEGORICAL_FEATURES}
    numeric = features[numeric_columns].to_numpy(dtype=dtype)
    return Inputs(categorical, numeric, numeric_columns, None if extra is None else extra.to_numpy(dtype=dtype), [] if extra is None else list(extra.columns))


def _codes(values: np.ndarray, known: List[str], dtype) -> np.ndarray:
    """Category codes exactly as b311.models._encode and LightGBM's pandas route produce them."""
    series = pd.Series(values, dtype="object")
    codes = pd.Categorical(series.where(series.isin(known), OTHER), categories=known + [OTHER]).codes
    out = codes.astype(dtype)
    out[codes < 0] = np.nan
    return out


def _matrix(inputs: Inputs, rows: np.ndarray, categories: Dict[str, List[str]], flag: Optional[float], dtype) -> np.ndarray:
    parts = [_codes(inputs.categorical[c][rows], categories[c], dtype).reshape(-1, 1) for c in CATEGORICAL_FEATURES]
    parts.append(inputs.numeric[rows].astype(dtype, copy=False))
    if inputs.extra is not None:
        parts.append(inputs.extra[rows].astype(dtype, copy=False))
    if flag is not None:
        parts.append(np.full((len(rows), 1), flag, dtype=dtype))
    return np.concatenate(parts, axis=1)


def fit_trees(new: Inputs, new_rows: np.ndarray, new_outcomes: pd.DataFrame,
              legacy: Optional[Inputs] = None, legacy_rows_: Optional[np.ndarray] = None, legacy_outcomes: Optional[pd.DataFrame] = None,
              new_weights: Optional[np.ndarray] = None, legacy_weights: Optional[np.ndarray] = None,
              seed: int = 42, n_rounds: int = 400, num_threads: int = 0, dtype=np.float64, settings: Optional[dict] = None,
              with_flag: Optional[bool] = None, lock: Optional[object] = None) -> Tuple[HazardGBM, Dict[str, float]]:
    """Fit the time-to-event trees on new-system rows, optionally with legacy rows and the source-system input.

    New-system rows come first and legacy rows after them, as in
    ``b311.recipes.fit_trees``. Returns a ``HazardGBM`` that forecasts
    through the release code, and a few measurements of the fit.
    """
    import lightgbm as lgb

    has_legacy = legacy is not None and legacy_rows_ is not None and len(legacy_rows_) > 0
    with_flag = has_legacy if with_flag is None else with_flag
    columns = list(CATEGORICAL_FEATURES) + list(new.numeric_columns) + list(new.extra_columns) + ([LEGACY_FLAG] if with_flag else [])
    categories: Dict[str, List[str]] = {}
    for c in CATEGORICAL_FEATURES:
        values = [new.categorical[c][new_rows]] + ([legacy.categorical[c][legacy_rows_]] if has_legacy else [])
        categories[c] = sorted(pd.unique(np.concatenate(values)).astype(str).tolist())
    outcomes = [new_outcomes] + ([legacy_outcomes] if has_legacy else [])
    both = pd.concat(outcomes, ignore_index=True) if len(outcomes) > 1 else outcomes[0].reset_index(drop=True)
    periods = person_periods(both)
    rows = periods["row"].to_numpy(); bins = periods["bin"].to_numpy(); labels = periods["outcome"].to_numpy()
    del periods
    weights = None
    if new_weights is not None or legacy_weights is not None:
        per_case = [np.ones(len(new_rows)) if new_weights is None else np.asarray(new_weights, dtype="float64")]
        if has_legacy:
            per_case.append(np.ones(len(legacy_rows_)) if legacy_weights is None else np.asarray(legacy_weights, dtype="float64"))
        weights = np.concatenate(per_case)[rows]

    model = HazardGBM(n_rounds=n_rounds, seed=seed)
    model.feature_columns = columns
    model.categories = categories
    model.max_bin_seen = int(bins.max())
    params = dict(DEFAULT_GBM, **(STUDY_SETTINGS if settings is None else settings), seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    if num_threads:
        params["num_threads"] = int(num_threads)

    waited = time.time()
    with (lock if lock is not None else _NoLock()):
        if lock is not None:
            # Two 8-byte copies never exist at once, so the table plus the case matrix is what has to fit.
            wait_for_memory((len(rows) + len(both)) * (len(columns) + 1) * np.dtype(dtype).itemsize / 1e9)
        started = time.time()
        blocks = [_matrix(new, new_rows, categories, 0.0 if with_flag else None, dtype)]
        if has_legacy:
            blocks.append(_matrix(legacy, legacy_rows_, categories, 1.0 if with_flag else None, dtype))
        cases = np.concatenate(blocks, axis=0) if len(blocks) > 1 else blocks[0]
        del blocks
        design = np.empty((len(rows), cases.shape[1] + 1), dtype=dtype)
        for a in range(0, len(rows), 2_000_000):
            b = min(a + 2_000_000, len(rows))
            design[a:b, :-1] = cases[rows[a:b]]
            design[a:b, -1] = bins[a:b]
        n_cases = cases.shape[0]
        del cases
        # The settings go to the table as well as to the training call. LightGBM reads its bin boundaries off a random sample of
        # rows when the table is built, and the sample depends on the seed: built without the settings, the same rows give other trees.
        data = lgb.Dataset(design, label=labels, weight=weights, feature_name=columns + ["interval"], categorical_feature=list(categories),
                           params=dict(params), free_raw_data=True)
        data.construct()
        table_bytes = int(design.nbytes)
        # The table and LightGBM's own binned copy are both in memory here. This is the fit's high-water mark, and unlike the
        # process peak it belongs to this fit alone when several are run one after another in one process.
        memory_with_table = process_memory_gb()
        del design
    built = time.time()
    model.booster = lgb.train(params, data, num_boost_round=n_rounds)
    finished = time.time()
    info = {"training_cases": int(n_cases), "training_rows": int(len(rows)), "inputs": int(len(columns) + 1), "table_gb": table_bytes / 1e9,
            "wait_for_lock_seconds": started - waited, "build_seconds": built - started, "train_seconds": finished - built,
            "fit_seconds": finished - started, "threads": int(params.get("num_threads", 0)), "trees": int(model.booster.num_trees()),
            "memory_with_table_gb": memory_with_table["now_gb"]}
    return model, info


def wait_for_memory(needed_gb: float, margin_gb: float = 2.0, timeout_seconds: float = 1800.0, poll_seconds: float = 5.0) -> float:
    """Wait until the machine has room for a training table. Returns the seconds waited.

    The PC is shared. Building a table when memory is short does not fail,
    it pushes every process on the machine into swapping, which is worse.
    After the timeout the build goes ahead anyway: a slow run beats a
    stalled one.
    """
    started = time.time()
    while time.time() - started < timeout_seconds:
        free = machine_load()["free_memory_gb"]
        if not np.isfinite(free) or free >= needed_gb + margin_gb:
            break
        time.sleep(poll_seconds)
    return time.time() - started


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def request_frame(inputs: Inputs, rows: np.ndarray, with_flag: bool) -> pd.DataFrame:
    """Requests as the frame ``HazardGBM.predict_cif`` expects (new-system requests: the source input is 0)."""
    frame = pd.DataFrame({c: inputs.categorical[c][rows] for c in CATEGORICAL_FEATURES})
    numeric = pd.DataFrame(inputs.numeric[rows].astype("float64"), columns=inputs.numeric_columns)
    parts = [frame, numeric]
    if inputs.extra is not None:
        parts.append(pd.DataFrame(inputs.extra[rows].astype("float64"), columns=inputs.extra_columns))
    out = pd.concat(parts, axis=1)
    if with_flag:
        out[LEGACY_FLAG] = 0.0
    return out


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------

class _MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def process_memory_gb() -> Dict[str, float]:
    """Memory held by this process now, and the most it has held since it started (resident memory, in GB)."""
    if sys.platform == "win32":
        counters = _MemoryCounters(); counters.cb = ctypes.sizeof(_MemoryCounters)
        psapi = ctypes.WinDLL("psapi"); kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MemoryCounters), ctypes.c_ulong]
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return {"now_gb": counters.WorkingSetSize / 1e9, "peak_gb": counters.PeakWorkingSetSize / 1e9}
        return {"now_gb": float("nan"), "peak_gb": float("nan")}
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1e9 if sys.platform == "darwin" else 1e6      # bytes on macOS, kilobytes on Linux
    return {"now_gb": float("nan"), "peak_gb": peak / scale}


def machine_load() -> Dict[str, float]:
    """Free memory and how busy the processors are right now. The PC is shared, so every timing is read with this next to it."""
    out = {"free_memory_gb": float("nan"), "cpu_busy_pct": float("nan"), "logical_cpus": float(os.cpu_count() or 0)}
    if sys.platform != "win32":
        return out

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    kernel = ctypes.WinDLL("kernel32")
    status = _Status(); status.dwLength = ctypes.sizeof(_Status)
    if kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
        out["free_memory_gb"] = status.ullAvailPhys / 1e9

    class _FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

    def times():
        idle, kern, user = _FileTime(), _FileTime(), _FileTime()
        kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
        value = lambda t: (t.high << 32) | t.low
        return value(idle), value(kern) + value(user)

    idle_a, total_a = times(); time.sleep(0.5); idle_b, total_b = times()
    if total_b > total_a:
        out["cpu_busy_pct"] = 100.0 * (1.0 - (idle_b - idle_a) / (total_b - total_a))
    return out


# ---------------------------------------------------------------------------
# Everything the scripts need, prepared once and cached outside Git
# ---------------------------------------------------------------------------

CACHE_VERSION = "v1"


@dataclass
class StudyData:
    prep: object                 # b311.experiments.Prepared for the new system
    full: LegacyFull
    build_id: str
    snapshot_id: str
    content_hash: str


def _cache_dir() -> Tuple[Path, Dict, str]:
    store = SnapshotStore(data_root() / "snapshots")
    manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    identifier = build_id(manifest)
    return OUTPUTS / "prepared" / f"{identifier}-{CACHE_VERSION}", manifest, identifier


def build_study_data(log=print):
    """Prepare everything from the development snapshot and cache it. Returns (data, account, verdicts, development)."""
    import json

    from b311.experiments import prepare

    folder, manifest, identifier = _cache_dir()
    started = time.time()
    dev = load_development()
    prep = prepare(dev.cases)
    full, account, verdicts = prepare_legacy_full(dev, prep.cases, log=log)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "complete.json").unlink(missing_ok=True)
    prep.cases.to_parquet(folder / "new_cases.parquet", index=False)
    prep.features.to_parquet(folder / "new_features.parquet", index=False)
    prep.outcomes.reset_index(drop=True).to_parquet(folder / "new_outcomes.parquet", index=False)
    prep.labels.reset_index(drop=True).to_parquet(folder / "new_labels.parquet", index=False)
    full.history.cases.to_parquet(folder / "legacy_cases.parquet", index=False)
    full.history.features.to_parquet(folder / "legacy_features.parquet", index=False)
    full.meta.assign(trusted_until=full.history.trusted_until.to_numpy()).to_parquet(folder / "legacy_meta.parquet", index=False)
    full.release_features.to_parquet(folder / "legacy_release_features.parquet", index=False)
    pd.DataFrame({"row": full.release_rows}).to_parquet(folder / "legacy_release_rows.parquet", index=False)
    (folder / "complete.json").write_text(json.dumps({
        "build_id": identifier, "snapshot_id": manifest["snapshot_id"], "content_hash": manifest["content_hash"],
        "records_hash": dev.build.get("records_hash"), "new_system_cases": int(len(prep.cases)), "legacy_cases": int(len(full.history.cases)),
        "development_end": str(FINAL_HOLDOUT_START)}, indent=1), encoding="utf-8")
    log(f"  prepared and cached in {time.time() - started:.0f}s: {folder}")
    return StudyData(prep, full, identifier, manifest["snapshot_id"], manifest["content_hash"]), account, verdicts, dev


def load_study_data(log=print) -> StudyData:
    """New-system development cases and the full legacy history, ready for every script of the study.

    Built once from the development snapshot (about two minutes) and kept
    as parquet files under ``outputs/history_ablation/prepared/``. The
    folder name carries the build of the normalised table, so a different
    snapshot or mapping can never be read by mistake.
    """
    from b311.experiments import Prepared

    folder, manifest, identifier = _cache_dir()
    if not (folder / "complete.json").exists():
        return build_study_data(log)[0]
    cases = pd.read_parquet(folder / "new_cases.parquet")
    prep = Prepared(cases, pd.read_parquet(folder / "new_features.parquet"), pd.read_parquet(folder / "new_outcomes.parquet"),
                    pd.read_parquet(folder / "new_labels.parquet"), FINAL_HOLDOUT_START)
    meta = pd.read_parquet(folder / "legacy_meta.parquet")
    history = LegacyHistory(pd.read_parquet(folder / "legacy_cases.parquet"), pd.read_parquet(folder / "legacy_features.parquet"),
                            pd.Series(pd.to_datetime(meta["trusted_until"]).to_numpy()), {})
    full = LegacyFull(history, meta.drop(columns=["trusted_until"]), pd.read_parquet(folder / "legacy_release_features.parquet"),
                      pd.read_parquet(folder / "legacy_release_rows.parquet")["row"].to_numpy())
    assert_development_only(prep.cases, "the new-system development table")
    assert_development_only(history.cases, "the legacy history")
    return StudyData(prep, full, identifier, manifest["snapshot_id"], manifest["content_hash"])
