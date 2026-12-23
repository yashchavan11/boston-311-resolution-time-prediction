"""The case registry: what was seen, when, and how the City's record of it changed.

The City publishes only the current state of each case. Yesterday's file
is gone once today's is out. To measure forecasts honestly the pipeline
has to keep its own memory of each case:

* when the case was **first seen**, and whether it was already closed by
  then (most quick cases are: the City exports once a day);
* the **first closure** it ever saw for the case. That is the outcome a
  forecast is scored against. If the City later reopens the case, closes
  it again at another time or changes the kind of closure, the change is
  counted and kept, and the first closure stays what it was;
* cases that **disappear** from the file, and reappear.

A snapshot is applied at most once. Delivering the same snapshot again
changes nothing, so a retried job cannot double-count.

Cases are identified by a keyed hash of source system and case number
(``match_key``). The registry and the prediction log never hold the case
number itself.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from b311.closure import NOT_CLOSED

COLUMNS = [
    "match_key", "service_first", "neighborhood_first", "opened_at_first",
    "first_seen_snapshot", "first_seen_at_utc", "open_at_first_seen",
    "first_closure_at", "first_closure_class", "first_closure_seen_snapshot", "first_closure_seen_at_utc",
    "latest_is_closed", "latest_closed_at", "latest_closure_class", "latest_service", "latest_neighborhood", "latest_opened_at",
    "last_seen_snapshot", "missing_since_snapshot", "times_reopened", "times_closure_changed", "times_details_changed", "times_reappeared",
]


def match_keys(case_keys: pd.Series, salt: bytes) -> pd.Series:
    """A keyed hash of each case's identity. The same case always gets the same key; the key does not reveal the case number."""
    if not salt:
        raise ValueError("a salt is required for match keys")
    return case_keys.astype(str).map(lambda value: hmac.new(salt, value.encode("utf-8"), hashlib.sha256).hexdigest()[:32])


def load_or_create_salt(path: Path, environment_variable: str = "B311_MATCH_SALT") -> bytes:
    """The key behind ``match_keys``: from the environment if set, otherwise from a file that is created once.

    The key is kept as text. The file made on one machine can then be
    copied into a host's secret store, and jobs running there give every
    case the same key as before. Losing the key means stored forecasts can
    no longer be matched to later outcomes, so the file must be kept.
    """
    value = os.environ.get(environment_variable, "").strip()
    if value:
        return value.encode("utf-8")
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32), encoding="ascii")
    text = path.read_text(encoding="ascii").strip()
    if len(text) < 32:
        raise ValueError(f"{path} does not hold a usable key")
    return text.encode("utf-8")


def empty_registry() -> pd.DataFrame:
    frame = pd.DataFrame({name: pd.Series(dtype="object") for name in COLUMNS})
    for name in ("opened_at_first", "first_closure_at", "latest_closed_at", "latest_opened_at"):
        frame[name] = pd.Series(dtype="datetime64[ns]")
    for name in ("first_seen_at_utc", "first_closure_seen_at_utc"):
        frame[name] = pd.Series(dtype="datetime64[ns]")
    for name in ("open_at_first_seen", "latest_is_closed"):
        frame[name] = pd.Series(dtype="bool")
    for name in ("times_reopened", "times_closure_changed", "times_details_changed", "times_reappeared"):
        frame[name] = pd.Series(dtype="int64")
    return frame


def _same(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Element-wise equality where two missing values count as equal."""
    left, right = a.to_numpy(dtype=object), b.to_numpy(dtype=object)
    both_missing = pd.isna(left) & pd.isna(right)
    with np.errstate(invalid="ignore"):
        equal = np.array([x == y for x, y in zip(left, right)], dtype=bool) if len(left) else np.zeros(0, dtype=bool)
    return equal | both_missing


def reconcile(registry: Optional[pd.DataFrame], cases: pd.DataFrame, snapshot_id: str, seen_at_utc: pd.Timestamp, salt: bytes
              ) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """Fold one snapshot's cases into the registry.

    Returns the updated registry, counts of what changed, and the rows of
    ``cases`` that were seen for the first time (with their ``match_key``),
    which are the cases that now need a forecast.
    """
    registry = empty_registry() if registry is None else registry.copy()
    seen_at_utc = pd.Timestamp(seen_at_utc).tz_localize(None) if pd.Timestamp(seen_at_utc).tzinfo is not None else pd.Timestamp(seen_at_utc)
    incoming = cases.copy()
    incoming["match_key"] = match_keys(incoming["case_key"], salt).to_numpy()
    duplicates = int(incoming["match_key"].duplicated().sum())
    incoming = incoming.drop_duplicates("match_key", keep="first")
    closed = incoming["is_closed"].astype(bool).to_numpy()
    now = pd.DataFrame({
        "match_key": incoming["match_key"].to_numpy(),
        "service": incoming["service_raw"].astype("object").to_numpy(),
        "neighborhood": incoming["neighborhood"].astype("object").to_numpy(),
        "opened_at": incoming["opened_at"].to_numpy(),
        "is_closed": closed,
        "closed_at": incoming["closed_at"].where(incoming["is_closed"].astype(bool)).to_numpy(),
        "closure_class": np.where(closed, incoming["closure_class"].astype("object").to_numpy(), NOT_CLOSED),
    }).set_index("match_key")

    known = registry.set_index("match_key")
    is_new = ~now.index.isin(known.index)
    events: Dict[str, Any] = {"snapshot_id": snapshot_id, "cases_in_snapshot": int(len(now)), "duplicate_rows_in_snapshot": duplicates}

    # -- cases seen before -------------------------------------------------------------
    old_keys = now.index[~is_new]
    before = known.loc[old_keys]
    current = now.loc[old_keys]
    was_closed = before["latest_is_closed"].astype(bool).to_numpy()
    is_closed = current["is_closed"].to_numpy()
    newly_closed = ~was_closed & is_closed
    reopened = was_closed & ~is_closed
    closure_changed = was_closed & is_closed & ~(_same(before["latest_closed_at"], current["closed_at"]) & _same(before["latest_closure_class"], current["closure_class"]))
    details_changed = ~(_same(before["latest_service"], current["service"]) & _same(before["latest_neighborhood"], current["neighborhood"])
                        & _same(before["latest_opened_at"], current["opened_at"]))
    reappeared = before["missing_since_snapshot"].notna().to_numpy()
    first_closure = newly_closed & before["first_closure_at"].isna().to_numpy()

    updated = before.copy()
    updated.loc[first_closure, "first_closure_at"] = current["closed_at"].to_numpy()[first_closure]
    updated.loc[first_closure, "first_closure_class"] = current["closure_class"].to_numpy()[first_closure]
    updated.loc[first_closure, "first_closure_seen_snapshot"] = snapshot_id
    updated.loc[first_closure, "first_closure_seen_at_utc"] = seen_at_utc
    updated["latest_is_closed"] = is_closed
    updated["latest_closed_at"] = current["closed_at"].to_numpy()
    updated["latest_closure_class"] = current["closure_class"].to_numpy()
    updated["latest_service"] = current["service"].to_numpy()
    updated["latest_neighborhood"] = current["neighborhood"].to_numpy()
    updated["latest_opened_at"] = current["opened_at"].to_numpy()
    updated["last_seen_snapshot"] = snapshot_id
    updated["missing_since_snapshot"] = None
    updated["times_reopened"] = before["times_reopened"].to_numpy() + reopened.astype("int64")
    updated["times_closure_changed"] = before["times_closure_changed"].to_numpy() + (closure_changed | (newly_closed & ~first_closure)).astype("int64")
    updated["times_details_changed"] = before["times_details_changed"].to_numpy() + details_changed.astype("int64")
    updated["times_reappeared"] = before["times_reappeared"].to_numpy() + reappeared.astype("int64")

    # -- cases that are not in this snapshot ----------------------------------------------
    absent = known.loc[~known.index.isin(now.index)].copy()
    newly_missing = absent["missing_since_snapshot"].isna().to_numpy()
    absent.loc[newly_missing, "missing_since_snapshot"] = snapshot_id

    # -- cases seen for the first time -------------------------------------------------------
    fresh = now.loc[is_new]
    fresh_closed = fresh["is_closed"].to_numpy()
    added = pd.DataFrame({
        "service_first": fresh["service"].to_numpy(), "neighborhood_first": fresh["neighborhood"].to_numpy(), "opened_at_first": fresh["opened_at"].to_numpy(),
        "first_seen_snapshot": snapshot_id, "first_seen_at_utc": seen_at_utc, "open_at_first_seen": ~fresh_closed,
        "first_closure_at": fresh["closed_at"].to_numpy(), "first_closure_class": np.where(fresh_closed, fresh["closure_class"].to_numpy(), None),
        "first_closure_seen_snapshot": np.where(fresh_closed, snapshot_id, None),
        "first_closure_seen_at_utc": pd.Series(np.where(fresh_closed, seen_at_utc.to_datetime64(), np.datetime64("NaT")), dtype="datetime64[ns]").to_numpy(),
        "latest_is_closed": fresh_closed, "latest_closed_at": fresh["closed_at"].to_numpy(), "latest_closure_class": fresh["closure_class"].to_numpy(),
        "latest_service": fresh["service"].to_numpy(), "latest_neighborhood": fresh["neighborhood"].to_numpy(), "latest_opened_at": fresh["opened_at"].to_numpy(),
        "last_seen_snapshot": snapshot_id, "missing_since_snapshot": None,
        "times_reopened": 0, "times_closure_changed": 0, "times_details_changed": 0, "times_reappeared": 0,
    }, index=fresh.index)

    pieces = [frame for frame in (updated, absent, added) if len(frame)]
    merged = pd.concat(pieces) if pieces else known
    merged.index.name = "match_key"
    merged = merged.reset_index()[COLUMNS]
    for name in ("opened_at_first", "first_closure_at", "latest_closed_at", "latest_opened_at", "first_seen_at_utc", "first_closure_seen_at_utc"):
        merged[name] = pd.to_datetime(merged[name])
    for name in ("open_at_first_seen", "latest_is_closed"):
        merged[name] = merged[name].astype(bool)
    for name in ("times_reopened", "times_closure_changed", "times_details_changed", "times_reappeared"):
        merged[name] = merged[name].astype("int64")
    merged = merged.sort_values(["opened_at_first", "match_key"], kind="stable").reset_index(drop=True)

    events.update({
        "new_cases": int(is_new.sum()), "new_cases_already_closed": int(fresh_closed.sum()), "newly_closed": int(newly_closed.sum()),
        "reopened": int(reopened.sum()), "closure_changed": int(closure_changed.sum()), "details_changed": int(details_changed.sum()),
        "disappeared": int(newly_missing.sum()), "reappeared": int(reappeared.sum()), "cases_in_registry": int(len(merged)),
        "currently_missing": int(merged["missing_since_snapshot"].notna().sum()),
    })
    new_rows = incoming[incoming["match_key"].isin(fresh.index)].reset_index(drop=True)
    return merged, events, new_rows
