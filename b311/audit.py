"""Reproducible data audit.

Run::

    python -m b311.audit                      # audit the LATEST snapshot
    python -m b311.audit --baseline 20260311T000000Z-local-import

and it writes aggregate tables to ``reports/data_audit/<snapshot_id>/``.

What may be written
-------------------
Only counts, shares, dates and category labels. No case numbers, no
addresses, no coordinates and no free text. The handful of illustrative
rows in ``examples_redacted.csv`` show timestamps with the case number
reduced to its last three digits.

Holdout discipline
------------------
Cases opened at or after ``config.FINAL_HOLDOUT_START`` are reserved for
the final evaluation. For those cases this module reports ingestion facts
only (row counts, duplicates, missing fields, date validity). Anything
that describes outcomes (share closed, closure classes, durations) is
computed on the development view: cases opened before the holdout start,
with closures recorded after it hidden.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.clock import parse_wall_clock
from b311.config import FINAL_HOLDOUT_START, TIER_RULES, TIER_SPARSE
from b311.dataset import DEFAULT_OUT as DEFAULT_NORMALIZED, build_cases
from b311.snapshot import DEFAULT_STORE, PROJECT_ROOT, SnapshotStore

DEFAULT_REPORTS = PROJECT_ROOT / "reports" / "data_audit"
MAPPINGS_DIR = Path(__file__).resolve().parent / "mappings"
REFERENCE_DIR = Path(__file__).resolve().parent / "reference"

_CLOSURE_TEXT_TIME = re.compile(
    r"Closed date : (?:\w{3} \w{3} \d{2} (\d{2}):(\d{2}):(\d{2}) (\w{3}) \d{4}|\d{4}-\d{2}-\d{2} (\d{2}):(\d{2}):(\d{2}))"
)


def _pct(numerator: float, denominator: float) -> float:
    return round(100.0 * numerator / denominator, 2) if denominator else float("nan")


def _month(series: pd.Series) -> pd.Series:
    return series.dt.to_period("M").astype(str)


# ---------------------------------------------------------------------------
# 1. Per file
# ---------------------------------------------------------------------------

def table_files(cases: pd.DataFrame, manifest: Dict[str, Any], build_report: Dict[str, Any]) -> pd.DataFrame:
    by_key = {e["source_key"]: e for e in manifest["resources"]}
    adapter = {r["source_file"]: r for r in build_report["sources"]}
    rows = []
    for key, group in cases.groupby("source_file", observed=True, sort=False):
        entry, rep = by_key[key], adapter[key]
        withheld = set(rep.get("withheld_fields", ()))
        rows.append(
            {
                "source_file": key,
                "rows": len(group),
                "unique_case_ids": int(group["case_id"].nunique()),
                "duplicate_case_ids": int(group["case_id"].duplicated().sum()),
                "first_opened": group["opened_at"].min(),
                "last_opened": group["opened_at"].max(),
                "last_close_recorded": group["closed_at"].max(),
                "catalog_last_modified_utc": entry.get("catalog_last_modified"),
                "retrieved_at_utc": entry.get("retrieved_at_utc"),
                "size_mb": round(entry["size_bytes"] / 1e6, 1),
                "sha256_prefix": entry["sha256"][:12],
                "unparseable_open": rep["unparseable_open"],
                "unparseable_close": rep["unparseable_close"],
                **{problem: None if "date_problems" in withheld else rep["date_problems"].get(problem, 0)
                   for problem in ("closed_before_opened", "closed_without_time", "open_with_close_time")},
                "unmapped_neighborhood_rows": None if "unmapped_neighborhood" in withheld else int(sum(rep["unmapped_neighborhood"].values())),
                "unmapped_channel_rows": None if "unmapped_channel" in withheld else int(sum(rep["unmapped_channel"].values())),
                "offset_label_on_open_time": "|".join(sorted((rep.get("offset_labels", {}).get("open_dt") or rep.get("offset_labels", {}).get("open_date") or {}).keys())) or "none",
                "estimated_clock_shift_hours": rep.get("clock_profile", {}).get("estimated_shift_hours"),
                "opened_before_6am_pct": None if rep.get("clock_profile", {}).get("overnight_share") is None else round(100 * rep["clock_profile"]["overnight_share"], 1),
                "closure_notes_with_time": rep.get("closure_note_agreement", {}).get("notes_with_time"),
                "close_time_equals_note_time_pct": None if rep.get("closure_note_agreement", {}).get("agreement") is None else round(100 * rep["closure_note_agreement"]["agreement"], 4),
            }
        )
    out = pd.DataFrame(rows)
    order = sorted(out["source_file"], key=lambda k: (k == "new_system", k))
    return out.set_index("source_file").loc[order].reset_index()


# ---------------------------------------------------------------------------
# 2. Source system by opening month
# ---------------------------------------------------------------------------

def table_source_month(cases: pd.DataFrame, dev: pd.DataFrame, since: str = "2024-01") -> pd.DataFrame:
    frame = cases[cases["opened_at"] >= pd.Timestamp(since + "-01")]
    frame = frame.assign(month=_month(frame["opened_at"]))
    grouped = frame.groupby(["source_system", "month"], observed=True)
    out = grouped.agg(
        cases=("case_id", "size"),
        unique_case_ids=("case_id", "nunique"),
        services=("service_raw", "nunique"),
        missing_service_pct=("service_raw", lambda s: _pct(s.isna().sum(), len(s))),
        missing_neighborhood_pct=("neighborhood_raw", lambda s: _pct(s.isna().sum(), len(s))),
        unmapped_neighborhood_group_pct=("neighborhood_group", lambda s: _pct(s.isna().sum(), len(s))),
        missing_zip_pct=("zip_code", lambda s: _pct(s.isna().sum(), len(s))),
        missing_target_pct=("target_at", lambda s: _pct(s.isna().sum(), len(s))),
        no_coordinates_pct=("has_coordinates", lambda s: _pct((~s.astype(bool)).sum(), len(s))),
        unknown_channel_pct=("channel", lambda s: _pct((s.astype(str) == "unknown").sum(), len(s))),
        date_problem_rows=("date_problem", lambda s: int((s.astype(str) != "none").sum())),
    ).reset_index()
    out["duplicate_case_ids"] = out["cases"] - out["unique_case_ids"]

    d = dev[dev["opened_at"] >= pd.Timestamp(since + "-01")]
    d = d.assign(month=_month(d["opened_at"]))
    outcome = d.groupby(["source_system", "month"], observed=True).agg(
        development_cases=("case_id", "size"),
        closed_pct_at_holdout_start=("is_closed", lambda s: _pct(s.astype(bool).sum(), len(s))),
    ).reset_index()
    out = out.merge(outcome, on=["source_system", "month"], how="left")
    holdout_month = FINAL_HOLDOUT_START.to_period("M").strftime("%Y-%m")
    out["contains_holdout_cases"] = out["month"] >= holdout_month
    # A month that is partly holdout reports its outcome share for the development part only.
    out["development_cases"] = out["development_cases"].fillna(0).astype(int)
    return out.sort_values(["month", "source_system"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. New-system services
# ---------------------------------------------------------------------------

def _tier(n_dev: int, days: float) -> str:
    for name, min_cases, min_days in TIER_RULES:
        if n_dev >= min_cases and days >= min_days:
            return name
    return TIER_SPARSE


def table_new_services(cases: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    new_all = cases[cases["source_system"] == "new_system"]
    new_dev = dev[dev["source_system"] == "new_system"]
    mapping = pd.read_csv(MAPPINGS_DIR / "service_legacy_to_new.csv", dtype=str, keep_default_na=False)
    best_conf = (
        mapping.assign(rank=mapping["confidence"].map({"high": 3, "medium": 2, "low": 1}))
        .sort_values("rank", ascending=False)
        .drop_duplicates("new_service")
        .set_index("new_service")
    )
    rows = []
    for service, group in new_all.groupby("service_raw", observed=True):
        d = new_dev[new_dev["service_raw"] == service]
        first = group["opened_at"].min()
        weekly = group.set_index("opened_at").resample("W-SUN")["case_id"].size()
        steady = weekly[weekly >= 10]
        # A service often shows a few stray cases weeks before it really starts.
        # History is counted from the Monday of the first week with 10 or more cases.
        steady_start = max(steady.index[0] - pd.Timedelta(days=6), first.normalize()) if len(steady) else None
        days = max((FINAL_HOLDOUT_START - steady_start).days, 0) if steady_start is not None else 0
        classes = d["closure_class"].astype(str).value_counts(normalize=True) * 100 if len(d) else pd.Series(dtype=float)
        rows.append(
            {
                "service": service,
                "department_most_common": group["department_raw"].astype(str).mode().iloc[0],
                "departments_seen": int(group["department_raw"].nunique()),
                "cases_in_snapshot": len(group),
                "development_cases": len(d),
                "first_case_opened": first.date(),
                "steady_intake_since": steady_start.date() if steady_start is not None else None,
                "days_of_steady_history_before_holdout": days,
                "provisional_tier": _tier(len(d), days),
                "dev_closed_pct_at_holdout_start": _pct(d["is_closed"].astype(bool).sum(), len(d)),
                "dev_resolved_pct": round(float(classes.get("resolved", 0.0)), 1),
                "dev_noted_pct": round(float(classes.get("noted", 0.0)), 1),
                "dev_transferred_pct": round(float(classes.get("transferred", 0.0)), 1),
                "dev_unclassified_pct": round(float(classes.get("unclassified", 0.0)), 1),
                "legacy_counterpart_confidence": best_conf["confidence"].get(service, "none"),
                "legacy_counterpart_relation": best_conf["relation"].get(service, "none"),
            }
        )
    return pd.DataFrame(rows).sort_values("cases_in_snapshot", ascending=False).reset_index(drop=True)


def table_new_service_month(cases: pd.DataFrame) -> pd.DataFrame:
    new_all = cases[cases["source_system"] == "new_system"]
    frame = new_all.assign(month=_month(new_all["opened_at"]))
    wide = frame.groupby(["service_raw", "month"], observed=True).size().unstack(fill_value=0)
    wide["total"] = wide.sum(axis=1)
    return wide.sort_values("total", ascending=False).reset_index().rename(columns={"service_raw": "service"})


# ---------------------------------------------------------------------------
# 4. Legacy recording quality
# ---------------------------------------------------------------------------

def table_legacy_department_month(cases: pd.DataFrame, since: str = "2024-01") -> pd.DataFrame:
    legacy = cases[(cases["source_system"] == "legacy") & (cases["opened_at"] >= pd.Timestamp(since + "-01"))]
    frame = legacy.assign(month=_month(legacy["opened_at"]))
    out = frame.groupby(["department_raw", "month"], observed=True).agg(
        cases=("case_id", "size"),
        still_open_pct=("is_closed", lambda s: _pct((~s.astype(bool)).sum(), len(s))),
        last_close_recorded=("closed_at", "max"),
    ).reset_index()
    return out[out["cases"] > 0].sort_values(["department_raw", "month"]).reset_index(drop=True)


def table_legacy_recording_end(cases: pd.DataFrame) -> pd.DataFrame:
    legacy = cases[cases["source_system"] == "legacy"]
    recent = legacy[legacy["source_file"].astype(str).isin(["legacy_2025", "legacy_2026"])]
    out = recent.groupby(["source_file", "department_raw"], observed=True).agg(
        cases=("case_id", "size"),
        last_opened=("opened_at", "max"),
        last_close_recorded=("closed_at", "max"),
        still_open_pct=("is_closed", lambda s: _pct((~s.astype(bool)).sum(), len(s))),
    ).reset_index()
    return out[out["cases"] >= 50].sort_values(["source_file", "cases"], ascending=[True, False]).reset_index(drop=True)


def table_legacy_open_by_year(cases: pd.DataFrame) -> pd.DataFrame:
    legacy = cases[cases["source_system"] == "legacy"]
    frame = legacy.assign(year=legacy["opened_at"].dt.year)
    out = frame.groupby("year").agg(
        cases=("case_id", "size"),
        still_open=("is_closed", lambda s: int((~s.astype(bool)).sum())),
    ).reset_index()
    out["still_open_pct"] = (100 * out["still_open"] / out["cases"]).round(2)
    return out


# ---------------------------------------------------------------------------
# 5. City schedule vs observed
# ---------------------------------------------------------------------------

def table_transition_schedule(cases: pd.DataFrame) -> pd.DataFrame:
    schedule = pd.read_csv(REFERENCE_DIR / "city_transition_schedule.csv", dtype=str, keep_default_na=False)
    new_all = cases[cases["source_system"] == "new_system"]
    service = new_all["service_raw"].astype("string")
    rows = []
    for item in schedule.itertuples(index=False):
        if item.match_kind == "department":
            mask = new_all["department_raw"].astype("string") == item.match_values
        elif item.match_kind == "service_prefix":
            mask = service.str.startswith(item.match_values, na=False)
        elif item.match_kind == "services":
            mask = service.isin(item.match_values.split("|"))
        else:
            mask = pd.Series(False, index=new_all.index)
        group = new_all[mask.fillna(False)]
        stated = pd.Timestamp(item.stated_transition_date)
        row = {
            "service_family": item.service_family,
            "city_stated_date": stated.date(),
            "matched_cases": len(group),
            "first_case_observed": None,
            "steady_intake_since": None,
            "first_case_minus_stated_days": None,
            "cases_before_stated_date": None,
            "note": item.note,
        }
        if len(group):
            first = group["opened_at"].min()
            weekly = group.set_index("opened_at").resample("W-SUN")["case_id"].size()
            steady = weekly[weekly >= 10]
            row.update(
                {
                    "first_case_observed": first.date(),
                    "steady_intake_since": max(steady.index[0] - pd.Timedelta(days=6), first.normalize()).date() if len(steady) else None,
                    "first_case_minus_stated_days": int((first.normalize() - stated).days),
                    "cases_before_stated_date": int((group["opened_at"] < stated).sum()),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Closure classes (development view only)
# ---------------------------------------------------------------------------

def table_closure_classes(dev: pd.DataFrame, since_year: int = 2019) -> pd.DataFrame:
    frame = dev[dev["opened_at"].dt.year >= since_year]
    frame = frame.assign(year=frame["opened_at"].dt.year)
    counts = frame.groupby(["source_system", "year", "closure_class"], observed=True).size().unstack(fill_value=0)
    share = (counts.div(counts.sum(axis=1), axis=0) * 100).round(1)
    share.insert(0, "development_cases", counts.sum(axis=1))
    return share.reset_index()


# ---------------------------------------------------------------------------
# 7. Category coverage
# ---------------------------------------------------------------------------

def tables_category_coverage(cases: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    mapping = pd.read_csv(MAPPINGS_DIR / "service_legacy_to_new.csv", dtype=str, keep_default_na=False)
    legacy = cases[(cases["source_system"] == "legacy") & (cases["opened_at"] >= "2024-01-01")]
    new_all = cases[cases["source_system"] == "new_system"]
    legacy_counts = legacy["service_raw"].astype(str).value_counts().rename_axis("legacy_type").reset_index(name="legacy_cases_2024_2026")
    legacy_counts = legacy_counts.merge(mapping, on="legacy_type", how="left")
    legacy_counts["confidence"] = legacy_counts["confidence"].fillna("none")
    legacy_counts["relation"] = legacy_counts["relation"].fillna("none")
    new_services = set(new_all["service_raw"].dropna().astype(str))
    legacy_counts["new_service_exists"] = legacy_counts["new_service"].isin(new_services)
    by_conf = legacy_counts.groupby("confidence").agg(
        legacy_types=("legacy_type", "size"), legacy_cases=("legacy_cases_2024_2026", "sum")
    ).reset_index()
    by_conf["share_of_legacy_cases_pct"] = (100 * by_conf["legacy_cases"] / by_conf["legacy_cases"].sum()).round(1)

    new_counts = new_all["service_raw"].astype(str).value_counts().rename_axis("new_service").reset_index(name="new_cases")
    mapped_new = mapping.groupby("new_service").agg(
        legacy_types=("legacy_type", lambda s: " | ".join(s)),
        best_confidence=("confidence", lambda s: sorted(s, key=["low", "medium", "high"].index)[-1]),
    ).reset_index()
    new_counts = new_counts.merge(mapped_new, on="new_service", how="left")
    new_counts["best_confidence"] = new_counts["best_confidence"].fillna("none")
    new_by_conf = new_counts.groupby("best_confidence").agg(
        new_services=("new_service", "size"), new_cases=("new_cases", "sum")
    ).reset_index()
    new_by_conf["share_of_new_cases_pct"] = (100 * new_by_conf["new_cases"] / new_by_conf["new_cases"].sum()).round(1)
    dangling = mapping[~mapping["new_service"].isin(new_services)]
    return {
        "mapping_coverage_legacy": by_conf,
        "mapping_coverage_new": new_by_conf,
        "unmapped_legacy_types": legacy_counts[legacy_counts["confidence"] == "none"][["legacy_type", "legacy_cases_2024_2026"]],
        "unmapped_new_services": new_counts[new_counts["best_confidence"] == "none"][["new_service", "new_cases"]],
        "mapping_targets_not_in_data": dangling[["legacy_type", "new_service"]],
    }


def table_value_sets(cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system, group in cases[cases["opened_at"] >= "2024-01-01"].groupby("source_system", observed=True):
        for column in ("service_raw", "service_group_raw", "department_raw", "team_raw", "channel_raw",
                       "neighborhood_raw", "status_raw", "police_district", "public_works_district"):
            rows.append({"source_system": system, "field": column,
                         "distinct_values": int(group[column].nunique()),
                         "missing_pct": _pct(group[column].isna().sum(), len(group))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Clock tests on raw files
# ---------------------------------------------------------------------------

def _clock_profile(path: Path, family: str) -> Dict[str, Any]:
    open_col, close_col = ("open_dt", "closed_dt") if family == "legacy" else ("open_date", "close_date")
    cols = [open_col, close_col] + (["closure_reason"] if family == "legacy" else [])
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], usecols=cols, encoding="utf-8-sig")
    opened, _ = parse_wall_clock(raw[open_col])
    hours = opened.dt.hour.value_counts(normalize=True).sort_index() * 100
    result = {
        "peak_open_hour_as_written": int(hours.idxmax()),
        "opened_00_to_05h_pct": round(float(hours.loc[0:5].sum()), 1),
        "opened_07_to_17h_pct": round(float(hours.loc[7:17].sum()), 1),
        "offset_label": raw[open_col].str.extract(r"([+-]\d{2}(?::?\d{2})?|Z)$")[0].dropna().unique().tolist() or ["none"],
    }
    if family == "legacy":
        closed, _ = parse_wall_clock(raw[close_col])
        parts = raw["closure_reason"].astype("string").str.extract(_CLOSURE_TEXT_TIME.pattern)
        hour = pd.to_numeric(parts[0].fillna(parts[4]), errors="coerce")
        minute = pd.to_numeric(parts[1].fillna(parts[5]), errors="coerce")
        second = pd.to_numeric(parts[2].fillna(parts[6]), errors="coerce")
        have = hour.notna() & closed.notna()
        text_seconds = hour[have] * 3600 + minute[have] * 60 + second[have]
        field_seconds = closed[have].dt.hour * 3600 + closed[have].dt.minute * 60 + closed[have].dt.second
        diff_hours = (((field_seconds - text_seconds) / 3600 + 12) % 24 - 12).round(0)
        result.update(
            {
                "closures_with_time_in_note": int(have.sum()),
                "close_field_equals_note_time_pct": _pct((diff_hours == 0).sum(), have.sum()),
                "close_field_4h_or_5h_before_note_pct": _pct(diff_hours.isin([-4, -5]).sum(), have.sum()),
            }
        )
    return result


def table_clock_tests(store: SnapshotStore, manifest: Dict[str, Any], baseline: Optional[Dict[str, Any]], years=(2015, 2019, 2023, 2024, 2025, 2026)) -> pd.DataFrame:
    rows = []
    for label, man in (("baseline", baseline), ("current", manifest)):
        if man is None:
            continue
        for entry in man["resources"]:
            if entry["family"] == "legacy" and entry.get("year") not in years:
                continue
            profile = _clock_profile(store.blob_path(entry["sha256"]), "legacy" if entry["family"] == "legacy" else "new_system")
            profile["offset_label"] = "|".join(profile["offset_label"])
            rows.append({"snapshot": man["snapshot_id"], "version": label, "source_file": entry["source_key"], **profile})
    return pd.DataFrame(rows)


def table_clock_linked_cases(dev: pd.DataFrame) -> pd.DataFrame:
    """Independent check of the new system's clock: legacy cases closed with a note citing the new case that replaced them.

    Legacy times are Boston wall-clock time (their closure notes print the
    same time with EST or EDT). A call taker re-enters the request in the
    new system and then closes the legacy case, so the new case should be
    opened shortly before the legacy case is closed, and after the legacy
    case was opened. The table shows how well each reading of the new
    system's digits fits that sequence.
    """
    legacy = dev[(dev["source_system"] == "legacy") & dev["linked_new_case_id"].notna()][["opened_at", "closed_at", "linked_new_case_id"]]
    new = dev.loc[dev["source_system"] == "new_system", ["case_id", "opened_at"]].rename(columns={"case_id": "linked_new_case_id", "opened_at": "new_opened"})
    pairs = legacy.assign(linked_new_case_id=legacy["linked_new_case_id"].astype(str)).merge(new.assign(linked_new_case_id=new["linked_new_case_id"].astype(str)), on="linked_new_case_id")
    if len(pairs) == 0:
        return pd.DataFrame()
    rows = []
    summer = pairs["closed_at"].dt.tz_localize("America/New_York", ambiguous=np.ones(len(pairs), dtype=bool), nonexistent="shift_forward")
    offset_minutes = ((summer.dt.tz_localize(None) - summer.dt.tz_convert("UTC").dt.tz_localize(None)).dt.total_seconds() / 60).to_numpy()
    for reading, shift in (("digits are Boston time (as written)", 0.0), ("digits are UTC (converted to Boston time)", offset_minutes)):
        to_close = (pairs["new_opened"] - pairs["closed_at"]).dt.total_seconds().to_numpy() / 60 + shift
        to_open = (pairs["new_opened"] - pairs["opened_at"]).dt.total_seconds().to_numpy() / 60 + shift
        near = np.abs(to_close) < 24 * 60
        rows.append({
            "reading": reading, "linked_pairs": int(len(pairs)),
            "new_case_opened_within_10_min_of_legacy_closing_pct": round(100 * float((np.abs(to_close) <= 10).mean()), 1),
            "within_1_hour_pct": round(100 * float((np.abs(to_close) <= 60).mean()), 1),
            "median_minutes_from_new_opening_to_legacy_closing": round(float(-np.median(to_close[near])), 1),
            "new_case_opened_after_legacy_case_was_opened_pct": round(100 * float((to_open[near] >= 0).mean()), 1),
            "new_case_opened_before_legacy_case_was_closed_pct": round(100 * float((to_close[near] <= 0).mean()), 1),
        })
    return pd.DataFrame(rows)


def table_clock_streetlights(dev: pd.DataFrame) -> pd.DataFrame:
    """Second independent check: street light outages are reported when it is dark.

    Share of online reports by hour as written, in the darkest and the
    lightest months. Sunset in Boston is about 16:15-16:45 from November
    to January and about 20:00-20:25 from May to July.
    """
    reports = dev[(dev["source_system"] == "new_system") & (dev["service_raw"].astype(str) == "Street Light Outage") & (dev["channel"].astype(str) == "online")]
    rows = []
    for season, months in (("November to January", [11, 12, 1]), ("May to July", [5, 6, 7])):
        part = reports[reports["opened_at"].dt.month.isin(months)]
        if len(part) == 0:
            continue
        share = part["opened_at"].dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0.0) * 100
        evening = part.loc[part["opened_at"].dt.hour >= 15, "opened_at"].dt.hour
        row = {"season": season, "online_reports": int(len(part)), "share_16_to_19h_pct": round(float(share.loc[16:19].sum()), 1),
               "share_20_to_23h_pct": round(float(share.loc[20:23].sum()), 1), "hour_with_most_evening_reports": int(evening.mode().iloc[0])}
        row.update({f"h{h:02d}_pct": round(float(share.loc[h]), 1) for h in range(24)})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 9. Revisions between two snapshots
# ---------------------------------------------------------------------------

def table_revisions(store: SnapshotStore, manifest: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    cols = ["case_enquiry_id", "open_dt", "closed_dt", "case_status", "type", "department", "neighborhood", "source"]
    now_by_key = {e["source_key"]: e for e in manifest["resources"]}
    rows, added_rows, removed_rows, examples = [], [], [], []
    for entry in baseline["resources"]:
        key = entry["source_key"]
        if key not in now_by_key:
            continue
        old = pd.read_csv(store.blob_path(entry["sha256"]), dtype=str, keep_default_na=False, na_values=[""], usecols=cols, encoding="utf-8-sig").set_index("case_enquiry_id")
        new = pd.read_csv(store.blob_path(now_by_key[key]["sha256"]), dtype=str, keep_default_na=False, na_values=[""], usecols=cols, encoding="utf-8-sig").set_index("case_enquiry_id")
        common = old.index.intersection(new.index)
        added, removed = new.index.difference(old.index), old.index.difference(new.index)
        oc, nc = old.loc[common], new.loc[common]
        o_open, _ = parse_wall_clock(oc["open_dt"]); n_open, _ = parse_wall_clock(nc["open_dt"])
        shift_h = ((n_open - o_open).dt.total_seconds() / 3600).round(0)
        dept_old = oc["department"].fillna("").str.rstrip("_"); dept_new = nc["department"].fillna("").str.rstrip("_")
        nb_old = oc["neighborhood"].fillna("").str.strip(); nb_new = nc["neighborhood"].fillna("").str.strip()
        rows.append(
            {
                "source_file": key,
                "rows_baseline": len(old),
                "rows_current": len(new),
                "cases_added": len(added),
                "cases_removed": len(removed),
                "removed_that_were_open": int((old.loc[removed, "case_status"] == "Open").sum()),
                "added_that_are_open": int((new.loc[added, "case_status"] == "Open").sum()),
                "open_to_closed": int(((oc["case_status"] == "Open") & (nc["case_status"] == "Closed")).sum()),
                "closed_to_open": int(((oc["case_status"] == "Closed") & (nc["case_status"] == "Open")).sum()),
                "open_time_shifted_4h_pct": _pct((shift_h == 4).sum(), len(common)),
                "open_time_shifted_5h_pct": _pct((shift_h == 5).sum(), len(common)),
                "open_time_unchanged_pct": _pct((shift_h == 0).sum(), len(common)),
                "request_type_changed": int((oc["type"].fillna("") != nc["type"].fillna("")).sum()),
                "department_changed_beyond_renaming": int((dept_old != dept_new).sum()),
                "neighborhood_changed": int((nb_old != nb_new).sum()),
                "channel_label_changed": int((oc["source"].fillna("") != nc["source"].fillna("")).sum()),
                "channel_label_changed_pct": _pct((oc["source"].fillna("") != nc["source"].fillna("")).sum(), len(common)),
            }
        )
        for label, index, frame, sink in (("added", added, new, added_rows), ("removed", removed, old, removed_rows)):
            if len(index):
                top = frame.loc[index, "type"].value_counts().head(8)
                for type_name, count in top.items():
                    sink.append({"source_file": key, "request_type": type_name, "cases": int(count)})
        if key in ("legacy_2019", "legacy_2024"):
            for case_id in list(common[:3]):
                examples.append(
                    {
                        "what": "same case, March 2026 file vs December 2026 file",
                        "source_file": key,
                        "case_id_last3": "…" + str(case_id)[-3:],
                        "opened_baseline": oc.at[case_id, "open_dt"],
                        "opened_current": nc.at[case_id, "open_dt"],
                        "closed_baseline": oc.at[case_id, "closed_dt"],
                        "closed_current": nc.at[case_id, "closed_dt"],
                    }
                )
    return {
        "revisions_by_year": pd.DataFrame(rows),
        "revisions_added_types": pd.DataFrame(added_rows),
        "revisions_removed_types": pd.DataFrame(removed_rows),
        "examples_redacted": pd.DataFrame(examples),
    }


# ---------------------------------------------------------------------------
# 10. Cross-system links and identity
# ---------------------------------------------------------------------------

def identity_summary(cases: pd.DataFrame) -> Dict[str, Any]:
    legacy = cases[cases["source_system"] == "legacy"]
    new_all = cases[cases["source_system"] == "new_system"]
    links = legacy["linked_new_case_id"].dropna().astype(str)
    new_ids = set(new_all["case_id"].astype(str))
    return {
        "legacy_rows": int(len(legacy)),
        "legacy_unique_case_ids": int(legacy["case_id"].nunique()),
        "legacy_ids_in_more_than_one_file": int(legacy["case_id"].duplicated().sum()),
        "legacy_open_year_differs_from_file_year": int(
            (legacy["opened_at"].dt.year.astype(str) != legacy["source_file"].astype(str).str[-4:]).sum()
        ),
        "new_system_rows": int(len(new_all)),
        "new_system_unique_case_ids": int(new_all["case_id"].nunique()),
        "ids_shared_between_systems": int(len(set(legacy["case_id"].astype(str)) & new_ids)),
        "legacy_closure_notes_citing_a_new_case": int(len(links)),
        "distinct_new_cases_cited": int(links.nunique()),
        "cited_new_cases_present_in_new_file": int(links.isin(new_ids).sum()),
    }


def source_lag(cases: pd.DataFrame, manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    by_key = {e["source_key"]: e for e in manifest["resources"]}
    rows = []
    for key in ("legacy_2025", "legacy_2026", "new_system"):
        if key not in by_key:
            continue
        group = cases[cases["source_file"].astype(str) == key]
        entry = by_key[key]
        retrieved = pd.Timestamp(entry["retrieved_at_utc"]).tz_convert("America/New_York").tz_localize(None)
        modified = entry.get("catalog_last_modified")
        modified_local = pd.Timestamp(modified, tz="UTC").tz_convert("America/New_York").tz_localize(None) if modified else pd.NaT
        last_event = group["file_last_event_at"].iloc[0]
        rows.append(
            {
                "source_file": key,
                "retrieved_boston_time": str(retrieved),
                "file_last_written_boston_time": str(modified_local),
                "latest_case_opened": str(group["opened_at"].max()),
                "latest_close_recorded": str(group["closed_at"].max()),
                "hours_from_latest_event_to_file_write": round((modified_local - last_event).total_seconds() / 3600, 1) if modified else None,
                "days_from_latest_event_to_retrieval": round((retrieved - last_event).total_seconds() / 86400, 1),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_audit(
    store: Optional[SnapshotStore] = None,
    snapshot_id: Optional[str] = None,
    baseline_id: Optional[str] = None,
    out_root: Path = DEFAULT_REPORTS,
    normalized_root: Optional[Path] = None,
    log=print,
) -> Dict[str, Any]:
    store = store or SnapshotStore(DEFAULT_STORE)
    manifest = store.load_manifest(snapshot_id)
    baseline = store.load_manifest(baseline_id) if baseline_id else None
    cases, build_report = build_cases(
        store, manifest["snapshot_id"], out_root=normalized_root or DEFAULT_NORMALIZED, log=log)
    dev = as_of(cases, FINAL_HOLDOUT_START)
    holdout = cases[cases["opened_at"] >= FINAL_HOLDOUT_START]

    out_dir = Path(out_root) / manifest["snapshot_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tables: Dict[str, pd.DataFrame] = {
        "files": table_files(cases, manifest, build_report),
        "source_month": table_source_month(cases, dev),
        "new_system_services": table_new_services(cases, dev),
        "new_system_service_month": table_new_service_month(cases),
        "legacy_department_month": table_legacy_department_month(cases),
        "legacy_recording_end": table_legacy_recording_end(cases),
        "legacy_open_by_year": table_legacy_open_by_year(cases),
        "transition_schedule": table_transition_schedule(cases),
        "closure_classes_development": table_closure_classes(dev),
        "value_sets": table_value_sets(cases),
        "clock_tests": table_clock_tests(store, manifest, baseline),
        "clock_linked_cases": table_clock_linked_cases(dev),
        "clock_street_light_reports": table_clock_streetlights(dev),
    }
    tables.update(tables_category_coverage(cases))
    if baseline is not None:
        tables.update(table_revisions(store, manifest, baseline))
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
        log(f"  wrote {name}.csv ({len(table)} rows)")

    tiers = tables["new_system_services"]["provisional_tier"].value_counts().to_dict()
    summary = {
        "snapshot_id": manifest["snapshot_id"],
        "snapshot_content_hash": manifest["content_hash"],
        "baseline_snapshot_id": baseline["snapshot_id"] if baseline else None,
        "build_id": build_report["build_id"],
        "records_hash": build_report["records_hash"],
        "schema_version": build_report["schema_version"],
        "dataset": manifest.get("dataset", {}),
        "total_rows": int(len(cases)),
        "rows_by_system": {str(k): int(v) for k, v in cases["source_system"].value_counts().items()},
        "final_holdout_start": str(FINAL_HOLDOUT_START),
        "holdout_cases_in_snapshot": int(len(holdout)),
        "holdout_cases_by_system": {str(k): int(v) for k, v in holdout["source_system"].value_counts().items() if v},
        "development_cases": int(len(dev)),
        "identity": identity_summary(cases),
        "source_lag": source_lag(cases, manifest),
        "new_system_first_case": str(cases.loc[cases["source_system"] == "new_system", "opened_at"].min()),
        "legacy_last_case": str(cases.loc[cases["source_system"] == "legacy", "opened_at"].max()),
        "new_system_services": int(tables["new_system_services"].shape[0]),
        "new_system_service_tiers": {str(k): int(v) for k, v in tiers.items()},
        "date_problem_rows": int((cases["date_problem"].astype(str) != "none").sum()),
        "warnings": manifest.get("warnings", []),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    log(f"audit written to {out_dir}")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Write the data audit tables for a snapshot.")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--snapshot", help="snapshot id (default: LATEST)")
    parser.add_argument("--baseline", help="older snapshot to compare against")
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORTS)
    args = parser.parse_args(argv)
    summary = run_audit(SnapshotStore(args.store), args.snapshot, args.baseline, args.out)
    print(json.dumps({k: summary[k] for k in ("snapshot_id", "total_rows", "development_cases", "holdout_cases_in_snapshot", "new_system_service_tiers")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
