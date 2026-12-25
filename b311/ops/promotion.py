"""Fail-closed validation for paired candidate reviews and the exact bundle approved."""
from __future__ import annotations

import math
import re
from typing import Mapping

import numpy as np
import pandas as pd

from b311.ops import scoring

POINTS = [1, 3, 7]
FORECAST = [f"closed_within_{h}d" for h in POINTS]
LABEL = [f"label_{h}d" for h in POINTS]
GATES = frozenset(("P1_data_checks_passed", "P2_enough_requests",
                   "P3_not_worse_than_champion_by_more_than_1pct", "P3_not_worse_than_simple_baseline",
                   "P4_calibration_within_0.05", "P5_no_new_service_over_0.10", "P6_bundle_passes_release_check"))


class IncompleteComparison(ValueError):
    """No individual key, value or subgroup size is included in a comparison error."""


def candidate_name(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Use a short candidate name with letters, digits, dashes or underscores")
    return name


def paired(frame: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Keep exactly one forecast for every reference request, in reference order.

    Service comes from the reference cases. A sorted replay must never
    transfer its forecasts to the services occupying the same positions.
    """
    for data, needed in ((labels, ["service", *LABEL]), (frame, FORECAST)):
        if (data.empty or not data.columns.is_unique or not {"match_key", *needed} <= set(data)
                or data.match_key.isna().any() or not data.match_key.is_unique or data.match_key.eq("").any()):
            raise IncompleteComparison("Empty, duplicate or incomplete comparison input")
    if len(frame) != len(labels) or not labels.match_key.isin(frame.match_key).all():
        raise IncompleteComparison("Forecast and reference cohorts differ")
    align = frame.set_index("match_key").loc[labels.match_key].reset_index(drop=True)
    output = labels[["match_key", "service", *LABEL]].reset_index(drop=True).copy()
    if output.service.isna().any() or ("service" in align and not align.service.astype(object).equals(output.service.astype(object))):
        raise IncompleteComparison("Service alignment failed")
    if "status" in align and not align.status.eq(scoring.SUPPORTED).fillna(False).all():
        raise IncompleteComparison("Model did not support the full comparison cohort")
    try:
        forecast = align[FORECAST].to_numpy(dtype=float, na_value=np.nan)
        truth = output[LABEL].to_numpy(dtype=float, na_value=np.nan)
    except (ValueError, TypeError):
        raise IncompleteComparison("Invalid comparison values") from None
    if (not np.isfinite(forecast).all() or (forecast < 0).any() or (forecast > 1).any()
            or (np.diff(forecast, axis=1) < 0).any() or not np.isin(truth, [0, 1]).all()
            or (np.diff(truth, axis=1) < 0).any()):
        raise IncompleteComparison("Missing, invalid or incoherent probabilities or labels")
    output[FORECAST] = forecast
    output["status"] = scoring.SUPPORTED
    return output


def require_budget(receipt: Mapping, bundle) -> None:
    """Validate operator-supplied benchmark evidence against the registered resource limits.

    This checks recorded measurements, not the identity of the reviewer.
    Approval is a separate human action. Synthetic runs provide invented
    measurement fixtures and never establish hosted performance.
    """
    def positive(field, maximum):
        v = receipt.get(field)
        return type(v) in (int, float) and math.isfinite(v) and 0 < v <= maximum

    def supported_tail(size):
        # The nearest-rank p95 leaves n - ceil(.95 n) observations above
        # its position. A concurrency setting cannot stand in for a sample.
        if type(size) is not int or size <= 0:
            return False
        rank = (95 * size + 99) // 100
        return min(rank - 1, size - rank) >= 11

    if (not isinstance(receipt, Mapping) or receipt.get("manifest_sha256") != bundle.manifest_sha256
            or receipt.get("bundle_id") != bundle.bundle_id or receipt.get("recipe") != bundle.recipe
            or type(receipt.get("concurrency")) is not int or receipt["concurrency"] != 20
            or type(receipt.get("failed_requests")) is not int or receipt["failed_requests"] != 0
            or not supported_tail(receipt.get("requests"))
            or not positive("serving_cpus", 1) or not positive("memory_limit_mb", 512)
            or not positive("p95_ms", 250) or not positive("ready_seconds", 15)
            or not positive("memory_mb", 400) or not positive("refresh_seconds", 600)
            or not positive("training_cores", 4) or not positive("training_seconds", 1800)
            or sum(p.stat().st_size for p in bundle.folder.iterdir() if p.is_file()) > 50_000_000):
        raise RuntimeError("The candidate needs matching, complete evidence within the serving and training budgets")


def verify_report(report: dict, champion, name: str) -> None:
    if not report or report.get("status") != "awaiting_approval" or report.get("name") != name:
        raise RuntimeError("The candidate is not awaiting approval")
    if not report.get("candidate_bundle_id") or not report.get("candidate_manifest_sha256"):
        raise RuntimeError("The reviewed candidate has no bundle eligible for promotion")
    if (report.get("recipe") != champion.recipe or report.get("same_recipe_as_champion") is not True):
        raise RuntimeError("A different recipe requires an independently reviewed shadow study")
    identity = report.get("champion") or {}
    if (identity.get("bundle_id") != champion.bundle_id or identity.get("manifest_sha256") != champion.manifest_sha256):
        raise RuntimeError("The champion changed after comparison. Review the challenger against the current bundle")
    gates = report.get("gates") or {}
    if (set(gates) != GATES or not all(v is True for v in gates.values())
            or report.get("recommendation") != "verify_budget"):
        raise RuntimeError("The comparison gates did not pass. An override cannot replace missing evidence")


def review_record(report: dict) -> dict:
    """Minimal internal review record. Never persist per-service errors, raw case counts or training exclusions."""
    result = {key: report[key] for key in (
        "name", "recipe", "champion", "created_at_utc", "trigger", "snapshot_id", "snapshot_content_hash",
        "inputs_version", "window", "status", "recommendation", "candidate_bundle_id",
        "candidate_manifest_sha256", "same_recipe_as_champion", "gates",
    ) if key in report}
    if report.get("gates", {}).get("P2_enough_requests") is True:
        result["primary_brier"] = {key: round(float(report["metrics"][key]["primary_brier"]), 4) for key in
                                   ("champion_as_logged", "challenger_replayed", "simple_baseline_replayed")}
        result["needs_budget_check"] = True
    return result
