"""Small statistical helpers used by the experiments.

Paired block bootstrap
----------------------
Two models are scored on the same cases. We want to know whether the
difference in their average error is real or could be luck.

Plain idea: resample the test set many times and see how much the
difference moves. Two details matter.

*Paired*: both models are always compared on the same resampled cases, so
anything that makes a case hard for both cancels out.

*Block*: cases from the same week are not independent. A snow storm makes
every request that week slow. If single cases were resampled, the result
would look far more certain than it is. So whole weeks are resampled, each
week carrying all of its cases.

The 95% interval is the range that holds the middle 95% of the resampled
differences. If it excludes zero, the difference is unlikely to be luck.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def paired_block_bootstrap(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    blocks: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Uncertainty of ``mean(loss_a) - mean(loss_b)`` when whole blocks are resampled.

    ``loss_a`` and ``loss_b`` are per-case losses of two models on the same
    cases, in the same order. ``blocks`` labels each case's block (for
    example its opening week). A negative difference means model A is better.
    """
    loss_a = np.asarray(loss_a, dtype="float64")
    loss_b = np.asarray(loss_b, dtype="float64")
    if loss_a.shape != loss_b.shape or loss_a.shape != np.asarray(blocks).shape:
        raise ValueError("losses and blocks must have the same length")
    frame = pd.DataFrame({"a": loss_a, "b": loss_b, "block": np.asarray(blocks)})
    per_block = frame.groupby("block", sort=True).agg(sum_a=("a", "sum"), sum_b=("b", "sum"), n=("a", "size"))
    sum_a = per_block["sum_a"].to_numpy()
    sum_b = per_block["sum_b"].to_numpy()
    counts = per_block["n"].to_numpy()
    n_blocks = len(per_block)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    total_n = counts[picks].sum(axis=1)
    diffs = (sum_a[picks].sum(axis=1) - sum_b[picks].sum(axis=1)) / total_n
    point = float(loss_a.mean() - loss_b.mean())
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "difference": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_cases": int(len(frame)),
        "n_blocks": int(n_blocks),
        "share_of_resamples_below_zero": float((diffs < 0).mean()),
    }


def block_bootstrap_mean(values: np.ndarray, blocks: np.ndarray, n_resamples: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Mean of per-case values with a 95% interval from resampling whole blocks."""
    zeros = np.zeros(len(values), dtype="float64")
    out = paired_block_bootstrap(np.asarray(values, dtype="float64"), zeros, blocks, n_resamples, seed)
    return {"mean": out["difference"], "ci_low": out["ci_low"], "ci_high": out["ci_high"],
            "n_cases": out["n_cases"], "n_blocks": out["n_blocks"]}


def week_blocks(opened_at: pd.Series) -> np.ndarray:
    """Label each case with the Monday of its opening week."""
    return opened_at.dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d").to_numpy()


def error_share_by_bucket(actual_days: np.ndarray, abs_error: np.ndarray, edges, labels) -> pd.DataFrame:
    """How much of the total absolute error each duration bucket carries.

    The share of a bucket is ``count * mean_error`` for that bucket divided
    by the same sum over all buckets, which is simply its sum of absolute
    errors over the grand total.
    """
    bucket = pd.cut(pd.Series(actual_days), bins=edges, labels=labels, include_lowest=True)
    frame = pd.DataFrame({"bucket": bucket, "abs_error": abs_error})
    out = frame.groupby("bucket", observed=True)["abs_error"].agg(count="size", mae="mean", total_abs_error="sum")
    out["share_of_cases_pct"] = (100 * out["count"] / out["count"].sum()).round(2)
    out["share_of_total_error_pct"] = (100 * out["total_abs_error"] / out["total_abs_error"].sum()).round(2)
    return out.reset_index()
