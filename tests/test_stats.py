"""Tests for the paired block bootstrap and the error-share table."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.stats import block_bootstrap_mean, error_share_by_bucket, paired_block_bootstrap, week_blocks


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------

class TestBootstrap:
    def test_detects_a_real_difference_and_not_a_fake_one(self):
        rng = np.random.default_rng(0)
        blocks = np.repeat(np.arange(40), 200)
        week_effect = np.repeat(rng.normal(0, 0.3, 40), 200)       # some weeks are hard for every model
        base = np.abs(rng.normal(1.0, 0.5, 8000) + week_effect)
        better = base - 0.05
        same = base + rng.normal(0, 0.01, 8000)
        real = paired_block_bootstrap(better, base, blocks)
        assert real["difference"] == pytest.approx(-0.05, abs=1e-9) and real["ci_high"] < 0
        fake = paired_block_bootstrap(same, base, blocks)
        assert fake["ci_low"] < 0 < fake["ci_high"]

    def test_blocks_widen_the_interval_when_weeks_differ(self):
        rng = np.random.default_rng(3)
        blocks = np.repeat(np.arange(30), 300)
        # Model A is worse only in some weeks: the difference is tied to the week, not the case.
        gap = np.repeat(rng.normal(0.0, 0.2, 30), 300)
        a = 1.0 + gap + rng.normal(0, 0.05, 9000); b = np.ones(9000)
        by_week = paired_block_bootstrap(a, b, blocks)
        by_case = paired_block_bootstrap(a, b, np.arange(9000))
        assert (by_week["ci_high"] - by_week["ci_low"]) > 5 * (by_case["ci_high"] - by_case["ci_low"])

    def test_week_blocks(self):
        opened = pd.Series(pd.to_datetime(["2026-11-09 00:00", "2026-11-15 23:59", "2026-11-16 00:00"]))
        assert week_blocks(opened).tolist() == ["2026-11-09", "2026-11-09", "2026-11-16"]

    def test_error_share(self):
        actual = np.array([0.5, 0.5, 0.5, 50.0]); err = np.array([1.0, 1.0, 1.0, 37.0])
        table = error_share_by_bucket(actual, err, [0, 30, 90], ["short", "long"])
        long = table[table["bucket"] == "long"].iloc[0]
        assert long["share_of_cases_pct"] == 25.0 and long["share_of_total_error_pct"] == 92.5

    def test_mean_with_interval(self):
        rng = np.random.default_rng(2)
        values = rng.normal(3.0, 1.0, 5000)
        out = block_bootstrap_mean(values, np.repeat(np.arange(50), 100))
        assert out["ci_low"] < 3.0 < out["ci_high"] and out["mean"] == pytest.approx(values.mean())

    def test_length_mismatch_is_an_error(self):
        with pytest.raises(ValueError):
            paired_block_bootstrap(np.ones(3), np.ones(4), np.arange(3))
