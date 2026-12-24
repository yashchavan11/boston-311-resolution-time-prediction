"""Explicit report fields for M1. No wildcard columns or case-level keys."""
from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Table, stat

# These are statistics on the same paired requests, including endpoints of
# block-resampling intervals on *sums over weeks*. No request percentile leaves M1.
_PAIR = {
    "control_brier": stat("requests"),
    "mature_brier": stat("requests"),
    "difference": stat("requests"),
    "relative_pct": stat("requests"),
}
TABLES = {
    "maturity/comparisons.csv": Table({
        "population": KEY, "question": KEY, "method": KEY, "availability": KEY, "block_days": SETTING,
        "requests": COUNT, "blocks": OTHER, **_PAIR,
        "difference_low": stat("requests"), "difference_high": stat("requests"),
        "relative_low_pct": stat("requests"), "relative_high_pct": stat("requests"),
        "strongest_control": KEY, "vs_strongest_control_pct": stat("requests"),
    }),
    "maturity/folds.csv": Table({
        "fold": KEY, "requests": COUNT, **_PAIR,
    }),
    "maturity/calibration.csv": Table({
        "population": KEY, "horizon_hours": SETTING, "method": KEY, "requests": COUNT,
        "control_gap": stat("requests"), "mature_gap": stat("requests"),
        "control_ece": stat("requests"), "mature_ece": stat("requests"),
    }),
    "maturity/provenance.csv": Table({
        "study": KEY, "plan_commit": KEY, "code_sha256": KEY, "snapshot": KEY, "build": KEY,
        "table_sha256": KEY, "python": OTHER, "numpy": OTHER, "pandas": OTHER, "pyarrow": OTHER,
        "resamples": SETTING, "seed": SETTING, "started_at_utc": OTHER, "elapsed_seconds": OTHER, "primary_screen": KEY,
    }),
}
