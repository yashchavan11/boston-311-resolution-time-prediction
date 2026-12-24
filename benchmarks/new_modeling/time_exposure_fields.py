"""M4 outputs, restricted to M3's two broad populations and its historical denominators."""
from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Table, stat

GROUP = {"question": KEY, "population": KEY, "schedule": KEY, "requests": COUNT}


def measures(*names):
    return {name: stat("requests") for name in names}


TABLES = {
    "scores": Table({**GROUP, "method": KEY, **measures("brier", "verbal_brier")}),
    "calibration": Table({**GROUP, "method": KEY, "hours": SETTING, **measures("mean_gap", "ece")}),
    "paired": Table({
        **GROUP, "opponent": KEY, "block_days": SETTING, "blocks": OTHER, "windows_improved": OTHER,
        **measures("difference", "relative_pct", "difference_low", "difference_high", "relative_low_pct", "relative_high_pct"),
    }),
    "m3_aggregate_only": Table({
        **GROUP, "method": KEY, "m3_method": KEY, **measures("m3_brier", "difference", "relative_pct"),
    }),
    "decision": Table({
        "question": KEY, "simple": KEY, "strongest": KEY, "windows_improved_against_both": OTHER,
        "service_guard": KEY, "improved_under_delay": KEY, "ambition": KEY, "screen": KEY,
    }),
    "provenance": Table({
        "study": KEY, "plan": KEY, "snapshot": KEY, "input_sha256": KEY, "m3_aggregates_sha256": KEY, "source_sha256": KEY,
        "started_utc": OTHER, "elapsed_seconds": OTHER, "exposure_seconds": OTHER, "draws": SETTING, "seed": SETTING,
        "python": OTHER, "numpy": OTHER, "pandas": OTHER, "pyarrow": OTHER,
    }),
}
