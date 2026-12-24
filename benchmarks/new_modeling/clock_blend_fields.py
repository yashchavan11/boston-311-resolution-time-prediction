"""M2 aggregate output contract. No new service, age, geographic or post-policy cross-tabs."""
from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Table, stat


def measures(*columns):
    return {k: stat("requests") for k in columns}


BASE = {"question": KEY, "population": KEY, "method": KEY, "requests": COUNT}
TABLES = {
    "clock_blend/scores.csv": Table({**BASE, **measures("brier", "verbal_brier", "optimism_loss")}),
    "clock_blend/pairs.csv": Table({
        **BASE, "comparator": KEY, "block_days": SETTING, "blocks": OTHER,
        **measures("difference", "relative_pct", "difference_low", "difference_high",
                   "relative_low_pct", "relative_high_pct"),
    }),
    "clock_blend/calibration.csv": Table({**BASE, "hours": SETTING, **measures("mean_gap", "ece", "verbal_gap")}),
    "clock_blend/folds.csv": Table({"fold": KEY, "method": KEY, "requests": COUNT,
                                     **measures("brier", "vs_simple", "vs_incumbent")}),
    "clock_blend/decision.csv": Table({"question": KEY, "method": KEY, "strongest_simple": KEY, "screen": KEY,
                                       "ambition": KEY, "broad_service_check": KEY}),
    "clock_blend/provenance.csv": Table({
        "plan": KEY, "snapshot": KEY, "development_sha256": KEY, "e4_sha256": KEY, "code_sha256": KEY,
        "started_utc": OTHER, "seconds": OTHER, "seed": SETTING, "draws": SETTING, "python": OTHER,
        "numpy": OTHER, "pandas": OTHER, "scipy": OTHER,
    }),
}
