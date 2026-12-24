"""M3 publishes the same aggregate populations as M1 and M2, with no new intersections."""
from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Table, stat

BASE = {"question": KEY, "population": KEY, "schedule": KEY, "requests": COUNT}
TABLES = {
    "publication_replay/scores.csv": Table({
        **BASE, "method": KEY, "brier": stat("requests"), "verbal_brier": stat("requests"),
    }),
    "publication_replay/comparisons.csv": Table({
        **BASE, "opponent": KEY, "block_days": SETTING, "blocks": OTHER,
        "difference": stat("requests"), "relative_pct": stat("requests"), "difference_low": stat("requests"),
        "difference_high": stat("requests"), "relative_low_pct": stat("requests"), "relative_high_pct": stat("requests"),
        "windows_improved": OTHER,
    }),
    "publication_replay/calibration.csv": Table({
        **BASE, "method": KEY, "hours": SETTING, "mean_gap": stat("requests"), "ece": stat("requests"),
    }),
    "publication_replay/decision.csv": Table({
        "question": KEY, "simple": KEY, "both_won_in_windows": OTHER, "service_guard": KEY,
        "improved_under_delay": KEY, "screen": KEY, "ambition": KEY,
    }),
    "publication_replay/provenance.csv": Table({
        "plan": KEY, "snapshot": KEY, "development_sha256": KEY, "code_sha256": KEY,
        "started_utc": OTHER, "seconds": OTHER, "fit_seconds": OTHER, "seed": SETTING, "draws": SETTING,
        "rounds": SETTING, "tree_seed": SETTING, "threads": SETTING, "python": OTHER,
        "numpy": OTHER, "pandas": OTHER, "lightgbm": OTHER,
    }),
}
