"""Project-wide constants that must not drift between modules."""

from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# Final holdout
# ---------------------------------------------------------------------------
# Every case opened at or after this Boston wall-clock time is reserved for
# the one-time final evaluation. It was fixed on 2026-12-22 from intake
# counts alone, before any outcome (closure, duration, closure reason) of
# those cases had been analysed.
#
# Why this date: the last services moved to the new system on 2026-11-05,
# and legacy intake stopped on 2026-11-10. Starting the holdout on Monday
# 2026-11-23 keeps the three most recent full weeks whose 7-day outcome was
# already known on 2026-12-22 (about 12,600 cases) for the final test, and
# leaves the late-migrating services at least 18 days of new-system history
# to learn from.
#
# Development work may use only cases opened before this time, and must
# also hide any closure recorded at or after it (see b311.asof.as_of), so
# that nothing about the holdout period reaches a model or a design choice.
FINAL_HOLDOUT_START = pd.Timestamp("2026-11-23 00:00:00")

# Horizons (days) at which "closed within h days" is reported.
HORIZON_DAYS = (1, 3, 7, 14, 30)

# Provisional descriptive tiers for how much new-system history a service has.
# These describe the data. The rule that decides which requests the product
# will answer is set later, from development results.
TIER_RULES = (
    ("established", 1000, 120),  # name, min development cases, min days of history
    ("developing", 200, 45),
    ("new", 50, 0),
)
TIER_SPARSE = "sparse"
