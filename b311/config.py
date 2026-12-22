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

# The snapshot all development experiments are run on. Pinned so that a later
# daily refresh cannot silently change the data behind a recorded result.
DEVELOPMENT_SNAPSHOT = "20261222T165551Z"

# The snapshot that preserves the files the original 2015-2024 study used.
ORIGINAL_STUDY_SNAPSHOT = "20260311T000000Z-local-import"

# ---------------------------------------------------------------------------
# Minimum support: when the product answers, and when it declines
# ---------------------------------------------------------------------------
# For a service and a horizon of h days, "support" is the number of its cases
# opened in the last 56 days that have already been watched for h days. That
# number is known at prediction time and does not depend on any outcome.
#
# Evidence (development folds, counting model refreshed daily, 63,012 test
# cases; benchmarks/new_system/support_evidence.py writes the tables to
# reports/experiments/coverage/). "Gap" is the difference between a service's
# average forecast and the share that really closed, averaged over services:
#   support 300 or more:  gap 0.02 at every horizon
#   support 100 to 299:   gap 0.04 to 0.06
#   support 30 to 99:     gap 0.06 to 0.11
#   support under 30:     gap 0.09 to 0.19, and up to 0.6 for a single service
# So 100 is the line for a normal answer and 30 the line below which no
# number is shown.
SUPPORT_FULL_CASES = 100
SUPPORT_MIN_CASES = 30
# A service also needs some cases that are a month old before it is treated as
# established. Six services in development had 100+ cases of support for the
# 7-day question but fewer than 30 cases a month old. Their gap was twice the
# usual one (0.036 against 0.017), and one of them (Abandoned Vehicles) was
# forecast at 45% when 9% closed. The evidence is thin, six services, and the
# rule is deliberately cautious: the largest of the six, Illegal Parking, was
# forecast well in its first month and is held back by this rule all the same.
SUPPORT_MONTH_OLD_CASES = 30
SUPPORT_WINDOW_DAYS = 56   # must equal features.RATE_WINDOW_DAYS
HEADLINE_HORIZONS = (1, 3, 7)
