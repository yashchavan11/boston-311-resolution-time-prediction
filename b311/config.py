"""Prediction horizons and support criteria used throughout the serving core."""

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

SUPPORT_FULL_CASES = 100
SUPPORT_MIN_CASES = 30
# A newly introduced service may acquire many filings before a full
# month of outcomes exists. Require older examples as a separate guard.
SUPPORT_MONTH_OLD_CASES = 30
SUPPORT_WINDOW_DAYS = 56   # must equal features.RATE_WINDOW_DAYS
HEADLINE_HORIZONS = (1, 3, 7)
