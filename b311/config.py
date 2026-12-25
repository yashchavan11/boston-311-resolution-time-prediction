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
