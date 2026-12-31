"""A controlled export change can alter a forecasting information set.

Only the time representation changes. Both sources use the same suffix.
All arrival counts are invented. No download, files, training or outcomes.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from b311 import clock
from b311.features import information_cutoff

# An artificial workday pattern. Its peak and overnight share are not
# estimates of Boston traffic. Repeat each block to exercise the size gate.
HOURLY_BLOCKS = (2, 2, 1, 1, 2, 3, 8, 20, 40, 42, 42, 37,
                 35, 35, 32, 28, 25, 24, 20, 14, 11, 9, 7, 4)
DATES = {"standard": "2025-01-14", "daylight": "2025-07-15"}


def require(ok):
    if not ok:
        raise ValueError("Generated clock check failed")


def arrivals(day):
    base = pd.Timestamp(day)
    hours = pd.Series(range(24)).repeat([20 * k for k in HOURLY_BLOCKS]).reset_index(drop=True)
    moments = base + pd.to_timedelta(hours, unit="h") + pd.Timedelta(minutes=15)
    return moments.astype("datetime64[ns]")


def encode(local, *, utc):
    # The original clock is known by construction. Neither edition infers
    # its own interpretation by looking for the most favorable diagnostic.
    digits = clock.local_to_utc(local) if utc else local
    return digits.dt.strftime("%Y-%m-%dT%H:%M:%S+00")


def compare(day):
    actual = arrivals(day)
    old_text = encode(actual, utc=False)
    new_text = encode(actual, utc=True)
    for text in (old_text, new_text):
        require(clock.check_offset_labels(text, "new_system", "opening") == {"+00": len(actual)})
    old, old_missing = clock.parse_wall_clock(old_text)
    right, instant, new_missing = clock.utc_digits_to_local(new_text)
    wrong, wrong_missing = clock.parse_wall_clock(new_text)
    require(old_missing == new_missing == wrong_missing == 0)
    require(old.equals(actual) and right.equals(actual) and instant.equals(clock.local_to_utc(old)))
    require(clock.check_clock_profile(right, "generated")["checked"])
    try:
        clock.check_clock_profile(wrong, "generated")
    except clock.ClockError:
        pass
    else:
        raise ValueError("The wrong interpretation passed the profile check")

    truth = information_cutoff(actual)
    require(information_cutoff(old).equals(truth) and information_cutoff(right).equals(truth))
    mistaken = information_cutoff(wrong)
    # At or after local noon, the historical replay can use the same-day
    # 08:30 cutoff. Reading UTC digits as local can cross noon too early.
    too_late = mistaken > truth
    require((truth < actual).all() and (mistaken >= truth).all())
    return {
        "generated_filings": len(actual),
        "apparent_shift_hours": clock.clock_profile(wrong)["estimated_shift_hours"],
        "later_information_cutoff": int(too_late.sum()),
        "cutoff_after_true_filing": int((mistaken > actual).sum()),
        "corrected_cutoff_disagreements": int((information_cutoff(right) != truth).sum()),
    }


def boundary_examples():
    # Separate analytic examples. The two fall instants share one clock label.
    begin = pd.Series(["2025-03-09T06:30:00+00", "2025-11-02T05:30:00+00"])
    end = pd.Series(["2025-03-09T07:30:00+00", "2025-11-02T06:30:00+00"])
    local_a, instant_a, a = clock.utc_digits_to_local(begin)
    local_b, instant_b, b = clock.utc_digits_to_local(end)
    require(a == b == 0)
    wall = (local_b - local_a) / pd.Timedelta(minutes=1)
    elapsed = clock.elapsed_days(instant_a, instant_b) * 1440
    require(elapsed.tolist() == [60, 60] and wall.tolist() == [120, 0])
    return {label: {"calendar_minutes": int(w), "elapsed_minutes": int(t)}
            for label, w, t in zip(("spring", "fall"), wall, elapsed)}


def demo():
    return {
        "scope": "generated time representation check",
        "seasons": {label: compare(day) for label, day in DATES.items()},
        "daylight_saving": boundary_examples(),
    }


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Run without inputs")
    print(json.dumps(demo(), indent=2))
