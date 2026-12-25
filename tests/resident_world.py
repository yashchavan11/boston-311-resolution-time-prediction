"""An invented city for the resident pages: issue types that close quickly, in days, slowly, or hardly at all.

Used by the tests of the answers a resident reads, by the browser tests of
the pages, and by the preview that is recorded for review. Nothing here
comes from the City's data. The issue type and neighborhood names are the
City's public labels, so that the pages are tried with names of realistic
length. How long each type takes is made up.

    cases = resident_cases(folder, now)                 # through the real adapter
    resident_bundle(folder / "bundle", cases, now)      # a bundle the service can load

The rows pass the adapter's own checks, including the one that opening
hours must look like Boston local time, so they are drawn from the hourly
pattern that check compares against.
"""

import random
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.adapters import adapt_new_system
from b311.clock import REFERENCE_HOUR_SHARES
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.release import build_bundle
from tests.test_adapters import new_row, write_csv
from tests.test_target_and_features import stamp

NEIGHBORHOODS = ("Dorchester", "Roxbury", "Jamaica Plain", "South Boston", "East Boston", "Allston", "Back Bay", "Roslindale")
FIRST_NUMBER = 5 * 10**7  # Generated within the temporary fixture only.

# (issue type, requests per day, [(share, kind, shortest, longest in hours)], how many days of history)
# kind: "resolved" or "noted" close the request, "moved" hands it to another team, "open" leaves it open.
DAYS = 24.0
SERVICES = (
    ("Illegal Parking", 70, [(0.86, "resolved", 0.5, 6), (0.10, "noted", 2, 30), (0.04, "open", 0, 0)], 120),     # by far the busiest type
    ("Missed Waste Pick-up", 10, [(0.70, "resolved", 3, 30), (0.20, "resolved", 30, 4 * DAYS), (0.05, "moved", 1, 10), (0.05, "open", 0, 0)], 120),
    ("Needle Pickup", 6, [(0.97, "resolved", 1, 5), (0.03, "open", 0, 0)], 120),
    ("Pothole", 12, [(0.50, "resolved", 1 * DAYS, 7 * DAYS), (0.22, "resolved", 7 * DAYS, 24 * DAYS), (0.06, "noted", 2, 2 * DAYS),
                     (0.07, "moved", 2, 3 * DAYS), (0.15, "open", 0, 0)], 120),
    ("Street Light Outage", 8, [(0.30, "resolved", 2 * DAYS, 9 * DAYS), (0.32, "resolved", 9 * DAYS, 40 * DAYS), (0.38, "open", 0, 0)], 120),
    ("Litter & Debris", 9, [(0.62, "resolved", 4, 40), (0.18, "resolved", 40, 6 * DAYS), (0.08, "noted", 1, 20), (0.12, "open", 0, 0)], 120),
    ("Sidewalk Repair", 5, [(0.10, "resolved", 3 * DAYS, 14 * DAYS), (0.12, "resolved", 30 * DAYS, 80 * DAYS), (0.05, "moved", 1 * DAYS, 5 * DAYS),
                           (0.73, "open", 0, 0)], 120),
    ("Abandoned Vehicles", 8, [(0.25, "resolved", 5 * DAYS, 13 * DAYS), (0.30, "resolved", 13 * DAYS, 29 * DAYS), (0.45, "open", 0, 0)], 38),    # under six weeks on record
    ("Illegal Graffiti", 20, [(0.50, "resolved", 6, 3 * DAYS), (0.50, "open", 0, 0)], 12),          # busy, but only twelve days old: counts, no estimate
    ("Bridge Maintenance", 0, [], 0),                                                                # five requests in all: no number at all
)
REASONS = {"resolved": "Resolved", "noted": "Noted", "moved": "Transitioned"}

# Deliberately separate from the small contract fixture. These distributions
# vary the stories in the private menu, and have no empirical interpretation.
DEMO_SERVICES = (
    ("Fallen Tree or Branches", 7, [(.72, "resolved", 2, 12 * DAYS), (.28, "open", 0, 0)], 110),
    ("Construction Debris", 5, [(.57, "resolved", 6, 8 * DAYS), (.18, "moved", 2, 3 * DAYS), (.25, "open", 0, 0)], 110),
    ("Overflowing Trash", 6, [(.80, "resolved", 1, 2 * DAYS), (.20, "open", 0, 0)], 110),
    ("Park Groundskeeping", 5, [(.60, "resolved", 2 * DAYS, 16 * DAYS), (.15, "moved", 1, 20), (.25, "open", 0, 0)], 110),
    ("Pruning Request", 8, [(.67, "resolved", 2 * DAYS, 21 * DAYS), (.33, "open", 0, 0)], 110),
    ("Illegal Dumping or Disposal", 5, [(.70, "resolved", 3, 4 * DAYS), (.30, "open", 0, 0)], 110),
    ("Improper Trash Storage", 6, [(.90, "resolved", 1, 11), (.10, "open", 0, 0)], 110),
)


def resident_rows(now: pd.Timestamp, seed: int = 311, *, established_graffiti: bool = False, demo_catalog: bool = False) -> List[dict]:
    """The raw rows, as the City's file would hold them, ending a few hours before ``now``."""
    rng = random.Random(seed)
    now = pd.Timestamp(now)
    newest = now - pd.Timedelta(hours=5)
    hours = list(range(24))
    rows, number = [], FIRST_NUMBER
    for name, per_day, outcomes, history_days in SERVICES + (DEMO_SERVICES if demo_catalog else ()):
        if established_graffiti and name == "Illegal Graffiti":
            history_days = 120  # In the demo the hold, rather than sample size, must decide.
        first_day = (now - pd.Timedelta(days=history_days)).normalize()
        for day in range(history_days + 1):
            for _ in range(per_day):
                opened = first_day + pd.Timedelta(days=day, hours=rng.choices(hours, weights=REFERENCE_HOUR_SHARES)[0], minutes=rng.randrange(60))
                if opened >= newest:
                    continue
                draw, kind, shortest, longest = rng.random(), "open", 0.0, 0.0
                for share, outcome, low, high in outcomes:
                    if draw < share:
                        kind, shortest, longest = outcome, low, high
                        break
                    draw -= share
                closed = None if kind == "open" else opened + pd.Timedelta(hours=rng.uniform(shortest, longest))
                if closed is not None and closed >= newest:
                    closed = None                                        # it had not happened yet when the file was written
                number += 1
                rows.append(new_row(f"BCS-{number:08d}", stamp(opened), stamp(closed.floor("s")) if closed is not None else "",
                                    closure_reason=REASONS[kind] if closed is not None else "", service_name=name, case_topic=name,
                                    neighborhood=rng.choice(NEIGHBORHOODS)))
    for i in range(5):
        number += 1
        rows.append(new_row(f"BCS-{number:08d}", stamp(now - pd.Timedelta(days=20 - 3 * i, hours=3)), service_name="Bridge Maintenance", case_topic="Bridge Maintenance",
                            neighborhood=NEIGHBORHOODS[i]))
    return rows


def resident_cases(folder: Path, now: pd.Timestamp, seed: int = 311, *, established_graffiti: bool = False, demo_catalog: bool = False) -> pd.DataFrame:
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    rows = resident_rows(now, seed, established_graffiti=established_graffiti, demo_catalog=demo_catalog)
    fixture = write_csv(folder / "invented.csv", NEW_SYSTEM_COLUMNS, rows)
    cases, _ = adapt_new_system(fixture, source_file="invented_resident_preview")
    cases.attrs["invented_resident_preview"] = True
    return cases


def resident_bundle(folder: Path, cases: pd.DataFrame, now: pd.Timestamp, recipe: str = "curve_daily_time_slot", trained=None,
                    policy: Optional[dict] = None) -> dict:
    """Invented counting fixture with a reproducible clock. No release may carry this preview table."""
    cutoff = pd.Timestamp(now) - pd.Timedelta(hours=4, minutes=30)
    extra = {"trained": trained} if trained is not None else {}
    if policy is not None:
        extra["policy"] = policy
    made = pd.Timestamp(now).tz_localize("America/New_York", ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
    extra["created_at_utc"] = made.strftime("%Y-%m-%dT%H:%M:%SZ")
    return build_bundle(cases, Path(folder), model_version="invented-city", recipe=recipe, as_of_time=cutoff,
                        evaluation={"summary": "Invented data. These figures say nothing about Boston.", "tables": [], "known_limits": []},
                        provenance={"snapshot_id": "invented"}, open_requests=True, **extra)
