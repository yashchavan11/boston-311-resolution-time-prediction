"""Synthetic cases of both source systems, built through the real adapters.

Used by the tests of the trained model and by the CI fixture that builds a
bundle for the container check. Nothing here comes from the City's data.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.adapters import adapt_legacy, adapt_new_system
from b311.raw_schema import LEGACY_COLUMNS, NEW_SYSTEM_COLUMNS
from tests.test_adapters import legacy_row, new_row, write_csv
from tests.test_target_and_features import history_rows, stamp


def legacy_stamp(moment) -> str:
    return f"{pd.Timestamp(moment):%Y-%m-%d %H:%M:%S}"


def legacy_rows(start="2023-01-02 09:15:00", days=1290, per_day=3, legacy_type="Request for Pothole Repair", neighborhood="Dorchester", id_base=101000000000):
    """A steady legacy stream: three in five close after a day and a half, one after twelve days, one never."""
    rows, k = [], 0
    start = pd.Timestamp(start)
    for d in range(days):
        for i in range(per_day):
            opened = start + pd.Timedelta(days=d, hours=2 * i)
            kind = k % 5
            closed = opened + pd.Timedelta(days=1, hours=12) if kind in (0, 1, 2) else opened + pd.Timedelta(days=12) if kind == 3 else None
            rows.append(legacy_row(id_base + k, legacy_stamp(opened), legacy_stamp(closed) if closed is not None else "", type=legacy_type, neighborhood=neighborhood))
            k += 1
    return rows


def new_rows(start="2026-08-01 10:00:00", days=140):
    """Three new-system services: a steady one, a quick one, and one too new for a forecast."""
    start = pd.Timestamp(start)
    rows = history_rows(start=str(start), days=days)                                             # Pothole, Dorchester
    for d in range(days):                                                                        # quick service: every case closes after three hours
        for i in range(6):
            opened = start.normalize() + pd.Timedelta(days=d, hours=9, minutes=30 + 60 * i)
            rows.append(new_row(f"BCS-{80000 + d * 6 + i:08d}", stamp(opened), stamp(opened + pd.Timedelta(hours=3)),
                                service_name="Needle Pickup", case_topic="Needle Pickup", neighborhood="Roxbury"))
    newest = start.normalize() + pd.Timedelta(days=days)
    for d in range(12):                                                                          # busy but only twelve days old: counts, no forecast
        for i in range(20):
            opened = newest - pd.Timedelta(days=12 - d) + pd.Timedelta(hours=8, minutes=30 * i)
            rows.append(new_row(f"BCS-{90000 + d * 20 + i:08d}", stamp(opened), stamp(opened + pd.Timedelta(days=1)) if i % 2 else "",
                                service_name="Rat Activity", case_topic="Rat Activity", neighborhood="Roxbury"))
    return rows


def two_system_world(folder: Path, new_start="2026-08-01 10:00:00", new_days=140, legacy_days=1290, extra_new_rows=()) -> pd.DataFrame:
    """Legacy pothole requests from January 2023 until the new system takes over, then new-system cases."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    legacy_start = pd.Timestamp(new_start).normalize() - pd.Timedelta(days=legacy_days) + pd.Timedelta(hours=9, minutes=15)
    legacy, _ = adapt_legacy(write_csv(folder / "legacy.csv", LEGACY_COLUMNS, legacy_rows(start=str(legacy_start), days=legacy_days - 10)), "legacy_2026",
                             enforce_clock_checks=False)
    new, _ = adapt_new_system(write_csv(folder / "new.csv", NEW_SYSTEM_COLUMNS, new_rows(new_start, new_days) + list(extra_new_rows)))
    return pd.concat([legacy, new], ignore_index=True)
