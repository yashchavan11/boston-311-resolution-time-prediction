"""Invented cases and sign controls only. No files or services are needed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from benchmarks.request_signals import open_method
from . import replay as study


def projection(rows):
    names, opened, ended, status = zip(*sorted(rows, key=lambda row: row[1]))
    filed = pd.Series(pd.to_datetime(opened), dtype="datetime64[ns]")
    stopped = pd.Series(pd.to_datetime(ended), dtype="datetime64[ns]")
    frame = pd.DataFrame({
        "source_system": study.source.NEW_SYSTEM, "service_raw": names, "neighborhood": None,
        "opened_at": filed, "opened_at_utc": local_to_utc(filed), "closed_at": stopped,
        "closed_at_utc": local_to_utc(stopped), "is_closed": stopped.notna(), "closure_class": status,
    })
    study.source.validate_development(frame)
    return frame


def history():
    rows = []
    for i in range(90, 0, -1):
        day = study.START.normalize() - pd.Timedelta(days=i)
        for name in ("Steady", "Newly eligible", study.WITHHELD):
            if name == "Newly eligible" and i > 37:
                continue
            for minute, (hours, status) in enumerate(((8, RESOLVED), (72, RESOLVED), (12, TRANSFERRED),
                                                       (96, RESOLVED), (None, NOT_CLOSED))):
                opened = day + pd.Timedelta(minutes=minute)
                ended = opened + pd.Timedelta(hours=hours) if hours is not None else pd.NaT
                rows.append((name, opened, ended, status))
    rows.append(("Sparse", study.START - pd.Timedelta(days=45), pd.NaT, NOT_CLOSED))
    return projection(rows)


def control():
    """Exercise the reviewed implementation before a development run can open a source."""
    study.require([study.headline(x) for x in (0.2, 0.5, 0.5001)] == [study.UNUSUAL, study.LONGER, study.USUAL],
                  "Threshold control failed")
    for code, expected in ((study.UNUSUAL, (0, 1.3)), (study.LONGER, (0.2, 0.5)), (study.USUAL, (0.7, 0))):
        values = study.loss([code, code], np.array([False, True]))
        study.require(np.array_equal(values, expected), "Loss control failed")
    morning = study.START.normalize() + pd.Timedelta(hours=8, minutes=30)
    known = study.known_history(history(), morning)
    method = open_method.OpenMethod(open_method.build(known, morning))
    current = study.service_catalog(known, morning, study.START, method)
    study.require(set(current) == {"Steady", "Newly eligible"} and current["Steady"][1] == study.LONGER,
                  "Invented eligibility or simple benchmark failed")
    # The clock rolls back that Sunday. The 72-hour reference falls at 13:00, not noon.
    opened, _ = study.instants(pd.Timestamp("2026-11-01 12:00"))
    study.require(opened.hour == 13, "Elapsed hour control failed")
