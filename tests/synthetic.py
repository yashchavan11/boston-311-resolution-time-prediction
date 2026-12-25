"""Deterministic toy rows. Both adapter layouts exist only in process memory."""
import csv
import io
from pathlib import Path

import pandas as pd

from b311.adapters import adapt_new_system
from b311.raw_schema import NEW_SYSTEM_COLUMNS


def write_csv(path: Path, columns, rows) -> bytes:
    """Encode a fixture in memory. The path is a descriptive label only."""
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})
        return stream.getvalue().encode("utf-8")


def legacy_row(case_id, opened, closed="", status=None, **extra):
    row = {
        "case_enquiry_id": str(case_id), "open_dt": opened, "closed_dt": closed,
        "case_status": status or ("Closed" if closed else "Open"),
        "closure_reason": extra.pop("closure_reason", f"Case Closed. Closed date : {closed} Case Resolved done" if closed else ""),
        "type": "Request for Pothole Repair", "reason": "Highway Maintenance", "subject": "Public Works Department",
        "department": "PWDx", "queue": "PWDx_Highway", "source": "Constituent Call", "neighborhood": "Dorchester",
    }
    row.update(extra)
    return row


def new_row(case_id, opened, closed="", status=None, **extra):
    row = {
        "case_id": case_id, "open_date": opened, "close_date": closed,
        "case_status": status or ("Closed" if closed else "In progress"),
        "closure_reason": extra.pop("closure_reason", "Resolved" if closed else ""),
        "service_name": "Pothole", "case_topic": "Pothole",
        "assigned_department": "Public Works Department (PWD)", "assigned_team": "Highway",
        "report_source": "BOS311", "neighborhood": "Dorchester",
    }
    row.update(extra)
    return row


def cases_from(tmp_path, rows, name="n.csv"):
    cases, _ = adapt_new_system(write_csv(tmp_path / name, NEW_SYSTEM_COLUMNS, rows))
    return cases


def stamp(moment) -> str:
    return f"{pd.Timestamp(moment)}+00"


def history_rows(start="2026-08-01 10:00:00", days=80, per_day=6, service="Pothole", neighborhood="Dorchester", id_base=0):
    """A steady stream of cases: most close after 2 days, some after 10, some never, some are transferred."""
    rows = []
    start = pd.Timestamp(start)
    k = 0
    for d in range(days):
        for i in range(per_day):
            opened = start + pd.Timedelta(days=d, hours=i)
            kind = k % 6
            if kind in (0, 1, 2):
                closed, reason = opened + pd.Timedelta(days=2), "Resolved"
            elif kind == 3:
                closed, reason = opened + pd.Timedelta(days=10), "Noted"
            elif kind == 4:
                closed, reason = opened + pd.Timedelta(hours=5), "Transitioned"
            else:
                closed, reason = None, ""
            rows.append(new_row(f"BCS-{id_base + k:08d}", stamp(opened), stamp(closed) if closed is not None else "",
                                closure_reason=reason, service_name=service, case_topic=service, neighborhood=neighborhood))
            k += 1
    return rows
