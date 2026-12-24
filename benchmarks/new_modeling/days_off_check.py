"""Check the historical holiday tables without rerunning selection or reading any later openings.

Read the frozen normalized cache through a projection. For the published
contrasts reconstruct only the matched denominators, same-day outcomes and
weighted baseline. Use disjoint bins to test what subtraction would reveal.
Do not write, print or persist the reconstructed counts.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from b311.target import EVENT_CLASSES
from benchmarks.new_modeling import days_off as study
from benchmarks.new_modeling import maturity_data as source


def _check(ok: bool) -> None:
    if not ok:
        raise ValueError("Historical holiday verification failed")


def _legacy_days(root: Path) -> pd.DataFrame:
    folder = root / "normalized" / source.BUILD
    report = source._metadata(folder / "build_report.json", source.REPORT_SHA)
    manifest = source._metadata(root / "snapshots" / "runs" / source.SNAPSHOT / "manifest.json", source.MANIFEST_SHA)
    source._check_metadata(manifest, report)
    path = folder / "cases.parquet"
    with path.open("rb") as stream:
        _check(hashlib.file_digest(stream, "sha256").hexdigest() == source.TABLE_SHA)
    field = ds.field
    start = pa.scalar(pd.Timestamp("2015-01-01"), type=source.WALL)
    stop = pa.scalar(pd.Timestamp("2026-01-01"), type=source.WALL)
    eligible = ((field("source_system") == "legacy") & (field("opened_at") >= start)
                & (field("opened_at") < stop) & field("service_raw").is_valid())
    # Never project an outcome after development or a request identifier.
    visible = (field("is_closed") & (field("closed_at_utc") < pa.scalar(source.END_UTC, type=source.UTC)))
    columns = {
        "time": field("opened_at"), "start": field("opened_at_utc"), "type": field("service_raw").cast(pa.string()),
        "end": pc.if_else(visible, field("closed_at_utc"), pa.scalar(None, type=source.UTC)),
        "kind": pc.if_else(visible, field("closure_class").cast(pa.string()), pa.scalar("")),
    }
    scanner = ds.dataset(path, format="parquet").scanner(filter=eligible, columns=columns, batch_size=65536, use_threads=False)
    groups = []
    for batch in scanner.to_batches():
        frame = batch.to_pandas(ignore_metadata=True)
        if frame.empty:
            continue
        opened = frame["time"]
        _check(opened.dt.year.isin(study.YEARS).all())
        work = opened.dt.hour.between(7, 16) & (opened.dt.dayofweek < 5)
        frame = frame.loc[work].copy()
        age = frame["end"] - frame["start"]
        event = frame["kind"].isin(EVENT_CLASSES)
        _check(not (event & age.lt(pd.Timedelta(0))).any())
        frame["date"] = frame["time"].dt.normalize()
        frame["n"] = 1
        for h in study.HOURS:
            frame[h] = (event & age.le(pd.Timedelta(hours=h))).astype("int64")
        groups.append(frame.groupby(["date", "type"])[["n", 8, 24]].sum())
    return pd.concat(groups).groupby(level=[0, 1]).sum()


def safe_partition(parts) -> bool:
    return all(x == 0 or x >= 11 for x in parts)


def _compare(per, dates, avoid, hours, row) -> bool:
    counts, expected, references = {h: 0 for h in hours}, {h: 0.0 for h in hours}, {h: 0 for h in hours}
    n = m = 0
    observed = set(per.index.get_level_values(0))
    for day in dates:
        neighbors = [day + pd.Timedelta(days=i) for i in study.NEIGHBOURS]
        keep = [d for d in neighbors if d in observed and d not in avoid]
        if day not in observed or not keep:
            continue
        left = per.loc[day]
        right = per.loc[keep].groupby(level="type").sum()
        left, right = left.align(right, join="inner", axis=0)
        n += int(left.n.sum())
        m += int(right.n.sum())
        for h in hours:
            counts[h] += int(left[h].sum())
            references[h] += int(right[h].sum())
            expected[h] += float((left.n * (right[h] / right.n)).sum())
    _check(n == int(row["requests"]) and min(n, m) >= 11)
    for h in hours:
        delta = f"difference_in_{h}h_points" if len(hours) > 1 else "difference_points"
        _check(round(100 * expected[h] / n, 1) == float(row[f"usually_closed_in_{h}h_pct"]))
        _check(round(100 * (counts[h] - expected[h]) / n, 1) == float(row[delta]))
    for total, outcomes in ((n, counts), (m, references)):
        levels = [0, *outcomes.values(), total]
        if not safe_partition(b - a for a, b in zip(levels, levels[1:])):
            return False
    return True


def verify(root=source.DEFAULT_DATA):
    per = _legacy_days(root)
    calendar = [study.named_days(year) for year in study.YEARS]
    avoided = {d for year in calendar for days in year.values() for d in days}
    with (study.FOLDER / "days.csv").open(encoding="utf8", newline="") as file:
        safe_days = [_compare(per, [d for year in calendar for d in year[r["day"]]], avoided, [8, 24], r)
                     for r in csv.DictReader(file)]
    mondays = [d for year in calendar for d in year["federal holidays (the yardstick)"] if d.weekday() == 0]
    avoided |= {d + pd.Timedelta(days=j) for d in mondays for j in range(1, 5)}
    collection = per.index.get_level_values("type") == study.COLLECTION
    safe_weeks = []
    with (study.FOLDER / "holiday_weeks.csv").open(encoding="utf8", newline="") as file:
        for row in csv.DictReader(file):
            offset = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday").index(row["weekday"])
            group = per[collection if row["requests_for"] == "missed collections" else ~collection]
            safe_weeks.append(_compare(group, [d + pd.Timedelta(days=offset) for d in mondays], avoided, [24], row))
    _check(len(safe_days) == 10 and len(safe_weeks) == 8 and all(safe_days) and all(safe_weeks))


if __name__ == "__main__":
    try:
        verify()
    except Exception:
        raise SystemExit("Historical holiday verification failed. Withhold publication.") from None
    study.say("Matched populations, contrasts and disclosure checks verified.")
