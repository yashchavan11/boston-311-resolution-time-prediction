"""Run O1 once from the pinned local development build.

From the worktree root use python -m benchmarks.open_landmarks.run --development.
The default destination is ignored. --publish creates the aggregate reports
locally. The runner never overwrites a report or writes a request, daily model,
identifier, forecast file or log of residents' questions.
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from benchmarks.open_landmarks import maturity_data as data
from benchmarks.open_landmarks.replay import PINNED, PLAN, REFERENCE, SEED, replay, require, verify_pins
from benchmarks.open_landmarks.reporting import DRAWS, TABLES, build_tables, checked, reconcile
from benchmarks.request_signals import common, open_method, open_screens
from benchmarks.request_signals import report_fields as rf


def source_hash() -> str:
    digest = hashlib.sha256()
    names = {
        *PINNED, "benchmarks/open_landmarks/reporting.py", "benchmarks/open_landmarks/replay.py",
        "benchmarks/open_landmarks/run.py", "benchmarks/request_signals/common.py",
        "benchmarks/request_signals/report_fields.py", "b311/asof.py", "b311/features.py",
        "b311/config.py", "b311/clock.py", "b311/closure.py", "b311/target.py",
    }
    for name in sorted(names):
        digest.update(name.encode("utf-8") + b"\x00")
        digest.update((data.ROOT / name).read_bytes().replace(b"\r\n", b"\n") + b"\x00")
    return digest.hexdigest()


def provenance(started: str, seconds: float) -> pd.DataFrame:
    """Nothing derived from request rows is permitted in this record."""
    row = {
        "study": "O1", "plan": PLAN, "reference": REFERENCE, "contract": open_screens.VERSION, "method": open_method.METHOD,
        "snapshot": data.SNAPSHOT, "build": data.BUILD, "input_sha256": data.TABLE_SHA, "study_sha256": source_hash(),
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pa.__version__,
        "started_at_utc": started, "elapsed_seconds": round(seconds, 2), "seed": SEED, "draws": DRAWS,
    }
    table = pd.DataFrame([row])
    require(set(row) == set(TABLES["provenance"].fields) and not rf.check("provenance", table, TABLES),
            "unregistered metadata")
    return table


def write_reports(tables: dict[str, pd.DataFrame], folder: Path, started: str, seconds: float) -> None:
    require({"coverage", "loss"} <= set(tables) <= set(TABLES) - {"provenance"}, "unexpected panels")
    safe = {name: checked(name, frame) for name, frame in tables.items()}
    reconcile(safe)
    safe["provenance"] = provenance(started, seconds)
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in safe.items():
        common.write(table, folder, name, spec=TABLES[name])


def run(folder: Path) -> None:
    require(not folder.exists(), "existing output")
    verify_pins()
    before = source_hash()
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tic = time.perf_counter()
    cases = data.load_development()
    observed = replay(cases, progress=lambda: print("O1 is checking daily resident screens in date order.", flush=True))
    require(np.unique(observed.weeks).tolist() == list(range(13)), "incomplete filing calendar")
    tables = build_tables(observed)
    require(source_hash() == before, "study implementation changed during execution")
    write_reports(tables, folder, started, time.perf_counter() - tic)
    print("O1 complete. Verified aggregate tables written.", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", required=True)
    parser.add_argument("--publish", action="store_true", help="Create local reviewed report files")
    options = parser.parse_args(argv)
    folder = data.ROOT / ("reports" if options.publish else "outputs") / "open_landmarks"
    if folder.exists():
        print("O1 refused to overwrite an existing run.")
        return 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run(folder)
    except Exception:
        # Never format an exception from Arrow, a source field, a service
        # name, an assertion or the method's private state into the log.
        print("O1 stopped. Input, computation or disclosure checks failed. No source details shown.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
