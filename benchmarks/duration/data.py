"""Read-only access to development data for the duration benchmark.

Two rules are enforced here, before any other code sees a row.

Development data only
    The table is cut at the start of the reserved period: a case opened on
    or after it is removed, and a closure recorded on or after it is
    hidden. The run stops if such a row is ever found afterwards. The
    reserved period has had its one evaluation, and nothing in this
    benchmark may be fitted to it or scored on it.
Nothing outside this working copy is written
    Raw snapshots and the normalised table are large, immutable and kept
    outside Git, so a second working copy of the repository has none of
    its own. They are read where they lie. If the normalised table is
    missing it is rebuilt into this benchmark's own output folder.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b311.asof import as_of
from b311.config import (
    DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES,
)
from b311.dataset import build_cases, build_id
from b311.experiments import Fold, Prepared, fold_data, prepare
from b311.features import daily_cutoffs, information_cutoff, support_status, support_table
from b311.pooled import LEGACY_FLAG, LegacyHistory, legacy_training_rows, prepare_legacy
from b311.snapshot import SnapshotStore

NAME = "duration_benchmark"
REPORTS = ROOT / "reports" / NAME
OUTPUTS = ROOT / "outputs" / NAME            # per-case forecasts: outside Git


class ReservedDataFound(RuntimeError):
    """A table holds something from the reserved period. The benchmark works on development data only."""


def data_root() -> Path:
    """The folder that holds ``snapshots/`` and ``normalized/``: ``B311_DATA_ROOT``, this working copy, or the main working copy."""
    candidates: List[Path] = []
    if os.environ.get("B311_DATA_ROOT"):
        candidates.append(Path(os.environ["B311_DATA_ROOT"]))
    candidates.append(ROOT / "data")
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        candidates.append(Path(common).parent / "data")
    except Exception:
        pass
    for candidate in candidates:
        if (candidate / "snapshots").is_dir():
            return candidate
    raise FileNotFoundError("no data folder with snapshots was found; set B311_DATA_ROOT to the folder that holds snapshots/")


def assert_development_only(frame: pd.DataFrame, what: str) -> None:
    """Stop if a table holds a case opened in the reserved period or a closure recorded in it."""
    opened_late = int((frame["opened_at"] >= FINAL_HOLDOUT_START).sum())
    closed_late = int((frame["closed_at"] >= FINAL_HOLDOUT_START).sum()) if "closed_at" in frame.columns else 0
    if opened_late or closed_late:
        raise ReservedDataFound(f"{what} holds {opened_late} cases opened and {closed_late} closures recorded on or after "
                                f"{FINAL_HOLDOUT_START:%d %B %Y}, the period reserved for the final evaluation")


@dataclass
class BenchmarkData:
    prep: Prepared                 # new-system development cases, their inputs and their outcomes at the end of development
    history: LegacyHistory         # mapped legacy cases, with the point up to which each can be trusted
    status: np.ndarray             # per new-system case: what the product would have done on the day (supported, limited, unsupported)
    build: Dict
    manifest: Dict


def load(log=print) -> BenchmarkData:
    """The pinned development snapshot, cut at the start of the reserved period, with inputs and outcomes for every new-system case."""
    root = data_root()
    store = SnapshotStore(root / "snapshots")
    manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    out_root = root / "normalized"
    if not (out_root / build_id(manifest) / "cases.parquet").exists():
        out_root = OUTPUTS / "normalized"
    cases, build = build_cases(store, DEVELOPMENT_SNAPSHOT, out_root=out_root, log=lambda _m: None)
    dev = as_of(cases, FINAL_HOLDOUT_START).reset_index(drop=True)
    del cases
    assert_development_only(dev, "the development table")
    prep = prepare(dev)
    history = prepare_legacy(dev, prep.cases, FINAL_HOLDOUT_START)
    assert_development_only(prep.cases, "the new-system table")
    assert_development_only(history.cases, "the legacy table")
    if (history.trusted_until > FINAL_HOLDOUT_START).any():
        raise ReservedDataFound("a legacy case is trusted beyond the start of the reserved period")
    log(f"development cases: {len(prep.cases):,} new-system, {len(history.cases):,} usable legacy; snapshot {manifest['snapshot_id']}")
    return BenchmarkData(prep, history, request_status(prep), build, manifest)


def request_status(prep: Prepared) -> np.ndarray:
    """Whether the product would have answered each request on the day it arrived. Opening times only, as in the strategy comparison."""
    dev = prep.cases
    service = dev["service_raw"].astype("object").fillna("unknown")
    support = support_table(dev.assign(service_raw=service), daily_cutoffs(dev["opened_at"].min(), FINAL_HOLDOUT_START))
    at_request = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(dev["opened_at"]), service])).fillna(0.0)
    at_request.index = dev.index
    return support_status(at_request, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES).to_numpy()


@dataclass
class FoldInputs:
    """Everything a contender may learn from at one training date, and the requests it then has to forecast."""

    fold: Fold
    new_x: pd.DataFrame            # new-system training cases: inputs
    new_y: pd.DataFrame            # ... and outcomes as known at the training date
    both_x: pd.DataFrame           # new-system and mapped legacy cases, with the input that says which system a row came from
    both_y: pd.DataFrame
    test_index: np.ndarray         # positions in ``prep.cases`` of the requests to forecast
    test_x: pd.DataFrame
    test_x_flagged: pd.DataFrame   # the same with the source input set to "new system"


def fold_inputs(data: BenchmarkData, fold: Fold) -> FoldInputs:
    """Training rows exactly as the strategy comparison builds them for its tree models (benchmarks/new_system/run_strategies.py)."""
    new_x, new_y, test_index = fold_data(data.prep, fold)
    legacy_x, legacy_y = legacy_training_rows(data.history, fold.train_cutoff)
    columns = list(new_x.columns)
    both_x = pd.concat([new_x.assign(**{LEGACY_FLAG: 0.0}), legacy_x[columns + [LEGACY_FLAG]]], ignore_index=True)
    both_y = pd.concat([new_y, legacy_y], ignore_index=True)
    test_x = data.prep.features.iloc[test_index].reset_index(drop=True)
    return FoldInputs(fold, new_x, new_y, both_x, both_y, test_index, test_x, test_x.assign(**{LEGACY_FLAG: 0.0}))


# ---------------------------------------------------------------------------
# The machine is shared: record what it was doing next to every timing
# ---------------------------------------------------------------------------

def machine_load() -> Dict[str, float]:
    """Free memory in GB and the number of logical processors (free memory is missing off Windows)."""
    out = {"free_memory_gb": float("nan"), "logical_cpus": float(os.cpu_count() or 0)}
    if sys.platform != "win32":
        return out

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = _Status(); status.dwLength = ctypes.sizeof(_Status)
    if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
        out["free_memory_gb"] = round(status.ullAvailPhys / 1e9, 1)
    return out
