"""Shared code of the next-model research.

The research asks what a later model should do differently. It runs on
development data only and changes nothing in the released model.

Two rules are enforced here, before any other code sees a row.

Development data only
    The table is cut at the start of the reserved period: a case opened on
    or after it is removed, and a closure recorded on or after it is
    hidden. The run stops if such a row is ever found afterwards. The
    reserved period has had its one evaluation. Nothing here is fitted to
    it, scored on it or tuned against its result. A candidate that comes
    out of this research is judged on cases that do not exist yet.
Nothing outside this working copy is written
    Raw snapshots, the normalised table and the forecasts stored by the
    strategy comparison are read where they lie.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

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
from b311.experiments import Prepared, prepare
from b311.features import daily_cutoffs, information_cutoff, support_status, support_table
from b311.snapshot import SnapshotStore
from b311.stats import paired_block_bootstrap, week_blocks

NAME = "next_model"
REPORTS = ROOT / "reports" / NAME
OUTPUTS = ROOT / "outputs" / NAME            # per-case tables: outside Git

REFERENCE = "service_curve_daily"
SLOT_CURVE = "curve_daily_time_slot"
TREES = "gbm_joint_flag"
RELEASED = "blend_slot_curve_joint_gbm"
NAMES = {
    REFERENCE: "Reference: service curve, recounted daily",
    SLOT_CURVE: "Time-slot curve (counting half of the released model)",
    TREES: "Survival trees on both systems (trained half of the released model)",
    RELEASED: "Released model: the average of the two halves",
}


class ReservedDataFound(RuntimeError):
    """A table holds something from the reserved period. The research works on development data only."""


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


def load_development(log=print) -> pd.DataFrame:
    """Both systems as they stood at the start of the reserved period. Nothing later is kept in memory."""
    root = data_root()
    store = SnapshotStore(root / "snapshots")
    manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    out_root = root / "normalized"
    if not (out_root / build_id(manifest) / "cases.parquet").exists():
        out_root = OUTPUTS / "normalized"
    cases, _build = build_cases(store, DEVELOPMENT_SNAPSHOT, out_root=out_root, log=lambda _m: None)
    dev = as_of(cases, FINAL_HOLDOUT_START).reset_index(drop=True)
    del cases
    assert_development_only(dev, "the development table")
    dev.attrs["snapshot_id"] = manifest["snapshot_id"]; dev.attrs["snapshot_content_hash"] = manifest["content_hash"]
    log(f"development table: {len(dev):,} cases; snapshot {manifest['snapshot_id']}")
    return dev


def load_new_system(dev: Optional[pd.DataFrame] = None, log=print) -> Prepared:
    """New-system development cases with their inputs and their outcomes at the end of development."""
    dev = load_development(log) if dev is None else dev
    prep = prepare(dev)
    assert_development_only(prep.cases, "the new-system table")
    prep.snapshot = snapshot_of(dev)                                  # the data version, for the ledger
    return prep


def request_status(prep: Prepared) -> np.ndarray:
    """Whether the product would have answered each request on the day it arrived. Opening times only, as in the strategy comparison."""
    dev = prep.cases
    service = dev["service_raw"].astype("object").fillna("unknown")
    support = support_table(dev.assign(service_raw=service), daily_cutoffs(dev["opened_at"].min(), FINAL_HOLDOUT_START))
    at_request = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(dev["opened_at"]), service])).fillna(0.0)
    at_request.index = dev.index
    return support_status(at_request, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES).to_numpy()


def stored_forecasts(experiment: str, models: Optional[Sequence[str]] = None, with_curves: bool = False) -> Dict[str, pd.DataFrame]:
    """Per-request forecasts stored by an experiment of the product work, by model, indexed by the request's position in the development table.

    ``e4_strategies`` is written by benchmarks/new_system/run_strategies.py and ``e1_model_families`` by
    benchmarks/new_system/run_experiments.py. They are kept outside Git. Rerun those scripts to regenerate them.
    """
    path = data_root().parent / "outputs" / "experiments" / experiment / "predictions.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the experiment that writes it first (see docs/product/experiments.md)")
    columns = ["model", "fold", "row"] + [f"closed_within_{h}d" for h in (1, 3, 7, 14, 30)] + (["cif"] if with_curves else [])
    table = pd.read_parquet(path, columns=columns)
    if models is not None:
        table = table[table["model"].isin(list(models))]
    return {name: part.drop(columns=["model"]).set_index("row").sort_index() for name, part in table.groupby("model", sort=False)}


def murphy(probability: np.ndarray, outcome: np.ndarray, bands: int = 20) -> Dict[str, float]:
    """Split a Brier score into the part the forecaster cannot avoid, the part earned and the part wasted.

    uncertainty   how unpredictable the outcome is by itself: share closed times share not closed. The score of always saying the overall share.
    resolution    how far the forecasts, grouped into bands, pull apart from the overall share. Earned: it is subtracted.
    reliability   how far each band's average forecast is from what happened in that band. Wasted: it is added. Zero when "80%" means 80%.

    Brier score = uncertainty - resolution + reliability, up to the small error of grouping forecasts into bands (returned as ``within_band``).
    """
    p = np.asarray(probability, dtype="float64"); y = np.asarray(outcome, dtype="float64")
    edges = np.linspace(0.0, 1.0, bands + 1)
    band = np.clip(np.digitize(p, edges[1:-1]), 0, bands - 1)
    frame = pd.DataFrame({"band": band, "p": p, "y": y})
    table = frame.groupby("band").agg(n=("y", "size"), mean_p=("p", "mean"), mean_y=("y", "mean"))
    base = y.mean(); weight = table["n"] / len(y)
    reliability = float((weight * (table["mean_p"] - table["mean_y"]) ** 2).sum())
    resolution = float((weight * (table["mean_y"] - base) ** 2).sum())
    uncertainty = float(base * (1.0 - base))
    score = float(np.mean((p - y) ** 2))
    return {"brier": score, "uncertainty": uncertainty, "resolution": resolution, "reliability": reliability,
            "within_band": score - (uncertainty - resolution + reliability)}


def paired(loss_a: np.ndarray, loss_b: np.ndarray, opened_at: pd.Series) -> Dict[str, float]:
    """Difference of two per-request losses on the same requests, with a 95% interval from resampling calendar weeks."""
    return paired_block_bootstrap(np.asarray(loss_a, dtype="float64"), np.asarray(loss_b, dtype="float64"), week_blocks(opened_at.reset_index(drop=True)))


def record_run(experiment: str, snapshot: Dict[str, str], settings: Dict, results: Dict, seconds: float) -> None:
    """Append one line to reports/next_model/ledger.jsonl: what was run, on which data, by which code, with what result.

    Every run is recorded, also the ones whose candidate lost. ``b311.experiments.record`` adds the time and the code revision.
    """
    from b311.experiments import record
    record({"experiment": experiment, "data": {"development_end": str(FINAL_HOLDOUT_START), **snapshot}, "settings": settings, "results": results,
            "seconds": round(float(seconds), 1)}, ledger=REPORTS / "ledger.jsonl")


def snapshot_of(frame: pd.DataFrame) -> Dict[str, str]:
    """The data version a table was built from, as ``load_development`` recorded it."""
    return {"snapshot_id": str(frame.attrs.get("snapshot_id", "")), "snapshot_content_hash": str(frame.attrs.get("snapshot_content_hash", ""))}


def write(table: pd.DataFrame, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
