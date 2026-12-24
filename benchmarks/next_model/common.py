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

A third rule was added on 24 December 2026, when Yash's stricter rule on
small groups was applied to this research.

Nothing leaves a study that describes fewer than 11 requests
    ``write`` is the only way a table leaves a script and ``record_run``
    the only way a ledger line does. Both look the table up in
    ``report_rule.py``, where every column is classified, hold back what
    the rule does not allow, and refuse a table or a column that is not
    classified. The studies used to print their working tables as they
    went. Those prints were written before the rule and are not held to
    it, so a study now prints nothing: ``load_development`` sends its
    output to nowhere. Read the tables it writes.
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


_TERMINAL = None


def quiet() -> None:
    """Send everything a study prints from here on to nowhere.

    The studies print tables as they compute them: closing shares of single days, counts of a service's cases in a
    week. Those lines were written before the small-group rule covered terminal output and logs, and they are not
    held to it. Rewriting some 180 print calls by hand would be the surest way to miss one. So nothing is printed:
    the tables a study writes go through the rule, and they are the result.
    """
    global _TERMINAL
    if _TERMINAL is None:
        _TERMINAL = sys.stdout
        sys.stdout = open(os.devnull, "w", encoding="utf-8")


def say(text: str) -> None:
    """One plain line to the real terminal: which study ran and where its tables are. Never a number computed from requests."""
    print(text, file=_TERMINAL or sys.stdout, flush=True)


def load_development(log=print) -> pd.DataFrame:
    """Both systems as they stood at the start of the reserved period. Nothing later is kept in memory."""
    quiet()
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
    The line is held to the small-group rule like a table: its fields are classified per experiment in ``report_rule.LEDGER``.
    """
    from b311.experiments import record
    from benchmarks.next_model import report_rule
    entry = {"experiment": experiment, "data": {"development_end": str(FINAL_HOLDOUT_START), **snapshot}, "settings": settings, "results": results,
             "seconds": round(float(seconds), 1)}
    spec = report_rule.LEDGER.get(experiment)
    if spec is None:
        raise Unclassified(f"the ledger line of {experiment} is not classified: say what each of its fields is in report_rule.LEDGER")
    try:
        entry = report_rule.apply_json(spec, entry)
    except KeyError as error:
        raise Unclassified(f"ledger line of {experiment}: {error.args[0]}") from None
    left = report_rule.check(experiment, report_rule.json_frame(entry), {experiment: spec})
    if left:
        raise SmallGroupFound(f"ledger line of {experiment}: the rule could not be met for {[(b.column, b.rule) for b in left]}")
    record(entry, ledger=REPORTS / "ledger.jsonl")
    say(f"{experiment}: recorded; tables in reports/{NAME}/")


def snapshot_of(frame: pd.DataFrame) -> Dict[str, str]:
    """The data version a table was built from, as ``load_development`` recorded it."""
    return {"snapshot_id": str(frame.attrs.get("snapshot_id", "")), "snapshot_content_hash": str(frame.attrs.get("snapshot_content_hash", ""))}


class Unclassified(KeyError):
    """A table, a column of one, or a ledger line has no entry in ``report_rule.py`` saying what it is."""


class SmallGroupFound(ValueError):
    """Something about to be written still describes fewer than 11 requests after the rule was applied."""


def write(table: pd.DataFrame, folder: Path, name: str) -> pd.DataFrame:
    """Write a report table under its classification, and return it as written.

    The table is looked up in ``report_rule.REGISTRY`` by its path below the reports folder. Everything the rule forbids
    is held back before the file is written: a count from 1 to 10 becomes "under 11", a value computed from such a group
    or a share with such a numerator or complement is left empty. Columns whose names start with an underscore exist only
    so that a share can be checked against its own denominator, and are not written. Build any further table, and any
    figure for the ledger, from what this function returns.
    """
    from benchmarks.next_model import report_rule
    folder = Path(folder)
    key = f"{folder.name}/{name}.csv"
    spec = report_rule.REGISTRY.get(key)
    if spec is None:
        raise Unclassified(f"{key} is not classified: say what each of its columns is in report_rule.py before it is written")
    try:
        out = report_rule.apply(spec, table)
    except KeyError as error:
        raise Unclassified(f"{key}: {error.args[0]}") from None
    left = report_rule.check(key, out, {key: spec})
    if left:
        raise SmallGroupFound(f"{key}: the rule could not be met for {[(b.column, b.rule) for b in left]}")
    out = out.drop(columns=[c for c in out.columns if str(c).startswith("_")])
    folder.mkdir(parents=True, exist_ok=True)
    out.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
    return out
