"""Shared code of the request-signals research.

The research asks whether information beyond the issue type, the place
and the clock makes a forecast better: what the resident wrote, a photo,
a few structured answers, and what the City's own operations were doing
at the time. It changes nothing in the released model.

Three rules are enforced here, before any other code sees a row.

Development data only, for anything that is fitted, tuned or compared
    The table is cut at the start of the reserved period: a case opened on
    or after it is removed and a closure recorded on or after it is hidden.
    A run stops if such a row is found afterwards. The reserved period has
    had its one evaluation and is not scored again. A candidate that comes
    out of this research is judged on cases opened after the protocol for
    that judgment was committed.
Nothing outside this working copy is written
    Raw snapshots, the normalised table and stored forecasts are read where
    they lie.
What a resident wrote stays on this machine
    Per-case tables go to ``outputs/request_signals/`` which Git ignores.
    Reports hold counts and shares, with small groups suppressed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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

NAME = "request_signals"
REPORTS = ROOT / "reports" / NAME
OUTPUTS = ROOT / "outputs" / NAME            # per-case tables and anything a resident wrote: outside Git
PRIVATE = OUTPUTS / "private"                # redacted text, case numbers, photo timings
OPEN311_STATE = OUTPUTS / "open311"          # the client's call log, call gate and access-denied marker

REFERENCE = "service_curve_daily"
SLOT_CURVE = "curve_daily_time_slot"
NEIGHBORHOOD_CURVE = "curve_daily_neighborhood"
TREES = "gbm_joint_flag"
RELEASED = "blend_slot_curve_joint_gbm"

SMALL_GROUP = 11        # a table cell built from fewer requests than this is not written to a report

FOCUS_SERVICES = ("Illegal Parking", "Litter & Debris", "Illegal Graffiti", "Sidewalk Repair")


class ReservedDataFound(RuntimeError):
    """A table holds something from the reserved period. Fitting and comparing use development data only."""


def data_root() -> Path:
    """The folder that holds ``snapshots/`` and ``normalized/``: ``B311_DATA_ROOT``, this working copy, or the main working copy."""
    candidates: List[Path] = []
    if os.environ.get("B311_DATA_ROOT"):
        candidates.append(Path(os.environ["B311_DATA_ROOT"]))
    candidates.append(ROOT / "data")
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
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
    dev.attrs["snapshot_id"] = manifest["snapshot_id"]
    dev.attrs["snapshot_content_hash"] = manifest["content_hash"]
    log(f"development table: {len(dev):,} cases; snapshot {manifest['snapshot_id']}")
    return dev


def load_new_system(dev: Optional[pd.DataFrame] = None, log=print) -> Prepared:
    """New-system development cases with their inputs and their outcomes at the end of development."""
    dev = load_development(log) if dev is None else dev
    prep = prepare(dev)
    assert_development_only(prep.cases, "the new-system table")
    prep.snapshot = snapshot_of(dev)
    return prep


def request_status(prep: Prepared) -> np.ndarray:
    """Whether the product would have answered each request on the day it arrived. Opening times only."""
    dev = prep.cases
    service = dev["service_raw"].astype("object").fillna("unknown")
    support = support_table(dev.assign(service_raw=service), daily_cutoffs(dev["opened_at"].min(), FINAL_HOLDOUT_START))
    at_request = support.reindex(pd.MultiIndex.from_arrays([information_cutoff(dev["opened_at"]), service])).fillna(0.0)
    at_request.index = dev.index
    return support_status(at_request, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES).to_numpy()


def stored_forecasts(experiment: str, models: Optional[Sequence[str]] = None, with_curves: bool = False,
                     file: str = "predictions.parquet") -> Dict[str, pd.DataFrame]:
    """Per-request forecasts stored by an experiment of the product work, by model, indexed by the request's position in the development table.

    ``e4_strategies`` is written by benchmarks/new_system/run_strategies.py. The files are kept outside Git;
    rerun that script to regenerate them.
    """
    path = data_root().parent / "outputs" / "experiments" / experiment / file
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the experiment that writes it first (see docs/product/experiments.md)")
    columns = ["model", "fold", "row"] + [f"closed_within_{h}d" for h in (1, 3, 7, 14, 30)] + (["cif"] if with_curves else [])
    table = pd.read_parquet(path, columns=columns)
    if models is not None:
        table = table[table["model"].isin(list(models))]
    return {name: part.drop(columns=["model"]).set_index("row").sort_index() for name, part in table.groupby("model", sort=False)}


def paired(loss_a: np.ndarray, loss_b: np.ndarray, opened_at: pd.Series, n_resamples: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Difference of two per-request losses on the same requests, with a 95% interval from resampling calendar weeks."""
    return paired_block_bootstrap(np.asarray(loss_a, dtype="float64"), np.asarray(loss_b, dtype="float64"),
                                  week_blocks(opened_at.reset_index(drop=True)), n_resamples=n_resamples, seed=seed)


def paired_weighted(loss_a: np.ndarray, loss_b: np.ndarray, weights: np.ndarray, opened_at: pd.Series, n_resamples: int = 2000,
                    seed: int = 0) -> Dict[str, float]:
    """Difference of two weighted mean losses on the same requests, with a 95% interval from resampling calendar weeks.

    Used when requests stand for a different mix than the one they were drawn from: each request carries a weight,
    and a resample recomputes sum(w x difference) / sum(w) over the weeks it drew. With equal weights it returns
    what ``paired`` returns.
    """
    a = np.asarray(loss_a, dtype="float64"); b = np.asarray(loss_b, dtype="float64"); w = np.asarray(weights, dtype="float64")
    frame = pd.DataFrame({"d": w * (a - b), "w": w, "b": w * b, "block": week_blocks(opened_at.reset_index(drop=True))})
    per = frame.groupby("block", sort=True).agg(d=("d", "sum"), w=("w", "sum"), b=("b", "sum"))
    d, wt, base = per["d"].to_numpy(), per["w"].to_numpy(), per["b"].to_numpy()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per), size=(n_resamples, len(per)))
    diffs = d[picks].sum(axis=1) / np.maximum(wt[picks].sum(axis=1), 1e-300)
    low, high = np.percentile(diffs, [2.5, 97.5])
    point = float(d.sum() / wt.sum())
    reference = float(base.sum() / wt.sum())
    return {"difference": point, "ci_low": float(low), "ci_high": float(high), "n_cases": int(len(frame)), "n_blocks": int(len(per)),
            "reference": reference, "difference_pct": 100 * point / reference, "ci_low_pct": 100 * float(low) / reference,
            "ci_high_pct": 100 * float(high) / reference}


def code_files_not_in_the_commit() -> List[str]:
    """Code files in this working copy that differ from the commit or are not in it at all.

    The ledger's own ``uncommitted_changes`` flag is true whenever any tracked file differs, which includes a report
    table or the ledger itself while an earlier line waits to be committed. That says nothing about the code. This
    list does: a run whose list is empty was made by exactly the code of the commit the line names.
    """
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "b311", "benchmarks", "tests"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except Exception:
        return ["(git could not be asked)"]
    return sorted(line[3:].strip().strip('"') for line in out.splitlines() if line.strip())


def record_run(experiment: str, snapshot: Dict[str, str], settings: Dict, results: Dict, seconds: float) -> None:
    """Append one line to reports/request_signals/ledger.jsonl: what was run, on which data, by which code, with what result."""
    from b311.experiments import record
    record({"experiment": experiment, "data": {"development_end": str(FINAL_HOLDOUT_START), **snapshot}, "settings": settings,
            "results": results, "seconds": round(float(seconds), 1), "code_files_not_in_the_commit": code_files_not_in_the_commit()},
           ledger=REPORTS / "ledger.jsonl")


def snapshot_of(frame: pd.DataFrame) -> Dict[str, str]:
    """The data version a table was built from, as ``load_development`` recorded it."""
    return {"snapshot_id": str(frame.attrs.get("snapshot_id", "")), "snapshot_content_hash": str(frame.attrs.get("snapshot_content_hash", ""))}


# ---------------------------------------------------------------------------
# Small groups: nothing is written or printed for fewer than SMALL_GROUP requests
# ---------------------------------------------------------------------------
#
# The rule is stated in full in ``report_fields.py``, with the classification of every published field:
# no count from 1 to 10, no value from a group under 11, no share whose numerator or complement is from
# 1 to 10, no percentile without 11 requests on each side, and nothing that gives a held-back value away.
#
# ``write``, ``write_json`` and ``show`` are the only ways a result leaves a script. Each one needs to
# know what every column is. ``write`` and ``write_json`` look the file up in the classification and
# refuse a file or a column that is not in it. ``show`` takes the same classification, or the name of a
# table already written in this run of which it prints a view. All three apply the rule themselves and
# then check their own work, so a script cannot publish what the rule forbids by forgetting a step.
#
# The helpers below them (``mask_small_counts`` and the rest) are how the scripts applied the rule
# before the classification existed. They are kept: several scripts still shape their tables with them.

WITHHELD = "withheld"       # the cell is not small itself, and is held back so that a small one beside it cannot be recovered

# Columns that hold a number of requests wherever they appear in this research. ``write`` and ``show`` check them without being
# asked, so that a new table with one of these columns is guarded from its first run. Counts of days, services, folds or calls
# are not counts of requests and are not listed.
COUNT_COLUMNS = frozenset({
    "requests", "cases", "n", "n_cases", "city_file_cases", "descriptions", "descriptions_with_one", "photos", "requests_with_a_photo", "fires",
    "requests_in_both", "requests_in_file", "requests_missing_from_file", "open311_only", "file_only", "in_both", "open311_requests", "open_today",
    "closed_today", "open311_only_with_trait", "phone_requests_in_file", "not_in_open311", "requests_checked", "cases_inside", "scored_requests",
    "scored_requests_8_hours", "still_open_after_5_days", "fell_back_for_a_tiny_denominator", "changed", "of_which_was_empty_before",
    "file_only_requests", "in_either_source", "in_neither", "cases_in_the_smallest",
})


def count_columns_of(table: pd.DataFrame, counts: Sequence[str] = ()) -> List[str]:
    """The columns of a table that are checked for small counts: those the caller names, and any whose name is a known count of requests."""
    return list(dict.fromkeys(list(counts) + [c for c in table.columns if isinstance(c, str) and c in COUNT_COLUMNS]))


class SmallGroupFound(ValueError):
    """A table about to be written or printed holds a count from 1 to 10 in a column of request counts."""


def small_count_cells(table: pd.DataFrame, count_columns: Sequence[str], minimum: int = SMALL_GROUP) -> int:
    """How many cells of the named count columns hold a number from 1 to ``minimum`` - 1."""
    cells = 0
    for column in count_columns:
        if column not in table.columns:
            raise KeyError(f"{column} was named as a count column and is not in the table")
        numbers = pd.to_numeric(table[column], errors="coerce")
        cells += int(((numbers >= 1) & (numbers < minimum)).sum())
    return cells


def mask_small_counts(table: pd.DataFrame, pairs: Dict[str, Sequence[str]], minimum: int = SMALL_GROUP) -> pd.DataFrame:
    """Write "under 11" for a count from 1 to 10 and blank every value computed from it. Zero stays zero.

    ``pairs`` maps each count column to the value columns that were computed from those requests.
    """
    out = table.copy()
    for count_column, value_columns in pairs.items():
        numbers = pd.to_numeric(table[count_column], errors="coerce")
        small = ((numbers >= 1) & (numbers < minimum)).to_numpy()
        out[count_column] = table[count_column].astype("object")
        out.loc[small, count_column] = f"under {minimum}"
        for column in value_columns:
            out[column] = out[column].astype("object")
            out.loc[small, column] = np.nan
    return out


def blank_where_fewer(table: pd.DataFrame, computed_from: Dict[str, Sequence[str]], minimum: int = SMALL_GROUP) -> pd.DataFrame:
    """Blank each value whose own denominator is under ``minimum``.

    ``computed_from`` maps a column holding the number of requests a value was computed from to the value
    columns concerned. The denominator need not be a column that is published: the caller drops helper
    columns afterwards. A denominator of zero blanks the value too, since there is nothing to report.
    """
    out = table.copy()
    for denominator, value_columns in computed_from.items():
        few = (pd.to_numeric(table[denominator], errors="coerce").fillna(0) < minimum).to_numpy()
        for column in value_columns:
            out[column] = out[column].astype("object")
            out.loc[few, column] = np.nan
    return out


def quantile_is_safe(n: float, q: float, minimum: int = SMALL_GROUP) -> bool:
    """A quantile may be written only if at least ``minimum`` requests lie on each side of it.

    The 99th percentile of 595 values sits among the six largest. Written to a tenth of a second it is one
    request's own number.
    """
    slack = 1e-9          # 110 * (1 - 0.9) is 10.999999999999998 in floating point
    return bool(n * q >= minimum - slack and n * (1.0 - q) >= minimum - slack)


def round_seconds(values) -> np.ndarray:
    """Seconds as a report should give them: whole seconds up to two minutes, two significant figures beyond.

    A percentile written to a tenth of a second is close to one request's own timestamp. Rounded, it still says
    "about a minute" or "about a month", which is all a reader needs.
    """
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    small = ok & (np.abs(x) < 120)
    out[small] = np.round(x[small])
    big = ok & ~small
    magnitude = np.floor(np.log10(np.abs(x[big])))
    out[big] = np.round(x[big] / 10 ** (magnitude - 1)) * 10 ** (magnitude - 1)
    return out


def blank_unsafe_quantiles(table: pd.DataFrame, count_column: str, quantiles: Dict[str, float], minimum: int = SMALL_GROUP) -> pd.DataFrame:
    """Blank each quantile column in the rows where fewer than ``minimum`` requests lie on one side of it."""
    out = table.copy()
    n = pd.to_numeric(table[count_column], errors="coerce").fillna(0).to_numpy(dtype=float)
    for column, q in quantiles.items():
        unsafe = np.array([not quantile_is_safe(count, q, minimum) for count in n])
        out[column] = out[column].astype("object")
        out.loc[unsafe, column] = np.nan
    return out


def suppress_complement(detail: pd.DataFrame, key: str, count_column: str, value_columns: Sequence[str], totals_published: Sequence,
                        minimum: int = SMALL_GROUP) -> pd.DataFrame:
    """Hold back the parts that would let a masked part be recovered from a published total.

    ``detail`` splits each ``key`` into parts (a service into its channels) and has already been through
    ``suppress_small`` or ``mask_small_counts``. Another table publishes one total per key. Where exactly one
    part of a key is masked and that key's total is published, the total minus the other parts is the masked
    part. So the other parts of that key are held back too, marked ``WITHHELD``. With two or more parts
    masked only their sum can be recovered, which is left as it is.
    """
    out = detail.copy()
    masked = out[count_column].astype(str).str.startswith("under ")
    published = set(totals_published)
    for value, part in out.groupby(key, sort=False):
        if value in published and int(masked[part.index].sum()) == 1 and len(part) > 1:
            others = part.index[~masked[part.index]]
            out[count_column] = out[count_column].astype("object")
            out.loc[others, count_column] = WITHHELD
            for column in value_columns:
                out[column] = out[column].astype("object")
                out.loc[others, column] = np.nan
    return out


def suppress_partition(table: pd.DataFrame, count_column: str, value_columns: Sequence[str], within: Sequence[str] = (),
                       minimum: int = SMALL_GROUP) -> pd.DataFrame:
    """Hold back one more cell where a single masked cell could be recovered from the others.

    For a table whose rows split one known total into parts (descriptions by language, photos by time bucket
    within a channel). The table has already been masked. If exactly one part of a split is masked, the total
    minus the rest gives it back, so the smallest part that is still shown is held back as well.
    """
    out = table.copy()
    masked = out[count_column].astype(str).str.startswith("under ")
    groups = [(None, out)] if not within else list(out.groupby(list(within), sort=False, observed=True))
    for _, part in groups:
        if int(masked[part.index].sum()) != 1 or len(part) < 2:
            continue
        shown = part.index[~masked[part.index]]
        if len(shown) == 0:
            continue
        smallest = pd.to_numeric(out.loc[shown, count_column], errors="coerce").idxmin()
        out[count_column] = out[count_column].astype("object")
        out.loc[smallest, count_column] = WITHHELD
        for column in value_columns:
            out[column] = out[column].astype("object")
            out.loc[smallest, column] = np.nan
    return out


class Unclassified(KeyError):
    """A table, or one of its columns, has no entry in ``report_fields.py`` saying what it is."""


_CHECKED: Dict[str, "report_fields.Table"] = {}          # the tables written or shown under a classification in this run, by name


def report_name(folder: Path, name: str, suffix: str = ".csv") -> str:
    """The name a report file is classified under: its path below the reports folder, such as ``still_open/scores.csv``."""
    folder = Path(folder)
    try:
        below = folder.resolve().relative_to(REPORTS.resolve()).as_posix()
    except ValueError:
        below = folder.name
    return f"{name}{suffix}" if below in ("", ".") else f"{below}/{name}{suffix}"


def _spec_for(key: str, spec):
    from benchmarks.request_signals import report_fields
    if spec is None:
        spec = report_fields.REGISTRY.get(key)
    if spec is None:
        raise Unclassified(f"{key} is not classified: say what each of its columns is in report_fields.py before it is written")
    return spec


def _held_to_the_rule(key: str, table: pd.DataFrame, spec) -> pd.DataFrame:
    """The table with the rule applied, after checking that nothing the rule forbids is left."""
    from benchmarks.request_signals import report_fields
    try:
        out = report_fields.apply(spec, table)
    except KeyError as error:
        raise Unclassified(f"{key}: {error.args[0]}") from None
    left = report_fields.check(key, out, {key: spec})
    if left:
        raise SmallGroupFound(f"{key}: the rule could not be met for {[(b.column, b.rule) for b in left]}")
    return out.drop(columns=[c for c in out.columns if str(c).startswith("_")])           # columns that exist only so that a share can be checked


def write(table: pd.DataFrame, folder: Path, name: str, counts: Sequence[str] = (), minimum: int = SMALL_GROUP, spec=None) -> pd.DataFrame:
    """Write a report table under its classification, and return it as written.

    The table is looked up in ``report_fields.REGISTRY`` by its path below the reports folder. ``spec`` gives a
    classification directly, for a table written somewhere else. Everything the rule forbids is held back before
    the file is written, and the table that comes back is the one to print or build further tables from.
    ``counts`` is accepted for the scripts written before the classification existed and is no longer needed.
    """
    key = report_name(folder, name)
    spec = _spec_for(key, spec)
    out = _held_to_the_rule(key, table, spec)
    Path(folder).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(folder) / f"{name}.csv", index=False, lineterminator="\n")
    _CHECKED[key] = spec
    return out


def write_json(summary: Dict, folder: Path, name: str, spec=None) -> Dict:
    """Write a JSON summary under its classification, read as one row of dotted paths. Returns it as written."""
    from benchmarks.request_signals import report_fields
    key = report_name(folder, name, ".json")
    spec = _spec_for(key, spec)
    try:
        out = report_fields.apply_json(spec, summary)
    except KeyError as error:
        raise Unclassified(f"{key}: {error.args[0]}") from None
    left = report_fields.check(key, report_fields.json_frame(out), {key: spec})
    if left:
        raise SmallGroupFound(f"{key}: the rule could not be met for {[(b.column, b.rule) for b in left]}")
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def show(table: pd.DataFrame, counts: Sequence[str] = (), log=None, minimum: int = SMALL_GROUP, name: Optional[str] = None, spec=None,
         view_of: Optional[str] = None, **to_string) -> None:
    """Print a table to the terminal under the rule. A log is an output like any other.

    The table has to be one of three things, and says which:
    ``name``     a classified table, by its name in ``report_fields.REGISTRY``: the rule is applied before it is printed
    ``spec``     a classification given here, for a table that is printed and never written
    ``view_of``  a reshaping (a pivot, a selection of rows or columns) of a table already written in this run, by that
                 table's name. The values were held to the rule when that table was written, so build the view from
                 what ``write`` returned.
    With none of the three, the table is accepted only if every one of its columns is classified by a single table
    already written in this run, and it is then held to that classification.
    """
    from benchmarks.request_signals import report_fields
    if isinstance(table, pd.Series):
        table = table.to_frame()
    if log is None:
        log = lambda text: print(text, flush=True)
    to_string.setdefault("index", False)
    if view_of is not None:
        for one in ([view_of] if isinstance(view_of, str) else list(view_of)):
            if one not in _CHECKED:
                raise Unclassified(f"{one} has not been written in this run, so nothing can be shown as a view of it")
        cells = small_count_cells(table, count_columns_of(table, counts), minimum)
        if cells:
            raise SmallGroupFound(f"{cells} cell(s) of a view hold a count from 1 to {minimum - 1}: build the view from the table that write() returned")
        log(table.to_string(**to_string))
        return
    if name is not None or spec is not None:
        key = name or "a table that is only printed"
        chosen = _spec_for(key, spec)
    else:
        covering = [(key, written) for key, written in _CHECKED.items() if all(written.field_of(str(c)) is not None for c in table.columns)]
        if not covering:
            raise Unclassified("a table was about to be printed without saying what its columns are: pass name=, spec= or view_of= (columns: "
                               + ", ".join(str(c) for c in table.columns)[:300] + ")")
        key, chosen = covering[-1]
    out = _held_to_the_rule(key, table, chosen)
    _CHECKED.setdefault(key, chosen)
    log(out.to_string(**to_string))


def count_text(value) -> str:
    """A number of requests as a log line may give it: itself, or "under 11" from 1 to 10."""
    from benchmarks.request_signals import report_fields
    number = float(value)
    return report_fields.UNDER if not report_fields.count_is_safe(number) else f"{int(number):,}"


def share_text(k, n, digits: int = 1) -> str:
    """k of n as a percentage for a log line, or "held back" where the rule does not allow it."""
    from benchmarks.request_signals import report_fields
    return f"{100.0 * float(k) / float(n):.{digits}f}%" if report_fields.share_is_safe(float(k), float(n)) else "held back"


def suppress_small(table: pd.DataFrame, count_column: str, value_columns: Sequence[str], minimum: int = SMALL_GROUP) -> pd.DataFrame:
    """Blank every value of a row whose group is smaller than ``minimum``, and say so.

    A share computed from a handful of requests can point at one of them.
    The count itself is replaced by a marker as well. This covers a group of zero too. It does not by itself
    stop a masked row from being recovered from a total and the other rows: see ``suppress_complement``.
    """
    out = table.copy()
    small = pd.to_numeric(out[count_column], errors="coerce").fillna(0).astype("float64") < minimum
    for column in value_columns:
        out[column] = out[column].astype("object")
        out.loc[small, column] = ""
    out[count_column] = out[count_column].astype("object")
    out.loc[small, count_column] = f"under {minimum}"
    return out
