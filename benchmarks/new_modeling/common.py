"""Shared code of the new modeling research.

This is workstream 4 of Yash's brief of 23 December 2026: the City's target
closure date, the life of a request across daily copies of the City's file,
service-specific forecasting, missing data and selection, operational
information not tried before, and how good the displayed duration is for a
new request.

It is built on the request-signals research, on whose branch it was cut
(research/request-signals at e97bc15), and it changes none of that
research's files. Four rules are taken from there and enforced here.

Development data only
    ``load_development`` cuts the table at the start of the reserved period
    and stops if a later row is found. No outcome of a request opened on or
    after 23 November 2026 is read by anything in this package. Where a
    question can only be asked of a later copy of the City's file (is a
    field filled in when a request first appears?), the script that asks
    it reads the fields named in its header and never a status or a closing
    time.
Nothing leaves a script that describes fewer than 11 requests
    ``write``, ``write_json`` and ``show`` are the only ways a table leaves
    a script, to a file or to the terminal, and ``record_run`` the only way
    a ledger line does. Each looks the table up in ``fields.py``, where
    every column is classified, and refuses what is not classified. The
    rule itself is ``benchmarks/request_signals/report_fields.py``.
    A share is written with few decimal places: one for a share of fewer
    than 100 requests, two below 1,000, three below 10,000 and four from
    there on. A share written to sixteen digits gives away the count it
    was computed from, because only one count near the true one turns it
    into a whole number of requests, and that count may differ from a
    published one by a few requests. With the places limited this way,
    every count of about the same size fits the written share equally
    well. The rule itself is decided on the exact value, before the
    rounding.
Nothing a resident wrote, and no call to Open311
    This package reads the City's published file and nothing else.
Nothing outside this working copy is written
    Snapshots, the normalised table and stored forecasts are read where
    they lie.
"""
from __future__ import annotations

import sys
from pathlib import Path
import math
from typing import Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b311.config import FINAL_HOLDOUT_START
from benchmarks.request_signals import common as request_signals
from benchmarks.request_signals import report_fields as rule
from benchmarks.request_signals.common import (                         # noqa: F401  (used by the studies of this package)
    REFERENCE, RELEASED, SLOT_CURVE, TREES, ReservedDataFound, SmallGroupFound, Unclassified, assert_development_only, count_text, data_root,
    load_development, load_new_system, paired, paired_weighted, request_status, share_text, snapshot_of, stored_forecasts,
)

NAME = "new_modeling"
REPORTS = ROOT / "reports" / NAME
OUTPUTS = ROOT / "outputs" / NAME            # per-case tables: outside Git
MAX_SHARE_DECIMALS = 4                       # a share is never written to more decimal places than this (a share given in percent: two fewer)


def _spec(key: str):
    from benchmarks.new_modeling import fields
    spec = fields.REGISTRY.get(key)
    if spec is None:
        raise Unclassified(f"{key} is not classified: say what each of its columns is in benchmarks/new_modeling/fields.py before it is written or printed")
    return spec


def share_decimals(n: float) -> int:
    """How many decimal places a share of ``n`` requests is written to: the largest d with 10 ** d <= n, between 1 and ``MAX_SHARE_DECIMALS``.

    Rounded to d places, a share is known to within half of 10 ** -d, which is at least half a request in n. So for every group
    of at least 10 ** d requests some whole number of them gives the written value, and the value cannot tell the true count
    from the counts around it.
    """
    if not np.isfinite(n) or n < 10:
        return 1
    return int(min(MAX_SHARE_DECIMALS, max(1, math.floor(math.log10(n) + 1e-9))))


def _rounded(table: pd.DataFrame, spec) -> pd.DataFrame:
    """The table with every share rounded to the places its group allows. Markers and empty cells stay as they are."""
    out = table.copy()
    for column in out.columns:
        field = spec.field_of(str(column))
        if field is None or field.kind != "share":
            continue
        if field.of is not None:
            size, unknown = rule._amount(out, field.of)
            size = np.where(unknown, np.nan, size)
        else:
            size = np.full(len(out), 1000.0)             # a share whose group is not a column of the table (it is safe by a stated reason): three places
        cells = []
        for value, n in zip(out[column].tolist(), size):
            number = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and np.isfinite(float(value))
            cells.append(round(float(value), max(share_decimals(n) - (2 if field.pct else 0), 0)) if number else value)
        out[column] = cells
    return out


def write(table: pd.DataFrame, folder: Path, name: str, derive=None) -> pd.DataFrame:
    """Write a report table under its classification, and return it as written. Build any view, and any figure for the ledger, from what comes back.

    The rule is applied to the exact values, the shares are then rounded, and the rounded table goes through the rule once more
    on its way to the file. The second pass can only hold back more, never less.

    ``derive`` adds columns computed from other columns of the table (a ratio of two shares, a share per day). It is given the
    table after the rule and the rounding, so that what it computes holds nothing the written columns do not hold. Such a column
    is classified as following the columns it is computed from.
    """
    key = request_signals.report_name(folder, name)
    spec = _spec(key)
    try:
        held = rule.apply(spec, table)
    except KeyError as error:
        raise Unclassified(f"{key}: {error.args[0]}") from None
    held = _rounded(held, spec)
    if derive is not None:
        helpers = [c for c in held.columns if str(c).startswith("_")]
        held = pd.concat([derive(held.drop(columns=helpers)), held[helpers]], axis=1)
    return request_signals.write(held, folder, name, spec=spec)


def number(column: pd.Series) -> pd.Series:
    """A written column as numbers: a marker or an empty cell becomes missing."""
    return pd.to_numeric(column, errors="coerce")


def write_json(summary: Dict, folder: Path, name: str) -> Dict:
    """Write a JSON summary under its classification, read as one row of dotted paths. Returns it as written."""
    return request_signals.write_json(summary, folder, name, spec=_spec(request_signals.report_name(folder, name, ".json")))


def show(table: pd.DataFrame, name: Optional[str] = None, view_of: Optional[str] = None, title: Optional[str] = None, **to_string) -> None:
    """Print a table under the rule: a classified table by its name, or a view of one already written in this run.

    ``name`` is the table's key in ``fields.REGISTRY`` (it need not be a table that is ever written: a table that is only
    printed is classified the same way). ``view_of`` names a table that ``write`` returned earlier in this run.
    """
    if title:
        say(f"\n{title}")
    if view_of is not None:
        request_signals.show(table, view_of=view_of, **to_string)
    else:
        if name is None:
            raise Unclassified("a table was about to be printed without saying which classified table it is: pass name= or view_of=")
        request_signals.show(table, name=name, spec=_spec(name), **to_string)


def say(text: str) -> None:
    """One plain line to the terminal. Never a number computed from requests unless it went through ``count_text`` or ``share_text``."""
    print(text, flush=True)


def record_run(experiment: str, snapshot: Dict[str, str], settings: Dict, results: Dict, seconds: float) -> None:
    """Append one line to reports/new_modeling/ledger.jsonl: what was run, on which data, by which code, with what result.

    The line is held to the small-group rule like a table: its fields are classified per experiment in ``fields.LEDGER``.
    It lists the code files the commit does not hold, so that a line with an empty list was made by exactly the code of the
    commit it names.
    """
    from b311.experiments import record
    from benchmarks.new_modeling import fields
    entry = {"experiment": experiment, "data": {"development_end": str(FINAL_HOLDOUT_START), **snapshot}, "settings": settings, "results": results,
             "seconds": round(float(seconds), 1), "code_files_not_in_the_commit": request_signals.code_files_not_in_the_commit()}
    spec = fields.LEDGER.get(experiment)
    if spec is None:
        raise Unclassified(f"the ledger line of {experiment} is not classified: say what each of its fields is in fields.LEDGER")
    try:
        entry = rule.apply_json(spec, entry)
    except KeyError as error:
        raise Unclassified(f"ledger line of {experiment}: {error.args[0]}") from None
    left = rule.check(experiment, rule.json_frame(entry), {experiment: spec})
    if left:
        raise SmallGroupFound(f"ledger line of {experiment}: the rule could not be met for {[(b.column, b.rule) for b in left]}")
    record(entry, ledger=REPORTS / "ledger.jsonl")
