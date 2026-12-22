"""The reserved period stays shut until the final evaluation has been run.

Cases opened on or after ``FINAL_HOLDOUT_START`` are reserved for one final
evaluation (docs/product/evaluation_plan.md). Reading a file that contains
them is fine: checking that a download arrived whole is ingestion. Fitting a
model on them, counting how fast they closed or scoring forecasts against
them is not, until that evaluation has been carried out.

The evaluation script writes a line to an unlock log before it reads any
reserved outcome. The commands that fit or score look for that log and refuse
to work on data that reaches past the reserved start without it. Once the log
exists, the service is expected to use everything the City has published.

The lock is on the command-line entry points, where a person or a scheduled
job starts work on a real file. Library functions stay free of it so that
tests and the evaluation itself can use any dates.

It exists because the rule was once broken by hand (DECISIONS.md, incident
I1): a trial of the operator commands built a bundle from the whole file.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.snapshot import PROJECT_ROOT

UNLOCK_LOG = PROJECT_ROOT / "reports" / "final_evaluation" / "unlock_log.jsonl"


class HoldoutLocked(RuntimeError):
    """Work was asked for on reserved data before the final evaluation was run."""


def is_unlocked(log_path: Optional[Path] = None) -> bool:
    """True once the final evaluation has recorded that it started."""
    path = Path(log_path) if log_path is not None else UNLOCK_LOG
    return path.exists() and path.read_text(encoding="utf-8").strip() != ""


def require_unlocked(data_end: pd.Timestamp, what: str, log_path: Optional[Path] = None) -> None:
    """Refuse ``what`` if the data reach into the reserved period and the evaluation has not been run.

    ``data_end`` is the moment the data describe (``release.data_cutoff``).
    Data that end at or before the reserved start hold no reserved case.
    """
    if pd.Timestamp(data_end) <= FINAL_HOLDOUT_START or is_unlocked(log_path):
        return
    raise HoldoutLocked(
        f"{what} would use records up to {pd.Timestamp(data_end):%d %b %Y %H:%M}, inside the period reserved for the final evaluation "
        f"(cases opened from {FINAL_HOLDOUT_START:%d %b %Y}). That evaluation has not been run. "
        "Run benchmarks/new_system/final_evaluation.py --unlock first, or work on data that end before the reserved period."
    )
