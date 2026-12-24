"""The reserved period stays shut until the final evaluation has finished and its saved results check out.

Cases opened on or after ``FINAL_HOLDOUT_START`` are reserved for one final
evaluation (docs/product/evaluation_plan.md). Reading a file that contains
them is fine: checking that a download arrived whole is ingestion. Fitting a
model on them, counting how fast they closed or scoring forecasts against
them is not, until that evaluation has been carried out.

What opens the lock
-------------------
Not the start of an evaluation. The evaluation script writes three kinds of
record to one append-only log, ``reports/final_evaluation/unlock_log.jsonl``:

``started``    before it reads any reserved outcome;
``failed``     if it stops with an error;
``completed``  only after it has written its report and its saved forecasts,
               read them back from disk and checked them, with a hash of
               every file.

The lock opens when the latest run is ``completed`` AND every file that run
recorded is still on disk with the same content. A run that started and
died, a failed run, a missing report or an edited forecast file all leave
it shut. The files live in Git next to the log, so the check gives the same
answer on any checkout.

Where the lock sits
-------------------
On the command-line entry points that fit, forecast or score real data
(``python -m b311.ops``, ``python -m b311.release``), where a person or a
scheduled job starts work on a real file. Library functions stay free of it
so that tests and the evaluation itself can use any dates.

It exists because the rule was once broken by hand (DECISIONS.md, incident
I1): a trial of the operator commands built a bundle from the whole file.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.snapshot import PROJECT_ROOT

UNLOCK_LOG = PROJECT_ROOT / "reports" / "final_evaluation" / "unlock_log.jsonl"

# Git may give a text file Windows line endings on one machine and Unix ones on another. The words are the
# same, so text files are compared with line endings made uniform. Anything else is compared byte for byte.
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".txt", ".md"}


class HoldoutLocked(RuntimeError):
    """Work was asked for on reserved data before the final evaluation finished and was verified."""


def _log(log_path: Optional[Path]) -> Path:
    return Path(log_path) if log_path is not None else UNLOCK_LOG


def _root(root: Optional[Path]) -> Path:
    return Path(root) if root is not None else PROJECT_ROOT


def _now() -> str:
    return pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def file_digest(path: Path) -> str:
    """SHA-256 of a file's content, with line endings of text files made uniform first."""
    data = Path(path).read_bytes()
    if Path(path).suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def read_log(log_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = _log(log_path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(record: Dict[str, Any], log_path: Optional[Path]) -> None:
    path = _log(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def evaluation_state(log_path: Optional[Path] = None) -> Dict[str, Any]:
    """Where the final evaluation stands: not_started, started, failed or completed (always of the latest run)."""
    records = read_log(log_path)
    if not records:
        return {"state": "not_started", "run_number": 0, "record": None}
    latest = max(int(r.get("run_number", 0)) for r in records)
    last = [r for r in records if int(r.get("run_number", 0)) == latest][-1]
    state = last.get("event") if last.get("event") in ("started", "failed", "completed") else "started"
    return {"state": state, "run_number": latest, "record": last}


def record_started(header: Dict[str, Any], rerun_reason: Optional[str] = None, log_path: Optional[Path] = None) -> int:
    """Write the line that says an evaluation is about to read reserved outcomes. Returns the run number.

    Any run after the first needs a written reason, whatever became of the
    earlier ones, so that a repeat can never happen quietly.
    """
    state = evaluation_state(log_path)
    if state["run_number"] > 0 and not (rerun_reason and rerun_reason.strip()):
        raise ValueError(f"run {state['run_number']} of the final evaluation is already on record ({state['state']}). Another run needs a written reason.")
    run_number = state["run_number"] + 1
    _append({"event": "started", "run_number": run_number, "started_at_utc": _now(), "rerun_reason": rerun_reason, **header}, log_path)
    return run_number


def _require_in_progress(run_number: int, log_path: Optional[Path]) -> None:
    state = evaluation_state(log_path)
    if state["run_number"] != run_number or state["state"] != "started":
        raise ValueError(f"run {run_number} is not the evaluation in progress (the log shows run {state['run_number']}, {state['state']})")


def record_failed(run_number: int, error: BaseException, log_path: Optional[Path] = None) -> None:
    """Write down that the run in progress stopped with an error. The lock stays shut."""
    _require_in_progress(run_number, log_path)
    _append({"event": "failed", "run_number": run_number, "failed_at_utc": _now(), "error": f"{type(error).__name__}: {error}"[:500]}, log_path)


def record_completed(run_number: int, files: Iterable[str], *, decision: Dict[str, Any], checks: Iterable[str],
                     log_path: Optional[Path] = None, root: Optional[Path] = None) -> Dict[str, Any]:
    """Write down that the run in progress finished, with a hash of every result file.

    ``files`` are paths relative to the repository root, with forward
    slashes. Call this only after the files have been read back and
    checked: ``checks`` names what was checked.
    """
    _require_in_progress(run_number, log_path)
    base = _root(root)
    digests = {}
    for name in files:
        path = base / name
        if not path.is_file():
            raise FileNotFoundError(f"{name} does not exist, so the evaluation cannot be recorded as finished")
        digests[str(name).replace("\\", "/")] = file_digest(path)
    record = {"event": "completed", "run_number": run_number, "completed_at_utc": _now(), "files": digests, "decision": decision, "checks": list(checks)}
    _append(record, log_path)
    return record


def verify_completion(log_path: Optional[Path] = None, root: Optional[Path] = None) -> Dict[str, Any]:
    """The completion record of the latest run, if that run finished and its files are intact. Raises HoldoutLocked otherwise."""
    state = evaluation_state(log_path)
    record = state["record"]
    if state["state"] == "not_started":
        raise HoldoutLocked("The final evaluation has not been run.")
    if state["state"] == "started":
        raise HoldoutLocked(f"The final evaluation was started on {record.get('started_at_utc', 'an unrecorded date')} (run {state['run_number']}) and did not finish.")
    if state["state"] == "failed":
        raise HoldoutLocked(f"The final evaluation failed on {record.get('failed_at_utc', 'an unrecorded date')} (run {state['run_number']}): {record.get('error', 'no error recorded')}")
    base = _root(root)
    files = record.get("files") or {}
    if not files:
        raise HoldoutLocked("The final evaluation is recorded as finished but names no result files.")
    for name, digest in files.items():
        path = base / name
        if not path.is_file():
            raise HoldoutLocked(f"The final evaluation finished, but its result file {name} is missing.")
        if file_digest(path) != digest:
            raise HoldoutLocked(f"The final evaluation finished, but its result file {name} has changed since it was recorded.")
    return record


THIRTY_DAY_NOTE = ("The 30-day figure is validated on development data only. No case in the final check was 30 days old. "
                   "It is checked on reserved cases on 20 January 2027.")
THIRTY_DAY_RESULT = "thirty_day_check.json"
FLOOR_FILE = Path(__file__).resolve().parent / "release_floor.json"


def release_policy(log_path: Optional[Path] = None, root: Optional[Path] = None) -> Dict[str, Any]:
    """What the finished final evaluation allows the product to show.

    Read from the verified completion record, so the product cannot show
    more than the evaluation decided: which recipe is released, which
    issue types are held back, and whether the 14- and 30-day figures
    appear. Raises ``HoldoutLocked`` if no finished, intact evaluation is
    on record.
    """
    record = verify_completion(log_path, root)
    decision = record.get("decision") or {}
    released = decision.get("release")
    long_horizons = bool(decision.get("show_14_and_30_day_figures"))
    longest, notes = (30, {"30": THIRTY_DAY_NOTE}) if long_horizons else (7, {})
    basis = f"final evaluation, run {record['run_number']}, completed {record['completed_at_utc']}"
    # Only a reviewed completion for the frozen source can change this horizon.
    # Missing, early, failed and malformed records leave the existing restriction intact.
    if long_horizons:
        from b311.followup import reviewed_result
        outcome = reviewed_result(_log(log_path), record)
        if outcome is not None:
            longest, notes = (30, {}) if outcome["passed"] else (14, {})
            basis += f"; 30-day check of {outcome['run_at_utc'][:10]}: {'passed' if outcome['passed'] else 'failed, 30-day figure removed'}"
    return {
        "forecasts_released": released is not None,
        "released_recipe": released,
        "limited_services": {name: None for name in decision.get("services_released_as_limited", [])},
        "longest_horizon_days": longest,
        "horizon_notes": notes,
        "basis": basis,
    }


def release_floor(log_path: Optional[Path] = None, root: Optional[Path] = None) -> Dict[str, Any]:
    """The least the service must enforce, whatever bundle it is handed: the evaluation's decision in a form it can check.

    The bundle carries the full policy, and the job applies it. The floor
    is a second, independent line: it ships inside the service's own code
    (``b311/release_floor.json``), so a bundle that shows a forecast the
    evaluation withheld, an unlabelled horizon or an unevaluated recipe is
    refused by the service even if a job built and signed it.
    """
    policy = release_policy(log_path, root)
    return {"basis": policy["basis"], "forecasts_released": policy["forecasts_released"], "released_recipe": policy["released_recipe"],
            "limited_services": sorted(policy["limited_services"]), "longest_horizon_days": int(policy["longest_horizon_days"]),
            "labelled_horizons": sorted(int(h) for h in policy["horizon_notes"])}


def write_floor(path: Optional[Path] = None) -> Dict[str, Any]:
    floor = release_floor()
    with open(Path(path) if path is not None else FLOOR_FILE, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(floor, indent=1) + "\n")
    return floor


def is_unlocked(log_path: Optional[Path] = None, root: Optional[Path] = None) -> bool:
    """True once the final evaluation has finished and its saved results are intact."""
    try:
        verify_completion(log_path, root)
    except HoldoutLocked:
        return False
    return True


def require_unlocked(data_end: pd.Timestamp, what: str, log_path: Optional[Path] = None, root: Optional[Path] = None) -> None:
    """Refuse ``what`` if the data reach into the reserved period and the evaluation has not finished.

    ``data_end`` is the moment the data describe (``release.data_cutoff``).
    Data that end at or before the reserved start hold no reserved case.
    """
    if pd.Timestamp(data_end) <= FINAL_HOLDOUT_START:
        return
    try:
        verify_completion(log_path, root)
    except HoldoutLocked as reason:
        raise HoldoutLocked(
            f"{what} would use records up to {pd.Timestamp(data_end):%d %b %Y %H:%M}, inside the period reserved for the final evaluation "
            f"(cases opened from {FINAL_HOLDOUT_START:%d %b %Y}). {reason} "
            "Run benchmarks/new_system/final_evaluation.py --unlock to the end first, or work on data that end before the reserved period."
        ) from None


if __name__ == "__main__":
    # python -m b311.holdout          shows where the final evaluation stands and writes the service's floor from it
    print(json.dumps(evaluation_state(), indent=1, default=str))
    print(json.dumps(write_floor(), indent=1))

