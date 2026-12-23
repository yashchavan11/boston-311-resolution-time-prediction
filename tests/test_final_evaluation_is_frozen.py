"""The final evaluation was run once. These tests keep it that way.

The reserved cases can test a model only once. After that their outcomes
are known, and any change made in their light would be tuned to them. So
the plan, the record of the run, the results, the write-up and the
disclosure of the one incident are pinned here by fingerprint.

A test that fails here is not asking for a new fingerprint. It is saying
that something which must stay as it was has changed. The only planned
addition is the 30-day check of 20 January 2027, which writes its own
file and touches none of these. Later findings belong in
docs/product/final_evaluation_addenda.md, and later models are judged on
cases opened after the reserved period, not on these.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311 import holdout

ROOT = Path(__file__).resolve().parents[1]

# Fingerprints of the text with Unix line ends, so they are the same on every machine (holdout.file_digest).
FROZEN = {
    "docs/product/evaluation_plan.md": "1adce8cc0505569969f163a0de5746a294087d3f44edfb54cc33e971f255a920",          # the criteria, fixed before the run
    "docs/product/final_evaluation.md": "d873ec7f9e23bb4f71723084beb495fe6ebf678bcc7fe1af1d45011726f83aba",         # the write-up, with what it does not show
    "reports/final_evaluation/unlock_log.jsonl": "d1c7f3e2228260aa0722a772d56eeb043e12e993ef16ffe2b16f38569aad4f48",  # the record: one run started, one run completed
    "reports/final_evaluation/summary.json": "e983fe312841f970e8170d0f4909d943609a8504915af21ba484cde8e253c6fc",
    "reports/final_evaluation/by_horizon.csv": "7d7c72f6d451aaa8f6986b3cf9270b3c044e1a8cc44e70a049914e4cd912f319",
    "reports/final_evaluation/by_service.csv": "6b36a5443e2e03e91ffe9cb296bb5d6f06b3af7ff6f0eeeb3cbc2c840478bc85",
    "reports/final_evaluation/stored_forecasts.parquet": "38d753bb6d00baf74925cb1fda587d43db01cd1529825953f08ceb30ab276c3c",
}
INCIDENT_I1 = "06dd464c667ecba716a9e996fe7c8d7b6f08296b30c999c56a1cbedd05ee12d5"


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_the_plan_the_record_the_results_and_the_write_up_are_unchanged(name):
    assert holdout.file_digest(ROOT / name) == FROZEN[name], (
        f"{name} has changed. The final evaluation is finished and its record is kept as it was. "
        "New findings go in docs/product/final_evaluation_addenda.md. New models are judged on later cases.")


def test_the_evaluation_ran_exactly_once_and_finished():
    records = [json.loads(line) for line in (ROOT / "reports" / "final_evaluation" / "unlock_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [(r["event"], r["run_number"]) for r in records] == [("started", 1), ("completed", 1)]
    assert records[0]["rerun_reason"] is None and records[0]["mode"] == "final evaluation"
    assert records[0]["candidate"] == "blend_slot_curve_joint_gbm" and records[0]["reserved_start"] == "2026-11-23 00:00:00"
    state = holdout.evaluation_state()
    assert state["state"] == "completed" and state["run_number"] == 1


def test_the_results_on_disk_are_the_ones_the_run_recorded():
    record = holdout.verify_completion()            # raises if a result file is missing or differs from the completion record
    assert sorted(record["files"]) == sorted(name for name in FROZEN if name.startswith("reports/") and not name.endswith(".jsonl"))


def test_the_decision_is_the_one_that_was_reached():
    decision = json.loads((ROOT / "reports" / "final_evaluation" / "summary.json").read_text(encoding="utf-8"))["decision"]
    assert decision == {"release": "blend_slot_curve_joint_gbm", "why": "the candidate meets every release criterion",
                        "services_released_as_limited": ["Illegal Graffiti"], "show_14_and_30_day_figures": True}
    assert holdout.evaluation_state()["record"]["decision"] == decision


def test_what_the_service_enforces_is_derived_from_that_decision_and_nothing_else():
    floor = json.loads((ROOT / "b311" / "release_floor.json").read_text(encoding="utf-8"))
    assert floor == holdout.release_floor()
    assert floor["released_recipe"] == "blend_slot_curve_joint_gbm" and floor["limited_services"] == ["Illegal Graffiti"]
    later = ROOT / "reports" / "final_evaluation" / "thirty_day_check.json"
    if not later.exists():
        assert floor["labelled_horizons"] == [30] and floor["longest_horizon_days"] == 30, "the 30-day figure stays labelled until the check of 20 January 2027 has been made"
    else:
        # The one planned change: the check settles the 30-day figure. Passed, it loses its label. Failed, it is removed.
        passed = bool(json.loads(later.read_text(encoding="utf-8"))["passed"])
        assert floor["labelled_horizons"] == [] and floor["longest_horizon_days"] == (30 if passed else 14)


def test_the_disclosure_of_the_incident_is_still_in_the_decision_log_word_for_word():
    text = (ROOT / "docs" / "product" / "DECISIONS.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    start = text.index("### Incident I1: a trial run used reserved data")
    end = min(position for position in (text.find("\n### ", start + 10), text.find("\n## ", start + 10)) if position != -1)
    section = text[start:end].rstrip() + "\n"
    assert hashlib.sha256(section.encode("utf-8")).hexdigest() == INCIDENT_I1, "the disclosure of incident I1 was edited or removed"


def test_a_second_run_cannot_start_without_a_written_reason(tmp_path):
    copy = tmp_path / "unlock_log.jsonl"                     # a copy, so that this test can never touch the record itself
    copy.write_bytes((ROOT / "reports" / "final_evaluation" / "unlock_log.jsonl").read_bytes())
    with pytest.raises(Exception, match="reason"):
        holdout.record_started({"candidate": "anything"}, rerun_reason=None, log_path=copy)
    assert copy.read_bytes() == (ROOT / "reports" / "final_evaluation" / "unlock_log.jsonl").read_bytes(), "a refused start writes nothing"
