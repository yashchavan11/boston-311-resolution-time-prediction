"""Invented normalized builds and one-time records. No project data or environment keys."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from b311 import followup as follow
from b311 import holdout
from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED, NOTED, RESOLVED, TRANSFERRED, UNCLASSIFIED
from b311.ops.registry import match_keys

spec = importlib.util.spec_from_file_location("jan_check", Path(__file__).resolve().parents[1] / "benchmarks/new_system/thirty_day_check.py")
command = importlib.util.module_from_spec(spec)
spec.loader.exec_module(command)

T = pd.Timestamp
NOW = T("2027-01-20T18:30:00Z")
SYNTHETIC = b"fictional-cohort-on-an-isolated-test-machine"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _document(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data), encoding="utf8")
    return _digest(path)


def _build(root, table, *, original, last=None):
    snapshot = follow.DEVELOPMENT_SNAPSHOT if original else "20270120T150000Z"
    day = "2026-12-22" if original else "2027-01-20"
    source = {"source_key": "new_system", "family": "new_system", "resource_id": "invented",
              "row_count": len(table), "sha256": hashlib.sha256(snapshot.encode()).hexdigest(),
              "catalog_last_modified": day + "T14:56:00", "retrieved_at_utc": day + ("T17:00:00Z" if original else "T15:00:00Z")}
    content = follow.content_hash([source])
    name = f"{content[:16]}-s{follow.SCHEMA_VERSION}-maaaaaaaa-all"
    folder = root / "data/normalized" / name
    folder.mkdir(parents=True)
    parquet = folder / "cases.parquet"
    table = table.copy()
    for column in ("source_system", "closure_class", "date_problem"):
        if column in table:
            table[column] = table[column].astype("category")
    table["case_key"] = table["case_key"].astype("string")
    table.to_parquet(parquet, index=False)
    report = {"build_id": name, "snapshot_id": snapshot, "snapshot_content_hash": content, "schema_version": follow.SCHEMA_VERSION,
              "new_system_clock": follow.WALL_CLOCK, "clock_checks_enforced": True, "records_hash": "a" * 64,
              "sources": [{"source_file": "new_system", "sha256": source["sha256"], "rows_out": len(table),
                           "clock_reading": follow.WALL_CLOCK, "clock_profile": {"checked": True},
                           "file_last_event_at": last or day + " 08:29:31"}]}
    manifest = {"status": "complete", "snapshot_id": snapshot, "content_hash": content, "resources": [source]}
    return {"snapshot": snapshot, "build": name, "parquet_sha256": _digest(parquet),
            "manifest_sha256": _document(root / "data/snapshots/runs" / snapshot / "manifest.json", manifest),
            "report_sha256": _document(folder / "build_report.json", report)}, report


def invented(tmp_path, monkeypatch, mean=0.5, change=None, last=None):
    """Make the exact shape of an approved run privately under pytest's temporary root."""
    root = tmp_path / "project"
    home = tmp_path / "private"
    home.mkdir(parents=True, mode=0o700)
    folder = root / "reports/final_evaluation"
    folder.mkdir(parents=True)
    log = folder / "unlock_log.jsonl"
    monkeypatch.setattr(holdout, "PROJECT_ROOT", root)
    monkeypatch.setattr(holdout, "UNLOCK_LOG", log)
    monkeypatch.setattr(follow, "_private_folder", lambda: home)
    monkeypatch.setattr(follow, "_now", lambda: NOW)
    monkeypatch.setattr(follow, "_matching_key", lambda: SYNTHETIC)
    monkeypatch.setattr(follow, "REVIEWED_RECEIPT_SHA256", None)

    # Seventy-two supported requests, 24 held requests and 24 reserved
    # openings outside the registered follow-up. None carries a real ID.
    opened = list(pd.date_range(follow.FINAL_HOLDOUT_START, periods=96, freq="6h"))
    opened[71] = T("2026-12-20 23:59:59.999999")
    opened.extend(pd.date_range(follow.STOP, periods=24, freq="h"))
    original = pd.DataFrame({"case_key": [f"synthetic-{i}" for i in range(len(opened))],
                             "source_system": "new_system", "opened_at": opened})
    saved = pd.DataFrame({"match_key": match_keys(original.case_key, SYNTHETIC), "status": ["supported"] * 72 + ["limited"] * 24 + ["supported"] * 24,
                          follow.PROBABILITY: [mean] * 72 + [np.nan] * 48, "another_model": -1.0})
    # Add a late backfill, a prospective case, and an older case. Give all
    # out-of-scope rows invalid labels so an accidental inclusion fails.
    fresh = pd.concat([original, pd.DataFrame({
        "case_key": ["unseen", "winter", "prior"], "source_system": "new_system",
        "opened_at": [T("2026-12-19"), T("2026-12-28"), T("2026-11-22")]})], ignore_index=True)
    fresh["is_closed"] = fresh.index < 54
    fresh["closure_class"] = ([RESOLVED] * 12 + [NOTED] * 12 + [UNCLASSIFIED] * 12
                              + [TRANSFERRED] * 18 + [NOT_CLOSED] * 18 + ["invalid-test-class"] * 51)
    fresh["date_problem"] = "none"
    fresh["closed_at_utc"] = local_to_utc(fresh.opened_at + pd.Timedelta(days=30)).where(fresh.is_closed)
    if change:
        change(original, saved, fresh)
    before, report = _build(root, original, original=True)
    after, _ = _build(root, fresh.sample(frac=1.0, random_state=1), original=False, last=last)
    header = {"mode": "final evaluation", "candidate": follow.RECIPE, "reserved_start": str(follow.FINAL_HOLDOUT_START),
              "data_end": "2026-12-22 08:30:00", "snapshot_id": follow.DEVELOPMENT_SNAPSHOT,
              "snapshot_content_hash": report["snapshot_content_hash"], "records_hash": report["records_hash"]}
    number = holdout.record_started(header, log_path=log)
    saved.sample(frac=1.0, random_state=3).to_parquet(root / follow.FORECAST, index=False)
    for name in follow.FILES - {follow.FORECAST}:
        (root / name).write_text("{}\n", encoding="utf8")
    holdout.record_completed(number, sorted(follow.FILES), log_path=log, root=root, checks=["synthetic"],
                             decision={"release": follow.RECIPE, "services_released_as_limited": ["Illegal Graffiti"],
                                       "show_14_and_30_day_figures": True})
    monkeypatch.setattr(follow, "FROZEN_LOG_SHA256", holdout.file_digest(log))
    plan = {"purpose": follow.PURPOSE, "approved_by": "Yash", "approved_at_utc": "2027-01-20T16:00:00Z",
            "frozen_log_sha256": holdout.file_digest(log), "original": before, "later": after}
    approval = home / "approval.json"
    digest = _document(approval, plan)
    return SimpleNamespace(root=root, log=log, home=home, approval=approval, digest=digest, plan=plan,
                           claim=home / "started.json", terminal=home / "terminal.json", public=folder / holdout.THIRTY_DAY_RESULT)


def reviewed(world, monkeypatch):
    world.public.write_bytes(world.terminal.read_bytes())
    monkeypatch.setattr(follow, "REVIEWED_RECEIPT_SHA256", holdout.file_digest(world.public))
    return holdout.release_floor(world.log, world.root)


def locked(world):
    floor = holdout.release_floor(world.log, world.root)
    assert floor["longest_horizon_days"] == 30 and floor["labelled_horizons"] == [30]
    assert floor["limited_services"] == ["Illegal Graffiti"]


def test_rehearsal_is_in_memory_and_independent_of_completion_and_private_material(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An invented rehearsal reached real input code.")
    for name in ("_metadata", "_private_folder", "_project", "_matching_key"):
        monkeypatch.setattr(follow, name, forbidden)
    assert command.main(["--rehearse"]) == 0


def test_legacy_helper_refuses_dates_that_touch_the_reserved_period():
    with pytest.raises(RuntimeError, match="rehearsal"):
        command.check(None, None, b"", reserved_start=follow.FINAL_HOLDOUT_START, data_end=follow.DUE,
                      horizon=30, models=[])


def test_no_ambient_or_replacement_matching_material(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("B311_MATCH_SALT", "only-a-synthetic-environment-value")
    with pytest.raises(follow.Refused, match="missing"):
        follow._matching_key()
    assert list(tmp_path.iterdir()) == []


def test_unknown_flags_do_not_echo_sensitive_error_text(capsys):
    with pytest.raises(SystemExit):
        command.main(["--rerun-reason", "untrusted words"])
    assert "untrusted words" not in capsys.readouterr().err


def test_only_originally_answered_rows_are_labelled_at_the_registered_horizon(tmp_path, monkeypatch):
    world = invented(tmp_path, monkeypatch)
    actual, frames, calls = follow.outcome_frame, [], []
    real_projection = follow._project
    def observe(view, end):
        frames.append((set(view), len(view)))
        assert view.opened_at_utc.min() == T("2026-11-23 05:00:00Z")
        assert view.opened_at_utc.max() == T("2026-12-21 04:59:59.999999Z")
        return actual(view, end)
    def projected(path, expected, columns, filters=None):
        calls.append((columns, bool(filters)))
        return real_projection(path, expected, columns, filters)
    monkeypatch.setattr(follow, "outcome_frame", observe)
    monkeypatch.setattr(follow, "_project", projected)
    assert command.main(["--status"]) == 0 and not calls
    assert command.main(["--approved-plan-sha256", world.digest]) == 0
    assert frames == [({"opened_at_utc", "closed_at_utc", "is_closed", "closure_class"}, 72)]
    assert calls[0] == (["case_key", "opened_at"], True)
    assert all(filtered or names == ["match_key"] for names, filtered in calls)
    assert not any("another_model" in columns for columns, _ in calls)
    assert {p.name for p in world.home.iterdir()} == {"approval.json", "started.json", "terminal.json"}
    text = world.terminal.read_text()
    assert all(term not in text for term in ("synthetic-", "fictional", "match_key", "case_key", str(world.root)))
    result = json.loads(text)
    assert result["scored"] == 72 and result["closed"] == 36 and result["passed"] is True
    assert not world.public.exists()
    assert follow.status()["previous_attempt_or_result"]
    assert command.main(["--approved-plan-sha256", world.digest]) == 1
    assert len(frames) == 1


def test_no_activation_from_a_boolean_or_unreviewed_valid_completion(tmp_path, monkeypatch):
    world = invented(tmp_path, monkeypatch)
    world.public.write_text('{"passed": true, "run_at_utc": "2027-01-20T18:30:00Z"}')
    locked(world)
    world.public.unlink()
    follow.execute(world.digest)
    world.public.write_bytes(world.terminal.read_bytes())
    locked(world)
    assert reviewed(world, monkeypatch)["labelled_horizons"] == []
    world.public.write_text(world.public.read_text() + " ")
    locked(world)


def test_closed_after_exactly_thirty_days_is_excluded(tmp_path, monkeypatch):
    def after(original, forecasts, cases):
        cases.loc[:11, "closed_at_utc"] += pd.Timedelta(seconds=1)
    world = invented(tmp_path, monkeypatch, change=after)
    follow.execute(world.digest)
    assert json.loads(world.terminal.read_text())["closed"] == 24


@pytest.mark.parametrize("case", ["selection", "closed", "still_open"])
def test_a_small_cell_or_its_complement_leaves_no_decision(tmp_path, monkeypatch, case):
    def make_unsafe(original, forecasts, cases):
        if case == "selection":
            forecasts.loc[:89, "status"] = "supported"
        elif case == "closed":
            cases.loc[6:35, "closure_class"] = TRANSFERRED
        else:
            cases.loc[36:65, "closure_class"] = RESOLVED
            cases.loc[36:65, "is_closed"] = True
            cases.loc[36:65, "closed_at_utc"] = local_to_utc(cases.loc[36:65, "opened_at"]) + pd.Timedelta(days=1)
    world = invented(tmp_path, monkeypatch, change=make_unsafe)
    with pytest.raises(follow.Refused):
        follow.execute(world.digest)
    terminal = json.loads(world.terminal.read_text())
    assert terminal["event"] == "failed"
    assert not {"passed", "closed", "average_forecast", "scored"}.intersection(terminal)
    locked(world)


def test_original_forecast_hash_must_still_match_before_the_key_is_read(tmp_path, monkeypatch):
    world = invented(tmp_path, monkeypatch)
    (world.root / follow.FORECAST).write_bytes(b"altered synthetic file")
    monkeypatch.setattr(follow, "_matching_key", lambda: pytest.fail("Protected key reached"))
    assert command.main(["--approved-plan-sha256", world.digest]) == 1
    assert not world.claim.exists()


def test_reading_an_altered_build_consumes_a_claim_but_creates_no_result(tmp_path, monkeypatch):
    world = invented(tmp_path, monkeypatch)
    folder = world.root / "data/normalized" / world.plan["later"]["build"]
    (folder / "cases.parquet").write_bytes(b"different synthetic file")
    assert command.main(["--approved-plan-sha256", world.digest]) == 1
    assert json.loads(world.terminal.read_text())["event"] == "failed"
    assert world.claim.exists() and not world.public.exists()
    assert command.main(["--approved-plan-sha256", world.digest]) == 1


@pytest.mark.parametrize("mean,passed", [(0.55, True), (0.45, True), (0.5501, False), (0.4499, False)])
def test_inclusive_five_point_limit_and_unchanged_service_exclusion(tmp_path, monkeypatch, mean, passed):
    world = invented(tmp_path, monkeypatch, mean)
    follow.execute(world.digest)
    result = json.loads(world.terminal.read_text())
    assert result["passed"] is passed
    floor = reviewed(world, monkeypatch)
    assert floor["longest_horizon_days"] == (30 if passed else 14)
    assert floor["labelled_horizons"] == [] and floor["limited_services"] == ["Illegal Graffiti"]


@pytest.mark.parametrize("change", [
    {"passed": "true"}, {"event": "started"}, {"event": "failed"}, {"passed": False},
    {"run_at_utc": "2027-01-20T04:59:59Z"}, {"run_at_utc": "2027-01-22T15:00:00Z"},
    {"data_end_boston": "2027-01-19 23:59:59"}, {"opened_before_boston": "2026-12-22 00:00:00"},
    {"stored_forecasts_sha256": "b" * 64}, {"frozen_log_sha256": "f" * 64}, {"released_model": "different"},
    {"unknown": "unclassified"}, {"average_forecast": float("nan")}, {"closed": 1}, {"scored": 37},
    {"closed": True}, {"horizon_days": 7}, {"limit": 0.10}, {"approval_sha256": ""},
    {"snapshot_id": "20270119T150000Z"}, {"snapshot_id": "99999999T150000Z"},
])
def test_invalid_receipt_keeps_the_label_even_if_its_file_digest_was_pinned(tmp_path, monkeypatch, change):
    world = invented(tmp_path, monkeypatch)
    follow.execute(world.digest)
    _document(world.public, {**json.loads(world.terminal.read_text()), **change})
    monkeypatch.setattr(follow, "REVIEWED_RECEIPT_SHA256", holdout.file_digest(world.public))
    locked(world)


def test_a_malformed_or_ambiguous_receipt_never_lifts_a_restriction(tmp_path, monkeypatch):
    world = invented(tmp_path, monkeypatch)
    for raw in ('{"passed":true,"passed":false}', '[]', '{', 'null', 'true'):
        world.public.write_text(raw)
        monkeypatch.setattr(follow, "REVIEWED_RECEIPT_SHA256", holdout.file_digest(world.public))
        locked(world)


@pytest.mark.parametrize("missing", ["key", "duplicate", "duplicate_later", "later", "opening", "moved_after_end",
                                     "forecast", "missing_outcome", "date", "probability"])
def test_no_silent_drops_or_labeling_of_revisions(tmp_path, monkeypatch, missing):
    def change(original, forecasts, later):
        if missing == "key":
            forecasts.loc[0, "match_key"] = "different"
        if missing == "duplicate":
            later.loc[1, "case_key"] = later.loc[0, "case_key"]
        if missing == "duplicate_later":
            later.loc[121, "case_key"] = later.loc[0, "case_key"]
        if missing == "later":
            later.drop(index=88, inplace=True)   # Even an unsupported disappearance is reported as uncertainty.
        if missing == "opening":
            later.loc[15, "opened_at"] += pd.Timedelta(minutes=30)
        if missing == "moved_after_end":
            later.loc[15, "opened_at"] = T("2026-12-28")
        if missing == "forecast":
            forecasts.drop(index=112, inplace=True)  # The entire original index must still reconcile.
        if missing == "missing_outcome":
            later.loc[0, "closed_at_utc"] = pd.NaT
        if missing == "date":
            later.loc[0, "date_problem"] = "closed_without_time"
        if missing == "probability":
            forecasts.loc[1, follow.PROBABILITY] = 1.1
    world = invented(tmp_path, monkeypatch, change=change)
    reached = []
    monkeypatch.setattr(follow, "outcome_frame", lambda *a: reached.append("labelled"))
    with pytest.raises(follow.Refused, match="Preserve"):
        follow.execute(world.digest)
    assert not reached and world.claim.exists()
    assert json.loads(world.terminal.read_text())["event"] == "failed"
    assert not world.public.exists()
    with pytest.raises(follow.Refused, match="already exists"):
        follow.execute(world.digest)


def test_stale_input_refused_before_attempt_or_key_access(tmp_path, monkeypatch):
    world = invented(tmp_path, monkeypatch, last="2027-01-19 23:45:01")
    monkeypatch.setattr(follow, "_matching_key", lambda: pytest.fail("Credential reached"))
    with pytest.raises(follow.Refused, match="due date"):
        follow.execute(world.digest)
    assert not world.claim.exists()


def test_completion_is_always_the_first_read_and_date_precedes_private_access(tmp_path, monkeypatch):
    world = invented(tmp_path, monkeypatch)
    monkeypatch.setattr(follow, "_now", lambda: T("2027-01-20T04:59:59Z"))
    def forbidden(*args, **kwargs):
        pytest.fail("Early input, forecast, key or plan access.")
    for name in ("_document", "_matching_key", "_project"):
        monkeypatch.setattr(follow, name, forbidden)
    monkeypatch.setattr(holdout, "verify_completion", forbidden)
    with pytest.raises(follow.Refused, match="not due"):
        follow.execute(world.digest)
    monkeypatch.setattr(follow, "_now", lambda: T("2027-01-20T05:00:00Z"))
    assert follow.status()["due_in_boston"]
    world.log.write_text('{"event":"failed"}')
    monkeypatch.setattr(follow, "_private_folder", forbidden)
    with pytest.raises(follow.Refused, match="frozen"):
        follow.execute(world.digest)
    assert not world.claim.exists()


@pytest.mark.parametrize("state", ["started.json", "terminal.json", "public", "bad_digest", "no_plan", "wrong_owner", "future_approval", "clock", "changed_build"])
def test_unapproved_or_prior_run_stops_before_matching(tmp_path, monkeypatch, state):
    world = invented(tmp_path, monkeypatch)
    if state in ("started.json", "terminal.json"):
        (world.home / state).write_text("{")
    elif state == "public":
        world.public.write_text("{")
    elif state == "no_plan":
        world.approval.unlink()
    elif state == "wrong_owner":
        world.digest = _document(world.approval, {**world.plan, "approved_by": ""})
    elif state == "future_approval":
        world.digest = _document(world.approval, {**world.plan, "approved_at_utc": "2027-01-21T02:00:00Z"})
    elif state in {"clock", "changed_build"}:
        spec = world.plan["original"]
        path = world.root / "data/normalized" / spec["build"] / "build_report.json"
        changed = dict(json.loads(path.read_text()), clock_checks_enforced=False)
        digest = _document(path, changed)
        if state == "clock":
            spec["report_sha256"] = digest
            world.digest = _document(world.approval, world.plan)
    else:
        world.digest = "b" * 64
    monkeypatch.setattr(follow, "_matching_key", lambda: pytest.fail("Credential reached"))
    monkeypatch.setattr(holdout, "verify_completion", lambda: pytest.fail("Forecast reached"))
    assert command.main(["--approved-plan-sha256", world.digest]) == 1


def test_concurrent_starts_claim_only_once(tmp_path, monkeypatch):
    world = invented(tmp_path, monkeypatch)
    def run(_):
        try:
            follow.execute(world.digest)
            return "done"
        except follow.Refused:
            return "refused"
    with ThreadPoolExecutor(max_workers=4) as pool:
        states = list(pool.map(run, range(4)))
    assert states.count("done") == 1 and states.count("refused") == 3
    assert json.loads(world.terminal.read_text())["event"] == "completed"


def test_a_crash_and_its_message_never_create_an_unsafe_recovery_path(tmp_path, monkeypatch, capsys):
    world = invented(tmp_path, monkeypatch)
    def interrupted(*args):
        raise KeyboardInterrupt("invented restricted detail")
    monkeypatch.setattr(follow, "_score", interrupted)
    assert command.main(["--approved-plan-sha256", world.digest]) == 1
    captured = capsys.readouterr()
    assert "invented restricted detail" not in captured.err + captured.out + world.terminal.read_text()
    assert json.loads(world.terminal.read_text())["event"] == "failed"
    assert command.main(["--approved-plan-sha256", world.digest]) == 1
