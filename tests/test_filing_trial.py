"""Private job contract, local audience checks and retries using only invented histories."""
from datetime import timedelta
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from benchmarks.service import filing_trial as trial
from deploy.reader import filing as reader


def fixture():
    services = {name: ["x"] * trial.WINDOW for name in reader.SERVICES}
    services["Pothole"] = [f"f7-{i % 11}" for i in range(trial.WINDOW)]
    return trial.canonical(dict(
        schema=1, source_utc=(trial.NOW - timedelta(minutes=30)).strftime(reader.CLOCK),
        start_utc=trial.NOW.strftime(reader.CLOCK),
        end_utc=(trial.NOW + trial.WINDOW * reader.STEP).strftime(reader.CLOCK), services=services,
    ))


def test_replay_is_immutable_and_idempotent_even_when_the_write_ack_is_lost():
    raw = fixture()
    pin = trial.digest(raw)
    grid = trial.rehearse(raw, pin)
    assert len(grid.rows) == 23 and len(grid.rows[0]) == 425
    assert grid.end - grid.source == timedelta(hours=35, minutes=55)
    store = trial.Memory("after")
    assert trial.publish(store, raw, pin) == grid
    original = store.values.copy()
    assert trial.publish(store, raw, pin) == grid
    assert store.values == original and set(original) == {"grid.json", "published.json"}


@pytest.mark.parametrize("key", ["grid.json", "published.json"])
def test_missing_or_modified_part_fails_closed(key):
    store = trial.Memory()
    raw = fixture()
    trial.publish(store, raw, trial.digest(raw))
    original = store.values.pop(key)
    with pytest.raises(ValueError):
        trial.readback(store, trial.digest(raw), trial.NOW)
    if key == "grid.json":
        with pytest.raises(ValueError):
            trial.publish(store, raw, trial.digest(raw))
        assert key not in store.values
    store.values[key] = original + b" "
    with pytest.raises(ValueError):
        trial.publish(store, raw, trial.digest(raw))


def test_competing_content_cannot_replace_a_prior_version():
    store = trial.Memory()
    a = fixture()
    b = a.replace(b"f7-1", b"f3-1")
    trial.publish(store, a, trial.digest(a))
    with pytest.raises(ValueError):
        trial.publish(store, b, trial.digest(b))
    assert trial.readback(store, trial.digest(a), trial.NOW).raw == a


@pytest.mark.parametrize("issue", ["extra", "duration", "hold", "source", "end", "empty", "blank", "number"])
def test_unapproved_input_never_reaches_storage(issue):
    data = json.loads(fixture())
    if issue == "extra":
        data["notes"] = "unapproved"
    if issue == "duration":
        data["services"]["Pothole"][0] = "d2"
    if issue == "hold":
        data["services"][reader.HELD][0] = "f7-4"
    if issue == "source":
        data["source_utc"] = (trial.NOW - timedelta(minutes=35)).strftime(reader.CLOCK)
    if issue == "end":
        data["end_utc"] = (trial.NOW + trial.WINDOW * reader.STEP + timedelta(seconds=1)).strftime(reader.CLOCK)
    if issue == "empty":
        data["services"]["Pothole"][:] = ["x"] * trial.WINDOW
    if issue == "blank":
        data["services"]["Pothole"][trial.WINDOW // 2] = "x"
    if issue == "number":
        data["services"]["Pothole"][0] = .6
    raw = trial.canonical(data)
    store = trial.Memory()
    with pytest.raises(ValueError):
        trial.publish(store, raw, trial.digest(raw))
    assert not store.values


def test_reader_uses_exclusive_end_and_treats_conflict_as_a_failure():
    raw = fixture()
    pin = trial.digest(raw)
    start = trial.NOW
    end = start + trial.WINDOW * reader.STEP
    board = reader._History()
    previous = trial.validate_window(raw, start, pin)
    board.accept(previous)
    for bad in (start - timedelta(microseconds=1), end, end + reader.STEP):
        with pytest.raises(ValueError):
            trial.validate_window(raw, bad, pin)
    other = raw.replace(b"f7-0", b"f7-3")
    with pytest.raises(ValueError):
        board.accept(trial.validate_window(other, start, trial.digest(other)))
    assert board.conflict
    with pytest.raises(ValueError):
        board.accept(previous)


def test_same_policy_thresholds_both_numerators_and_holds():
    from b311.serving.predictor import SUPPORTED
    record = dict(status=SUPPORTED, horizons=[1, 3, 7],
                  recent_cases_old_enough={"1": 100, "3": 100, "7": 100, "30": 30},
                  recent_cases_closed={"1": 11, "3": 50, "7": 89})
    assert trial.eligible(record)
    assert not trial.eligible(dict(record, held_back_by_policy=True))
    for horizon, count in (("1", 10), ("7", 90)):
        assert not trial.eligible(dict(record, recent_cases_closed={**record["recent_cases_closed"], horizon: count}))
    assert not trial.eligible(dict(record, recent_cases_old_enough={**record["recent_cases_old_enough"], "30": 29}))


def test_restart_between_grid_and_marker_keeps_the_first_object():
    target = trial.Memory("marker")
    raw = fixture()
    with pytest.raises(ValueError):
        trial.publish(target, raw, trial.digest(raw))
    assert set(target.values) == {"grid.json"}
    before = target.values["grid.json"]
    with pytest.raises(ValueError):
        trial.readback(target, trial.digest(raw), trial.NOW)
    target.fault = "never"
    trial.publish(target, raw, trial.digest(raw))
    assert target.values["grid.json"] is before


@pytest.fixture(scope="module")
def generated():
    return trial.generated_grid()


def test_fitted_grid_matches_independently_verified_bytes(generated):
    assert trial.digest(generated) == trial.EXPECTED
    assert trial.rehearse(generated, trial.EXPECTED).raw == generated


@pytest.mark.skipif(not shutil.which("node"), reason="Node is required for the browser contract")
def test_generated_batch_and_changing_tokens_in_the_browser(generated):
    # Run actual fitting on artificial input. The browser receives only rounded decisions.
    command = Path(__file__).parent / "js" / "filing_trial.cjs"
    for raw in (generated, fixture()):
        run = subprocess.run(["node", str(command)], input=raw, capture_output=True, timeout=60)
        assert run.returncode == 0 and run.stdout.strip() == b"verified"


def test_read_only_rehearsal_requires_the_exact_two_generations(generated):
    from benchmarks.service import filing_readback as ro
    versions = ro.Release("100", "101")
    reads = []
    def fetch(name, generation, limit):
        reads.append((name, generation))
        raw = ro.EXPECTED_PROOF if name == "published.json" else generated
        assert len(raw) <= limit
        return raw
    assert ro.rehearse(fetch, versions)["expired_refused"]
    assert reads == [("published.json", "100"), ("grid.json", "101")]
    for invalid in ("", "0", "1/2", "123?version", " 1", 10, True):
        with pytest.raises(ValueError):
            ro.Release(invalid, "101")
    with pytest.raises(ValueError):
        ro.rehearse(lambda *args: b"{}", versions)
    with pytest.raises(ValueError):
        ro.rehearse(lambda name, *_: ro.EXPECTED_PROOF if name == "published.json" else fixture(), versions)


def test_unapproved_marker_never_triggers_the_body_read():
    from benchmarks.service import filing_readback as ro
    attempts = []
    def broken(name, *_):
        attempts.append(name)
        return ro.EXPECTED_PROOF + b" "
    with pytest.raises(ValueError):
        ro.rehearse(broken, ro.Release("100", "101"))
    assert attempts == ["published.json"]
