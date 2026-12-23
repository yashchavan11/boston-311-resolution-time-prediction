"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True, scope="session")
def no_release_floor():
    """Tests build bundles of many recipes on invented data. The release floor is for the real service.

    It is switched off for the whole test run, and switched on, with a
    floor of the test's own, by the tests that are about it
    (tests/test_evaluation_decision_enforced.py). It is set once per run
    and not through ``monkeypatch``, because some tests call
    ``monkeypatch.undo()`` and module-wide fixtures are built before any
    per-test patch exists.
    """
    from b311.serving import predictor
    real = predictor.FLOOR_FILE
    predictor.FLOOR_FILE = None
    yield
    predictor.FLOOR_FILE = real
