"""Offline rehearsal on invented cases, confined to a new temporary directory.

Use python -m b311.ops.simulate with no arguments in a development checkout.
Historical simulation reports belong to an earlier procedure. This command
never opens, updates or reproduces them.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import secrets
import sys
import tempfile

import pandas as pd

from b311.asof import as_of, cutoff_to_utc
from b311.dataset import records_hash
from b311.ops import pipeline, predictions, training_guard
from b311.ops.store import Paused
from b311.serving import predictor
from b311.training import fit_recipe


def _check(condition):
    if not condition:
        raise RuntimeError("The invented rehearsal did not meet its checks.")


def _snapshot(cases, cutoff):
    observed = cutoff_to_utc(cutoff) + pd.Timedelta(hours=3)
    view = as_of(cases, cutoff)
    return pipeline.Snapshot(observed.strftime("%Y%m%dT%H%M%SZ"), records_hash(view), observed.tz_localize(None), view,
                             checks_verified=True)


def _rehearse():
    from tests.worlds import two_system_world

    _check(predictor.FLOOR_FILE == Path(__file__).resolve().parents[1] / "release_floor.json")
    floor = predictor.load_floor()
    _check(floor and floor["forecasts_released"] and floor["released_recipe"] == "blend_slot_curve_joint_gbm")
    recipe = floor["released_recipe"]
    policy = {key: floor[key] for key in ("forecasts_released", "released_recipe", "longest_horizon_days")}
    policy.update(limited_services=dict.fromkeys(floor["limited_services"]),
                  horizon_notes={str(h): "Independent review pending" for h in floor["labelled_horizons"]})

    with tempfile.TemporaryDirectory(prefix="b311-invented-") as scratch:
        folder = Path(scratch)
        # The existing synthetic adapter fixture, with fixed dates and seed.
        cases = two_system_world(folder / "invented", new_start="2026-06-03 10:00:00", new_days=140)
        first, second = [_snapshot(cases, pd.Timestamp("2026-10-14 08:30") + pd.Timedelta(days=day)) for day in (0, 1)]
        store = training_guard.synthetic_store(folder / "ops", snapshots=[first, second])
        training_guard.require_training(store, first)
        salt = secrets.token_bytes(32)
        model, _ = fit_recipe(recipe, first.cases, pipeline.release_cutoff(first), seed=42, n_rounds=3)
        initial = pipeline.bootstrap(store, first, salt=salt, now_utc=first.retrieved_at_utc, model_version="invented-rehearsal",
                                     recipe=recipe, trained=model, trigger="simulation", policy=policy)

        def refresh():
            # An explicit empty destination prevents inherited alert settings.
            return pipeline.daily(store, second, salt=salt, now_utc=second.retrieved_at_utc, trigger="simulation",
                                  webhook_url="", policy=policy)

        store.pause("invented operator pause")
        try:
            refresh()
        except Paused:
            store.resume()
        else:
            raise RuntimeError("The pause check failed.")
        refresh()
        updated = pipeline.load_active(store).bundle_id
        _check(updated != initial["bundle_id"])
        receipt = store.read_lines(predictions.INDEX)
        _check(receipt and not predictions.read_all(store, verify=True).empty)
        refresh()
        _check(pipeline.load_active(store).bundle_id == updated and store.read_lines(predictions.INDEX) == receipt)

        # One refresh cannot establish mature performance. Exercise the real
        # refusal path, without lowering a gate or manufacturing approval.
        report = pipeline.train_candidate(store, second, name="invented-challenger", recipe=recipe,
                                          now_utc=second.retrieved_at_utc, trigger="simulation", policy=policy)
        _check(report["status"] == "not_trained" and report["recommendation"] == "wait")
        restored = pipeline.rollback(store, second.retrieved_at_utc + pd.Timedelta(minutes=1), "invented rollback")
        _check(restored["bundle_id"] == initial["bundle_id"] == pipeline.load_active(store).bundle_id)
        return {"mode": "invented", "pause": "verified", "refresh": "verified", "duplicate": "unchanged",
                "challenger": "wait", "rollback": "verified"}


def run():
    """Return only fixed categorical outcomes. No caller-controlled paths or data."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return _rehearse()
    except (Exception, SystemExit):
        raise RuntimeError("The invented rehearsal could not be verified.") from None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    if args:
        print("The invented rehearsal accepts no files, paths or options.")
        return 2
    try:
        result = run()
    except RuntimeError:
        print("The invented rehearsal could not be verified.")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
