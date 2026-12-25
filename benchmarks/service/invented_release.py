"""Run the ordinary filing interface on an invented signed release.

    python -I -B benchmarks/service/invented_release.py --port 8767

The public response contract is exercised with both experimental routes
disabled. A conspicuous local notice is the only page override. The clock
is fixed, the history is generated, and the private reader is replaced by
a fresh temporary folder. Nothing is sent to the City or a hosting service.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import secrets
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi.responses import Response

from b311.ops.publish import FALLBACK, publish
from b311.release import build_bundle
from b311.serving.app import create_app
from b311.serving.fetch import folder_reader
from b311.serving.predictor import load_floor
from b311.training import fit_recipe
from tests.worlds import two_system_world
from tests.test_target_and_features import history_rows


STAMP = pd.Timestamp("2026-10-21 15:00")
OBSERVED = STAMP + pd.Timedelta(minutes=30)
FIXED_UTC = datetime(2026, 10, 21, 19, 30, tzinfo=timezone.utc)
NOTICE = "Local release test · All requests and waits are invented"


def build_example(work):
    """Construct a short training run under the real floor in a new scratch folder."""
    work = Path(work)
    if not work.is_dir() or work.is_symlink() or any(work.iterdir()):
        raise ValueError("Use a new empty folder for the example")
    floor = load_floor()
    if not floor or floor.get("released_recipe") != "blend_slot_curve_joint_gbm":
        raise ValueError("This example requires the reviewed release recipe")
    policy = {k: floor[k] for k in ("forecasts_released", "released_recipe", "longest_horizon_days")}
    policy.update(limited_services=dict.fromkeys(floor["limited_services"]),
                  horizon_notes={str(day): "Independent review pending" for day in floor["labelled_horizons"]})
    start = "2026-06-03 10:00:00"
    extra = []
    for i, name in enumerate(["Illegal Graffiti", "Needle Pickup", "Street Light Outage", "Missed Waste Pick-up",
                              "Example with no display evidence"]):
        extra.extend(history_rows(start=start, days=140, service=name, id_base=1_000_000 + i * 100_000))
    cases = two_system_world(work / "invented", new_start=start, new_days=140, extra_new_rows=extra)
    model, info = fit_recipe(floor["released_recipe"], cases, STAMP, n_rounds=5)
    folder = work / "bundle"
    build_bundle(cases, folder, model_version="local-example", trained=model, as_of_time=STAMP,
                 provenance={"trained_as_of": info["trained_as_of"], "snapshot_id": "20261021T190100Z", "example_history": True},
                 policy=policy, evaluation={"summary": NOTICE})
    key = secrets.token_bytes(32)
    target = work / "release"
    publish(folder, target, key, pointer_name=FALLBACK)
    selected = publish(folder, target, key)
    # Read no inherited deployment settings and leave other threads alone.
    app = create_app(bundle_source=folder_reader(target), bundle_key=key, now=lambda: OBSERVED,
                     settings={"B311_BUNDLE_CACHE": str(work / "cache"), "B311_NOINDEX": "1"},
                     start_refresher=False, warm_in_background=False, rate_limit_per_minute=600)
    if app.state.service.predictor is None or app.state.refresher.last_result.get("on_fallback"):
        raise RuntimeError("The ordinary application could not load the signed example")
    app.state.expected_publication = selected["bundle_id"]

    @app.middleware("http")
    async def show_fixture_notice(request, call_next):
        if request.url.path == "/static/config.js":
            return Response('window.B311_CONFIG = {apiBase:"",fixture:true,notice:"' + NOTICE + '"};',
                            media_type="application/javascript", headers={"Cache-Control": "no-store"})
        return await call_next(request)

    return app


def main(argv=None):
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        raise SystemExit("Choose an unprivileged local port")
    # This helper owns only its process and scratch directory.
    with tempfile.TemporaryDirectory(prefix="b311-release-example-") as where:
        app = build_example(Path(where))
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning", proxy_headers=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
