"""Exercise the ordinary filing API with five training rounds on generated cases.

The independently fitted current and earlier releases share an ephemeral
in-process signing key. Both must pass the same signature and release checks.
This demonstration is not evidence of performance on real requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi.responses import Response

from b311.bundle import load_bundle
from b311.ops.publish import FALLBACK, POINTER, pack, signature
from b311.release import build_bundle
from b311.serving.app import create_app
from b311.serving.predictor import load_floor
from b311.training import fit_recipe
from tests.synthetic import history_rows
from tests.worlds import two_system_world


STAMP = pd.Timestamp("2026-10-21 15:00")
OBSERVED = STAMP + pd.Timedelta(minutes=30)
NOTICE = "Local release test · All requests and waits are invented"


def _signed_fixture(folder, target, pointer_name, verifier):
    """Write only new fixture files. The verifier never goes to disk."""
    bundle = load_bundle(folder)
    data = pack(folder)
    digest = hashlib.sha256(data).hexdigest()
    name = f"bundle-{bundle.bundle_id.replace('+', '_')}-{digest[:12]}.tar.gz"
    with (target / name).open("xb") as archive:
        archive.write(data)
    pointer = {
        "bundle_id": bundle.bundle_id, "model_version": bundle.model_version, "recipe": bundle.recipe,
        "data_cutoff": str(bundle.data_cutoff), "manifest_sha256": bundle.manifest_sha256,
        "archive": name, "archive_sha256": digest, "archive_bytes": len(data),
        "signature": signature(verifier, digest, bundle.manifest_sha256, bundle.bundle_id),
    }
    with (target / pointer_name).open("x", encoding="utf-8") as handle:
        json.dump(pointer, handle, sort_keys=True, allow_nan=False)
    return bundle.bundle_id


def _prepare(work):
    """Construct two snapshots of the same invented history in a new scratch folder."""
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
        extra.extend(history_rows(start=start, days=140, service=name, id_base=(i + 1) * 10**6))
    cases = two_system_world(work / "invented", new_start=start, new_days=140, extra_new_rows=extra)
    target = work / "release"
    target.mkdir()
    verifier = secrets.token_bytes(32)
    versions = ((FALLBACK, "local-backup", STAMP - pd.Timedelta(days=1)), (POINTER, "local-example", STAMP))
    for pointer, version, moment in versions:
        trained, info = fit_recipe(floor["released_recipe"], cases, moment, n_rounds=5)
        folder = work / version
        created = moment.tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        build_bundle(cases, folder, model_version=version, trained=trained, as_of_time=moment,
                     provenance={"trained_as_of": info["trained_as_of"], "snapshot_id": "invented", "example_history": True},
                     policy=policy, evaluation={"summary": NOTICE}, created_at_utc=created)
        selected = _signed_fixture(folder, target, pointer, verifier)
    return target, verifier, selected


def build_example(work):
    """Return the verified filing app without preview routes or ambient settings."""
    target, verifier, selected = _prepare(work)
    app = create_app(release_dir=target, bundle_key=verifier, now=lambda: OBSERVED,
                     rate_limit_per_minute=600, rehearsal=True)
    if app.state.service.predictor.bundle.bundle_id != selected:
        raise RuntimeError("The ordinary application could not load the signed example")
    app.state.expected_publication = selected

    @app.middleware("http")
    async def show_fixture_notice(request, call_next):
        if request.url.path == "/static/config.js":
            return Response('window.B311_CONFIG = {apiBase:"",fixture:true,notice:"' + NOTICE + '"};',
                            media_type="application/javascript", headers={
                                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                "Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex, nofollow",
                                "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
                            })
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
