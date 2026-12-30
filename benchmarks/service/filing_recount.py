"""Exercise the daily path. The preceding fit and the second day are entirely invented.

Use a short initial fit, sign and restore its bundle, then add a later source.
Only the projection and aggregate checks leave the temporary directory.
No live artifact, signing key, account, network source or scheduler is needed.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory

def publish_next(target, previous, current):
    """Commit an immutable successor. Never silently recreate a lost completed grid."""
    view = verify_next(previous, current)
    proof = batch.canonical({"scope": SCOPE, "source": view.source.strftime(reader.CLOCK),
                             "grid_sha256": EXPECTED, "prior_sha256": batch.EXPECTED, "slots": batch.WINDOW})
    marker = target.get("published.json")
    if marker is not None:
        require(marker == proof and target.get("grid.json") == current)
        return view
    for label, body in (("grid.json", current), ("published.json", proof)):
        if target.get(label) is None:
            try:
                target.create(label, body)
            except (FileExistsError, TimeoutError):
                pass
        require(target.get(label) == body)
    require(target.get("published.json") == proof)
    return verify_next(previous, target.get("grid.json"))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from benchmarks.service import filing_trial as batch
from b311.bundle import load_bundle
from b311.ops.publish import POINTER, UntrustedBundle, pack, signature
from b311.release import build_bundle
from b311.schema import NEW_SYSTEM
from b311.serving import fetch, predictor
from b311.serving.identity import data_origin
from deploy.reader import filing as reader
from tests.synthetic import cases_from, history_rows


CURRENT = batch.NOW + timedelta(days=1)
SCOPE = "generated-recount-trial-v1"
EXPECTED = "610e6cf7939eabb8b6a51f3651397a06948a34ff3bdb2abecb1638cc04fbf006"
require = batch.require


def signed_predecessor(folder, original):
    """Restore a new isolated bundle using the ordinary pointer and verifier."""
    require(data_origin(original) == "example" and original.open_requests is None)
    folder.mkdir()
    data = pack(original.folder)
    checksum = batch.digest(data)
    key = secrets.token_bytes(32)
    archive = "bundle-" + original.bundle_id.replace("+", "_") + "-" + checksum[:12] + ".tar.gz"
    metadata = dict(bundle_id=original.bundle_id, model_version=original.model_version, recipe=original.recipe,
                    data_cutoff=str(original.data_cutoff), manifest_sha256=original.manifest_sha256, archive=archive,
                    archive_sha256=checksum, archive_bytes=len(data),
                    signature=signature(key, checksum, original.manifest_sha256, original.bundle_id))
    with (folder / archive).open("xb") as f:
        f.write(data)
    with (folder / POINTER).open("xb") as f:
        f.write(batch.canonical(metadata))
    try:
        fetch.load_signed(folder, secrets.token_bytes(32), rehearsal=True)
    except UntrustedBundle:
        pass
    else:
        raise ValueError("Foreign verifier accepted")
    model, fallback = fetch.load_signed(folder, key, rehearsal=True)
    require(not fallback and model.bundle.manifest_sha256 == original.manifest_sha256)
    require(data_origin(model.bundle) == "example")
    return model.bundle


def next_history(folder, previous, cutoff):
    """No later filing or label can inform the earlier tree fit."""
    new = previous[previous["source_system"] == NEW_SYSTEM]
    rows = []
    for j, service in enumerate(reader.SERVICES):
        rows.extend(history_rows(start="2026-10-22 08:00:00", days=1, service=service,
                                 id_base=40_000_000 + j * 1_000))
    latest = cases_from(folder, rows)
    require(latest.opened_at.min() > cutoff and latest.opened_at.max() < cutoff + pd.Timedelta(days=1))
    return pd.concat([new, latest], ignore_index=True)


def recount(folder, incumbent, history):
    """Hold fitted parameters and release decisions fixed when refreshing counts."""
    require(data_origin(incumbent) == "example" and incumbent.open_requests is None)
    require(incumbent.trees_text and incumbent.recipe == "blend_slot_curve_joint_gbm")
    cutoff = incumbent.data_cutoff + pd.Timedelta(days=1)
    require((history.source_system == NEW_SYSTEM).all() and history.opened_at.max() < cutoff)
    require(history.opened_at.max() > incumbent.data_cutoff)
    provenance = {"snapshot_id": "invented", "example_history": True}
    build_bundle(history, folder, model_version=incumbent.model_version, carry_from=incumbent,
                 as_of_time=cutoff, provenance=provenance, evaluation={},
                 created_at_utc="2026-10-22T19:00:00Z")
    latest = load_bundle(folder)
    require(data_origin(latest) == "example" and latest.data_cutoff == cutoff)
    require(latest.model_version == incumbent.model_version and latest.recipe == incumbent.recipe)
    require(latest.trees_text == incumbent.trees_text and latest.manifest["trees"] == incumbent.manifest["trees"])
    require(latest.evaluation == {} and latest.open_requests is None)
    require(latest.manifest["provenance"]["trained_as_of"] == incumbent.manifest["provenance"]["trained_as_of"])
    require(latest.manifest["provenance"]["cases_counted"] > incumbent.manifest["provenance"]["cases_counted"])
    predictor.check_return_scope(incumbent, latest, pending_holds=(reader.HELD,))
    predictor.release_check(predictor.Predictor(latest))
    return latest


def verify_next(previous, current, *, now=CURRENT):
    before = batch.validate_window(previous, batch.NOW, batch.EXPECTED)
    after = reader._verified_grid(current, EXPECTED, now)
    require(after.source - before.source == timedelta(days=1) and after.start == CURRENT)
    require(after.end - before.end == timedelta(days=1) and len(after.rows) == 23)
    require(all(x == "x" for x in after.rows[reader.SERVICES.index(reader.HELD)]))
    history = reader._History()
    history.accept(before)
    history.accept(after)
    try:
        history.accept(before)
    except ValueError:
        pass
    else:
        raise ValueError("Stale release accepted")
    require(history.latest is after)
    return after


def generate():
    with TemporaryDirectory(prefix="generated-daily-") as scratch:
        root = Path(scratch)
        original, prior_cases = batch.build_fixture(root, include_history=True)
        approved = signed_predecessor(root / "pinned", original)
        previous = batch.render_fixture(approved)
        require(batch.digest(previous) == batch.EXPECTED)
        history = next_history(root, prior_cases, approved.data_cutoff)
        updated = recount(root / "recount", approved, history)
        current = batch.render_fixture(updated, now=CURRENT)
        verify_next(previous, current)
        return previous, current


if __name__ == "__main__":
    require(len(sys.argv) == 1)
    initial, latest = generate()
    print("Verified signed predecessor, retained model, refreshed counts, held service and stale refusal.")
    print("Generated recount SHA-256", batch.digest(latest))
