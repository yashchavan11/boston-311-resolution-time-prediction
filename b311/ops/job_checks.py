"""Conditions for advancing a hosted job, with no resident data in its output.

The live provider configuration and its separate approval remain outside
this module. Importing it performs no I/O. All checks can use invented inputs.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit
import urllib.request
from zoneinfo import ZoneInfo

from b311.ops import hosted, source_evidence
from b311.ops.publish import POINTER, ROTATION, pointer_digest, strict_json
from b311.serving.identity import INTERFACE, serving_digest

BOSTON = ZoneInfo("America/New_York")
MAX_REPLY = 128 * 1024
SAVED_ONLY = frozenset({"weekly-report", "decline", "limit", "restore", "pause", "resume"})
PUBLISH = frozenset({"daily", "start", "approve", "rollback", "activate"})
READ_ONLY = frozenset({"status", "test-alert"})
SIGNALS = ("data_is_stale", "forecasts_withheld", "answering_from_fallback", "refresh_failed", "rolled_back")


class Refused(Exception):
    pass


def require(ok):
    if not ok:
        raise Refused("The operation could not be verified.")


def disposition(command, code):
    """Only documented successes can publish. No skipped-step coercion."""
    if type(code) is not str or command not in hosted.COMMANDS:
        return "refused"
    if code == "2" and command in {"daily", "approve"}:
        return "incident"
    if code == "3" and command == "daily":
        return "paused"
    if code != "0":
        return "refused"
    if command in READ_ONLY:
        return "no_write"
    if command in SAVED_ONLY:
        return "persist"
    if command in PUBLISH:
        return "publish"
    # Training needs the separately checked development inputs. The hosted
    # starter cannot manufacture a development cohort from a fresh snapshot.
    return "refused"


def _stamp(text):
    require(isinstance(text, str) and re.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d{1,6})?", text))
    return datetime.fromisoformat(text)


def _floor_ok(floor, policy, recipe):
    return (isinstance(floor, dict) and isinstance(policy, dict)
            and floor.get("forecasts_released") is True and policy.get("forecasts_released") is True
            and floor.get("released_recipe") == recipe == policy.get("released_recipe")
            and floor.get("longest_horizon_days") == policy.get("longest_horizon_days") == 30
            and isinstance(floor.get("limited_services"), list) and "Illegal Graffiti" in floor["limited_services"]
            and isinstance(policy.get("limited_services"), (dict, list))
            and set(floor["limited_services"]).issubset(policy["limited_services"])
            and floor.get("labelled_horizons") == [30] and isinstance(policy.get("horizon_notes"), dict)
            and bool(policy["horizon_notes"].get("30")))


def _active_identity(expected, ready, model, now_utc):
    """Verify serving compatibility. A loadable legacy artifact proves no source day."""
    require(now_utc.tzinfo is not None and now_utc.utcoffset() == timezone.utc.utcoffset(now_utc))
    require(ready.get("status") == "ready" and all(ready.get(k) is False for k in SIGNALS))
    # The suffix of a bundle ID is only a short hash. An older deployment
    # could load the same model without enforcing this resident interface.
    manifest = expected.get("manifest_sha256")
    require(isinstance(manifest, str) and re.fullmatch(r"[0-9a-f]{64}", manifest))
    for response in (ready, model):
        require(response.get("manifest_sha256") == manifest and response.get("data_origin") == "city"
                and response.get("resident_interface") == INTERFACE
                and response.get("serving_sha256") == serving_digest())
    for field in ("bundle_id", "model_version"):
        val = expected[field]
        require(isinstance(val, str) and re.fullmatch(r"[a-zA-Z0-9_.+~-]{1,160}", val)
                and val == ready.get(field) == model.get(field))
    require(expected["bundle_id"].endswith("+" + manifest[:8]))
    require(expected["recipe"] == model.get("recipe") == "blend_slot_curve_joint_gbm")
    require(_floor_ok(model.get("enforced_floor"), model.get("release_policy"), expected["recipe"]))
    cutoff = _stamp(expected["data_cutoff"])
    require(cutoff == _stamp(ready.get("data_cutoff_boston_time")) == _stamp(model.get("data_cutoff_boston_time")))
    local = now_utc.astimezone(BOSTON).replace(tzinfo=None)
    age = ready.get("data_age_hours")
    elapsed = (now_utc - cutoff.replace(tzinfo=BOSTON).astimezone(timezone.utc)).total_seconds() / 3600
    require(type(age) in (int, float) and math.isfinite(age) and 0 <= age <= 48 and 0 <= elapsed <= 48
            and abs(age - elapsed) <= .1 and cutoff <= local)
    source = model["provenance"]["snapshot_id"]
    require(isinstance(source, str) and re.fullmatch(r"\d{8}T\d{6}Z", source))
    started = datetime.strptime(source, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    require(started <= now_utc and started.strftime("%Y%m%dT%H%M%SZ") == source)
    return cutoff, started


def assess(expected, ready, model, now_utc, *, source=None):
    """Only a matching private receipt can establish a Boston publication day."""
    cutoff, started = _active_identity(expected, ready, model, now_utc)
    require(type(source) is source_evidence.SourceProof)
    require(source.manifest_sha256 == expected["manifest_sha256"] and source.cutoff == cutoff
            and source.snapshot_id == model["provenance"]["snapshot_id"])
    require(started <= source.retrieved_utc <= source.created_utc <= now_utc
            and source.published_utc <= source.retrieved_utc
            and cutoff <= source.retrieved_utc.astimezone(BOSTON).replace(tzinfo=None))
    require(source.published_utc.astimezone(BOSTON).date() == source.retrieved_utc.astimezone(BOSTON).date() == cutoff.date())
    return cutoff.date()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise Refused("No redirects allowed.")


def receiver(base):
    parts = urlsplit(base)
    require(parts.scheme == "https" and parts.hostname and not parts.username and not parts.password
            and not parts.query and not parts.fragment and parts.path in ("", "/") and parts.port in (None, 443))
    opener = urllib.request.build_opener(_NoRedirect)

    def read(path):
        require(path in ("/readyz", "/api/v1/model"))
        request = urllib.request.Request(base.rstrip("/") + path, headers={"Cache-Control": "no-store"})
        with opener.open(request, timeout=30) as response:
            require(response.status == 200)
            raw = response.read(MAX_REPLY + 1)
        require(len(raw) <= MAX_REPLY)
        answer = strict_json(raw)
        require(isinstance(answer, dict))
        return answer
    return read


def now():
    return datetime.now(timezone.utc)


def wait_for_activation(expected, read, *, source=None, integrity_only=False, clock=now, pause=time.sleep, deadline=time.monotonic, patience=600):
    """Sandwich model metadata between two checks of the loaded identity."""
    require(type(integrity_only) is bool and (integrity_only or type(source) is source_evidence.SourceProof))
    until = deadline() + patience
    while True:
        try:
            first = read("/readyz")
            model = read("/api/v1/model")
            second = read("/readyz")
            stamp = clock()
            if integrity_only:
                _active_identity(expected, first, model, stamp)
                _active_identity(expected, second, model, stamp)
                return None
            day = assess(expected, first, model, stamp, source=source)
            require(day == assess(expected, second, model, stamp, source=source))
            return day
        except Exception:
            remaining = until - deadline()
            if remaining <= 0:
                raise Refused("Expected active model could not be verified.") from None
            pause(min(15, remaining))


def pointer(env):
    path = Path(env.get("B311_PUBLISH_DIR") or "published") / POINTER
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 65536)
    value = strict_json(path.read_bytes())
    receipt = Path(env.get("B311_OPS_STORE") or hosted.DEFAULT_OPS) / ROTATION
    require(receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size < 131072)
    history = strict_json(receipt.read_bytes())
    require(history.get("version") == 1 and history["offered"][POINTER] == pointer_digest(value))
    return value


def local_source(env, expected, *, now_utc):
    """Bind the signer's choice to the current checked intake, without a storage or signing key."""
    from b311.snapshot import SnapshotStore, content_hash
    try:
        identity = expected["bundle_id"]
        require(isinstance(identity, str) and re.fullmatch(r"[A-Za-z0-9_.+-]{1,150}", identity))
        root = Path(env.get("B311_OPS_STORE") or hosted.DEFAULT_OPS) / "bundles"
        path = root / identity.replace("+", "_") / "manifest.json"
        require(not path.is_symlink() and not path.parent.is_symlink() and path.is_file()
                and path.resolve().is_relative_to(root.resolve()) and path.stat().st_size <= 1024 * 1024)
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected["manifest_sha256"])
        model = strict_json(raw)
        require(all(model[k] == expected[k] for k in ("model_version", "recipe", "data_cutoff")))
        proof = source_evidence.from_manifest(model, expected["manifest_sha256"], now_utc=now_utc)
        latest = SnapshotStore(Path(env.get("B311_SNAPSHOT_STORE") or hosted.DEFAULT_STORE)).load_manifest()
        entries = latest["resources"]
        resource, = (r for r in entries if r["family"] == "new_system")
        provenance = model["provenance"]
        require(latest["content_hash"] == content_hash(entries) == provenance["snapshot_content_hash"])
        receipt = provenance[source_evidence.FIELD]
        require(latest["dataset"]["dataset_id"] == receipt["dataset_id"] and
                latest["dataset"]["dataset_name"] == receipt["dataset_name"])
        source_evidence.require_resource(receipt, resource)
        return proof
    except Exception:
        raise Refused("The private daily source does not match the publication.") from None


def send_output(env, field, value):
    with Path(env["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
        stream.write(f"{field}={value}\n")


def run(task, env):
    cmd = env.get("INPUT_COMMAND")
    if task == "classify":
        result = disposition(cmd, env.get("EXIT_CODE"))
        send_output(env, "disposition", result)
        return
    stage = disposition(cmd, env.get("EXIT_CODE"))
    require(stage in {"persist", "publish", "incident"})
    if task == "save":
        result = hosted.save_state(env)
        require(result.get("restore_verified") is True)
        return
    require(stage == "publish")
    if task == "archive":
        require(not env.get("B311_PUBLIC_TOKEN") and not env.get("B311_STATE_TOKEN") and not env.get("B311_STORE_KEY"))
    expected = pointer(env)
    source = local_source(env, expected, now_utc=now()) if cmd == "daily" else None
    if task == "publish":
        require(env.get("B311_STATE_REPO") and env.get("B311_PUBLIC_REPO") == env["B311_STATE_REPO"]
                and env.get("B311_PUBLIC_TOKEN"))
        published = hosted.publish_bundle(env)
        require(published.get("published") == expected["bundle_id"])
    elif task == "archive":
        from b311.serving.fetch import verified_active_source, verify_active_release
        if cmd == "daily":
            require(verified_active_source(expected, resource_id=source.resource_id, published_utc=source.published_utc,
                                           now_utc=now(), env=env) == source)
        else:
            require(verify_active_release(expected["bundle_id"], env=env))
    elif task == "verify":
        day = wait_for_activation(expected, receiver(env["B311_SERVICE_URL"]), source=source, integrity_only=cmd != "daily", clock=now)
        if cmd == "daily":
            local = now().astimezone(BOSTON)
            if day != local.date():
                require(local.hour < 12)
                print("Waiting for today's publication. No current-day signal.")
                return
            send_output(env, "confirmed", day.isoformat())
    elif task == "heartbeat":
        today = now().astimezone(BOSTON).date()
        require(cmd == "daily" and date.fromisoformat(env["CONFIRMED_DAY"]) == today == source.cutoff.date()
                == source.published_utc.astimezone(BOSTON).date() == source.retrieved_utc.astimezone(BOSTON).date())
        result = hosted.heartbeat(env)["heartbeat"]
        require(result == "sent")
    else:
        raise Refused("Unknown operation.")


def main(args):
    try:
        require(len(args) == 1)
        run(args[0], os.environ)
    except (Exception, SystemExit):
        print("::error::Operation unconfirmed. Inspect the verified state and the active release before recovery.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
