"""Conditions for advancing a hosted job, with no resident data in its output.

The live provider configuration and its separate approval remain outside
this module. Importing it performs no I/O. All checks can use invented inputs.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import math
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit
import urllib.request
from zoneinfo import ZoneInfo

from b311.ops import hosted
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


def assess(expected, ready, model, now_utc):
    """Return the Boston source day only after a matching, active publication.

    A same-day result also needs a genuine same-day recorded source cutoff
    and snapshot. A healthy older release cannot refresh the watchdog.
    """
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
    retrieved = datetime.strptime(source, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    local_stamp = retrieved.astimezone(BOSTON).replace(tzinfo=None)
    require(retrieved <= now_utc and cutoff <= local_stamp)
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


def wait_for_activation(expected, read, *, clock=now, pause=time.sleep, deadline=time.monotonic, patience=600):
    """Sandwich model metadata between two checks of the loaded identity."""
    until = deadline() + patience
    while True:
        try:
            first = read("/readyz")
            model = read("/api/v1/model")
            second = read("/readyz")
            stamp = clock()
            day = assess(expected, first, model, stamp)
            require(day == assess(expected, second, model, stamp))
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
    expected = pointer(env)
    if task == "publish":
        require(env.get("B311_STATE_REPO") and env.get("B311_PUBLIC_REPO") == env["B311_STATE_REPO"]
                and env.get("B311_PUBLIC_TOKEN"))
        published = hosted.publish_bundle(env)
        require(published.get("published") == expected["bundle_id"])
    elif task == "archive":
        from b311.serving.fetch import verify_active_release
        require(not env.get("B311_PUBLIC_TOKEN") and not env.get("B311_STATE_TOKEN"))
        require(verify_active_release(expected["bundle_id"], env=env))
    elif task == "verify":
        day = wait_for_activation(expected, receiver(env["B311_SERVICE_URL"]), clock=now)
        if cmd == "daily":
            local = now().astimezone(BOSTON)
            if day != local.date():
                require(local.hour < 12)
                print("Waiting for today's publication. No current-day signal.")
                return
            send_output(env, "confirmed", day.isoformat())
    elif task == "heartbeat":
        today = now().astimezone(BOSTON).date()
        require(cmd == "daily" and date.fromisoformat(env["CONFIRMED_DAY"]) == today == _stamp(expected["data_cutoff"]).date())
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
