"""Rehearse three operator actions against a running service, and check each from outside.

The service reads its bundle from a folder (or an address) that the jobs
publish to, and looks for a new one every few seconds. This script runs
the real commands and then asks the running service what it shows:

1. Hold an issue type back. The service must switch to counts only for it.
2. Roll back. The service must return to the earlier bundle, forecast included.
3. Publish a bundle signed with another key. The service must refuse it,
   keep answering from the bundle it has, and tell the operator why.

Every check raises if it does not hold, so a failed rehearsal cannot look
like a passed one.

    python benchmarks/service/check_operations.py --base http://127.0.0.1:7860 --publish-dir published

Standard library only. The keys come from the environment, as for the jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional


def get(base: str, path: str, token: Optional[str] = None) -> Dict[str, Any]:
    request = urllib.request.Request(base + path, headers={"X-Admin-Token": token} if token else {})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def ops(*argv: str, env: Optional[Dict[str, str]] = None) -> None:
    """Run one command of the jobs. 0 is fine, 2 means it ran and a critical alert is open. Anything else stops the rehearsal."""
    done = subprocess.run([sys.executable, "-m", "b311.ops", *argv], env=env)
    if done.returncode not in (0, 2):
        raise SystemExit(f"python -m b311.ops {argv[0]} ended with exit status {done.returncode}")


def wait_for(what: str, condition: Callable[[], Any], seconds: float) -> Any:
    deadline, last = time.monotonic() + seconds, None
    while time.monotonic() < deadline:
        try:
            last = condition()
            if last:
                return last
        except Exception as problem:  # noqa: BLE001 - the service may be between bundles
            last = problem
        time.sleep(2)
    raise SystemExit(f"Waited {seconds:.0f} seconds for {what}. Last seen: {last!r}")


def notice(title: str, text: str) -> None:
    print(f"::notice title={title}::{text}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="http://127.0.0.1:7860")
    parser.add_argument("--publish-dir", default="published")
    parser.add_argument("--issue-type", default="Pothole")
    parser.add_argument("--wait-seconds", type=float, default=90.0)
    parser.add_argument("--refresh-seconds", type=float, default=5.0, help="how often the service looks for a new bundle")
    args = parser.parse_args(argv)
    admin = os.environ.get("B311_ADMIN_TOKEN") or None
    answer_path = "/api/v1/predictions?service=" + urllib.parse.quote(args.issue_type)

    def bundle_in_service() -> str:
        return get(args.base, "/readyz")["bundle_id"]

    def shown() -> Dict[str, Any]:
        return get(args.base, answer_path)

    # ---- 1. hold an issue type back --------------------------------------------------
    before = bundle_in_service()
    first = shown()
    if first["status"] != "supported" or first["estimate"] is None:
        raise SystemExit(f"{args.issue_type} must start with a forecast for this rehearsal, but its status is {first['status']!r}")
    ops("limit", "--service", args.issue_type, "--reason", "Staging rehearsal: checking that an operator edit reaches the service.", "--by", "staging rehearsal")
    ops("daily", "--skip-refresh", "--publish", args.publish_dir)
    edited = wait_for("the service to load the bundle that holds the issue type back", lambda: bundle_in_service() != before and bundle_in_service(), args.wait_seconds)
    held = shown()
    if held["status"] != "limited" or held["estimate"] is not None:
        raise SystemExit(f"After the hold, {args.issue_type} shows status {held['status']!r} and estimate {held['estimate']!r}. It must show counts only.")
    listed = next(s for s in get(args.base, "/api/v1/options")["services"] if s["name"] == args.issue_type)
    if listed["status"] != "limited":
        raise SystemExit(f"The list of issue types still shows {args.issue_type} as {listed['status']!r}")
    notice("Operator edit", f"holding {args.issue_type} back reached the running service: bundle {before} gave way to {edited}, and the issue type now shows counts only")

    # ---- 2. roll back ------------------------------------------------------------------
    ops("rollback", "--reason", "Staging rehearsal: checking rollback.", "--publish", args.publish_dir)
    wait_for("the service to return to the earlier bundle", lambda: bundle_in_service() == before, args.wait_seconds)
    back = shown()
    if back["status"] != "supported" or back["estimate"] is None:
        raise SystemExit(f"After the rollback, {args.issue_type} shows status {back['status']!r}. Its forecast must be back.")
    notice("Rollback", f"the service returned to bundle {before} and {args.issue_type} has its forecast back")

    # ---- 3. a publication signed with another key ---------------------------------------
    forged = {**os.environ, "B311_BUNDLE_KEY": secrets.token_hex(32)}
    ops("daily", "--skip-refresh", "--publish", args.publish_dir, env=forged)
    with open(os.path.join(args.publish_dir, "ACTIVE.json"), encoding="utf-8") as handle:
        offered = json.load(handle)["bundle_id"]
    if offered == before:
        raise SystemExit("The forged publication offers the bundle already in service, so it proves nothing")
    time.sleep(args.refresh_seconds * 4)
    if bundle_in_service() != before:
        raise SystemExit(f"The service loaded {bundle_in_service()}, which was signed with a key it does not hold")
    if admin:
        reason = str((get(args.base, "/admin/dashboard", admin).get("service") or {}).get("last_bundle_error") or "")
        if "signature" not in reason:
            raise SystemExit(f"The operator page does not say that a publication was refused for its signature. It says: {reason!r}")
    after = shown()
    if after["status"] != "supported" or after["estimate"] is None:
        raise SystemExit("The service stopped answering after refusing the forged publication")
    notice("Forged publication", f"a bundle signed with a different key ({offered}) was refused, the service kept {before} and kept answering")
    return 0


if __name__ == "__main__":
    import _annotate
    _annotate.run("Operator actions", main)
