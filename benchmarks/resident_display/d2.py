"""D2. A coarsened disclosure extension for D1, with the same policies and inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import warnings

from . import bounds, certificate, run as d1
from .reference import ROOT, UI, check_sources, load_reference, normalized, pinned, require, verify_blob
from .replay import CACHE_SHA, inputs, render, source

PLAN = "ecb4ef2cf5056d0be254586f913d30c6ce94a3ef"
PLAN_FILE = "docs/product/display_replay_d2_plan.md"
PLAN_BLOB = "44ef187464ed11be8e4df9d0a093756b68d40a4f"
D1 = "4af24359acb906eac4d0a4be272a1329824543e7"
D1_FILES = {
    "__init__.py": "19679d7b500eafacc6689cac38422699c05e2f3d",
    "disclosure.py": "a9b98e47b83adfc1f1fd625951e9af3957706f0e",
    "measure.py": "8359b282eecd333cbc7510d8812560564d8ff925",
    "reference.py": "5a004625974e5f19d714e2b910f222e0fc637f41",
    "replay.py": "61495b9f0d724f83b6ffb1e1592105cecb725b6a",
    "run.py": "717100faf7ec2c7197fef70e21e5b8b28ae8cc45",
}
MODULES = ("bounds.py", "certificate.py", "d2.py")
DEST = ROOT / "reports" / "resident_display" / "d2"
META = {
    "protocol": PLAN, "d1": D1, "ui": UI, "snapshot": source.SNAPSHOT, "end_exclusive": "2026-11-23",
    "forecast_sha256": CACHE_SHA, "study": "D2_whole_block_display_bounds",
    "certificate": "joint_public_integer_box", "coverage_grid_pp": 1, "duration_grid_pp": 2,
}
NEW_FIELDS = {"implementation": "commit", "script_sha256": "digest", "payload_sha256": "digest", "run_utc": "stamp"}


def metadata(data):
    require(set(data) == set(META) | set(NEW_FIELDS) and all(type(data[k]) is type(v) and data[k] == v for k, v in META.items()),
            "Unclassified D2 metadata")
    for key, kind in NEW_FIELDS.items():
        pattern = {"digest": r"[0-9a-f]{64}", "commit": r"[0-9a-f]{40}", "stamp": r"[0-9]{8}T[0-9]{6}Z"}[kind]
        require(isinstance(data[key], str) and re.fullmatch(pattern, data[key]), "Invalid D2 provenance")
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")


def verify_sources():
    check_sources()
    pinned(ROOT, PLAN, PLAN_FILE, PLAN_BLOB)
    verify_blob(normalized(ROOT / PLAN_FILE), PLAN_BLOB)
    for name, blob in D1_FILES.items():
        path = "benchmarks/resident_display/" + name
        verify_blob(normalized(ROOT / path), blob)
        pinned(ROOT, D1, path, blob)


def committed():
    commit = subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "HEAD"],
                                     stderr=subprocess.DEVNULL, timeout=30).decode("ascii").strip()
    require(re.fullmatch(r"[a-f0-9]{40}", commit), "Missing D2 revision")
    files = {}
    for name in MODULES:
        path = "benchmarks/resident_display/" + name
        raw = normalized(ROOT / path)
        digest = hashlib.sha1(("blob " + str(len(raw)) + "\x00").encode("ascii") + raw, usedforsecurity=False).hexdigest()
        pinned(ROOT, commit, path, digest)
        files[path] = raw
    return commit, d1.digest(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ui-repo", type=Path, required=True)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args(argv)
    stage = "source verification"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            verify_sources()
            ref = load_reference(args.ui_repo)
            stage = "synthetic controls"
            d1.examples(ref)
            require(certificate.certified([], []), "Invalid public constraints")
            if not args.development:
                print("D2 source and synthetic checks passed. No case or forecast data read.")
                return 0
            stage = "publication guard"
            require(not DEST.exists() and not DEST.is_symlink() and DEST.parent.is_dir() and not DEST.parent.is_symlink(),
                    "Invalid or occupied output directory")
            commit, code = committed()
            stage = "input alignment"
            cases, curves = inputs()
            incumbent = curves["incumbent"]
            del curves
            stage = "display decisions"
            five = render(ref, cases, incumbent)
            six = render(ref, cases, incumbent, mechanical=True)
            del incumbent
            stage = "prior cohort verification"
            groups = bounds.prior(cases, five, six)
            stage = "protected intervals"
            blocks = list(bounds.classify(cases, five, six, *groups))
            coarse = bounds.coverage(blocks, cases)
            grade = bounds.duration_bands(blocks, cases, five, six)
            stage = "public interval certificate"
            payloads = certificate.serialize(*certificate.accepted(coarse, grade))
            stage = "source stability"
            verify_sources()
            require(committed() == (commit, code), "Source changed")
            record = metadata({**META, "implementation": commit, "script_sha256": code, "payload_sha256": d1.digest(payloads),
                               "run_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")})
            stage = "guarded aggregate write"
            DEST.mkdir(exist_ok=False)
            for name, content in {**payloads, "provenance.json": record}.items():
                with (DEST / name).open("xb") as out:
                    out.write(content)
            print("D2 approved aggregate files written. No D1 output changed.")
            return 0
    except Exception:
        print("D2 stopped during " + stage + ". No source values or tracebacks are shown.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
