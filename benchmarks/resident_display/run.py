"""D1. Default: synthetic checks only. --development creates the guarded aggregate report."""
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

import numpy as np

from .disclosure import serialize
from .measure import measurements
from .reference import PLAN, ROOT, UI, check_sources, load_reference, normalized, pinned, require
from .replay import CACHE_SHA, Cases, DURATION, FREQUENCY, NO_NUMBER
from .replay import EDGES, EXTRA, WITHHELD, all_displays, inputs, render, source

DEST = ROOT / "reports" / "resident_display"
MODULES = ("__init__.py", "reference.py", "disclosure.py", "replay.py", "measure.py", "run.py")
PROVENANCE = {
    "protocol": "commit", "implementation": "commit", "display_source": "commit",
    "development_snapshot": "date", "development_end_exclusive": "boundary",
    "cache_sha256": "digest", "script_sha256": "digest", "payload_sha256": "digest",
    "run_utc": "date", "study": "design",
}


def digest(files):
    h = hashlib.sha256()
    for key, content in sorted(files.items()):
        h.update(key.encode("utf-8") + b"\x00" + content + b"\x00")
    return h.hexdigest()


def committed_sources():
    """A development run cannot silently include an uncommitted implementation."""
    commit = subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "HEAD"],
                                     stderr=subprocess.DEVNULL, timeout=30).decode("ascii").strip()
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "Unverified implementation")
    files = {}
    for module in MODULES:
        path = "benchmarks/resident_display/" + module
        data = normalized(ROOT / path)
        expected = hashlib.sha1(("blob " + str(len(data)) + "\x00").encode("ascii") + data,
                                usedforsecurity=False).hexdigest()
        pinned(ROOT, commit, path, expected)
        files[path] = data
    return commit, digest(files)


def provenance(fields):
    require(set(fields) == set(PROVENANCE), "Unknown provenance field")
    for key, kind in PROVENANCE.items():
        value = fields[key]
        require(type(value) is str, "Invalid provenance value")
        if kind in ("commit", "digest"):
            require(re.fullmatch(r"[0-9a-f]{40}" if kind == "commit" else r"[0-9a-f]{64}", value), "Invalid source fingerprint")
        elif kind == "date":
            require(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", value), "Invalid source time")
        elif kind == "boundary":
            require(value == "2026-11-23", "Invalid development window")
        else:
            require(kind == "design" and value == "D1_historical_filing_display", "Unknown study")
    require(fields["protocol"] == PLAN and fields["display_source"] == UI and fields["cache_sha256"] == CACHE_SHA
            and fields["development_snapshot"] == source.SNAPSHOT, "Incorrect provenance")
    return (json.dumps(fields, indent=2, sort_keys=True) + "\n").encode("utf-8")


def examples(ref):
    """Check all decisions and the precision order on invented curves before any input access."""
    names = np.array(["Needle Pickup", EXTRA, "Pothole", "Pothole", "Pothole", WITHHELD, "Unlisted",
                      "Pothole", "Needle Pickup", "Needle Pickup", "Pothole", "Pothole", "Pothole"], object)
    n = len(names)
    status = np.array(["supported"] * n, object)
    status[7] = "limited"
    cases = Cases(names, status, np.ones((n, 5), bool), np.full(n, 24.0), np.full(n, 720.0),
                  np.zeros(n, bool), np.zeros(n, int))
    curves = np.full((n, len(EDGES)), 0.5)
    curves[2] = np.where(EDGES < 3, 0.6496, 0.71)
    curves[3] = 0.65
    curves[4] = 0.05
    curves[8] = np.where(EDGES < 30, 0.2, 0.9)
    curves[9] = 0.8
    curves[10], curves[11], curves[12] = 0.95, 0.5, 0.15
    shown, six = all_displays(ref, cases, {"incumbent": curves})
    actual = shown["incumbent"]
    require(list(actual.mode) == [DURATION, FREQUENCY, FREQUENCY, FREQUENCY, FREQUENCY, NO_NUMBER, NO_NUMBER,
                                  NO_NUMBER, FREQUENCY, DURATION, FREQUENCY, FREQUENCY, FREQUENCY],
            "Invented eligibility mismatch")
    require(list(actual.days[[2, 3, 4, 8, 10]]) == [3, 1, 7, 7, 1]
            and list(actual.phrase[[2, 3, 4, 8, 10, 11, 12]]) == [7, 7, 0, 2, 10, 5, 2],
            "Invented frequency mismatch")
    require(actual.hours[0] == actual.hours[9] == 1 and not actual.under_hour[0] and actual.under_hour[9]
            and six.mode[1] == DURATION, "Invented duration mismatch")
    require(render(ref, cases, np.round(curves, 3)).days[2] == 1, "Precision control failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ui-repo", type=Path, required=True, help="Local Git checkout containing the pinned display sources.")
    parser.add_argument("--development", action="store_true", help="Use the predeclared inputs and create the aggregate folder once.")
    args = parser.parse_args(argv)
    stage = "source verification"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            check_sources()
            ref = load_reference(args.ui_repo)
            stage = "invented-case verification"
            examples(ref)
            if not args.development:
                print("D1 source and synthetic checks passed. No case or forecast data read.")
                return 0
            stage = "publication guard"
            require(not DEST.exists() and not DEST.is_symlink(), "Existing report")
            commit, fingerprint = committed_sources()
            stage = "development alignment"
            cases, curves = inputs()
            stage = "display replay"
            results, six = all_displays(ref, cases, curves)
            stage = "joint disclosure review"
            payloads = serialize(measurements(ref, cases, results, six, curves))
            stage = "report integrity"
            require(committed_sources() == (commit, fingerprint), "Source changed during the run")
            meta = provenance({"protocol": PLAN, "implementation": commit, "display_source": UI,
                               "development_snapshot": source.SNAPSHOT, "development_end_exclusive": str(source.END.date()),
                               "cache_sha256": CACHE_SHA, "script_sha256": fingerprint, "payload_sha256": digest(payloads),
                               "study": "D1_historical_filing_display",
                               "run_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")})
            stage = "aggregate publication"
            DEST.mkdir(exist_ok=False)
            for name, data in {**payloads, "provenance.json": meta}.items():
                with (DEST / name).open("xb") as handle:
                    handle.write(data)
            print("D1 aggregate report written. Check the approved report files before release.")
            return 0
    except Exception:
        print("D1 stopped during " + stage + ". No input values or tracebacks are shown.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
