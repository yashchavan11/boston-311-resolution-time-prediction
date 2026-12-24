"""D3 stage one. Measure feasibility without computing either new forecast arm."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from . import bounds, certificate, d2, run as d1
from .reference import ROOT, load_reference, normalized, pinned, require, verify_blob
from .replay import FREQUENCY, inputs, render

PLAN = "4156c217aafacddfa84a7e10ed79bf072d0074ea"
PLAN_FILE = "docs/product/refinement_plan.md"
PLAN_BLOB = "c6ed43f26bd85b0e3496d9d90a93ef29cc0c6aee"
D2 = "6267da501fa692010d041fef5d93a0857a86fb38"
D2_REPORT = "8caf1c7d25bf0d998e160c7b17ab6ec6e0628de888dcb892656f5b4481566bb9"
ORIGINAL = {
    "bounds.py": "5dd3f87cdf65622b410836cf7f5b6410809a0068",
    "certificate.py": "d431333b7e84e3e1444cf10cb5f50d56340968e6",
    "d2.py": "78eb1aa7bd661e63ceda02f00d56319dc426b834",
}
UI = "4bf3293f776c689fad53bdc028a294e1ac311bfc"
NEW_DISPLAY = "3542b92fbd8235aef0b64255af6f1ae731bd7553"
SOURCE_PATH = "benchmarks/resident_display/refinement.py"
DEST = ROOT / "reports" / "resident_display" / "d3"
SETTINGS = {"plan": PLAN, "study": "D3_disclosure_preflight", "d2": D2, "d2_report": D2_REPORT,
            "ui": UI, "snapshot": d2.META["snapshot"], "forecast_sha256": d2.CACHE_SHA, "end_exclusive": "2026-11-23",
            "denominator": bounds.INITIAL, "tolerance": .002, "threshold": .65, "refit": False}


def decisions(shown, take):
    """Recover the three threshold decisions from the one visible sentence."""
    days = shown.days[take]
    require((shown.mode[take] == FREQUENCY).all() and np.isin(days, [1, 3, 7]).all()
            and np.isin(shown.phrase[take], np.arange(11)).all(), "Missing frequency answer")
    reached = shown.phrase[take] >= 7
    require(np.all((days == 7) | reached), "Unrecognized early deadline")
    return (np.array([1, 3, 7])[None, :] >= days[:, None]) & reached[:, None]


def cost(action, y):
    require(action.dtype == bool and y.shape == action.shape and y.shape[1:] == (3,)
            and np.isin(y, (0, 1)).all(), "Unrecognized threshold decision")
    return np.where(action, 13 * (1 - y), 7 * y).mean(axis=1) / 20


def preflight(blocks, supported):
    """Read support and the existing protected sets only, never hidden decisions."""
    require(supported.dtype == bool and supported.ndim == 1 and supported.sum() == bounds.INITIAL,
            "Unsupported prior cohort")
    seen = np.zeros(len(supported), dtype=bool)
    ambiguous = 0
    for packet in blocks:
        rows = packet.rows
        require(rows.ndim == 1 and len(rows) > 0 and rows.dtype.kind in "iu"
                and rows.min() >= 0 and rows.max() < len(supported) and len(np.unique(rows)) == len(rows)
                and not seen[rows].any() and np.all(supported[rows] == supported[rows[0]])
                and packet.possible and packet.possible <= bounds.CATEGORIES
                and (packet.sealed or (len(packet.possible) == 1 and len(rows) >= 11)), "Broken protected partition")
        seen[rows] = True
        if supported[rows[0]] and packet.sealed and packet.possible.intersection("XF"):
            ambiguous += len(rows)
    require(seen[supported].all(), "Incomplete prior partition")
    # Exact lattice comparison. Each potentially affected hidden request
    # contributes an interval from -13/20 to +13/20 on the common denominator.
    # Neither the number of records nor an exact width may leave this check.
    return resolution(ambiguous, bounds.INITIAL)


def resolution(ambiguous, denominator):
    require(type(ambiguous) is int and 0 <= ambiguous <= denominator and denominator == bounds.INITIAL,
            "Invalid disclosure domain")
    # 1.30 k / N >= .002 iff 650 k >= N. Either possible
    # answer must leave at least 23 integer possibilities on its side.
    cut = (denominator + 649) // 650
    require(min(cut, denominator - cut + 1) >= 23, "Insufficient resolution privacy")
    return "stop_before_refit" if 650 * ambiguous >= denominator else "review_second_stage"


def metadata(record):
    extra = {"outcome", "started_utc", "implementation", "code_sha256"}
    require(set(record) == set(SETTINGS) | extra and all(type(record[k]) is type(v) and record[k] == v
            for k, v in SETTINGS.items()) and record["outcome"] in {"stop_before_refit", "review_second_stage"},
            "Unclassified D3 result")
    for k, exp in {"started_utc": r"\d{8}T\d{6}Z", "implementation": r"[a-f0-9]{40}",
                   "code_sha256": r"[a-f0-9]{64}"}.items():
        require(isinstance(record[k], str) and re.fullmatch(exp, record[k]), "Invalid provenance")
    return (json.dumps(record, sort_keys=True, indent=2) + "\n").encode("utf-8")


def references(ui):
    from . import reference
    d2.verify_sources()
    verify_blob(normalized(ROOT / PLAN_FILE), PLAN_BLOB)
    pinned(ROOT, PLAN, PLAN_FILE, PLAN_BLOB)
    for name, digest in ORIGINAL.items():
        filename = "benchmarks/resident_display/" + name
        verify_blob(normalized(ROOT / filename), digest)
        pinned(ROOT, D2, filename, digest)
    files = {name: normalized(d2.DEST / name) for name in ("coverage.csv", "duration.csv")}
    require(d1.digest(files) == D2_REPORT, "Earlier disclosure record changed")
    old = load_reference(ui)
    blobs = {**reference.BLOBS, "b311/serving/display.py": NEW_DISPLAY}
    with patch.object(reference, "UI", UI), patch.object(reference, "BLOBS", blobs):
        new = reference.load_reference(ui)
    require(old.policy == new.policy and new.display.SHARE_FROM == .65 and tuple(new.display.SHARE_DAYS) == (1, 3, 7),
            "UI policy changed")
    d1.examples(old)
    d1.examples(new)
    return old, new


def prepared():
    code = normalized(ROOT / SOURCE_PATH)
    commit = subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "HEAD"],
                                     stderr=subprocess.DEVNULL, timeout=15).decode("ascii").strip()
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "Invalid source identity")
    require(subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), "cat-file", "blob",
                                     commit + ":" + SOURCE_PATH], stderr=subprocess.DEVNULL, timeout=15) == code,
            "Uncommitted preflight code")
    return commit, d1.digest({SOURCE_PATH: code})


def execute(ui):
    require(not DEST.exists() and not DEST.is_symlink() and not DEST.parent.is_symlink(), "Existing calculation")
    when = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ref, _ = references(ui)
    revision, digest = prepared()
    cases, curves = inputs()
    original = render(ref, cases, curves["incumbent"])
    six = render(ref, cases, curves["incumbent"], mechanical=True)
    del curves
    blocks = list(bounds.classify(cases, original, six, *bounds.prior(cases, original, six)))
    coverage, duration = bounds.coverage(blocks, cases), bounds.duration_bands(blocks, cases, original, six)
    require(d1.digest(certificate.serialize(*certificate.accepted(coverage, duration))) == D2_REPORT,
            "Reconstructed aggregate controls differ")
    decision = preflight(blocks, cases.supported & cases.mature)
    require(prepared() == (revision, digest), "Execution code changed")
    references(ui)
    result = metadata({**SETTINGS, "started_utc": when, "outcome": decision,
                       "implementation": revision, "code_sha256": digest})
    DEST.mkdir(exist_ok=False)
    with (DEST / "resolution.json").open("xb") as out:
        out.write(result)
    print("D3 preflight completed. No new forecasts or fits.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ui-repo", type=Path, required=True)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    try:
        if args.development:
            execute(args.ui_repo)
        else:
            references(args.ui_repo)
            print("D3 source and invented controls passed.")
        return 0
    except (Exception, SystemExit) as problem:
        print("D3 stopped at " + type(problem).__name__ + ". No input details shown.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
