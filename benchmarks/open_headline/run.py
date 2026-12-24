"""O2. No development access unless --development and both source checks pass."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import warnings

from . import certificate, measure, partition, prior, replay, synthetic
from .replay import require, source

PLAN = "5d63d6a76539222a85088604d920c02bc658c3bc"
METHOD = "f44cf1a7ee85b9b3b6b723ee8ca6339ad642ec4d"
DEST = source.ROOT / "reports/open_headline"
SOURCES = {
    "docs/product/open_headline_plan.md": "83aca0a964b86a6709a1fee32f6c9e6072438311",
    "benchmarks/open_landmarks/maturity_data.py": "ed34aad8c9192b5da621f342d59715f9b0a5ad7d",
    "benchmarks/request_signals/open_method.py": "560d3e8593f6a9329ac4c1869eb4de4eaf318547",
    "benchmarks/request_signals/open_screens.py": "bf56701330ed7efab0ff4c1270692d562f14654a",
    "b311/asof.py": "85bfad836d41e102597d574c17a6bf10b16f26f2",
    "b311/clock.py": "1fb55279a5fa451d93ad2d47c02aa1f16b90e3b6",
    "b311/config.py": "c100e513e7bf02a744e02a450cf3944cef9cad7e",
    "b311/features.py": "cc366044b6299e72c736505b7a8fca104b358ac1",
    "b311/target.py": "601a4b64e1eaeabc65a9e3a70b4e780ba229dbf3",
    "b311/release_floor.json": "4a1cead4c7b086073de41471c921d822c5657c73",
}
FILES = ("__init__", "replay", "prior", "partition", "measure", "certificate", "synthetic", "run")
FIELDS = {"measurement": "registered", "unit": "scale", "point_lower": "lower", "point_upper": "upper",
          "weekly_lower": "lower", "weekly_upper": "upper", "fortnight_lower": "lower",
          "fortnight_upper": "upper", "judgment": "derived"}
SCALES = {"rate": "percent", "absolute": "reviewed_minus_simple_loss", "relative": "relative_change_pct"}
META = {"study": "O2_forward_service_benchmark", "protocol": PLAN, "method": METHOD, "contract": "0.4.2",
        "projection_blob": SOURCES["benchmarks/open_landmarks/maturity_data.py"], "snapshot": source.SNAPSHOT,
        "age_elapsed_hours": 72, "from_boston_noon": "2026-08-03", "until_boston_noon_exclusive": "2026-11-09",
        "cutoff_exclusive": "2026-11-23", "resamples": measure.BOOTSTRAPS, "seed": measure.SEED,
        "certificate": "protected_partition_and_public_box"}
VARIABLE = {"implementation": "commit", "sources_sha256": "digest", "bounds_sha256": "digest", "written_at_utc": "timestamp"}


def _normalized(name):
    return (source.ROOT / name).read_bytes().replace(b"\r\n", b"\n")


def _blob(data):
    return hashlib.sha1(("blob " + str(len(data)) + "\x00").encode() + data, usedforsecurity=False).hexdigest()


def _git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(source.ROOT), *args],
                                   stderr=subprocess.DEVNULL, timeout=30).decode("ascii").strip()


def source_check(*, development=False):
    """Require source bytes, policy and release boundary before input access."""
    h = hashlib.sha256()
    commit = _git("rev-parse", "HEAD") if development else None
    for name in (*SOURCES, *("benchmarks/open_headline/" + f + ".py" for f in FILES)):
        raw = _normalized(name)
        identity = _blob(raw)
        if name in SOURCES:
            require(identity == SOURCES[name], "Changed dependency")
        if development:
            require(identity == _git("rev-parse", commit + ":" + name), "Uncommitted study source")
            if name in SOURCES:
                require(identity == _git("rev-parse", PLAN + ":" + name), "Plan dependency mismatch")
        h.update(name.encode() + b"\x00" + raw + b"\x00")
    require(replay.open_screens.VERSION == "0.4.2" and replay.open_method.METHOD == "open-counting-rescaled-1"
            and replay.open_method.WITHOUT_ESTIMATE == (replay.WITHHELD,), "Unapproved method")
    return commit, h.hexdigest()


def metadata(receipt):
    require(set(receipt) == set(META) | set(VARIABLE)
            and all(type(receipt[k]) is type(v) and receipt[k] == v for k, v in META.items()), "Unclassified receipt")
    for key, kind in VARIABLE.items():
        shape = {"digest": r"[a-f0-9]{64}", "commit": r"[a-f0-9]{40}", "timestamp": r"[0-9]{8}T[0-9]{6}Z"}[kind]
        require(type(receipt[key]) is str and re.fullmatch(shape, receipt[key]), "Invalid receipt")
    return (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode("utf-8")


def report(metrics):
    require(certificate.certified(metrics), "Uncertified public result")
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(FIELDS), lineterminator="\n")
    writer.writeheader()
    for (name, scale), item in metrics.items():
        def number(value):
            return format(value / 100, ".2f") if scale == "absolute" else str(value)

        row = {"measurement": name, "unit": SCALES[scale],
               "point_lower": number(item.low), "point_upper": number(item.high),
               "weekly_lower": number(item.week_low), "weekly_upper": number(item.week_high),
               "fortnight_lower": number(item.fortnight_low), "fortnight_upper": number(item.fortnight_high),
               "judgment": measure.band_judgment(name, item)}
        require(set(row) == set(FIELDS), "Unclassified column")
        writer.writerow(row)
    return output.getvalue().encode("utf-8")


def run_development():
    """No other runner, alternate input path, or cache is consulted."""
    cases = source.load_development()
    earlier = prior.EarlierMasks(cases)
    observations = replay.replay(cases, earlier)
    constraints = [*prior.temporal_masks(cases), *earlier.masks()]
    cells = partition.protected_cells(observations, constraints)
    # The only objects returned across this interface are whole or opaque blocks.
    partition.verify(cells)
    return cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", help="Create the approved, one-time O2 aggregate output")
    args = parser.parse_args(argv)
    stage = "source verification"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            commit, fingerprint = source_check(development=args.development)
            stage = "synthetic controls"
            synthetic.control()
            require(certificate.certified({}), "Certificate self-check")
            if not args.development:
                print("O2 synthetic controls passed. No case data read.")
                return 0
            stage = "publication guard"
            require(not DEST.exists() and not DEST.is_symlink(), "Output exists")
            stage = "chronological replay and prior memberships"
            cells = run_development()
            stage = "protected comparison"
            payload = report(certificate.release(measure.assess(cells)))
            stage = "source stability"
            require(source_check(development=True) == (commit, fingerprint), "Revision changed")
            receipt = metadata({**META, "implementation": commit, "sources_sha256": fingerprint,
                                "bounds_sha256": hashlib.sha256(payload).hexdigest(),
                                "written_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")})
            stage = "aggregate publication"
            DEST.mkdir(exist_ok=False)
            for name, data in (("bounds.csv", payload), ("provenance.json", receipt)):
                with (DEST / name).open("xb") as stream:
                    stream.write(data)
            print("O2 complete. Only protected aggregate outputs were written.")
            return 0
    except Exception:
        print("O2 stopped during " + stage + ". Source values are withheld.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
