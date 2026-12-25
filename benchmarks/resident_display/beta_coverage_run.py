"""D4. The default is a source and public-constraint preflight only.

The separately authorized attempt also requires --development --ui-repo
with the local checkout containing the original D1 interface revision.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

from . import beta_coverage as measurement, beta_coverage_certificate as proof, beta_coverage_source as source
from . import bounds, certificate, replay, run as d1
from .reference import ROOT, require

DEST = ROOT / "reports" / "resident_display" / "d4"
AUDIT = ROOT / "outputs" / "resident_display" / "d4"


def protected(cases, five, six):
    """Reproduce only the authorized prior checks. No reconstruction of an omitted D1 result."""
    packets = list(bounds.classify(cases, five, six, *bounds.prior(cases, five, six)))
    coverage = bounds.coverage(packets, cases)
    duration = bounds.duration_bands(packets, cases, five, six)
    files = certificate.serialize(*certificate.accepted(coverage, duration))
    require(d1.digest(files) == proof.PRIOR_DIGEST, "D2 checks differ")
    return packets


def serialize(band, feasible):
    """A single registered band or the same withholding outcome for every unresolved case."""
    if band is None:
        data = {"status": "withheld"}
    else:
        require(proof.valid_band(band) and band in feasible
                and proof.certified(*proof.public_bands(), band), "Uncertified output")
        data = {"status": "bounded", "lower_pp": band.lo, "upper_pp": band.hi}
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def validate(raw, feasible):
    """Check value types, field names, duplicate keys, certificate and canonical encoding."""
    row = json.loads(raw)
    require(type(row) is dict and row.get("status") in {"bounded", "withheld"}, "Unknown D4 field")
    band = None if row["status"] == "withheld" else bounds.Range(row["lower_pp"], row["upper_pp"])
    require(raw == serialize(band, feasible), "Unrecognized D4 output")


def _write_once(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _receipt(stage, revision, payload=None):
    require(stage in ("started", "completed") and (stage == "completed") == (payload is not None), "Unexpected stage")
    head, code = revision
    record = dict(study="D4", stage=stage, plan=source.PLAN, research=source.BASE, integration=source.TARGET,
                  implementation=head, code_sha256=code, d2_sha256=proof.PRIOR_DIGEST,
                  input_sha256=replay.source.TABLE_SHA, protected_cache_sha256=replay.CACHE_SHA,
                  recorded_utc=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if payload is not None:
        record["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    _write_once(AUDIT / (stage + ".json"), (json.dumps(record, sort_keys=True) + "\n").encode("ascii"))


def _admissible():
    for path in (DEST, AUDIT):
        require(not os.path.lexists(path) and path.resolve().is_relative_to(ROOT.resolve())
                and not path.parent.is_symlink() and not path.parent.parent.is_symlink(),
                "Existing attempt or unsafe destination")
    require(DEST.parent.is_dir(), "D2 release location unavailable")


def _measurement(old, target, feasible):
    # The same calls as D1 inputs(), retaining the validated projection in
    # memory so no second scan or auxiliary source is necessary.
    frame = replay.source.load_development()
    view = replay.prepare(frame)
    replay._check_cohorts(view, replay.populations(view))
    cases = replay.cohort(frame, view)
    incumbent = replay._read_cache(view)["incumbent"]
    five = replay.render(old, cases, incumbent)
    six = replay.render(old, cases, incumbent, mechanical=True)
    del incumbent
    packets = protected(cases, five, six)
    guard = measurement.ServiceGuard(frame, view, cases, target)
    return measurement.assess(cases, five, six, packets, guard, feasible)


def execute(ui, target, feasible):
    _admissible()
    revision = source.revision()
    old = source.previous(ui, target)
    AUDIT.mkdir(parents=True, exist_ok=False)
    _receipt("started", revision)
    band = _measurement(old, target, feasible)
    raw = serialize(band, feasible)
    validate(raw, feasible)
    require(source.revision() == revision, "Implementation changed")
    source.previous(ui, source.check_sources())
    DEST.mkdir(exist_ok=False)
    path = DEST / "coverage.json"
    _write_once(path, raw)
    require(path.read_bytes() == raw, "D4 output changed")
    _receipt("completed", revision, raw)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args and (len(args) != 3 or args[:2] != ["--development", "--ui-repo"] or not args[2]):
        print("Use the source-only preflight or the separately reviewed D4 command.")
        return 2
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            if args:
                _admissible()
            target = source.check_sources()
            feasible = proof.preflight()
            if not args:
                print("D4 frozen source and public constraints verified. No historical inputs opened.")
                return 0
            execute(Path(args[2]), target, feasible)
            print("D4 attempt completed. Review the single classified output privately.")
            return 0
    except (Exception, SystemExit, KeyboardInterrupt):
        print("D4 withheld. No details are available.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
