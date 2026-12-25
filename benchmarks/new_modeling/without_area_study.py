"""M8. Guarded historical entry point, only after synthetic verification and review.

    python -B -m benchmarks.new_modeling.without_area_study --development
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__":
    # This process only. Keep the same LightGBM budget as the verified M5 fits.
    os.environ["OMP_THREAD_LIMIT"] = "10"
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import lightgbm
import numpy as np
import pandas as pd

from benchmarks.new_modeling import area_mixture_study as prior, common, maturity as stats, maturity_data as data
from benchmarks.new_modeling import optional_area as m5, without_area as model, without_area_measure as measure
from benchmarks.new_modeling.maturity_replay import prepare, require
from benchmarks.request_signals import common as output, report_fields as rule
from benchmarks.request_signals.report_fields import KEY, OTHER, SETTING, Table

NAME = "without_area"
PLAN_FILE = "docs/product/without_area_plan.md"
MODULES = ("without_area.py", "without_area_measure.py", "without_area_study.py")
TABLES = {**measure.TABLES, "provenance": Table({
    "plan": KEY, "implementation": KEY, "source": KEY, "input": KEY, "snapshot": KEY,
    "seed": SETTING, "draws": SETTING, "tree_seed": SETTING, "threads": SETTING, "rounds": SETTING,
    "fits": SETTING, "minutes": SETTING, "started_utc": OTHER, "fit_seconds": OTHER, "elapsed_seconds": OTHER,
    "numpy": OTHER, "lightgbm": OTHER, "pandas": OTHER, "python": OTHER,
})}


def identity():
    # The inherited chain includes the M1 projection, M3 tree assembly, M5
    # comparator, M7 reference checks and the reporting and scoring functions.
    digest = hashlib.sha256(prior.identity().encode("ascii"))
    for name in (PLAN_FILE, *("benchmarks/new_modeling/" + p for p in MODULES)):
        source = data.ROOT / name
        require(not source.is_symlink() and source.resolve().is_relative_to(data.ROOT.resolve()), "Untrusted source")
        digest.update(name.encode("ascii") + b"\0" + source.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def revision():
    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", "--no-replace-objects", "-C", str(data.ROOT), *args],
                              capture_output=True, check=True, timeout=20, text=True).stdout.strip()

    head = git("rev-parse", "HEAD")
    require(re.fullmatch("[a-f0-9]{40}", head) and head != model.PLAN
            and git("branch", "--show-current") == "research/new-modeling" and not git("status", "--porcelain"),
            "M8 requires a separate, clean implementation revision on the research branch")
    git("merge-base", "--is-ancestor", model.PLAN, head)
    require(git("rev-parse", model.PLAN + ":" + PLAN_FILE) == git("rev-parse", head + ":" + PLAN_FILE),
            "M8 plan changed")
    for name in MODULES:
        git("cat-file", "-e", head + ":benchmarks/new_modeling/" + name)
    return head


def provenance(head, start, elapsed, fitting):
    return pd.DataFrame([dict(
        plan=model.PLAN, implementation=head, source=identity(), input=data.TABLE_SHA, snapshot=data.SNAPSHOT,
        seed=stats.SEED, draws=stats.DRAWS, tree_seed=model.SEED, threads=model.THREADS, rounds=model.ROUNDS,
        fits=model.FITS, minutes=m5.STEP, started_utc=start, fit_seconds=round(fitting, 3),
        elapsed_seconds=round(elapsed, 3), numpy=np.__version__, lightgbm=lightgbm.__version__,
        pandas=pd.__version__, python=platform.python_version())])


def validate(tables):
    require(set(tables) == set(TABLES), "Unexpected M8 output")
    measure.validate({key: tables[key] for key in measure.TABLES})
    frame = tables["provenance"]
    require(len(frame) == 1 and frame.columns.is_unique and set(frame) == set(TABLES["provenance"].fields)
            and not frame.isna().any().any(), "Invalid provenance fields")
    r = frame.iloc[0]
    start = datetime.strptime(r.started_utc, prior.CLOCK).strftime(prior.CLOCK)
    require(re.fullmatch("[a-f0-9]{40}", r.implementation) and r.implementation != model.PLAN
            and 0 < r.fit_seconds <= r.elapsed_seconds < 86400
            and frame.equals(provenance(r.implementation, start, r.elapsed_seconds, r.fit_seconds))
            and not rule.check("provenance", frame, TABLES), "Unverified source or computation")


def _stamp():
    return datetime.now(timezone.utc).strftime(prior.CLOCK)


def receipt(directory, stage, start, head, source):
    require(stage in ("started", "controls_verified", "completed"), "Unrecognized receipt stage")
    record = dict(study="M8", stage=stage, start_utc=start, recorded_utc=_stamp(), plan=model.PLAN,
                  implementation=head, input=data.TABLE_SHA, source=source)
    with (directory / (stage + ".json")).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())


def destinations():
    folder = data.ROOT / "reports" / NAME
    audit = data.ROOT / "outputs" / NAME
    require(not folder.exists() and not audit.exists() and
            all(not p.is_symlink() and p.resolve().is_relative_to(data.ROOT.resolve())
                for p in (folder, audit, folder.parent, audit.parent)), "M8 attempt or unsafe destination found")
    return folder, audit


def _publish(folder, tables):
    validate(tables)
    with tempfile.TemporaryDirectory(prefix=".m8-", dir=folder.parent) as scratch:
        staged = Path(scratch) / NAME
        for key, frame in tables.items():
            output.write(frame.round(9), staged, key, spec=TABLES[key])
        written = {key: pd.read_csv(staged / f"{key}.csv") for key in TABLES}
        validate(written)
        require(not folder.exists() and not folder.is_symlink(), "M8 output already exists")
        staged.rename(folder)


def run():
    folder, audit = destinations()
    head, source = revision(), identity()
    start, clock = _stamp(), time.perf_counter()
    audit.mkdir(parents=True, exist_ok=False)
    receipt(audit, "started", start, head, source)
    stats._verify_configuration()
    require((model.THREADS, model.ROUNDS, model.SEED, model.FITS, m5.STEP, stats.DRAWS, stats.SEED)
            == (10, 400, 42, 16, 5, 4000, 20261224), "Changed M8 settings")
    fixed = prior.reference()
    cases = data.load_development()
    stats.pilot(cases)
    query = m5.five_minutes(cases)
    view = prepare(cases)
    masks = stats.populations(view)
    stats._check_cohorts(view, masks)
    simple = model.controls(cases, query, view)
    prior.verify(view, masks, simple[model.SCHEDULED], fixed)
    receipt(audit, "controls_verified", start, head, source)
    common.say("M8 pilot and scheduled counting controls verified. Starting paired fits.")
    estimates, fitting = model.refit(cases, query, view, simple)
    panels = {s: {**simple[s], **estimates[s]} for s in model.SCHEDULES}
    prior.verify(view, masks, panels[model.SCHEDULED], fixed, refitted=True)
    tables = measure.evaluate(view, masks, panels)
    tables["provenance"] = provenance(head, start, time.perf_counter() - clock, fitting)
    require(revision() == head and identity() == source, "M8 source changed during execution")
    _publish(folder, tables)
    receipt(audit, "completed", start, head, source)
    common.say("M8 completed with verified aggregate tables only.")


def main(argv=None):
    if list(sys.argv[1:] if argv is None else argv) != ["--development"]:
        print("M8 requires the explicit development flag and no other arguments.")
        return 2
    try:
        run()
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        frame = error.__traceback__
        while frame.tb_next and Path(frame.tb_next.tb_frame.f_code.co_filename).name in MODULES:
            frame = frame.tb_next
        common.say(f"M8 stopped at {frame.tb_lineno}. Details withheld. Review before any further action.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
