"""Rehearse the whole prospective evaluation on development requests, through the very steps the real run takes.

    python benchmarks/request_signals/prospective/rehearse.py

The one run of the protocol happens on or after 2 March 2027, on requests that do not exist yet, with nobody
watching it. This script runs the same steps now (``run.py``, in the mode "rehearsal"), on requests that are
allowed to be looked at, so that a mistake in the code shows before it can cost the run.

What stands in for what
-----------------------
the window            six whole weeks of development, 28 September to 8 November 2026, scored on a table cut at
                      the start of the reserved period. Every 7-day answer is known.
the store             the local folder of daily copies. It holds the copies of 22 and 23 December and none of the
                      window, so the rehearsal reports no same-day copy, and T7 comes out as not valid. That is the
                      rule of the protocol doing its work.
the legacy files      the development snapshot's own files, linked into a folder. Nothing is downloaded.
the released trees    the released recipe fitted five weeks before the window, as the real ones were fitted five
                      weeks before theirs
the refitted trees    the same recipe fitted at the start of the window
the operational trees the refit rows with ten more inputs

Its numbers are not results of the protocol. They are on development requests, several choices of this research
were made on these same requests, and six weeks is not eight. Tables go to
reports/request_signals/prospective_rehearsal/. The run-once log of the rehearsal and its work folder are private.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from b311.config import DEVELOPMENT_SNAPSHOT
from b311.snapshot import SnapshotStore
from benchmarks.request_signals import common
from benchmarks.request_signals.prospective import data, recipes, run

FOLDER = common.REPORTS / "prospective_rehearsal"
PRIVATE = common.OUTPUTS / "prospective_rehearsal"
LAYER = common.OUTPUTS / "layers" / "open_space.geojson"


def legacy_folder() -> Path:
    """The development snapshot's legacy files under the names the steps expect. Links, so nothing is copied or fetched."""
    store = SnapshotStore(common.data_root() / "snapshots")
    folder = common.OUTPUTS / "prospective_inputs" / "legacy"
    folder.mkdir(parents=True, exist_ok=True)
    for entry in store.load_manifest(DEVELOPMENT_SNAPSHOT)["resources"]:
        if entry["family"] == "legacy" and int(entry["source_key"].split("_")[1]) in data.LEGACY_YEARS:
            target = folder / f"{entry['source_key']}.csv"
            if not target.exists():
                try:
                    os.link(store.blob_path(entry["sha256"]), target)
                except OSError:
                    shutil.copyfile(store.blob_path(entry["sha256"]), target)
    return folder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--store", type=Path, default=common.data_root() / "prospective", help="the folder of daily copies")
    parser.add_argument("--threads", type=int, default=2, help="threads for the trees. The private runner has two")
    parser.add_argument("--rounds", type=int, default=recipes.ROUNDS, help="400 is the release setting. Fewer is for a quick check of the code and writes nothing under reports/")
    args = parser.parse_args(argv)
    trial = args.rounds != recipes.ROUNDS
    started = time.time()
    private = PRIVATE.with_name(PRIVATE.name + "_trial") if trial else PRIVATE
    out = private / "out" if trial else FOLDER
    for folder in (out, private / "work"):
        if folder.exists():
            shutil.rmtree(folder)
    code = run.main(["all", "--mode", "rehearsal", "--store", str(args.store), "--legacy", str(legacy_folder()), "--layer", str(LAYER), "--work", str(private / "work"),
                     "--out", str(out), "--rounds", str(args.rounds), "--threads", str(args.threads)])
    if code:
        return code
    private.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out / "evaluation_log.jsonl"), str(private / f"evaluation_log_{time.strftime('%Y%m%dT%H%M%S')}.jsonl"))       # the rehearsal's log is kept privately
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    facts = json.loads((private / "work" / "facts.json").read_text(encoding="utf-8"))
    cost = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((private / "work" / "cost").glob("*.json"))}
    if not trial:
        common.record_run("prospective_rehearsal", {"final_copy": facts["final_copy"]["file"], "final_copy_sha256": facts["final_copy"]["sha256"],
                                                    "earliest_copy": facts["earliest_copy"]["file"], "final_table_fingerprint": facts["final_table_fingerprint"]},
                          {"window": facts["window"], "rounds": args.rounds, "threads": args.threads, "mode": "rehearsal"},
                          {"tests_passed": summary["tests_passed"], "thresholds": summary["thresholds"], "t7_valid": summary["validity"]["t7_valid"],
                           "requests_in_the_window": summary["requests_in_the_window"], "tolerances_hold": summary["tolerances_hold"],
                           "most_memory_held_mb": max(c["peak_memory_mb"] for c in cost.values()), "seconds_in_the_steps": round(sum(c["seconds"] for c in cost.values()), 0)},
                          time.time() - started)
    print(f"rehearsal finished in {time.time() - started:.0f} s: tests passed {summary['tests_passed']}, T7 valid {summary['validity']['t7_valid']}")   # safe: names of tests and a timing
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
