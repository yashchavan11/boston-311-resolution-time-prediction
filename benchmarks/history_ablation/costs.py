"""What each history window costs: data to handle, time and memory to train, time to forecast.

The fits of the comparison itself ran side by side on a PC shared with
other work, so their timings say more about that evening than about the
windows. This script measures each window again under controlled
conditions: one fit at a time, each in a process of its own (so that the
memory peak belongs to that fit alone), on the last and largest fold, and
it records how busy the machine was before every fit.

Two thread counts are measured: 16, a realistic training machine, and 4,
the "4-core machine" on which the evaluation plan allows a candidate 30
minutes of training.

Also measured, because a longer window has to be read before it can be
trained on: the size of the yearly files each window needs, and the time to
normalise them (clock, closure and schema checks included).

Forecasts are identical whatever the thread count (the fits are
deterministic), so nothing measured here changes a score.

Writes reports/history_ablation/costs_measured.csv and data_handling.csv.

Run:  python benchmarks/history_ablation/costs.py [--threads 16 4] [--skip-files]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from b311.adapters import adapt_legacy
from b311.config import DEVELOPMENT_SNAPSHOT
from b311.experiments import make_folds
from b311.snapshot import SnapshotStore
from benchmarks.history_ablation.study import OUTPUTS, REPORTS, data_root, machine_load

WINDOWS = ["new_only", "from_2023", "from_2020", "from_2015", "all_years", "all_reliable", "all_reliable_decay_2y", "older_as_priors"]
FIRST_YEAR = {"new_only": None, "from_2023": 2023, "from_2020": 2020, "from_2015": 2015, "all_years": 2011, "all_reliable": 2011,
              "all_reliable_decay_2y": 2011, "older_as_priors": 2011}
SLOW_ON_4_THREADS = ["from_2023", "all_years"]        # the reference and the largest window are enough for the training budget


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", nargs="+", type=int, default=[16, 4])
    parser.add_argument("--skip-files", action="store_true", help="do not re-time the normalisation of the yearly files")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    REPORTS.mkdir(parents=True, exist_ok=True)
    last = make_folds()[-1].name
    rows = []
    for threads in args.threads:
        tag = f"cost{threads}"
        shutil.rmtree(OUTPUTS / tag, ignore_errors=True)
        (OUTPUTS / f"costs_{tag}.jsonl").unlink(missing_ok=True)
        for window in (WINDOWS if threads >= 8 else SLOW_ON_4_THREADS):
            before = machine_load()
            started = time.time()
            subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("run_trees.py")), "--variant", window, "--folds", last, "--threads", str(threads), "--tag", tag],
                           check=True, capture_output=True, text=True)
            wall = time.time() - started
            record = json.loads((OUTPUTS / f"costs_{tag}.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            rows.append({"window": window, "threads": threads, "fold": last, "legacy_cases": record["legacy_cases"], "effective_legacy_cases": round(record["effective_legacy_cases"]),
                         "new_system_cases": record["new_system_cases"], "training_rows": record["training_rows"], "inputs": record["inputs"], "table_gb": round(record["table_gb"], 2),
                         "build_seconds": round(record["build_seconds"], 1), "train_seconds": round(record["train_seconds"], 1),
                         "train_minutes": round((record["build_seconds"] + record["train_seconds"]) / 60.0, 2), "whole_process_seconds": round(wall, 1),
                         "peak_memory_gb": round(record["process_peak_memory_gb"], 2), "model_megabytes": round(record["model_megabytes"], 2),
                         "forecast_ms_per_1000_requests": round(record["predict_ms_per_1000_requests"], 1),
                         "cpu_busy_pct_before": round(before["cpu_busy_pct"], 1), "free_memory_gb_before": round(before["free_memory_gb"], 1)})
            print(f"  {window:24s} {threads:>2} threads  train {rows[-1]['train_minutes']:5.2f} min  peak {rows[-1]['peak_memory_gb']:5.2f} GB  "
                  f"machine busy before {rows[-1]['cpu_busy_pct_before']:4.1f}%", flush=True)
            pd.DataFrame(rows).to_csv(REPORTS / "costs_measured.csv", index=False)
        shutil.rmtree(OUTPUTS / tag, ignore_errors=True)
    print(pd.DataFrame(rows).to_string(index=False))

    store = SnapshotStore(data_root() / "snapshots")
    manifest = store.load_manifest(DEVELOPMENT_SNAPSHOT)
    files = []
    for entry in manifest["resources"]:
        if entry["family"] != "legacy":
            continue
        seconds = float("nan")
        if not args.skip_files:
            started = time.time()
            adapt_legacy(store.blob_path(entry["sha256"]), entry["source_key"])
            seconds = time.time() - started
        files.append({"year": int(entry["year"]), "megabytes": round(entry["size_bytes"] / 1e6, 1), "rows": int(entry["row_count"]), "normalise_seconds": round(seconds, 1)})
        print(f"  legacy {files[-1]['year']}: {files[-1]['megabytes']:7.1f} MB  {files[-1]['rows']:>8,} rows  normalised in {seconds:5.1f}s", flush=True)
    files = pd.DataFrame(files).sort_values("year")
    handling = []
    for window, first in FIRST_YEAR.items():
        part = files[files["year"] >= first] if first is not None else files.iloc[0:0]
        handling.append({"window": window, "yearly_legacy_files": int(len(part)), "megabytes": round(float(part["megabytes"].sum()), 1), "rows_to_read": int(part["rows"].sum()),
                         "normalise_seconds": round(float(part["normalise_seconds"].sum()), 1)})
    handling = pd.DataFrame(handling)
    handling.to_csv(REPORTS / "data_handling.csv", index=False)
    print(handling.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
