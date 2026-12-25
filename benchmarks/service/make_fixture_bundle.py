"""Build a bundle from synthetic cases, for checking a container without any City data.

    python benchmarks/service/make_fixture_bundle.py fixture-bundle

The cases are invented (tests/worlds.py) and end today, so the service
treats the bundle as fresh. The recipe and the number of trees are the
ones the released model uses, so the service does the same amount of
work per answer as it does in production. The answers themselves mean
nothing.

The bundle is built under the release policy of the final evaluation, as
every real bundle is. The service refuses a bundle that shows more than
the evaluation allows, whatever data it was built from.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from b311 import holdout
from b311.release import build_bundle
from b311.training import fit_recipe
from tests.worlds import two_system_world


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--recipe", default="blend_slot_curve_joint_gbm")
    parser.add_argument("--rounds", type=int, default=400, help="boosting rounds, as in production")
    parser.add_argument("--work", type=Path, default=None, help="folder for the synthetic raw files (default: beside the bundle)")
    args = parser.parse_args(argv)

    started = time.time()
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None).floor("min")
    first_new_day = (now - pd.Timedelta(days=140)).normalize() + pd.Timedelta(hours=10)
    cases = two_system_world(args.work or args.out.parent / f"{args.out.name}-raw", new_start=str(first_new_day), new_days=140)
    model, info = fit_recipe(args.recipe, cases, now, n_rounds=args.rounds)
    manifest = build_bundle(cases, args.out, model_version="fixture-synthetic-data", trained=model, as_of_time=now,
                            provenance={"trained_as_of": info["trained_as_of"], "training": info, "example_history": True},
                            policy=holdout.release_policy(),
                            evaluation={"summary": "Synthetic data. This bundle exists to test the service and says nothing about Boston.", "tables": [], "known_limits": []})
    size = sum(p.stat().st_size for p in args.out.iterdir())
    print(json.dumps({"bundle": str(args.out), "recipe": manifest["recipe"], "data_cutoff": str(manifest["data_cutoff"]), "megabytes": round(size / 1e6, 2),
                      "new_system_cases": info["new_system_cases"], "legacy_cases": info["legacy_cases"], "seconds": round(time.time() - started, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
