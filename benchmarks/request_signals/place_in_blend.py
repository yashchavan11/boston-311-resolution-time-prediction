"""The place split inside the released design: does it help the model that is actually released?

The released blend is the average of a counting curve (service, then time slot) and trees. Here the
counting half gets one more split, placed first: inside an open space or not. The trees are the
stored ones, untouched. The result is compared with the released blend on the same development requests.

This is the smallest change to the released design that uses the new information, and it is test T2
of the protocol (docs/product/request_signals_protocol.md).

Table: reports/request_signals/place_in_blend/scores.csv

Run:  python benchmarks/request_signals/place_in_blend.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from benchmarks.request_signals import common, place
from benchmarks.request_signals.baselines import current_mix_weights, supportable_status
from benchmarks.request_signals.common import REFERENCE, RELEASED, SLOT_CURVE, TREES
from benchmarks.request_signals.counting import Level, Replay, brier_at, primary_loss, stack

FOLDER = common.REPORTS / "place_in_blend"


def main() -> int:
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    stored = common.stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    service = cases["service_raw"].astype("object").fillna("unknown").iloc[rows].to_numpy()
    status = common.request_status(prep)[rows]
    supportable = supportable_status(prep)[rows] == "supported"
    labels = place.load_labels(cases["case_id"])
    has_point = labels["has_point"].fillna(False).to_numpy(dtype=bool); inside = labels["in_open_space"].fillna(False).to_numpy(dtype=bool)
    replay = Replay(prep, rows)
    where = Level("place", np.where(~has_point, 2, np.where(inside, 1, 0)).astype("int64"), 3)
    slot = replay.slot_level()
    trees, blend = stack(stored[TREES]), stack(stored[RELEASED])
    assert np.abs((replay.nested([slot]) + trees) / 2 - blend).max() < 1e-6            # the released blend, rebuilt
    variants = {"place, then time slot (the protocol's challenger)": replay.nested([where, slot]), "time slot, then place": replay.nested([slot, where])}
    out = []
    for name, counting in variants.items():
        challenger = (counting + trees) / 2.0
        for label, h in (("primary", None), ("8 hours", 8 / 24), ("1 day", 1.0), ("7 days", 7.0), ("30 days", 30.0)):
            la = primary_loss(challenger, prep, rows) if h is None else brier_at(challenger, prep, rows, h)
            lb = primary_loss(blend, prep, rows) if h is None else brier_at(blend, prep, rows, h)
            known = ~np.isnan(lb)
            weights, _ = current_mix_weights(service, opened, supportable, known & supportable)
            for population, mask, w in (("answered", known & (status == "supported"), np.ones(len(rows))), ("supportable", known & supportable, np.ones(len(rows))),
                                        ("current mix", known & supportable & (weights > 0), weights)):
                r = common.paired_weighted(la[mask], lb[mask], w[mask], opened[mask])
                out.append({"counting_half": name, "question": label, "population": population, "requests": int(mask.sum()), "released_blend": r["reference"],
                            "difference_pct": r["difference_pct"], "ci_low_pct": r["ci_low_pct"], "ci_high_pct": r["ci_high_pct"]})
    table = pd.DataFrame(out)
    common.write(table, FOLDER, "scores")
    pd.set_option("display.width", 220)
    print(table.round(4).to_string(index=False))
    head = table[(table["question"] == "primary") & (table["counting_half"].str.startswith("place"))].set_index("population")["difference_pct"].to_dict()
    common.record_run("place_in_blend", prep.snapshot, {"variants": list(variants)}, {"primary_pct_against_released_blend": head}, time.time() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
