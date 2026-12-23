"""The same new information, given to the complicated model.

``operations.py`` adds each piece of information to a counting curve, the
simplest model there is. This script gives the same pieces to the released
model's trees, refitted with the release settings (both systems, 400
rounds, the same seed), so that two questions can be kept apart:

    what is the information worth?        trees with it against the stored trees without it
    what is the bigger model worth?       trees with it against the counting curve with it

Variants (each is the release's 51 inputs plus the columns named)
-----------------------------------------------------------------
place_channel       inside an open space or not; filed in the app or by phone
pace_city_file      how busy and quick the service was, as the City's daily file would show it
                    (the 08:30 cutoff the product already uses)
pace_live           the same numbers as a live feed would show them, 15 minutes before filing.
                    Not available to the product today. It measures what a live feed could add.
all_city_file       place, channel and the City-file pace together
unit_state          the state of the usual team and the usual department of the service, as known at the
                    same 08:30 cutoff: the product's own 11 state numbers at two more levels, and two
                    ratios (``department_state.py``). This is the comparison with the 39 system-state
                    inputs the release already has: the same kind of number, at the level where work is
                    shared out.
everything          place, channel, the City-file pace and the unit state together: every operational
                    input of this research that the product could have with the daily file

Legacy rows have none of the new columns and carry missing values there, which the trees handle.

Forecasts go to outputs/request_signals/tree_challenger/ (outside Git) and are reused on a rerun.
Tables in reports/request_signals/tree_challenger/:

scores.csv         every variant against the stored trees, and every blend against the released blend
by_service.csv     the same for each service with 500 or more supportable requests
two_by_two.csv     simple and complicated, without and with the new information, on the same requests

Run:  python benchmarks/request_signals/tree_challenger.py [--threads 12]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import fold_data, make_folds
from b311.models import HazardGBM
from b311.pooled import LEGACY_FLAG, legacy_training_rows, prepare_legacy
from benchmarks.request_signals import common, department_state, pace, place
from benchmarks.request_signals.baselines import current_mix_weights, supportable_status
from benchmarks.request_signals.common import REFERENCE, RELEASED, SLOT_CURVE, TREES
from benchmarks.request_signals.counting import Level, Replay, brier_at, primary_loss, stack

FOLDER = common.REPORTS / "tree_challenger"
OUT = common.OUTPUTS / "tree_challenger"
PLACE = ["in_open_space", "filed_in_app"]
PACE = ["pace_4h", "pace_8h", "pace_1d", "arrivals_ratio", "cleared_ratio", "open_recent", "arrivals_24h", "closures_24h"]
VARIANTS = {
    "place_channel": PLACE,
    "pace_city_file": [f"city_{c}" for c in PACE],
    "pace_live": [f"live_{c}" for c in PACE],
    "all_city_file": PLACE + [f"city_{c}" for c in PACE],
    "unit_state": list(department_state.NEW_COLUMNS),
    "everything": PLACE + [f"city_{c}" for c in PACE] + list(department_state.NEW_COLUMNS),
}
QUESTIONS = (("primary", None), ("8 hours", 8 / 24), ("1 day", 1.0), ("7 days", 7.0), ("30 days", 30.0))


def new_columns(prep) -> pd.DataFrame:
    """The new inputs for every new-system development case, each from what was known when the case was filed."""
    cases = prep.cases
    everyone = np.arange(len(cases))
    labels = place.load_labels(cases["case_id"])
    out = pd.DataFrame({
        "in_open_space": np.where(labels["has_point"].fillna(False).to_numpy(dtype=bool), labels["in_open_space"].fillna(False).to_numpy(dtype=float), np.nan),
        "filed_in_app": (cases["channel_raw"].astype(str) == "BOS311").to_numpy(dtype=float),
    })
    city = pace.pace_features(prep, everyone, pace.known_at_city_file(prep, everyone))
    live = pace.pace_features(prep, everyone, pace.known_at_live(prep, everyone, 15.0))
    for column in PACE:
        out[f"city_{column}"] = city[column].to_numpy()
        out[f"live_{column}"] = live[column].to_numpy()
    units = department_state.new_inputs(prep)
    for column in department_state.NEW_COLUMNS:
        out[column] = units[column].to_numpy()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=400, help="400 is the release setting; fewer is for a trial run only")
    parser.add_argument("--only", nargs="*", help="fit only these variants")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    trial = args.rounds != 400
    out_dir = OUT.with_name(OUT.name + "_trial") if trial else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = common.load_development(log=lambda m: print(m, flush=True))
    prep = common.load_new_system(dev, log=lambda m: None)
    release_columns = list(prep.features.columns)
    extra = new_columns(prep)
    prep.features = pd.concat([prep.features.reset_index(drop=True), extra], axis=1)
    folds = make_folds()

    history = None
    fitted, reused = {}, []
    for name, columns in VARIANTS.items():
        if args.only and name not in args.only:
            continue
        path = out_dir / f"{name}.parquet"
        if path.exists():
            fitted[name] = pd.read_parquet(path)
            reused.append(name)
            continue
        if history is None:
            history = prepare_legacy(dev, prep.cases, FINAL_HOLDOUT_START)
            common.assert_development_only(history.cases, "the legacy table")
        use = release_columns + columns
        pieces = []
        for fold in folds:
            t = time.time()
            train_x, train_y, test_index = fold_data(prep, fold)
            legacy_x, legacy_y = legacy_training_rows(history, fold.train_cutoff)
            legacy_x = legacy_x.assign(**{c: np.nan for c in columns})                    # the legacy system has none of the new columns
            both_x = pd.concat([train_x[use].assign(**{LEGACY_FLAG: 0.0}), legacy_x[use + [LEGACY_FLAG]]], ignore_index=True)
            both_y = pd.concat([train_y, legacy_y], ignore_index=True)
            model = HazardGBM(n_rounds=args.rounds, seed=42, params={"num_threads": args.threads}).fit(both_x, both_y)
            test_x = prep.features.iloc[test_index][use].reset_index(drop=True).assign(**{LEGACY_FLAG: 0.0})
            cif = model.predict_cif(test_x)
            gain = model.importance()
            share = float(gain.reindex(columns).fillna(0.0).sum() / gain.sum())
            pieces.append(pd.DataFrame({"row": test_index, "fold": fold.name, "cif": list(cif.astype("float32")), "share_of_gain_from_new_inputs": share}))
            print(f"  {fold.name}  {name:16s} {len(use) + 1} inputs  train {len(both_x):>7,}  new inputs carry {share:.1%} of what the trees learn  {time.time() - t:5.1f}s", flush=True)
        fitted[name] = pd.concat(pieces, ignore_index=True)
        fitted[name].to_parquet(path, index=False)
    del dev

    stored = common.stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    service = cases["service_raw"].astype("object").fillna("unknown").iloc[rows].to_numpy()
    supportable = supportable_status(prep)[rows] == "supported"
    slot = stack(stored[SLOT_CURVE])
    curves = {"stored trees": stack(stored[TREES]), "released blend": stack(stored[RELEASED])}
    for name, table in fitted.items():
        curves[f"trees, {name}"] = np.vstack(table.set_index("row").loc[rows, "cif"].to_numpy()).astype("float64")
        curves[f"blend, {name}"] = (curves[f"trees, {name}"] + slot) / 2.0

    # the simple side of the two-by-two: the locked counting curves, without and with place and channel
    replay = Replay(prep, rows)
    kind, part, hood = replay.day_kind_level(), replay.part_of_day_level(), replay.column_level("neighborhood", cases["neighborhood"])
    labels = place.load_labels(cases["case_id"])
    has_point = labels["has_point"].fillna(False).to_numpy(dtype=bool); inside = labels["in_open_space"].fillna(False).to_numpy(dtype=bool)
    place_level = Level("place", np.where(~has_point, 2, np.where(inside, 1, 0)).astype("int64"), 3)
    channel_level = replay.column_level("channel", cases["channel_raw"])
    simple = {
        "counting, without": {"long": replay.nested([], recent_half_life=28.0, recent_strength=200.0), "short": replay.nested([kind, part, hood])},
        "counting, place_channel": {"long": replay.nested([place_level, channel_level], recent_half_life=28.0, recent_strength=200.0),
                                    "short": replay.nested([place_level, channel_level, kind, part])},
    }

    def loss_of(name: str, horizon) -> np.ndarray:
        if name in simple:
            if horizon is None:
                return primary_loss(simple[name]["long"], prep, rows)
            return brier_at(simple[name]["short" if horizon < 1 else "long"], prep, rows, horizon)
        return primary_loss(curves[name], prep, rows) if horizon is None else brier_at(curves[name], prep, rows, horizon)

    score_rows, service_rows, grid = [], [], []
    for label, horizon in QUESTIONS:
        known = ~np.isnan(loss_of("stored trees", horizon)) & supportable
        weights, _ = current_mix_weights(service, opened, supportable, known)
        populations = (("supportable", known, np.ones(len(rows))), ("current mix", known & (weights > 0), weights))
        for name in curves:
            if name in ("stored trees", "released blend"):
                continue
            against = "stored trees" if name.startswith("trees") else "released blend"
            la, lb = loss_of(name, horizon), loss_of(against, horizon)
            for population, mask, w in populations:
                out = common.paired_weighted(la[mask], lb[mask], w[mask], opened[mask])
                score_rows.append({"model": name, "against": against, "question": label, "population": population, "requests": int(mask.sum()),
                                   "score": float(np.average(la[mask], weights=w[mask])), "against_score": out["reference"],
                                   "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
            if label in ("primary", "8 hours"):
                for svc, count in pd.Series(service[known]).value_counts().items():
                    if count < 500:
                        continue
                    m = known & (service == svc)
                    out = common.paired_weighted(la[m], lb[m], np.ones(int(m.sum())), opened[m])
                    service_rows.append({"model": name, "against": against, "question": label, "service": svc, "requests": int(count),
                                         "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
        if "trees, place_channel" in curves:
            base = loss_of("counting, without", horizon)
            for population, mask, w in populations:
                for name in ("counting, without", "counting, place_channel", "stored trees", "trees, place_channel", "released blend", "blend, place_channel"):
                    la = loss_of(name, horizon)
                    out = common.paired_weighted(la[mask], base[mask], w[mask], opened[mask])
                    grid.append({"question": label, "population": population, "model": name, "score": float(np.average(la[mask], weights=w[mask])),
                                 "vs_counting_without_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
    scores = pd.DataFrame(score_rows); by_service = pd.DataFrame(service_rows); grid = pd.DataFrame(grid)
    folder = FOLDER.with_name(FOLDER.name + "_trial") if trial else FOLDER
    common.write(scores, folder, "scores"); common.write(by_service, folder, "by_service"); common.write(grid, folder, "two_by_two")
    print(scores.round(3).to_string(index=False), flush=True)
    print(grid.round(3).to_string(index=False), flush=True)
    if len(by_service):
        for name in sorted(by_service["model"].unique()):
            if not name.startswith("trees"):
                continue
            view = by_service[by_service["model"] == name].pivot(index="service", columns="question", values="difference_pct")
            print(f"\n{name}: % against the stored trees, by service"); print(view.sort_values("primary").round(2).to_string(), flush=True)
    if not trial:
        gain = {name: float(table["share_of_gain_from_new_inputs"].mean()) for name, table in fitted.items()}
        best = scores[(scores["question"] == "primary") & (scores["population"] == "current mix")].set_index("model")["difference_pct"].to_dict()
        # A rerun scores forecasts that an earlier run fitted and stored. The ledger says so, because the commit it names is then the
        # commit of the scoring, not of the fitting.
        common.record_run("tree_challenger", prep.snapshot, {"variants": {k: v for k, v in VARIANTS.items() if k in fitted}, "rounds": args.rounds, "seed": 42,
                                                             "forecasts_reused_from_an_earlier_run": reused},
                          {"primary_current_mix_pct": best, "share_of_gain_from_new_inputs": gain}, time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
