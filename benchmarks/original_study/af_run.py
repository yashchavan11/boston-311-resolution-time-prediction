"""Controlled ablations A to E of the original study (F is in af_population.py).

Every run uses the study's model and settings (CatBoost, MAE loss on log
days, scripts/09 Experiment 1), its 99 published inputs, and three random
seeds. All runs are scored on exactly the same test cases: those present
in the test set of all three inputs.

A     original implementation, original timestamps (the published setup)
B     corrected timestamps only

One leakage path corrected at a time, everything else as published:
C1o   target encoding, out of fold        C1t  rebuilt in time order      C1tf  same, frozen at the training date
C2o   historical aggregates, out of fold  C2t  rebuilt in time order      C2tf  same, frozen
C3    department velocity from closures before the opening day
C4    backlog at the moment of opening, all cases       C4w  same, cases opened in the last 90 days only
C5    workload counts from all arrivals
C6    temporal validation: training labels must be known by the training date
C34   C3 and C4 together (the single corrections do not add up; this pair shows why)

C     all leakage paths corrected, with the smallest change that removes each leak
      (C1o + C2o + C3 + C4 + C5 + C6)
Cw    C with the 90-day backlog
Ct    C with the category statistics rebuilt in strict time order (C1t + C2t)     Ctf  same, frozen
D     C with corrected timestamps                                                Dt   Ct with corrected timestamps
E0    original implementation on the City's re-issued files
E0x   the same with the 102 inputs the study's code would pick on those files (three
      district columns are numeric there and its rule takes every numeric column)
E     C on the re-issued files                                                   Et   Ct on the re-issued files

"Out of fold" removes a training row's own outcome from its own feature and
changes nothing else. "In time order" also makes every statistic use only
cases closed before the row's opening month. See corrected.py.

Requires af_build.py for the three inputs.
Run:  python benchmarks/original_study/af_run.py
"""
import json
import time

import numpy as np
import pandas as pd

from af_common import (
    AF, FROZEN, MINIMAL, REPORT, SEEDS, TIME_ORDER, assemble, check_reproduction, fit_predict, load_build, metrics, study_features,
)
from b311.stats import paired_block_bootstrap, week_blocks
from src.utils import detect_catboost_device

# (code, description, input, {group: flavour}, labels cut off at the training date)
PLAN = [
    ("A", "original implementation, original timestamps", "march", {}, False),
    ("C1o", "target encoding: out of fold", "march", {"target_enc": "oof"}, False),
    ("C1t", "target encoding: rebuilt in time order", "march", {"target_enc": "asof"}, False),
    ("C1tf", "target encoding: time order, frozen at the training date", "march", {"target_enc": "asof_frozen"}, False),
    ("C2o", "historical aggregates: out of fold", "march", {"history": "oof"}, False),
    ("C2t", "historical aggregates: rebuilt in time order", "march", {"history": "asof"}, False),
    ("C2tf", "historical aggregates: time order, frozen", "march", {"history": "asof_frozen"}, False),
    ("C3", "department velocity: closures before the opening day", "march", {"velocity": "asof"}, False),
    ("C4", "backlog: open at the moment of opening, all cases", "march", {"backlog": "asof"}, False),
    ("C4w", "backlog: same, cases opened in the last 90 days", "march", {"backlog": "asof90"}, False),
    ("C5", "workload: all arrivals", "march", {"workload": "asof"}, False),
    ("C6", "temporal validation: labels known by the training date", "march", {}, True),
    ("C34", "velocity and backlog corrected together", "march", {"velocity": "asof", "backlog": "asof"}, False),
    ("C", "all leakage paths corrected (minimal corrections)", "march", MINIMAL, True),
    ("Cw", "C with the 90-day backlog", "march", {**MINIMAL, "backlog": "asof90"}, True),
    ("Ct", "C with category statistics in strict time order", "march", TIME_ORDER, True),
    ("Ctf", "Ct with statistics frozen at the training date", "march", FROZEN, True),
    ("B", "corrected timestamps only", "march_clockfix", {}, False),
    ("D", "corrected timestamps and all leakage paths", "march_clockfix", MINIMAL, True),
    ("Dt", "corrected timestamps, leakage paths, strict time order", "march_clockfix", TIME_ORDER, True),
    ("E0", "original implementation, re-issued files", "december", {}, False),
    ("E0x", "original implementation, re-issued files, the 102 inputs its own rule selects there", "december", {}, False),
    ("E", "corrected implementation, re-issued files", "december", MINIMAL, True),
    ("Et", "corrected implementation in strict time order, re-issued files", "december", TIME_ORDER, True),
]
EXTRA_COMPARISONS = [("C", "C6"), ("Cw", "C"), ("Ct", "C"), ("Ctf", "Ct"), ("C1t", "C1o"), ("C1tf", "C1t"), ("C2t", "C2o"), ("C2tf", "C2t"), ("C4w", "C4"), ("C34", "C3"), ("C34", "C4"),
                     ("D", "C"), ("D", "B"), ("Dt", "Ct"), ("E", "D"), ("E", "E0"), ("E0", "B"), ("E0x", "E0"), ("Et", "Dt"), ("Et", "E")]


def test_ids(name: str) -> pd.DataFrame:
    return pd.read_parquet(AF / name / "test.parquet", columns=["CASE_ENQUIRY_ID", "OPEN_DT", "resolution_days"])


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    REPORT.mkdir(parents=True, exist_ok=True)
    (AF / "predictions").mkdir(parents=True, exist_ok=True)
    device = detect_catboost_device()
    started = time.time()
    inputs = ("march", "march_clockfix", "december")
    tests = {name: test_ids(f"{name}__original").set_index("CASE_ENQUIRY_ID") for name in inputs}
    ids = {name: set(tests[name].index) for name in inputs}
    common = np.array(sorted(ids["march"] & ids["march_clockfix"] & ids["december"]))
    actual = tests["march_clockfix"].loc[common, "resolution_days"].to_numpy()
    blocks = week_blocks(tests["march_clockfix"].loc[common, "OPEN_DT"])
    features = study_features()
    print(f"device {device}; test cases: " + ", ".join(f"{n} {len(ids[n]):,}" for n in inputs) + f"; in all three {len(common):,}", flush=True)

    rows, errors, reproduction, own_features = [], {}, {}, {}
    loaded = {"name": None, "build": None}
    for code, what, source, spec, temporal in PLAN:
        if loaded["name"] != source:
            loaded["build"] = None                                  # free the previous input before loading the next
            loaded.update(name=source, build=load_build(f"{source}__original", features))
            reproduction[source] = check_reproduction(loaded["build"])
            own_features[source] = [c for c in loaded["build"]["own_features"] if c not in features]
            print(f"  {source}: re-implemented category statistics match the study's to within {max(reproduction[source].values()):.1e}; "
                  f"inputs the study's code would add on this file: {own_features[source] or 'none'}", flush=True)
        frames = assemble(loaded["build"], spec, temporal)
        inputs_used = features
        if code == "E0x":
            inputs_used = loaded["build"]["own_features"]
            as_numbers = [c for c in inputs_used if not pd.api.types.is_numeric_dtype(frames["train"][c])]
            frames = {part: frame.assign(**{c: pd.to_numeric(frame[c], errors="coerce") for c in as_numbers}) for part, frame in frames.items()}
        per_seed = []
        for seed in SEEDS:
            t0 = time.time()
            pred, n_train, best = fit_predict(frames, inputs_used, seed, device, temporal)
            pred.rename("pred_days").rename_axis("CASE_ENQUIRY_ID").reset_index().to_parquet(AF / "predictions" / f"{code}_{seed}.parquet", index=False)
            p = pred.loc[common].to_numpy()
            per_seed.append(np.abs(p - actual))
            row = {"run": code, "what": what, "input": source, "seed": seed, "inputs": len(inputs_used), "train_rows": n_train,
                   "test_cases_scored": int(len(common)), "best_iteration": best, **metrics(p, actual), "seconds": round(time.time() - t0, 1)}
            rows.append(row)
            print(f"  {code:5s} seed {seed}  MAE {row['mae_days']:.4f}  bias {row['bias_days']:+.3f}  train {n_train:,}  ({row['seconds']}s)  {what}", flush=True)
            if seed == SEEDS[0] and code in ("A", "B", "C", "D", "E0", "E0x", "E", "Et"):
                test = frames["test"].set_index("CASE_ENQUIRY_ID")
                own = metrics(pred.to_numpy(), test.loc[pred.index, "resolution_days"].to_numpy())
                rows.append({"run": f"{code}*", "what": f"{what}: scored on its own full test population", "input": source, "seed": seed,
                             "train_rows": n_train, "test_cases_scored": int(len(pred)), **own})
                added = ~pred.index.isin(common)
                if source == "december" and added.any():
                    extra = metrics(pred[added].to_numpy(), test.loc[pred.index[added], "resolution_days"].to_numpy())
                    rows.append({"run": f"{code}+", "what": f"{what}: only the test cases not in the common set", "input": source, "seed": seed,
                                 "train_rows": n_train, "test_cases_scored": int(added.sum()), **extra})
        errors[code] = np.mean(per_seed, axis=0)                     # a case's absolute error, averaged over the three seeds
        pd.DataFrame(rows).to_csv(REPORT / "af_runs.csv", index=False)       # progress survives an interruption
    runs = pd.DataFrame(rows)

    def compare(code: str, reference: str) -> dict:
        boot = paired_block_bootstrap(errors[code], errors[reference], blocks, n_resamples=2000, seed=1)
        return {"run": code, "reference": reference, "mae_difference_days": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                "relative_pct": 100 * boot["difference"] / float(errors[reference].mean()), "n_cases": boot["n_cases"], "n_week_blocks": boot["n_blocks"]}

    comp = pd.DataFrame([compare(code, "A") for code in errors if code != "A"] + [compare(code, ref) for code, ref in EXTRA_COMPARISONS])
    comp.to_csv(REPORT / "af_differences.csv", index=False)

    same = runs[~runs["run"].str.contains(r"[*+]")]
    summary = same.groupby(["run", "what"], sort=False).agg(mae_days=("mae_days", "mean"), seed_min=("mae_days", "min"), seed_max=("mae_days", "max"),
                                                            median_ae_days=("median_ae_days", "mean"), rmse_days=("rmse_days", "mean"), bias_days=("bias_days", "mean"),
                                                            within_1d_pct=("within_1d_pct", "mean"), within_7d_pct=("within_7d_pct", "mean"),
                                                            train_rows=("train_rows", "first"), test_cases_scored=("test_cases_scored", "first")).reset_index()
    summary.to_csv(REPORT / "af_summary.csv", index=False)
    print("\nSAME TEST CASES (mean of three seeds)")
    print(summary.round(4).to_string(index=False))
    print("\nPAIRED DIFFERENCES, 95% interval over calendar weeks; negative = lower error than the reference")
    print(comp.round(4).to_string(index=False))
    print("\nOWN POPULATIONS (seed 42)")
    print(runs[runs["run"].str.contains(r"[*+]")][["run", "what", "test_cases_scored", "mae_days", "median_ae_days", "bias_days"]].round(4).to_string(index=False))
    a = same[same["run"] == "A"]["mae_days"]
    (REPORT / "af_summary.json").write_text(json.dumps({
        "device": device, "seeds": list(SEEDS), "features": len(features), "common_test_cases": int(len(common)),
        "test_cases_by_input": {name: len(ids[name]) for name in inputs},
        "seed_range_days": {code: round(float(g["mae_days"].max() - g["mae_days"].min()), 4) for code, g in same.groupby("run", sort=False)},
        "published_setup_mae_on_common_cases": round(float(a.mean()), 4),
        "inputs_the_study_code_would_add": own_features,
        "reimplementation_max_abs_difference": reproduction, "seconds": round(time.time() - started, 1)}, indent=1), encoding="utf-8")
    print(f"\ntotal {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
