"""Why do the same test cases score differently on the City's re-issued files?

Runs B and E0 use the same code and are scored on the same cases. Only the
input files differ: the March 2026 files with the clock corrected, and the
files the City re-issued in September 2026. This script compares, for the
test cases present in both, every one of the 99 model inputs as the study's
unmodified code computes it from each input, and the training sets.

Writes reports/original_study/af_reissue_input_changes.csv.
Run:  python benchmarks/original_study/af_reissue_diff.py
"""
import json

import numpy as np
import pandas as pd

from af_common import AF, REPORT, load_build, study_features

GROUP_OF = {"velocity": "velocity", "open_cases": "backlog", "backlog": "backlog", "requests_prev": "workload", "Source": "reporting channel",
            "hist_": "historical aggregates", "sla_": "historical aggregates", "_target_enc": "target encoding", "_freq_enc": "frequency encoding"}


def group_of(name: str) -> str:
    for key, group in GROUP_OF.items():
        if key in name:
            return group
    return "request, clock and location"


def main() -> int:
    pd.set_option("display.width", 230); pd.set_option("display.max_rows", 200)
    features = study_features()
    old = load_build("march_clockfix__original", features); new = load_build("december__original", features)

    def part(build, which):
        bounds = np.cumsum([0] + build["sizes"]); i = ("train", "val", "test").index(which)
        return build["rows"].iloc[bounds[i]:bounds[i + 1]]

    a = part(old, "test").set_index("CASE_ENQUIRY_ID"); b = part(new, "test").set_index("CASE_ENQUIRY_ID")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    rows = []
    for name in features:
        x, y = a[name].to_numpy(dtype="float64"), b[name].to_numpy(dtype="float64")
        scale = float(np.nanstd(x)) or 1.0
        differs = ~np.isclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True)
        rows.append({"input": name, "group": group_of(name), "cases_with_a_different_value_pct": round(100 * float(differs.mean()), 2),
                     "mean_march": float(np.nanmean(x)), "mean_reissued": float(np.nanmean(y)),
                     "mean_abs_change_in_sd_units": round(float(np.nanmean(np.abs(x - y))) / scale, 4),
                     "correlation": round(float(np.corrcoef(np.nan_to_num(x), np.nan_to_num(y))[0, 1]), 4) if differs.any() else 1.0})
    table = pd.DataFrame(rows).sort_values("mean_abs_change_in_sd_units", ascending=False)
    table.to_csv(REPORT / "af_reissue_input_changes.csv", index=False)
    print(f"test cases in both inputs: {len(common):,}")
    print(table.head(40).to_string(index=False))
    by_group = table.groupby("group").agg(inputs=("input", "size"), median_cases_changed_pct=("cases_with_a_different_value_pct", "median"),
                                          largest_change_in_sd_units=("mean_abs_change_in_sd_units", "max")).sort_values("largest_change_in_sd_units", ascending=False)
    print(by_group.to_string())

    # The raw categories behind the encodings, for the same cases.
    cats = []
    for column in ("Source", "Department", "TYPE", "REASON", "SUBJECT", "QUEUE", "neighborhood", "fire_district", "pwd_district", "city_council_district",
                   "police_district", "ward"):
        x = a[column].astype("object").fillna("(missing)").to_numpy(); y = b[column].astype("object").fillna("(missing)").to_numpy()
        cats.append({"column": column, "cases_with_a_different_label_pct": round(100 * float((x != y).mean()), 2),
                     "labels_march": int(pd.Series(x).nunique()), "labels_reissued": int(pd.Series(y).nunique()),
                     "missing_march_pct": round(100 * float(np.isin(x, ["(missing)", "Unknown", " "]).mean()), 2),
                     "missing_reissued_pct": round(100 * float(np.isin(y, ["(missing)", "Unknown", " "]).mean()), 2)})
    cats = pd.DataFrame(cats)
    cats.to_csv(REPORT / "af_reissue_label_changes.csv", index=False)
    print(cats.to_string(index=False))

    train_a, train_b = part(old, "train"), part(new, "train")
    ids_a, ids_b = set(train_a["CASE_ENQUIRY_ID"]), set(train_b["CASE_ENQUIRY_ID"])
    summary = {"test_cases_in_both": int(len(common)), "train_rows_march": len(ids_a), "train_rows_reissued": len(ids_b),
               "train_rows_only_in_march": len(ids_a - ids_b), "train_rows_only_in_reissued": len(ids_b - ids_a),
               "test_rows_march": int(old["sizes"][2]), "test_rows_reissued": int(new["sizes"][2])}
    (REPORT / "af_reissue_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
