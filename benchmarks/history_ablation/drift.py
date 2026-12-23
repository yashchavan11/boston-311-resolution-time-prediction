"""How far is each period of legacy history from what the new system does today?

No model is fitted. For every mapped service, the share of cases closed
within 1, 7 and 30 days is counted in four periods of the legacy system and
in the new system, on development data. A period whose shares sit far from
the new system's has less to teach a model that forecasts new-system
requests, however many cases it holds.

A case counts for a horizon only if it could be watched that long (the
calendar rule of b311.target). Legacy cases are watched up to the point
they can be trusted, as everywhere else.

Writes to reports/history_ablation/:

drift_by_service_and_period.csv
    One row per service and period: cases, share closed within 1, 7 and 30 days.
drift_by_period.csv
    Per period, the gap to the new system averaged over services, each
    service weighted by its share of the new-system requests in the eight
    test windows. Also how many legacy cases the period holds.
rare_services.csv
    Services that are rare in the new system, and how much legacy history
    each window would give them.

Run:  python benchmarks/history_ablation/drift.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.target import CLOSED, horizon_labels, outcome_frame
from benchmarks.history_ablation.study import REPORTS, load_study_data

PERIODS = (("2011-2014", "2011-01-01", "2015-01-01"), ("2015-2019", "2015-01-01", "2020-01-01"), ("2020-2022", "2020-01-01", "2023-01-01"),
           ("2023 on (release window)", "2023-01-01", "2027-01-01"))
HORIZONS = (1, 7, 30)
MIN_CASES = 100


def shares(services: np.ndarray, labels: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame({"service": services})
    out = {"cases": frame.groupby("service").size()}
    for h in HORIZONS:
        column = labels[f"closed_within_{h}d"].to_numpy()
        known = ~np.isnan(column)
        grouped = pd.DataFrame({"service": services[known], "y": column[known]}).groupby("service")["y"]
        out[f"cases_{h}d"] = grouped.size(); out[f"closed_within_{h}d"] = grouped.mean()
    return pd.DataFrame(out)


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    data = load_study_data()
    prep, full = data.prep, data.full
    REPORTS.mkdir(parents=True, exist_ok=True)

    new_services = prep.cases["service_raw"].astype("object").fillna("unknown").to_numpy()
    new = shares(new_services, prep.labels).add_prefix("new_")

    cases = full.history.cases
    watch = full.history.trusted_until.clip(upper=FINAL_HOLDOUT_START); watch.index = cases.index
    legacy_labels = horizon_labels(outcome_frame(as_of(cases, FINAL_HOLDOUT_START), watch)).reset_index(drop=True)
    legacy_services = full.history.features["service"].astype("object").to_numpy()
    opened = cases["opened_at"]

    folds = make_folds()
    in_test = ((prep.cases["opened_at"] >= folds[0].train_cutoff) & (prep.cases["opened_at"] < folds[-1].test_end)).to_numpy()
    test_share = pd.Series(new_services[in_test]).value_counts(normalize=True)

    rows, summary = [], []
    for name, first, last in PERIODS:
        mask = ((opened >= first) & (opened < last)).to_numpy()
        table = shares(legacy_services[mask], legacy_labels[mask].reset_index(drop=True))
        joined = table.join(new, how="inner")
        joined.insert(0, "period", name)
        rows.append(joined.reset_index())
        entry = {"period": name, "usable_legacy_cases": int(mask.sum()), "services_compared": 0}
        for h in HORIZONS:
            ok = (joined[f"cases_{h}d"] >= MIN_CASES) & (joined[f"new_cases_{h}d"] >= MIN_CASES)
            part = joined[ok]
            weight = test_share.reindex(part.index).fillna(0.0)
            gap = (part[f"closed_within_{h}d"] - part[f"new_closed_within_{h}d"])
            entry[f"services_compared_{h}d"] = int(ok.sum())
            entry[f"share_of_test_requests_covered_{h}d"] = float(weight.sum())
            entry[f"mean_absolute_gap_{h}d"] = float((gap.abs() * weight).sum() / weight.sum()) if weight.sum() > 0 else np.nan
            entry[f"mean_signed_gap_{h}d"] = float((gap * weight).sum() / weight.sum()) if weight.sum() > 0 else np.nan
        entry["services_compared"] = entry["services_compared_7d"]
        summary.append(entry)
    by_service = pd.concat(rows, ignore_index=True)
    by_service["share_of_test_requests"] = by_service["service"].map(test_share).fillna(0.0)
    by_service.round(4).to_csv(REPORTS / "drift_by_service_and_period.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.round(4).to_csv(REPORTS / "drift_by_period.csv", index=False)
    print("GAP BETWEEN EACH LEGACY PERIOD AND THE NEW SYSTEM (share closed within h days; services weighted by their share of test requests)")
    print(summary.round(4).to_string(index=False))
    wide = by_service[by_service["share_of_test_requests"] >= 0.01].pivot(index="service", columns="period", values="closed_within_7d")
    wide["new system"] = new["new_closed_within_7d"].reindex(wide.index)
    wide["share of test requests"] = test_share.reindex(wide.index)
    print("\nSHARE CLOSED WITHIN 7 DAYS, SERVICES WITH AT LEAST 1% OF TEST REQUESTS")
    print(wide.sort_values("share of test requests", ascending=False).round(3).to_string())

    # Rare services: how much legacy history each window would add.
    counts = pd.Series(new_services[in_test]).value_counts()
    development = pd.Series(new_services).value_counts()
    table = []
    for service, n in counts.items():
        if development[service] >= 1000:
            continue
        mine = legacy_services == service
        table.append({"service": service, "requests_in_test_windows": int(n), "new_system_development_cases": int(development[service]),
                      "legacy_cases_from_2023": int((mine & (opened >= "2023-01-01").to_numpy()).sum()),
                      "legacy_cases_from_2020": int((mine & (opened >= "2020-01-01").to_numpy()).sum()),
                      "legacy_cases_from_2015": int((mine & (opened >= "2015-01-01").to_numpy()).sum()), "legacy_cases_all_years": int(mine.sum()),
                      "legacy_cases_all_reliable": int((mine & (full.meta["passes_recording_checks"].to_numpy() | (opened >= "2023-01-01").to_numpy())
                                                        & ~(full.meta["inconsistent_dates"].to_numpy() & (opened < "2023-01-01").to_numpy())).sum())})
    rare = pd.DataFrame(table).sort_values("requests_in_test_windows", ascending=False)
    rare.to_csv(REPORTS / "rare_services.csv", index=False)
    with_history = rare[rare["legacy_cases_all_years"] > 0]
    print(f"\nSERVICES WITH FEWER THAN 1,000 NEW-SYSTEM DEVELOPMENT CASES: {len(rare)}, holding {int(rare['requests_in_test_windows'].sum()):,} test requests; "
          f"{len(with_history)} of them have any mapped legacy history ({int(with_history['requests_in_test_windows'].sum()):,} test requests)")
    print(rare.head(40).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
