"""Tests for the historical-data ablation study.

They cover the parts a wrong result could hide in: which legacy records
count as usable, the two recording checks for the older years, the
selection of training rows for a history window (nothing recorded after
the training date, nothing from the reserved period), the priors taken
from the older years, and the memory-lean way of fitting the trees, which
has to give the release model and not a lookalike.

Everything runs on small synthetic data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.adapters import adapt_legacy
from b311.asof import as_of
from b311.config import FINAL_HOLDOUT_START
from b311.experiments import Fold, fold_data, prepare
from b311.holdout import HoldoutLocked
from b311.models import HazardGBM
from b311.pooled import LEGACY_FLAG, LegacyHistory, legacy_training_rows, prepare_legacy
from b311.raw_schema import LEGACY_COLUMNS
from b311.target import CLOSED, STILL_OPEN
from benchmarks.history_ablation import study
from benchmarks.history_ablation.study import (
    LegacyFull, account_legacy, age_weights, assert_development_only, build_lock, eligibility_by_year, fit_trees, legacy_rows, older_block_tables,
    prior_feature_names, prior_features, recording_checks, request_frame, to_inputs,
)
from tests.test_adapters import legacy_row, new_row, write_csv
from tests.test_experiments import history
from tests.test_target_and_features import cases_from, stamp

T = pd.Timestamp


# ---------------------------------------------------------------------------
# The reserved period
# ---------------------------------------------------------------------------

class TestReservedPeriod:
    def frame(self, opened, closed):
        return pd.DataFrame({"opened_at": pd.to_datetime(opened, format="ISO8601"), "closed_at": pd.to_datetime(closed, format="ISO8601")})

    def test_a_table_of_development_cases_passes(self):
        assert_development_only(self.frame(["2026-11-22 23:59:59", "2019-03-01"], ["2026-11-22 23:59:59.999", None]))

    def test_a_case_opened_in_the_reserved_period_stops_the_run(self):
        with pytest.raises(HoldoutLocked):
            assert_development_only(self.frame(["2026-11-23 00:00:00"], [None]))

    def test_a_closure_recorded_in_the_reserved_period_stops_the_run(self):
        """The case is from development. What happened to it afterwards is not."""
        with pytest.raises(HoldoutLocked):
            assert_development_only(self.frame(["2026-11-20 09:00:00"], ["2026-11-23 00:00:00"]))

    def test_the_cut_hides_reserved_closures_instead_of_tripping_over_them(self, tmp_path):
        cases = cases_from(tmp_path, [
            new_row("BCS-00000001", stamp("2026-11-20 09:00:00"), stamp("2026-11-25 09:00:00")),     # closed inside the reserved period
            new_row("BCS-00000002", stamp("2026-11-24 09:00:00"), stamp("2026-11-24 10:00:00")),     # opened inside it
        ])
        with pytest.raises(HoldoutLocked):
            assert_development_only(cases)
        view = as_of(cases, FINAL_HOLDOUT_START)
        assert_development_only(view)
        assert list(view["case_id"]) == ["BCS-00000001"] and not bool(view["is_closed"].iloc[0])


# ---------------------------------------------------------------------------
# Which legacy records can be used
# ---------------------------------------------------------------------------

def legacy_world(tmp_path):
    """Four years of legacy cases of four request types, and a new system that two of the services have moved to."""
    rows = []
    serial = 101000000000

    def add(kind, opened, closes_after_days=1.0):
        nonlocal serial
        serial += 1
        opened = T(opened)
        closed = "" if closes_after_days is None else str(opened + pd.Timedelta(days=closes_after_days))
        rows.append(legacy_row(serial, str(opened), closed, type=kind))

    for month in pd.period_range("2021-01", "2026-09", freq="M"):
        for i in range(40):
            day = month.start_time + pd.Timedelta(days=i % 27, hours=9 + i % 8)
            add("Request for Pothole Repair", day)
            # Parking: closures stop being recorded from June 2024 on.
            add("Parking Enforcement", day, None if (month >= pd.Period("2024-06") and i % 2 == 0) else 0.2)
        for i in range(5):
            day = month.start_time + pd.Timedelta(days=3 * i, hours=10)
            add("Sign Repair", day)                       # mapped with low confidence only
            add("Schedule a Bulk Item Pickup", day)       # no counterpart in the mapping
    legacy, _ = adapt_legacy(write_csv(tmp_path / "legacy.csv", LEGACY_COLUMNS, rows), "legacy_2026", enforce_clock_checks=False)
    new_rows = [new_row(f"BCS-{i:08d}", stamp(T("2026-06-22 08:00:00") + pd.Timedelta(hours=7 * i)), service_name="Pothole", case_topic="Pothole")
                for i in range(200)]
    new = cases_from(tmp_path, new_rows, name="new.csv")
    return pd.concat([legacy, new], ignore_index=True)


class TestAccount:
    def test_the_account_agrees_with_the_pooling_code_on_every_case(self, tmp_path):
        cases = as_of(legacy_world(tmp_path), FINAL_HOLDOUT_START).reset_index(drop=True)
        legacy = cases[cases["source_system"] == "legacy"]; new = cases[cases["source_system"] == "new_system"]
        account = account_legacy(legacy, new)
        pooled = prepare_legacy(cases, new, FINAL_HOLDOUT_START, start="2011-01-01")
        assert set(account.loc[account["reason"] == "eligible", "case_key"]) == set(pooled.cases["case_key"].astype("object"))
        released = prepare_legacy(cases, new, FINAL_HOLDOUT_START)
        from_2023 = account[(account["reason"] == "eligible") & (account["opened_at"] >= "2023-01-01")]
        assert set(from_2023["case_key"]) == set(released.cases["case_key"].astype("object")), "the default window is January 2023 on"

    def test_every_excluded_case_carries_its_first_reason(self, tmp_path):
        cases = as_of(legacy_world(tmp_path), FINAL_HOLDOUT_START).reset_index(drop=True)
        legacy = cases[cases["source_system"] == "legacy"]; new = cases[cases["source_system"] == "new_system"]
        account = account_legacy(legacy, new)
        by_type = account.groupby("legacy_type")["reason"].agg(lambda r: sorted(set(r)))
        assert by_type["Schedule a Bulk Item Pickup"] == ["no_counterpart"]
        assert by_type["Sign Repair"] == ["low_confidence_match"]
        pothole = account[account["legacy_type"] == "Request for Pothole Repair"]
        assert set(pothole.loc[pothole["opened_at"] >= "2026-06-22", "reason"]) == {"after_migration"}, "the service has moved to the new system"
        assert set(pothole.loc[pothole["opened_at"] < "2026-06-22", "reason"]) == {"eligible"}
        parking = account[account["legacy_type"] == "Parking Enforcement"]
        assert set(parking.loc[parking["opened_at"] >= "2024-06-01", "reason"]) == {"after_recording_broke"}
        assert set(parking.loc[parking["opened_at"] < "2024-06-01", "reason"]) == {"eligible"}
        assert (account["service"].notna() == account["legacy_type"].isin(["Request for Pothole Repair", "Parking Enforcement"])).all()

    def test_the_yearly_table_adds_up(self, tmp_path):
        cases = as_of(legacy_world(tmp_path), FINAL_HOLDOUT_START).reset_index(drop=True)
        legacy = cases[cases["source_system"] == "legacy"]; new = cases[cases["source_system"] == "new_system"]
        account = account_legacy(legacy, new)
        passes = pd.Series(True, index=account.index)
        passes[(account["legacy_type"] == "Parking Enforcement") & (account["year"] == 2021)] = False
        bad = pd.Series(False, index=account.index)
        bad.iloc[[0, 1, 2]] = True                                   # three cases of January 2021
        table = eligibility_by_year(account, bad, passes)
        reasons = [c for c in study.REASONS]
        assert (table[reasons].sum(axis=1) == table["legacy_cases"]).all(), "every case has exactly one reason"
        assert (table["reliable"] + table["eligible_but_inconsistent_dates"] + table["eligible_but_fails_recording_check"] == table["eligible"]).all()
        first = table[table["year"] == 2021].iloc[0]
        assert first["eligible_but_fails_recording_check"] > 0 and first["eligible_but_inconsistent_dates"] >= 1
        later = table[table["year"] == 2023].iloc[0]
        assert later["reliable"] == later["eligible"], "the checks for older years leave 2023 and later alone"


# ---------------------------------------------------------------------------
# Recording checks for the years before 2023
# ---------------------------------------------------------------------------

def recorded(kind, year, cases, unreadable=0, instant=0, never_closed=0, reason="eligible"):
    """Rows of one request type and year: how many closures have no readable kind, how many closed within seconds, how many never closed."""
    rows = []
    for i in range(cases):
        opened = T(f"{year}-03-01 09:00:00") + pd.Timedelta(hours=i)
        closed = i >= never_closed
        seconds = 20.0 if i < never_closed + instant else 86400.0
        rows.append({"legacy_type": kind, "year": year, "opened_at": opened, "reason": reason, "is_closed": closed,
                     "opened_at_utc": opened, "closed_at_utc": opened + pd.Timedelta(seconds=seconds) if closed else pd.NaT,
                     "closure_class": ("unclassified" if i >= cases - unreadable else "resolved") if closed else "not_closed"})
    return rows


def judge(rows):
    frame = pd.DataFrame(rows)
    frame["closed_at_utc"] = pd.to_datetime(frame["closed_at_utc"])
    table, passes = recording_checks(frame[["is_closed", "opened_at_utc", "closed_at_utc", "closure_class"]], frame[["legacy_type", "year", "opened_at", "reason"]])
    return table.set_index(["legacy_type", "year"]), pd.Series(passes.to_numpy(), index=pd.MultiIndex.from_frame(frame[["legacy_type", "year"]]))


class TestRecordingChecks:
    def test_a_year_of_unreadable_closure_kinds_is_left_out(self):
        table, passes = judge(recorded("inspection", 2018, 200, unreadable=60) + recorded("inspection", 2019, 200, unreadable=4))
        assert bool(table.loc[("inspection", 2018), "fails_unreadable"]) and not bool(table.loc[("inspection", 2018), "passes"])
        assert bool(table.loc[("inspection", 2019), "passes"])
        assert not passes[("inspection", 2018)].any() and passes[("inspection", 2019)].all()

    def test_a_year_of_instant_closures_is_left_out(self):
        table, _ = judge(recorded("pothole", 2016, 150, instant=30) + recorded("pothole", 2021, 150, instant=3))
        assert bool(table.loc[("pothole", 2016), "fails_instant"]) and bool(table.loc[("pothole", 2021), "passes"])
        assert table.loc[("pothole", 2016), "instant_share"] == pytest.approx(0.20)

    def test_exactly_at_the_limit_passes(self):
        table, _ = judge(recorded("at_limit", 2017, 100, unreadable=10) + recorded("over", 2017, 100, unreadable=11)
                         + recorded("instant_at_limit", 2017, 100, instant=10) + recorded("instant_over", 2017, 100, instant=11))
        assert bool(table.loc[("at_limit", 2017), "passes"]) and not bool(table.loc[("over", 2017), "passes"])
        assert bool(table.loc[("instant_at_limit", 2017), "passes"]) and not bool(table.loc[("instant_over", 2017), "passes"])

    def test_the_unreadable_share_is_among_closures_not_among_cases(self):
        """200 cases, 100 never closed, 20 of the 100 closures unreadable: 20% of closures, although 10% of cases."""
        table, _ = judge(recorded("slow", 2018, 200, unreadable=20, never_closed=100))
        assert table.loc[("slow", 2018), "unreadable_share"] == pytest.approx(0.20) and not bool(table.loc[("slow", 2018), "passes"])

    def test_a_small_year_is_judged_with_its_recording_era(self):
        rows = recorded("rare", 2012, 40, unreadable=20) + recorded("rare", 2013, 40, unreadable=20)         # one era, 80 cases together
        rows += recorded("rare", 2016, 40, unreadable=0)                                                      # next era, clean, too small alone
        rows += recorded("rare", 2018, 40, unreadable=0)
        table, _ = judge(rows)
        assert table.loc[("rare", 2012), "judged_on"] == "its recording era" and not bool(table.loc[("rare", 2012), "passes"])
        assert bool(table.loc[("rare", 2016), "passes"]), "a bad early era does not condemn a later one"

    def test_too_few_cases_to_judge_are_kept(self):
        table, passes = judge(recorded("tiny", 2017, 10, unreadable=10))
        assert table.loc[("tiny", 2017), "judged_on"] == "too few cases to judge" and bool(table.loc[("tiny", 2017), "passes"])
        assert passes.all()

    def test_years_from_2023_and_cases_already_excluded_are_not_judged(self):
        rows = recorded("inspection", 2023, 200, unreadable=200) + recorded("unmapped", 2015, 200, unreadable=200, reason="no_counterpart")
        table, passes = judge(rows)
        assert len(table) == 0 and passes.all(), "2023 on belongs to the existing rule; an unmapped case is out whatever the verdict"

    def test_a_closure_seen_only_after_the_first_training_date_cannot_change_a_verdict(self, tmp_path):
        """The verdicts are fixed tables every fold uses, so they are built from what was visible at the first training date."""
        rows = [new_row(f"BCS-{i:08d}", stamp(T("2019-05-01 09:00:00") + pd.Timedelta(hours=i)), stamp("2026-09-10 09:00:00"), closure_reason="")
                for i in range(120)]
        cases = cases_from(tmp_path, rows)
        account = pd.DataFrame({"legacy_type": "late", "year": 2019, "opened_at": cases["opened_at"], "reason": "eligible"}, index=cases.index)
        hindsight, _ = recording_checks(cases, account)
        assert not bool(hindsight["passes"].iloc[0]), "with hindsight every closure is unreadable"
        table, _ = recording_checks(as_of(cases, study.FIRST_TRAINING_CUTOFF), account)
        assert int(table["closures"].iloc[0]) == 0 and bool(table["passes"].iloc[0])


# ---------------------------------------------------------------------------
# Training rows of a history window
# ---------------------------------------------------------------------------

def small_history(tmp_path, rows, trusted_until="2026-12-01", inconsistent=(), failing=()):
    cases = cases_from(tmp_path, rows)
    features = pd.DataFrame({"service": cases["service_raw"].astype("object"), LEGACY_FLAG: 1.0})
    trusted = pd.Series([T(trusted_until)] * len(cases))
    ids = cases["case_id"].astype("object")
    meta = pd.DataFrame({"legacy_type": "t", "year": cases["opened_at"].dt.year.to_numpy(), "inconsistent_dates": ids.isin(list(inconsistent)).to_numpy(),
                         "passes_recording_checks": (~ids.isin(list(failing))).to_numpy()})
    return LegacyFull(LegacyHistory(cases, features, trusted, {}), meta), cases


class TestLegacyRows:
    CUTOFF = T("2026-09-14")

    def rows(self):
        return [
            new_row("BCS-00000001", stamp("2016-03-01 09:00:00"), stamp("2016-03-03 09:00:00")),
            new_row("BCS-00000002", stamp("2021-06-01 09:00:00"), stamp("2021-06-11 09:00:00")),
            new_row("BCS-00000003", stamp("2022-12-31 23:59:59"), stamp("2023-01-05 09:00:00")),
            new_row("BCS-00000004", stamp("2023-01-01 00:00:00"), stamp("2023-01-02 00:00:00")),
            new_row("BCS-00000005", stamp("2026-09-10 09:00:00"), stamp("2026-09-20 09:00:00")),      # closes after the training date
            new_row("BCS-00000006", stamp("2026-09-13 23:59:59")),
            new_row("BCS-00000007", stamp("2026-09-14 00:00:00"), stamp("2026-09-14 01:00:00")),      # opened at the training date: not yet known
        ]

    def test_the_release_window_gives_the_rows_and_outcomes_of_the_pooling_code(self, tmp_path):
        full, _ = small_history(tmp_path, self.rows(), trusted_until="2026-09-12")
        positions, outcomes = legacy_rows(full, self.CUTOFF)
        release = LegacyHistory(full.history.cases.iloc[3:].reset_index(drop=True), full.history.features.iloc[3:].reset_index(drop=True),
                                full.history.trusted_until.iloc[3:].reset_index(drop=True), {})
        _, expected = legacy_training_rows(release, self.CUTOFF)
        assert positions.tolist() == [3, 4, 5]
        pd.testing.assert_frame_equal(outcomes, expected)

    def test_a_window_starts_on_its_first_day_and_ends_before_the_training_date(self, tmp_path):
        full, cases = small_history(tmp_path, self.rows())
        ids = lambda positions: [c[-1] for c in cases["case_id"].iloc[positions]]
        assert ids(legacy_rows(full, self.CUTOFF, T("2023-01-01"))[0]) == ["4", "5", "6"]
        assert ids(legacy_rows(full, self.CUTOFF, T("2021-01-01"))[0]) == ["2", "3", "4", "5", "6"]
        assert ids(legacy_rows(full, self.CUTOFF, T("2011-01-01"))[0]) == ["1", "2", "3", "4", "5", "6"]
        assert ids(legacy_rows(full, self.CUTOFF, T("2011-01-01"), end=T("2023-01-01"))[0]) == ["1", "2", "3"], "the older years alone"

    def test_outcomes_are_what_was_known_at_the_training_date(self, tmp_path):
        full, _ = small_history(tmp_path, self.rows())
        positions, outcomes = legacy_rows(full, self.CUTOFF, T("2011-01-01"))
        assert outcomes["state"].tolist() == [CLOSED, CLOSED, CLOSED, CLOSED, STILL_OPEN, STILL_OPEN]
        assert outcomes["time_days"].iloc[4] == pytest.approx(3.625), "opened 10 September 09:00, watched until midnight starting 14 September"
        assert outcomes["time_days"].iloc[2] == pytest.approx(4.375 + 1 / 86400), "a case of the older years keeps its real closing time"

    def test_a_closure_after_trust_ended_is_not_an_event(self, tmp_path):
        full, _ = small_history(tmp_path, self.rows(), trusted_until="2023-01-01 12:00:00")
        _, outcomes = legacy_rows(full, self.CUTOFF, T("2021-01-01"))
        # Case 3 closed on 5 January 2023, after trust ended at noon on 1 January: watched for 12 hours and 1 second, still open.
        assert outcomes["state"].tolist()[:3] == [CLOSED, STILL_OPEN, STILL_OPEN]
        assert outcomes["time_days"].iloc[1] == pytest.approx(0.5 + 1 / 86400)

    def test_a_closure_exactly_at_the_training_date_is_not_yet_known(self, tmp_path):
        rows = [new_row("BCS-00000001", stamp("2026-09-10 00:00:00"), stamp("2026-09-14 00:00:00")),
                new_row("BCS-00000002", stamp("2026-09-10 00:00:00"), stamp("2026-09-13 23:59:59"))]
        full, _ = small_history(tmp_path, rows)
        _, outcomes = legacy_rows(full, self.CUTOFF)
        assert outcomes["state"].tolist() == [STILL_OPEN, CLOSED]

    def test_inconsistent_dates_are_left_out_before_2023_only(self, tmp_path):
        full, cases = small_history(tmp_path, self.rows(), inconsistent=("BCS-00000002", "BCS-00000004"))
        kept = cases["case_id"].iloc[legacy_rows(full, self.CUTOFF, T("2011-01-01"))[0]].tolist()
        assert "BCS-00000002" not in kept and "BCS-00000004" in kept, "the release window is used exactly as released"

    def test_the_recording_checks_apply_before_2023_and_only_when_asked(self, tmp_path):
        full, cases = small_history(tmp_path, self.rows(), failing=("BCS-00000001", "BCS-00000005"))
        everything = cases["case_id"].iloc[legacy_rows(full, self.CUTOFF, T("2011-01-01"))[0]].tolist()
        reliable = cases["case_id"].iloc[legacy_rows(full, self.CUTOFF, T("2011-01-01"), reliable_only=True)[0]].tolist()
        assert "BCS-00000001" in everything and "BCS-00000001" not in reliable
        assert "BCS-00000005" in reliable, "a verdict on a case from 2023 on is ignored: that period has its own rule"

    def test_later_events_cannot_change_an_earlier_window(self, tmp_path):
        """Rewrite everything after the training date. The rows and outcomes of the window must not move."""
        before = self.rows()
        after = [dict(r) for r in before]
        after[4]["close_date"] = stamp("2026-09-14 08:00:00")                              # a different closing time, still after the training date
        after[5]["close_date"] = stamp("2026-10-01 09:00:00"); after[5]["case_status"] = "Closed"; after[5]["closure_reason"] = "Resolved"
        after.append(new_row("BCS-00000008", stamp("2026-09-15 09:00:00"), stamp("2026-09-15 10:00:00")))
        (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
        a, _ = small_history(tmp_path / "a", before); b, _ = small_history(tmp_path / "b", after)
        rows_a, out_a = legacy_rows(a, self.CUTOFF, T("2011-01-01")); rows_b, out_b = legacy_rows(b, self.CUTOFF, T("2011-01-01"))
        assert rows_a.tolist() == rows_b.tolist()
        pd.testing.assert_frame_equal(out_a, out_b)


class TestAgeWeights:
    def test_weight_halves_with_every_half_life(self):
        opened = pd.Series(pd.to_datetime(["2026-09-14", "2024-09-14", "2022-09-15", "2026-09-20"]))
        w = age_weights(opened, T("2026-09-14"), 730.0)
        assert w[0] == pytest.approx(1.0) and w[1] == pytest.approx(0.5, abs=1e-3) and w[2] == pytest.approx(0.25, abs=1e-3)
        assert w[3] == pytest.approx(1.0), "a weight never exceeds one"


# ---------------------------------------------------------------------------
# Priors and seasonal patterns from the older years
# ---------------------------------------------------------------------------

def older_cases(spec, seed=0):
    """spec: (service, year, month, cases, share closed within a day). The rest close after ten days."""
    rng = np.random.default_rng(seed)
    services, opened, time_days = [], [], []
    for service, year, month, cases, share in spec:
        quick = rng.permutation(cases) < round(cases * share)
        services += [service] * cases
        opened += [T(year=year, month=month, day=1 + i % 27, hour=10) for i in range(cases)]
        time_days += list(np.where(quick, 0.5, 10.0))
    outcomes = pd.DataFrame({"time_days": time_days, "state": CLOSED, "follow_up_days": 1000.0})
    return np.array(services, dtype=object), pd.Series(pd.to_datetime(opened)), outcomes


class TestOlderYears:
    def test_a_month_that_closes_faster_than_its_own_year_shows_as_seasonal(self):
        spec = [("snow", year, month, 400, 0.9 if month == 1 else 0.5) for year in (2018, 2019) for month in range(1, 13)]
        _, by_month = older_block_tables(*older_cases(spec))
        assert by_month.loc[("snow", 1), "old_season_1d"] > 1.0 and abs(by_month.loc[("snow", 6), "old_season_1d"]) < 0.25
        assert by_month.loc[("snow", 1), "old_season_volume"] == pytest.approx(1.0, abs=0.01)

    def test_a_service_that_got_slower_over_the_years_is_not_mistaken_for_a_seasonal_one(self):
        """2015 holds only January to June and was fast. 2020 holds only July to December and was slow. No month differs from its own year."""
        spec = [("sidewalk", 2015, month, 400, 0.8) for month in range(1, 7)] + [("sidewalk", 2020, month, 400, 0.2) for month in range(7, 13)]
        services, opened, outcomes = older_cases(spec)
        by_service, by_month = older_block_tables(services, opened, outcomes)
        assert by_month.loc["sidewalk", "old_season_1d"].abs().max() < 0.05
        # Pooled without regard to the year, January would look far faster than the service as a whole.
        pooled_january = float((outcomes["time_days"][opened.dt.month == 1] <= 1).mean())
        assert pooled_january - by_service.loc["sidewalk", "old_rate_1d"] > 0.25

    def test_a_thin_month_is_pulled_toward_no_difference(self):
        spec = [("rare", 2019, month, 100, 0.5) for month in range(2, 13)] + [("rare", 2019, 1, 4, 1.0)]
        _, by_month = older_block_tables(*older_cases(spec))
        assert 0.0 < by_month.loc[("rare", 1), "old_season_1d"] < 0.4, "four cases cannot claim a season"

    def test_long_run_shares_are_pulled_toward_the_overall_share_when_cases_are_few(self):
        spec = [("big", 2019, 5, 2000, 0.5), ("tiny", 2019, 5, 5, 1.0)]
        by_service, _ = older_block_tables(*older_cases(spec))
        assert by_service.loc["big", "old_rate_1d"] == pytest.approx(0.5, abs=0.01)
        assert 0.55 < by_service.loc["tiny", "old_rate_1d"] < 0.65, "five cases and twenty borrowed ones"
        assert by_service.loc["big", "old_log_cases"] > by_service.loc["tiny", "old_log_cases"]

    def test_lookup_for_requests(self):
        spec = [("snow", 2019, month, 200, 0.5) for month in (1, 2, 12)]
        tables = older_block_tables(*older_cases(spec))
        requests = prior_features(np.array(["snow", "snow", "never seen"], dtype=object), pd.Series(pd.to_datetime(["2026-01-15", "2026-07-15", "2026-01-15"])), *tables)
        assert list(requests.columns) == prior_feature_names() and len(requests) == 3
        assert requests.iloc[2].isna().all(), "a service the older years never saw has nothing to offer"
        assert requests.loc[1, "old_season_7d"] == 0.0, "a month the older years never saw for this service: no known difference"
        assert requests.loc[1, "old_season_volume"] < 0.1 < requests.loc[0, "old_season_volume"], "and it was a quiet month"
        assert requests.loc[1, "old_rate_7d"] == requests.loc[0, "old_rate_7d"]


# ---------------------------------------------------------------------------
# Fitting the trees
# ---------------------------------------------------------------------------

FOLD = Fold("2026-09-15", T("2026-09-15"), T("2026-09-29"))
END = T("2026-10-19")


def two_systems(tmp_path):
    new = prepare(history(tmp_path, name="new"), development_end=END)
    old = prepare(history(tmp_path, name="old"), development_end=END)       # stands in for mapped legacy cases
    train_x, train_y, test_index = fold_data(new, FOLD)
    legacy_x, legacy_y, _ = fold_data(old, FOLD)
    new_rows = np.flatnonzero((new.cases["opened_at"] < FOLD.train_cutoff).to_numpy())
    old_rows = np.flatnonzero((old.cases["opened_at"] < FOLD.train_cutoff).to_numpy())
    return new, old, train_x, train_y, legacy_x, legacy_y, new_rows, old_rows, test_index


class TestFitTrees:
    def test_same_forecasts_as_the_release_code(self, tmp_path):
        new, old, train_x, train_y, legacy_x, legacy_y, new_rows, old_rows, test_index = two_systems(tmp_path)
        both_x = pd.concat([train_x.assign(**{LEGACY_FLAG: 0.0}), legacy_x.assign(**{LEGACY_FLAG: 1.0})], ignore_index=True)
        both_y = pd.concat([train_y, legacy_y], ignore_index=True)
        test_x = new.features.iloc[test_index].reset_index(drop=True).assign(**{LEGACY_FLAG: 0.0})
        expected = HazardGBM(n_rounds=30, seed=7).fit(both_x, both_y).predict_cif(test_x)
        new_inputs, old_inputs = to_inputs(new.features), to_inputs(old.features)
        model, info = fit_trees(new_inputs, new_rows, train_y, old_inputs, old_rows, legacy_y, seed=7, n_rounds=30, settings={})
        requests = request_frame(new_inputs, test_index, True)
        assert list(requests.columns) == model.feature_columns == list(both_x.columns) and (requests[LEGACY_FLAG] == 0.0).all()
        np.testing.assert_array_equal(model.predict_cif(requests), expected)
        assert info["training_cases"] == len(both_x) and info["trees"] == 90
        # The settings the study adds for reproducibility change no forecast.
        study_model, _ = fit_trees(new_inputs, new_rows, train_y, old_inputs, old_rows, legacy_y, seed=7, n_rounds=30, num_threads=2)
        np.testing.assert_allclose(study_model.predict_cif(requests), expected, atol=1e-9)

    def test_without_legacy_rows_it_is_the_new_system_model(self, tmp_path):
        new, _, train_x, train_y, _, _, new_rows, _, test_index = two_systems(tmp_path)
        expected = HazardGBM(n_rounds=20, seed=3).fit(train_x, train_y).predict_cif(new.features.iloc[test_index].reset_index(drop=True))
        inputs = to_inputs(new.features)
        model, _ = fit_trees(inputs, new_rows, train_y, seed=3, n_rounds=20, settings={})
        assert LEGACY_FLAG not in model.feature_columns
        np.testing.assert_array_equal(model.predict_cif(request_frame(inputs, test_index, False)), expected)

    def test_weights_reach_the_model_as_in_the_release_code(self, tmp_path):
        new, old, train_x, train_y, legacy_x, legacy_y, new_rows, old_rows, test_index = two_systems(tmp_path)
        both_x = pd.concat([train_x.assign(**{LEGACY_FLAG: 0.0}), legacy_x.assign(**{LEGACY_FLAG: 1.0})], ignore_index=True)
        both_y = pd.concat([train_y, legacy_y], ignore_index=True)
        w_new = age_weights(new.cases["opened_at"].iloc[new_rows], FOLD.train_cutoff, 20.0)
        w_old = age_weights(old.cases["opened_at"].iloc[old_rows], FOLD.train_cutoff, 20.0)
        test_x = new.features.iloc[test_index].reset_index(drop=True).assign(**{LEGACY_FLAG: 0.0})
        expected = HazardGBM(n_rounds=20, seed=7).fit(both_x, both_y, np.concatenate([w_new, w_old])).predict_cif(test_x)
        new_inputs, old_inputs = to_inputs(new.features), to_inputs(old.features)
        weighted, _ = fit_trees(new_inputs, new_rows, train_y, old_inputs, old_rows, legacy_y, new_weights=w_new, legacy_weights=w_old, seed=7, n_rounds=20, settings={})
        plain, _ = fit_trees(new_inputs, new_rows, train_y, old_inputs, old_rows, legacy_y, seed=7, n_rounds=20, settings={})
        requests = request_frame(new_inputs, test_index, True)
        np.testing.assert_array_equal(weighted.predict_cif(requests), expected)
        assert np.abs(weighted.predict_cif(requests) - plain.predict_cif(requests)).max() > 1e-4, "the weights do something"

    def test_extra_inputs_from_the_older_years_are_columns_of_the_model(self, tmp_path):
        new, old, _, train_y, _, legacy_y, new_rows, old_rows, test_index = two_systems(tmp_path)
        extra_new = pd.DataFrame({"old_rate_7d": np.linspace(0, 1, len(new.features)), "old_log_cases": 2.0})
        extra_old = pd.DataFrame({"old_rate_7d": np.linspace(1, 0, len(old.features)), "old_log_cases": np.nan})
        new_inputs, old_inputs = to_inputs(new.features, extra=extra_new), to_inputs(old.features, extra=extra_old)
        model, _ = fit_trees(new_inputs, new_rows, train_y, old_inputs, old_rows, legacy_y, seed=7, n_rounds=10)
        assert model.feature_columns[-3:] == ["old_rate_7d", "old_log_cases", LEGACY_FLAG]
        requests = request_frame(new_inputs, test_index, True)
        assert list(requests.columns) == model.feature_columns and requests["old_rate_7d"].tolist() == extra_new["old_rate_7d"].iloc[test_index].tolist()
        cif = model.predict_cif(requests)
        assert np.isfinite(cif).all() and (np.diff(cif, axis=1) >= -1e-12).all()


class TestBuildLock:
    def test_the_lock_is_held_inside_and_released_after(self, tmp_path):
        path = tmp_path / "lock"
        with build_lock(path):
            assert path.is_dir()
        assert not path.exists()

    def test_a_lock_left_by_a_dead_process_is_cleared(self, tmp_path):
        path = tmp_path / "lock"; path.mkdir()
        with build_lock(path, stale_after_seconds=0.0, poll_seconds=0.01):
            assert path.is_dir()
        assert not path.exists()


# ---------------------------------------------------------------------------
# Calendar of a service, the age input, and the helpers of the scoring and winter scripts
# ---------------------------------------------------------------------------

def calendar_history(spec):
    """spec: (service, month, cases). All cases opened in 2018."""
    services, opened = [], []
    for service, month, cases in spec:
        services += [service] * cases
        opened += [T(year=2018, month=month, day=1 + i % 27, hour=9) for i in range(cases)]
    cases = pd.DataFrame({"opened_at": pd.to_datetime(opened)})
    features = pd.DataFrame({"service": services})
    return LegacyFull(LegacyHistory(cases, features, pd.Series([T("2030-01-01")] * len(cases)), {}), pd.DataFrame({"year": 2018}, index=cases.index))


class TestServiceCalendar:
    def test_a_winter_service_a_steady_one_and_one_whose_season_spans_new_year(self):
        from benchmarks.history_ablation.score import seasonal_services
        from benchmarks.history_ablation.study import service_calendar
        spec = [("snow", m, 100) for m in (1, 2, 3)] + [("steady", m, 50) for m in range(1, 13)] + [("heat", m, 100) for m in (12, 1, 2)] + [("heat", m, 10) for m in range(3, 12)]
        full = calendar_history(spec)
        table = service_calendar(full).set_index("service")
        assert table.loc["snow", "busiest_three_months_share"] == pytest.approx(1.0) and table.loc["snow", "busiest_three_months_start"] == 1
        assert table.loc["snow", "december_to_march_share"] == pytest.approx(1.0)
        assert table.loc["steady", "busiest_three_months_share"] == pytest.approx(0.25) and table.loc["steady", "december_to_march_share"] == pytest.approx(1 / 3)
        assert table.loc["heat", "busiest_three_months_start"] == 12, "December, January and February are three consecutive months"
        assert table.loc["heat", "busiest_three_months_share"] == pytest.approx(300 / 390)
        assert set(seasonal_services(full)["service"]) == {"snow", "heat"}, "a service spread evenly over the year is not seasonal"

    def test_only_the_named_years_count(self):
        from benchmarks.history_ablation.study import service_calendar
        full = calendar_history([("snow", 1, 10)])
        assert len(service_calendar(full, first="2019-01-01", last="2020-01-01")) == 0


class TestAgeInput:
    def test_age_is_measured_at_the_training_date_and_is_zero_for_a_request(self):
        from benchmarks.history_ablation.run_trees import VARIANTS, with_age
        inputs = study.Inputs({"service": np.array(["a", "b", "c"], dtype=object), "neighborhood": np.array(["x", "y", "z"], dtype=object)}, np.zeros((3, 2)), ["u", "v"])
        opened = pd.Series(pd.to_datetime(["2016-09-14", "2026-03-14", "2026-09-20"]))
        aged = with_age(inputs, opened, T("2026-09-14"))
        assert aged.extra_columns == ["case_age_years"] and aged.numeric is inputs.numeric
        assert aged.extra[:, 0] == pytest.approx([10.0, 0.504, 0.0], abs=0.002), "a request opened after the training date has age zero"
        assert VARIANTS["all_reliable_age_input"].reliable_only and VARIANTS["all_reliable_age_input"].age_input
        assert not any(v.age_input for name, v in VARIANTS.items() if name != "all_reliable_age_input")


class TestWinterHelpers:
    def test_a_window_reaches_back_a_number_of_days_or_to_the_start_of_the_files(self):
        from benchmarks.history_ablation.winter_backtest import window_start
        assert window_start(T("2020-12-01"), "1y") == T("2019-12-02") and window_start(T("2020-12-01"), "4y") == T("2016-12-01")
        assert window_start(T("2020-12-01"), "all") == study.EARLIEST and window_start(T("2020-12-01"), "all_decay_2y") == study.EARLIEST

    def test_the_daily_counting_curve_is_the_release_counting_curve(self, tmp_path):
        """With the all-services curve taken from the same cases, the winter script's formula must give EmpiricalCurve's curves."""
        from b311.models import EmpiricalCurve
        from benchmarks.history_ablation.winter_backtest import counting_curves
        prep = prepare(history(tmp_path), development_end=END)
        services = prep.features["service"].astype("object").to_numpy()
        expected = EmpiricalCurve(group_column="service").fit(prep.features, prep.outcomes)
        overall = EmpiricalCurve(group_column=None).fit(None, prep.outcomes)
        curves = counting_curves(prep.outcomes, services, None, overall.overall_closed, overall.overall_competing)
        assert set(curves) == set(expected.hazards_closed)
        for service, (closed, competing) in curves.items():
            np.testing.assert_allclose(closed, expected.hazards_closed[service]); np.testing.assert_allclose(competing, expected.hazards_competing[service])

    def test_a_subset_keeps_cases_inputs_and_trust_together(self, tmp_path):
        from benchmarks.history_ablation.winter_backtest import subset
        full, cases = small_history(tmp_path, TestLegacyRows().rows(), failing=("BCS-00000002",))
        part = subset(full, np.array([1, 4]))
        assert list(part.history.cases["case_id"]) == ["BCS-00000002", "BCS-00000005"] and len(part.history.features) == 2 and len(part.history.trusted_until) == 2
        assert part.meta["passes_recording_checks"].tolist() == [False, True]


class TestScorer:
    def world(self, tmp_path):
        from benchmarks.history_ablation.score import Scorer
        prep = prepare(history(tmp_path), development_end=END)
        opened = prep.cases["opened_at"]
        folds = [Fold("a", T("2026-09-01"), T("2026-09-15")), Fold("b", T("2026-09-15"), T("2026-09-29"))]
        name = pd.Series("", index=prep.cases.index, dtype="object")
        for fold in folds:
            name[(opened >= fold.train_cutoff) & (opened < fold.test_end)] = fold.name
        rows = np.flatnonzero((name != "").to_numpy())
        scorer = Scorer(prep, rows, name.to_numpy()[rows])
        labels = prep.labels.iloc[rows].reset_index(drop=True)
        seven = labels["closed_within_7d"].fillna(0.0).to_numpy()
        from b311.target import BIN_EDGES_DAYS
        # A forecast that knows the 7-day answer (and says the same at every horizon), and one that always says one half.
        knowing = np.repeat(np.clip(seven, 0.05, 0.95).reshape(-1, 1), len(BIN_EDGES_DAYS), axis=1)
        scorer.add("knowing", knowing); scorer.add("half", np.full_like(knowing, 0.5))
        return scorer, labels

    def test_the_better_forecast_wins_on_the_same_requests_in_every_fold(self, tmp_path):
        scorer, labels = self.world(tmp_path)
        result = scorer.paired("knowing", "half", horizons=(7,))
        assert result["difference"] < 0 and result["ci_high"] < 0 and result["brier"] < result["reference_brier"] == pytest.approx(0.25)
        assert result["n_cases"] == int(labels["closed_within_7d"].notna().sum()), "only requests whose answer is known are scored"
        assert scorer.mean("half", horizons=(7,))["brier"] == pytest.approx(0.25)

    def test_a_group_too_small_to_judge_is_not_judged(self, tmp_path):
        scorer, labels = self.world(tmp_path)
        few = np.zeros(len(labels), dtype=bool); few[:20] = True
        assert scorer.paired("knowing", "half", few, horizons=(7,)) is None
        assert scorer.paired("knowing", "half", few, horizons=(7,), min_cases=10) is not None

    def test_folds_better_counts_folds_on_the_primary_metric(self, tmp_path):
        scorer, _ = self.world(tmp_path)
        assert scorer.folds_better("half", "half") == 0, "a tie is not a win"
        assert 0 <= scorer.folds_better("knowing", "half") <= 2
