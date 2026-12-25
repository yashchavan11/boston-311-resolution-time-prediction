"""Tests for the as-of view (what was knowable at a moment) and the audit report.

The as-of tests encode the central rule of the project: a forecast made at
some moment may use only what had happened and been recorded by then.
"""

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b311.adapters import adapt_legacy, adapt_new_system
from b311.asof import as_of, observed_days
from b311.audit import run_audit
from b311.config import FINAL_HOLDOUT_START
from b311.raw_schema import LEGACY_COLUMNS, NEW_SYSTEM_COLUMNS
from b311.snapshot import SnapshotStore, take_snapshot
from tests.test_adapters import FakeSession, legacy_row, new_row, write_csv


def new_cases(tmp_path, rows, name="new.csv"):
    cases, _ = adapt_new_system(write_csv(tmp_path / name, NEW_SYSTEM_COLUMNS, rows))
    return cases


# ---------------------------------------------------------------------------
# as_of
# ---------------------------------------------------------------------------

class TestAsOf:
    @pytest.fixture
    def three_cases(self, tmp_path):
        """A 9 am request, a 4 pm request the same day, and closures that come later."""
        return new_cases(tmp_path, [
            new_row("BCS-00000001", "2026-11-10 09:00:00+00", "2026-11-12 15:00:00+00"),   # the 9 am request
            new_row("BCS-00000002", "2026-11-10 16:00:00+00", "2026-11-10 18:00:00+00"),   # filed at 4 pm
            new_row("BCS-00000003", "2026-11-09 08:00:00+00", "2026-11-10 08:30:00+00"),   # closed before 9 am
            new_row("BCS-00000004", "2026-11-09 10:00:00+00"),                              # still open
        ])

    def test_view_at_nine_contains_only_what_existed_then(self, three_cases):
        view = as_of(three_cases, pd.Timestamp("2026-11-10 09:00:01"))
        ids = set(view["case_id"])
        assert ids == {"BCS-00000001", "BCS-00000003", "BCS-00000004"}, "the 4 pm request did not exist yet"
        by_id = view.set_index("case_id")
        assert not by_id.at["BCS-00000001", "is_closed"], "its closure two days later is not visible"
        assert pd.isna(by_id.at["BCS-00000001", "closed_at"]) and pd.isna(by_id.at["BCS-00000001", "closed_at_utc"])
        assert by_id.at["BCS-00000001", "closure_class"] == "not_closed"
        assert by_id.at["BCS-00000003", "is_closed"], "a closure before the cutoff is visible"

    def test_later_events_cannot_change_the_earlier_view(self, tmp_path, three_cases):
        cutoff = pd.Timestamp("2026-11-10 09:00:01")
        before = as_of(three_cases, cutoff)
        altered = new_cases(tmp_path, [
            new_row("BCS-00000001", "2026-11-10 09:00:00+00", "2026-12-30 23:00:00+00", closure_reason="Noted"),  # different outcome
            new_row("BCS-00000002", "2026-11-10 16:30:00+00"),                                                   # changed later arrival
            new_row("BCS-00000003", "2026-11-09 08:00:00+00", "2026-11-10 08:30:00+00"),
            new_row("BCS-00000004", "2026-11-09 10:00:00+00", "2026-11-10 12:00:00+00"),                         # closes after cutoff
            new_row("BCS-00000005", "2026-11-10 12:00:00+00", "2026-11-10 12:05:00+00"),                         # brand-new later case
        ], name="altered.csv")
        after = as_of(altered, cutoff)
        pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))

    def test_does_not_modify_its_input(self, three_cases):
        copy = three_cases.copy(deep=True)
        as_of(three_cases, pd.Timestamp("2026-11-10 09:00:01"))
        pd.testing.assert_frame_equal(three_cases, copy)

    def test_publication_delay_hides_recent_events(self, three_cases):
        cutoff = pd.Timestamp("2026-11-10 09:00:01")
        view = as_of(three_cases, cutoff, publication_lag=pd.Timedelta(hours=24))
        # Only events at least a day old are visible: case 3's 08:30 closure is too recent.
        assert set(view["case_id"]) == {"BCS-00000003"}
        assert not view["is_closed"].iloc[0]

    def test_works_on_categorical_columns_and_row_order(self, three_cases):
        frame = three_cases.copy()
        frame["closure_class"] = frame["closure_class"].astype("category")
        shuffled = frame.sample(frac=1.0, random_state=3)
        a = as_of(frame, pd.Timestamp("2026-11-10 09:00:01")).sort_values("case_id").reset_index(drop=True)
        b = as_of(shuffled, pd.Timestamp("2026-11-10 09:00:01")).sort_values("case_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)

    def test_boundary_exactly_at_cutoff_is_excluded(self, three_cases):
        view = as_of(three_cases, pd.Timestamp("2026-11-10 09:00:00"))
        assert "BCS-00000001" not in set(view["case_id"]), "a case opened exactly at the cutoff is not yet known"
        closes_at_cutoff = as_of(three_cases, pd.Timestamp("2026-11-10 08:30:00"))
        assert not closes_at_cutoff.set_index("case_id").at["BCS-00000003", "is_closed"]


class TestObservedDays:
    def test_closed_and_still_open_cases(self, tmp_path):
        cases = new_cases(tmp_path, [
            new_row("BCS-00000001", "2026-11-10 09:00:00+00", "2026-11-12 09:00:00+00"),
            new_row("BCS-00000002", "2026-11-10 09:00:00+00"),
        ])
        out = observed_days(cases, pd.Timestamp("2026-11-14 09:00:00")).set_index(cases["case_id"])
        assert out.at["BCS-00000001", "duration_days"] == pytest.approx(2.0) and out.at["BCS-00000001", "event"] == 1
        # Open after four days: it lasted at least four days. That is all we know.
        assert out.at["BCS-00000002", "duration_days"] == pytest.approx(4.0) and out.at["BCS-00000002", "event"] == 0

    def test_per_case_observation_end(self, tmp_path):
        cases = new_cases(tmp_path, [new_row("BCS-00000001", "2026-11-10 09:00:00+00"),
                                     new_row("BCS-00000002", "2026-11-10 09:00:00+00")])
        ends = pd.Series(pd.to_datetime(["2026-11-11 09:00:00", "2026-11-09 09:00:00"]), index=cases.index)
        out = observed_days(cases, ends)
        assert out["duration_days"].tolist() == [pytest.approx(1.0), 0.0], "follow-up can never be negative"

    def test_view_then_duration_matches_the_cutoff(self, tmp_path):
        cases = new_cases(tmp_path, [new_row("BCS-00000001", "2026-11-10 09:00:00+00", "2026-11-20 09:00:00+00")])
        cutoff = pd.Timestamp("2026-11-13 09:00:00")
        out = observed_days(as_of(cases, cutoff), cutoff)
        assert out["event"].iloc[0] == 0 and out["duration_days"].iloc[0] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# Audit report
# ---------------------------------------------------------------------------

@pytest.fixture
def audited(tmp_path):
    h = FINAL_HOLDOUT_START
    legacy_rows = [legacy_row(101000000000 + i, f"2026-0{1 + i % 6}-{1 + i % 27:02d} 09:{i % 60:02d}:00",
                              f"2026-0{1 + i % 6}-{2 + i % 27:02d} 10:00:00" if i % 4 else "") for i in range(1200)]
    new_rows = []
    for i in range(700):  # development cases, well before the holdout
        opened = pd.Timestamp("2026-10-01 08:00:00") + pd.Timedelta(hours=i)
        closed = opened + pd.Timedelta(hours=30) if i % 5 else None
        new_rows.append(new_row(f"BCS-{i:08d}", f"{opened}+00", f"{closed}+00" if closed is not None else ""))
    # Opened just before the holdout, closed inside it: the closure must be hidden from outcome tables.
    new_rows.append(new_row("BCS-00009001", f"{h - pd.Timedelta(hours=5)}+00", f"{h + pd.Timedelta(days=2)}+00"))
    for i in range(400):  # holdout cases, all closed quickly
        opened = h + pd.Timedelta(hours=i)
        new_rows.append(new_row(f"BCS-{10000 + i:08d}", f"{opened}+00", f"{opened + pd.Timedelta(hours=1)}+00"))
    src = tmp_path / "src"; src.mkdir()
    routes = {
        "https://data.boston.gov/2026.csv": write_csv(src / "l.csv", LEGACY_COLUMNS, legacy_rows).read_bytes(),
        "https://data.boston.gov/new.csv": write_csv(src / "n.csv", NEW_SYSTEM_COLUMNS, new_rows).read_bytes(),
    }
    catalog = {"success": True, "result": {"id": "d", "name": "311-service-requests", "resources": [
        {"id": "r26", "name": "311 Service Requests - 2026", "format": "CSV", "url": "https://data.boston.gov/2026.csv",
         "last_modified": "2026-12-22T14:48:07"},
        {"id": "rnew", "name": "311 Service Requests - NEW SYSTEM", "format": "CSV", "url": "https://data.boston.gov/new.csv",
         "last_modified": "2026-12-22T14:48:42"},
    ]}}
    store = SnapshotStore(tmp_path / "store")
    take_snapshot(store, session=FakeSession(routes), catalog_payload=catalog,
                  now=datetime(2026, 12, 22, 17, tzinfo=timezone.utc), log=lambda _m: None, sleep=lambda _s: None)
    summary = run_audit(store, out_root=tmp_path / "reports", normalized_root=tmp_path / "normalized",
                        log=lambda _m: None)
    return summary, tmp_path / "reports" / summary["snapshot_id"]


class TestAudit:
    def test_counts(self, audited):
        summary, _ = audited
        assert summary["total_rows"] == 1200 + 700 + 1 + 400
        assert summary["holdout_cases_in_snapshot"] == 400
        assert summary["development_cases"] == 1200 + 701
        assert summary["identity"]["ids_shared_between_systems"] == 0

    def test_holdout_months_carry_no_outcome_statistics(self, audited):
        _, folder = audited
        table = pd.read_csv(folder / "source_month.csv")
        december = table[(table["month"] == "2026-12") & (table["source_system"] == "new_system")]
        assert len(december) == 1 and december["cases"].iloc[0] > 0
        assert december["closed_pct_at_holdout_start"].isna().all()
        assert december["development_cases"].iloc[0] == 0

    def test_closures_inside_the_holdout_period_are_hidden(self, audited):
        _, folder = audited
        table = pd.read_csv(folder / "source_month.csv")
        november = table[(table["month"] == "2026-11") & (table["source_system"] == "new_system")].iloc[0]
        # November holds development cases (all of whose visible closures predate the holdout)
        # and holdout cases (every one closed within an hour). If holdout outcomes leaked,
        # the closed share would be far higher than the development cases alone can give.
        services = pd.read_csv(folder / "new_system_services.csv").iloc[0]
        assert services["development_cases"] == 701
        assert services["dev_closed_pct_at_holdout_start"] == pytest.approx(100 * 560 / 701, abs=0.01)
        assert november["closed_pct_at_holdout_start"] < 100.0

    def test_report_contains_no_case_numbers_addresses_or_free_text(self, audited):
        _, folder = audited
        id_like = re.compile(r"BCS-\d{6,8}|\b1010\d{8}\b")
        banned_columns = {"case_id", "case_key", "full_address", "street_name", "location", "latitude",
                          "longitude", "closure_comments", "case_title", "closure_reason"}
        files = list(folder.glob("*"))
        assert len(files) >= 12
        for path in files:
            text = path.read_text(encoding="utf-8")
            assert not id_like.search(text), f"{path.name} contains a case number"
            if path.suffix == ".csv":
                header = set(text.splitlines()[0].split(",")) if text else set()
                assert not header & banned_columns, f"{path.name} has a banned column"

    def test_service_table_has_tiers_and_history(self, audited):
        _, folder = audited
        services = pd.read_csv(folder / "new_system_services.csv")
        assert set(services["provisional_tier"]) <= {"established", "developing", "new", "sparse"}
        assert (services["days_of_steady_history_before_holdout"] >= 0).all()
