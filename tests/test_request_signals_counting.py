"""Tests for the nested counting replay and the intake watch of the request-signals research.

The replay is only worth having if it gives what the release code gives
when that code is run morning by morning on the as-of view, and if
nothing that happens after a morning can change a forecast made from it.
All cases, descriptions and case numbers are invented.
"""

import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.adapters import adapt_new_system
from b311.asof import as_of
from b311.experiments import prepare
from b311.features import daily_cutoffs, information_cutoff
from b311.models import EmpiricalCurve, StratifiedCurve, bin_counts, time_slot
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.target import BIN_EDGES_DAYS, cumulative_incidence, outcome_frame
from benchmarks.request_signals import common, intake_watch
from benchmarks.request_signals.counting import Level, Replay, brier_at, labels_at, primary_loss
from tests.test_adapters import new_row, write_csv
from tests.test_target_and_features import history_rows, stamp

T = pd.Timestamp
END = T("2026-10-19 00:00")
FIRST_TEST_DAY = T("2026-09-21 00:00")


def make_rows(change_after=None):
    """Three made-up services. With ``change_after`` every event after that moment is rewritten: a different world from then on."""
    rows = history_rows(start="2026-06-01 10:00:00", days=139)
    rows += history_rows(start="2026-06-01 07:15:00", days=139, per_day=4, service="Litter & Debris", neighborhood="Roxbury", id_base=50000)
    start = T("2026-06-01")
    for d in range(139):
        for i in range(5):
            opened = start + pd.Timedelta(days=d, hours=9, minutes=30 + 170 * i)
            closed = opened + pd.Timedelta(hours=3 + i) if (d + i) % 7 else None
            rows.append(new_row(f"BCS-{80000 + d * 5 + i:08d}", stamp(opened), stamp(closed) if closed is not None else "",
                                service_name="Illegal Parking", case_topic="Illegal Parking", neighborhood="Roxbury" if i % 2 else "Dorchester"))
    if change_after is None:
        return rows
    out = []
    for row in rows:
        opened = T(row["open_date"][:-3])
        closed = T(row["close_date"][:-3]) if row["close_date"] else None
        row = dict(row)
        if opened >= change_after:
            continue                                            # the case never existed
        if closed is None or closed >= change_after:
            row["close_date"] = stamp(change_after + pd.Timedelta(minutes=1))   # everything still open then closes a minute later
            row["case_status"] = "Closed"
            row["closure_reason"] = "Resolved"
        out.append(row)
    burst = change_after + pd.Timedelta(hours=1)
    for i in range(300):                                        # and a burst of quick new cases arrives
        out.append(new_row(f"BCS-{900000 + i:08d}", stamp(burst + pd.Timedelta(minutes=i)), stamp(burst + pd.Timedelta(minutes=i + 5)),
                           service_name="Illegal Parking", case_topic="Illegal Parking", neighborhood="Roxbury"))
    return out


def build(tmp_path, rows, end=END):
    cases, _ = adapt_new_system(write_csv(tmp_path / "new.csv", NEW_SYSTEM_COLUMNS, rows))
    return prepare(as_of(cases, end).reset_index(drop=True), development_end=end)


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    return build(tmp_path_factory.mktemp("counting"), make_rows())


@pytest.fixture(scope="module")
def setup(prep):
    opened = prep.cases["opened_at"]
    rows = np.flatnonzero(((opened >= FIRST_TEST_DAY) & (opened < END)).to_numpy())
    mornings = daily_cutoffs(FIRST_TEST_DAY, END)
    return Replay(prep, rows, mornings), rows


def release_forecasts(prep, rows, make_model):
    """The release code, refitted on the as-of view of every morning: the slow and obvious way."""
    opened = prep.cases["opened_at"]
    cutoff_of = information_cutoff(opened.iloc[rows])
    out = np.full((len(rows), len(BIN_EDGES_DAYS)), np.nan)
    for cutoff in sorted(cutoff_of.unique()):
        train = (opened < cutoff).to_numpy()
        then = as_of(prep.cases[train], cutoff)
        model = make_model().fit(prep.features[train].reset_index(drop=True), outcome_frame(then, cutoff).reset_index(drop=True))
        here = np.flatnonzero((cutoff_of == cutoff).to_numpy())
        out[here] = model.predict_cif(prep.features.iloc[rows[here]].reset_index(drop=True))
    return out


def test_the_service_level_equals_the_reference_model(prep, setup):
    replay, rows = setup
    mine = replay.nested([])
    theirs = release_forecasts(prep, rows, lambda: EmpiricalCurve(group_column="service"))
    assert mine.shape == theirs.shape and np.allclose(mine, theirs, atol=1e-10)


def test_one_split_equals_the_released_time_slot_curve(prep, setup):
    replay, rows = setup
    levels = replay.nested([replay.slot_level()], return_all_levels=True)
    assert np.allclose(levels[1], release_forecasts(prep, rows, lambda: StratifiedCurve(split="time_slot")), atol=1e-10)
    assert np.allclose(levels[0], release_forecasts(prep, rows, lambda: EmpiricalCurve(group_column="service")), atol=1e-10)


def test_adding_a_split_below_does_not_disturb_the_levels_above(prep, setup):
    replay, rows = setup
    constant = Level("nothing", np.zeros(len(prep.cases), dtype="int64"), 1, prior=50.0)
    with_it = replay.nested([replay.slot_level(), constant], return_all_levels=True)
    without = replay.nested([replay.slot_level()], return_all_levels=True)
    assert np.allclose(with_it[0], without[0], atol=1e-12) and np.allclose(with_it[1], without[1], atol=1e-12)
    # A cell that holds exactly its parent's cases is not its parent: it is pulled toward the parent, and the parent was itself pulled
    # toward the service. So it sits between the parent and the cell's own raw share, never outside them.
    slot_only_light = replay.nested([Level("time slot", replay.slot_level().code, 3, prior=1e-9)])     # almost no pull: the raw share
    low = np.minimum(with_it[1], slot_only_light) - 1e-9; high = np.maximum(with_it[1], slot_only_light) + 1e-9
    hazard_level = with_it[2][:, 0]                                                                  # the first interval is a plain share
    assert ((hazard_level >= low[:, 0]) & (hazard_level <= high[:, 0])).all()


def test_two_nested_splits_equal_the_formula_applied_by_hand_to_the_release_code(prep, setup):
    """Service, then time slot, then neighborhood: each cell's counts plus 50 imaginary cases of the released time-slot curve."""
    replay, rows = setup
    slot = replay.slot_level()
    hood = replay.column_level("neighborhood", prep.cases["neighborhood"])
    mine = replay.nested([slot, hood])
    opened = prep.cases["opened_at"]
    cutoff_of = information_cutoff(opened.iloc[rows])
    cell_of = (prep.cases["service_raw"].astype(str) + "|" + pd.Series(time_slot(prep.features)).astype(str) + "|" + prep.cases["neighborhood"].astype(str)).to_numpy()
    by_hand = np.full(mine.shape, np.nan)
    for cutoff in sorted(cutoff_of.unique()):
        train = (opened < cutoff).to_numpy()
        then = as_of(prep.cases[train], cutoff)
        outcomes = outcome_frame(then, cutoff).reset_index(drop=True)
        parent = StratifiedCurve(split="time_slot").fit(prep.features[train].reset_index(drop=True), outcomes)
        counts = bin_counts(outcomes, cell_of[train])
        here = np.flatnonzero((cutoff_of == cutoff).to_numpy())
        parent_closed, parent_competing = parent.predict_hazards(prep.features.iloc[rows[here]].reset_index(drop=True))
        own = np.zeros((len(here), 3, len(BIN_EDGES_DAYS)))
        for i, cell in enumerate(cell_of[rows[here]]):
            if cell in counts.index.get_level_values(0):
                table = counts.loc[cell].reindex(range(len(BIN_EDGES_DAYS))).fillna(0.0)
                own[i] = table[["at_risk", "closed", "competing"]].to_numpy().T
        closed = (own[:, 1] + 50.0 * parent_closed) / (own[:, 0] + 50.0)
        competing = (own[:, 2] + 50.0 * parent_competing) / (own[:, 0] + 50.0)
        by_hand[here] = cumulative_incidence(closed, competing)
    assert np.allclose(mine, by_hand, atol=1e-10)
    assert (np.diff(mine, axis=1) >= -1e-12).all() and (mine >= 0).all() and (mine <= 1).all()            # a closing curve never falls
    service = prep.cases["service_raw"].astype(str).to_numpy()[rows]
    assert not np.allclose(mine[service == "Illegal Parking"], replay.nested([slot])[service == "Illegal Parking"], atol=1e-4)   # the split does something


def test_an_empty_cell_takes_its_parent(prep, setup):
    replay, rows = setup
    code = np.zeros(len(prep.cases), dtype="int64")
    code[rows[:3]] = 1                                         # three test requests fall into a cell that no earlier case is in
    odd = Level("rare", code, 2, prior=50.0)
    levels = replay.nested([odd], return_all_levels=True)
    first_morning = replay.morning_of[:3].min()
    earliest = [i for i in range(3) if replay.morning_of[i] == first_morning]
    assert np.allclose(levels[1][earliest], levels[0][earliest], atol=1e-12)


def test_nothing_that_happens_after_a_morning_can_change_a_forecast_made_from_it(tmp_path, prep, setup):
    """The brief's leakage test for the replay: rewrite the future, keep the forecast."""
    replay, rows = setup
    opened = prep.cases["opened_at"]
    change = T("2026-10-05 08:30")                             # a morning cutoff in the middle of the test window
    other = build(tmp_path, make_rows(change_after=change))
    before_change = (information_cutoff(opened.iloc[rows]) <= change).to_numpy()
    keys = prep.cases["case_id"].iloc[rows[before_change]].tolist()
    # only requests that still exist in the rewritten world can be compared: those opened before the change
    position = {k: i for i, k in enumerate(other.cases["case_id"].tolist())}
    kept = [i for i, k in enumerate(keys) if k in position]
    assert len(kept) > 100
    other_rows = np.array([position[keys[i]] for i in kept])
    other_replay = Replay(other, other_rows, replay.mornings)
    for levels_of in (lambda r, p: [], lambda r, p: [r.slot_level()], lambda r, p: [r.slot_level(), r.column_level("neighborhood", p.cases["neighborhood"])]):
        mine = replay.nested(levels_of(replay, prep))[np.flatnonzero(before_change)[kept]]
        theirs = other_replay.nested(levels_of(other_replay, other))
        assert np.allclose(mine, theirs, atol=1e-12)
    # and the rewrite is a real one: forecasts made after the change do differ
    after = np.flatnonzero(~before_change)
    after_keys = prep.cases["case_id"].iloc[rows[after]].tolist()
    assert not set(after_keys) & set(position)                 # those requests do not even exist in the other world


def test_whether_a_request_counts_depends_on_the_calendar_not_on_how_it_ended(prep, setup):
    replay, rows = setup
    follow = prep.outcomes["follow_up_days"].iloc[rows].to_numpy()
    for horizon in (1 / 3, 1, 7):
        label = labels_at(prep, rows, horizon)
        assert np.array_equal(np.isnan(label), follow < horizon)
    cif = replay.nested([])
    loss = primary_loss(cif, prep, rows)
    assert np.array_equal(np.isnan(loss), follow < 7)
    known = ~np.isnan(loss)
    by_hand = np.mean([(cif[known, list(BIN_EDGES_DAYS).index(float(h))] - labels_at(prep, rows, h)[known]) ** 2 for h in (1, 3, 7)], axis=0)
    assert np.allclose(loss[known], by_hand)
    assert np.allclose(brier_at(cif, prep, rows, 1 / 3)[~np.isnan(labels_at(prep, rows, 1 / 3))],
                       (cif[:, list(BIN_EDGES_DAYS).index(1 / 3)] - labels_at(prep, rows, 1 / 3))[~np.isnan(labels_at(prep, rows, 1 / 3))] ** 2)


# ---------------------------------------------------------------------------
# The intake watch
# ---------------------------------------------------------------------------

SALT = b"a-test-salt"
SEEN = T("2026-12-23 15:00:05")


def live_row(**changes):
    row = {"service_request_id": "BCS-09000001", "status": "open", "service_name": "Other", "service_code": "fdd312ca",
           "description": "Red hatchback on the crosswalk at 9 Oak St, plate 7QRS12", "requested_datetime": "2026-12-23T14:58:00Z",
           "updated_datetime": "2026-12-23T14:58:50Z", "address": "9 Oak St", "lat": 42.3, "long": -71.1, "media_url": "https://example.invalid/a.jpg",
           "token": "00000000-0000-4000-8000-000000000000",
           "extended_attributes": {"photos": [{"media_url": "https://example.invalid/a.jpg", "title": "Photo Added", "created_at": "2026-12-23T14:58:48Z"}]}}
    row.update(changes)
    return row


def test_an_observation_keeps_no_words_no_place_and_no_picture():
    line = intake_watch.observe(live_row(), SEEN, SALT)
    text = json.dumps(line)
    for secret in ("hatchback", "crosswalk", "Oak", "7QRS12", "42.3", "-71.1", "example.invalid", "00000000-0000"):
        assert secret not in text
    assert line["has_description"] and line["n_words"] == 10 and len(line["description_fingerprint"]) == 16
    assert line["photo_offsets_seconds"] == [48.0] and line["service_name"] == "Other" and line["status"] == "open"


def test_the_fingerprint_notices_an_edit_and_means_nothing_without_the_salt():
    first = intake_watch.observe(live_row(), SEEN, SALT)
    same = intake_watch.observe(live_row(updated_datetime="2026-12-23T16:00:00Z"), SEEN, SALT)
    edited = intake_watch.observe(live_row(description="Red hatchback on the crosswalk, still here"), SEEN, SALT)
    other_salt = intake_watch.observe(live_row(), SEEN, b"another-salt")
    assert first["description_fingerprint"] == same["description_fingerprint"]
    assert first["description_fingerprint"] != edited["description_fingerprint"]
    assert first["description_fingerprint"] != other_salt["description_fingerprint"]
    assert not intake_watch.changed(first, same)                      # an update time alone is not a tracked change
    assert intake_watch.changed(first, edited) and intake_watch.changed(None, first)


class FakeFeed:
    def __init__(self, pages):
        self.pages, self.calls = list(pages), []

    def requests(self, **filters):
        self.calls.append(filters)
        return self.pages.pop(0) if self.pages else []


def test_a_poll_writes_a_line_only_when_something_tracked_changed():
    start = datetime(2026, 12, 23, 14, 55, tzinfo=timezone.utc); end = datetime(2026, 12, 23, 15, 0, tzinfo=timezone.utc)
    last_seen, out = {}, io.StringIO()
    feed = FakeFeed([[live_row()], [live_row(updated_datetime="2026-12-23T15:02:00Z")],
                     [live_row(service_name="Illegal Parking", service_code="3584f86f", status="closed", status_notes="Ticket issued")]])
    first = intake_watch.poll_once(feed, start, end, SALT, last_seen, out)
    second = intake_watch.poll_once(feed, start, end, SALT, last_seen, out)
    third = intake_watch.poll_once(feed, start, end, SALT, last_seen, out)
    assert (first["new_requests"], second["new_requests"] + second["changed_requests"], third["changed_requests"]) == (1, 0, 1)
    lines = [json.loads(t) for t in out.getvalue().splitlines()]
    assert len(lines) == 2 and lines[0]["first_sight"] and not lines[1]["first_sight"]
    assert lines[1]["service_name"] == "Illegal Parking" and lines[1]["has_status_notes"] and "Ticket" not in out.getvalue()
    assert feed.calls[0]["updated_after"] == "2026-12-23T14:55:00Z" and feed.calls[0]["per_page"] == 300


def test_the_summary_measures_first_sight_and_later_changes():
    def line(case, seen, requested, service="Other", status="open", described=True, offsets=(), note=False, fingerprint="aa"):
        return {"case_id": case, "observed_at_utc": T(seen), "requested_utc": T(requested), "updated_utc": T(seen), "service_name": service,
                "service_code": service, "status": status, "has_description": described, "description_fingerprint": fingerprint if described else "",
                "n_words": 5 if described else 0, "photo_offsets_seconds": list(offsets), "has_status_notes": note}
    obs = pd.DataFrame([
        line("BCS-1", "2026-12-23 15:01:00", "2026-12-23 15:00:00"),                                                  # seen after 60 s, no photo yet
        line("BCS-1", "2026-12-23 15:06:00", "2026-12-23 15:00:00", offsets=(55.0,)),                                 # the photo appears
        line("BCS-1", "2026-12-23 17:00:00", "2026-12-23 15:00:00", service="Illegal Parking", status="closed", offsets=(55.0,), note=True),
        line("BCS-2", "2026-12-23 15:11:00", "2026-12-23 15:08:00", service="Pothole", offsets=(50.0,)),              # seen after 180 s, never changes
        line("BCS-3", "2026-12-23 15:01:00", "2026-12-20 09:00:00", status="closed", note=True),                      # an old request that was updated
    ])
    polls = pd.DataFrame({"polled_at": pd.to_datetime(["2026-12-23 15:01", "2026-12-23 15:06", "2026-12-23 15:11", "2026-12-23 17:00"]),
                          "window_start": pd.to_datetime(["2026-12-23 14:54", "2026-12-23 14:59", "2026-12-23 15:04", "2026-12-23 16:53"]),
                          "calls": [1, 1, 1, 1]})
    s = intake_watch.summarise(obs, polls)
    assert s["requests_seen"] == 3 and s["requests_opened_during_the_watch"] == 2          # the old request is not a first sight
    assert s["first_sight_seconds_after_request"]["p50"] == 120.0
    assert s["at_first_sight"] == {"status_open": 1.0, "has_description": 1.0, "has_a_photo": 0.5, "has_status_note": 0.0}
    c = s["changes_after_first_sight"]
    assert c["issue_type_changed"] == 0.5 and c["photo_added_within_10_minutes_of_request"] == 0.5 and c["closed_by_last_sight"] == 0.5
    assert c["description_edited"] == 0.0 and c["description_appeared"] == 0.0


# ---------------------------------------------------------------------------
# Two scales, more splits, and a weighted comparison
# ---------------------------------------------------------------------------

def test_two_scales_with_an_overwhelming_pull_is_the_all_history_curve(prep, setup):
    replay, rows = setup
    levels = [replay.slot_level()]
    plain = replay.nested(levels)
    assert np.allclose(replay.nested(levels, recent_half_life=28.0, recent_strength=1e12), plain, atol=1e-8)
    two_scales = replay.nested(levels, recent_half_life=28.0, recent_strength=200.0)
    assert not np.allclose(two_scales, plain, atol=1e-5)                     # with the release strength it does follow the last weeks
    assert (np.diff(two_scales, axis=1) >= -1e-12).all() and (two_scales >= 0).all() and (two_scales <= 1).all()


def test_replaying_a_few_mornings_at_a_time_gives_the_same_curves(prep, setup):
    replay, rows = setup
    levels = [replay.day_kind_level(), replay.part_of_day_level()]
    assert np.allclose(replay.nested(levels, mornings_per_pass=1), replay.nested(levels, mornings_per_pass=1000), atol=1e-12)
    a = replay.nested(levels, return_all_levels=True, mornings_per_pass=3); b = replay.nested(levels, return_all_levels=True, mornings_per_pass=1000)
    assert all(np.allclose(x, y, atol=1e-12) for x, y in zip(a, b)) and np.allclose(a[-1], replay.nested(levels), atol=1e-12)


def test_kinds_of_day_put_a_holiday_with_sunday_and_its_eve_with_friday(tmp_path):
    rows = []
    for i, (when, _) in enumerate([("2026-09-03 10:00", "Thursday"), ("2026-09-04 10:00", "Friday"), ("2026-09-05 10:00", "Saturday"),
                                   ("2026-09-06 10:00", "Sunday, and the eve of Labor Day"), ("2026-09-07 10:00", "Labor Day, a Monday"),
                                   ("2026-11-10 10:00", "Tuesday, the eve of Veterans Day"), ("2026-11-11 10:00", "Veterans Day"),
                                   ("2026-11-12 23:30", "Thursday night")]):
        rows.append(new_row(f"BCS-{i:08d}", stamp(when), "", service_name="Pothole", case_topic="Pothole", neighborhood="Roxbury"))
    small = build(tmp_path, rows, end=T("2026-11-20 00:00"))
    replay = Replay(small, np.arange(len(small.cases)), daily_cutoffs(T("2026-09-01"), T("2026-11-20")))
    assert replay.day_kind_level().code.tolist() == [0, 1, 2, 3, 3, 1, 3, 0]
    assert replay.part_of_day_level().code.tolist() == [2, 2, 2, 2, 2, 2, 2, 5]


def test_a_weighted_comparison_with_equal_weights_is_the_plain_one():
    rng = np.random.default_rng(3)
    opened = pd.Series(pd.Timestamp("2026-09-01") + pd.to_timedelta(rng.integers(0, 70, 4000), unit="D"))
    a = rng.random(4000); b = a + rng.normal(0.01, 0.05, 4000)
    plain = common.paired(a, b, opened); weighted = common.paired_weighted(a, b, np.ones(4000), opened)
    for key in ("difference", "ci_low", "ci_high"):
        assert weighted[key] == pytest.approx(plain[key], abs=1e-12)
    # weights that switch half of the requests off give the comparison on the other half
    keep = np.arange(4000) % 2 == 0
    half = common.paired(a[keep], b[keep], opened[keep]); masked = common.paired_weighted(a, b, keep.astype(float), opened)
    assert masked["difference"] == pytest.approx(half["difference"], abs=1e-12)
    # and doubling one group's weight moves the answer toward that group
    group = np.arange(4000) < 2000
    b2 = b + np.where(group, 0.05, 0.0)
    even = common.paired_weighted(a, b2, np.ones(4000), opened)["difference"]; tilted = common.paired_weighted(a, b2, np.where(group, 3.0, 1.0), opened)["difference"]
    assert tilted < even < 0


# ---------------------------------------------------------------------------
# A request that is already open
# ---------------------------------------------------------------------------

from benchmarks.request_signals.counting import EDGES, chance_given_still_open


def test_the_chance_given_still_open_is_the_textbook_ratio_with_hand_offs_counted_out():
    closed = np.zeros((3, len(EDGES))); left = np.zeros((3, len(EDGES)))
    five, seven = EDGES.index(5.0), EDGES.index(7.0)
    closed[0, five], closed[0, seven], left[0, five] = 0.50, 0.60, 0.10       # 40% still open at day 5, 10 points close by day 7
    closed[1, five], closed[1, seven] = 0.20, 0.60                            # no hand-offs: 1 - S(7) / S(5) = 1 - 0.4 / 0.8
    closed[2, five], closed[2, seven], left[2, five] = 0.90, 0.905, 0.09      # 1% still open: two tiny numbers, not trusted
    got = chance_given_still_open(closed, left, 5.0, 7.0)
    assert got[0] == pytest.approx(0.25) and got[1] == pytest.approx(0.5) and np.isnan(got[2])
    assert chance_given_still_open(closed, left, 5.0, 7.0, floor=0.001)[2] == pytest.approx(0.5)


def test_the_hand_off_curve_equals_the_release_code_and_never_overlaps_the_closing_curve(prep, setup):
    replay, rows = setup
    closed, left = replay.nested([], with_exits=True)
    assert np.allclose(closed, replay.nested([]), atol=1e-12)
    assert (closed + left <= 1 + 1e-9).all() and (np.diff(left, axis=1) >= -1e-12).all() and left.max() > 0.05
    opened = prep.cases["opened_at"]
    cutoff_of = information_cutoff(opened.iloc[rows])
    cutoff = sorted(cutoff_of.unique())[3]
    train = (opened < cutoff).to_numpy()
    then = as_of(prep.cases[train], cutoff)
    model = EmpiricalCurve(group_column="service").fit(prep.features[train].reset_index(drop=True), outcome_frame(then, cutoff).reset_index(drop=True))
    here = np.flatnonzero((cutoff_of == cutoff).to_numpy())
    hazard_closed, hazard_left = model.predict_hazards(prep.features.iloc[rows[here]].reset_index(drop=True))
    assert np.allclose(left[here], cumulative_incidence(hazard_left, hazard_closed), atol=1e-10)


def test_a_forecast_made_later_is_counted_from_what_was_published_by_then(prep, setup):
    replay, rows = setup
    opened = prep.cases["opened_at"]
    early = rows[(opened.iloc[rows] < END - pd.Timedelta(days=6)).to_numpy()]            # asked five days later, still inside the replayed mornings
    asked = opened.iloc[early] + pd.Timedelta(days=5)
    later = Replay(prep, early, replay.mornings, forecast_at=asked)
    mine = later.nested([])
    cutoff_of = information_cutoff(pd.Series(asked.to_numpy()))
    for cutoff in sorted(cutoff_of.unique())[::4]:
        train = (opened < cutoff).to_numpy()
        then = as_of(prep.cases[train], cutoff)
        model = EmpiricalCurve(group_column="service").fit(prep.features[train].reset_index(drop=True), outcome_frame(then, cutoff).reset_index(drop=True))
        here = np.flatnonzero((cutoff_of == cutoff).to_numpy())
        assert np.allclose(mine[here], model.predict_cif(prep.features.iloc[early[here]].reset_index(drop=True)), atol=1e-10)
    assert not np.allclose(mine, Replay(prep, early, replay.mornings).nested([]), atol=1e-6)        # five more days of history do change the curve


def test_the_table_of_cells_holds_the_curve_a_request_of_that_morning_would_get(prep, setup):
    replay, rows = setup
    levels = [replay.slot_level()]
    opened = prep.cases["opened_at"]
    cutoff_of = information_cutoff(opened.iloc[rows])
    morning = sorted(cutoff_of.unique())[10]
    table, seen = replay.cell_table(levels, morning)
    assert table.shape == (replay.n_services, 3, len(BIN_EDGES_DAYS)) and seen.shape == (replay.n_services, 3)
    per_request = replay.nested(levels)
    here = np.flatnonzero((cutoff_of == morning).to_numpy())
    assert len(here) > 5
    for i in here:
        assert np.allclose(table[replay.service_code[rows[i]], levels[0].code[rows[i]]], per_request[i], atol=1e-12)
    recent, _ = replay.cell_table(levels, morning, recent_half_life=28.0)
    two_scales = replay.nested(levels, recent_half_life=28.0)
    assert np.allclose(recent[replay.service_code[rows[here[0]]], levels[0].code[rows[here[0]]]], two_scales[here[0]], atol=1e-12)
    # every case opened before the morning sits in exactly one cell, except one opened in the hour before it and still open:
    # its first hour is not over, so nothing is known about that interval yet
    before = int((opened < morning).sum()); last_hour = int(((opened < morning) & (opened >= morning - pd.Timedelta(hours=1))).sum())
    assert before - last_hour <= seen.sum() <= before


def test_the_ledger_line_lists_code_files_that_the_commit_does_not_hold(tmp_path, monkeypatch):
    import json
    from benchmarks.request_signals import common

    monkeypatch.setattr(common, "REPORTS", tmp_path)
    monkeypatch.setattr(common, "code_files_not_in_the_commit", lambda: ["benchmarks/request_signals/not_yet_committed.py"])
    common.record_run("a test", {"snapshot_id": "none", "snapshot_content_hash": "none"}, {"setting": 1}, {"result": 2}, 0.5)
    line = json.loads((tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert line["code_files_not_in_the_commit"] == ["benchmarks/request_signals/not_yet_committed.py"]
    assert line["experiment"] == "a test" and line["code"]["commit"]


def test_the_list_of_code_files_is_a_list_of_paths_under_the_code_folders():
    from benchmarks.request_signals import common

    for path in common.code_files_not_in_the_commit():
        assert path.startswith(("b311/", "benchmarks/", "tests/", "(git"))
