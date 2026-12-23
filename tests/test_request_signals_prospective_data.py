"""From a folder of daily copies to the evaluation's tables: the reader, the calendar of publications, and the steps' own refusals.

Every case, file and polygon here is invented. The store is built with the daily collector itself, from invented
files written the way the City writes its own: each day's file shows a case only once it is opened, and shows a
closure only once it has happened.
"""
import csv
import gzip
import hashlib
import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from b311.adapters import adapt_new_system
from b311.asof import as_of
from b311.experiments import prepare
from b311.features import build_features, build_state, daily_cutoffs, information_cutoff
from b311.raw_schema import NEW_SYSTEM_COLUMNS
from b311.serving.predictor import EXPIRED_AFTER_HOURS
from benchmarks.request_signals import report_fields
from benchmarks.request_signals.daily_collection import collect
from benchmarks.request_signals.prospective import data, evaluate, frozen, recipes, run
from tests.test_adapters import new_row, write_csv
from tests.test_target_and_features import stamp

T = pd.Timestamp
FIRST, LAST = date(2026, 10, 5), date(2026, 10, 18)            # the days copies are made on
NOT_PUBLISHED = {date(2026, 10, 9), date(2026, 10, 13), date(2026, 10, 14), date(2026, 10, 15)}
NO_CHECK = {date(2026, 10, 11)}
FETCHED_NEXT_DAY = {date(2026, 10, 7)}
TEAM_CHANGES_ON = date(2026, 10, 12)


def master_rows():
    """Two invented services over three months. Most cases close after some hours or days, a few never do."""
    rows, k = [], 0
    start = T("2026-07-20")
    for d in range(91):
        for i in range(14):
            opened = start + pd.Timedelta(days=d, hours=7, minutes=55 * i)
            service = "Illegal Parking" if i % 2 else "Litter & Debris"
            closed = None if k % 9 == 0 else opened + pd.Timedelta(hours=3 + (k % 5) * 20)
            rows.append(new_row(f"BCS-{k:08d}", stamp(opened), stamp(closed) if closed is not None else "", service_name=service, case_topic=service,
                                neighborhood="Roxbury" if k % 3 else "Dorchester", report_source="BOS311" if k % 4 else "Constituent Call",
                                latitude="42.30" if k % 10 else "", longitude="-71.06" if k % 10 else "", assigned_team="Team A"))
            k += 1
    return rows


def file_as_of(rows, cutoff: pd.Timestamp, team_b_for=()):
    """The City's file as it would be written at ``cutoff``: later cases absent, later closures not shown."""
    out = []
    for row in rows:
        opened = T(row["open_date"][:19])
        if opened >= cutoff:
            continue
        row = dict(row)
        if row["close_date"] and T(row["close_date"][:19]) >= cutoff:
            row.update(close_date="", case_status="In progress", closure_reason="")
        if row["case_id"] in team_b_for:
            row["assigned_team"] = "Team B"
        out.append(row)
    return out


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("copies")
    store, rows = root / "store", master_rows()
    moved = {row["case_id"] for row in rows if "2026-10-06" <= row["open_date"][:10] <= "2026-10-08"}
    moved = set(sorted(moved)[:14])
    day = FIRST
    while day <= LAST:
        if day not in NO_CHECK:
            cutoff = T(day) + pd.Timedelta(hours=8, minutes=30)
            if day in NOT_PUBLISHED:
                collect.append_line(store / "runs.jsonl", {"boston_date": day.isoformat(), "outcome": "unchanged, by the catalog"})
            else:
                raw = write_csv(root / f"city-{day}.csv", NEW_SYSTEM_COLUMNS, file_as_of(rows, cutoff, moved if day >= TEAM_CHANGES_ON else ()))
                got = {"sha256": collect.file_sha256(raw), "size_bytes": raw.stat().st_size}
                fetched = datetime(day.year, day.month, day.day + (1 if day in FETCHED_NEXT_DAY else 0), 16, tzinfo=timezone.utc)
                collect.keep_copy(store, raw, got, {"last_modified": f"{day.isoformat()}T14:00:00"}, fetched, "collected")
                collect.append_line(store / "runs.jsonl", {"boston_date": fetched.date().isoformat(), "outcome": "kept"})
        day = date.fromordinal(day.toordinal() + 1)
    copies = data.open_store(store)
    final = data.final_copy(copies, LAST)
    cases, _ = data.new_system_cases(copies, final, root / "scratch")
    end = data.table_end(final)
    prep, state = data.prepare_open(data.combine(cases), end)
    return {"root": root, "store": store, "copies": copies, "final": final, "prep": prep, "state": state, "end": end, "rows": rows, "moved": moved}


# ---- the folder of copies -----------------------------------------------------------------------------------------------------------

def test_the_store_is_read_with_every_copy_checked(world):
    copies = world["copies"]
    assert len(copies.manifest) == 14 - len(NOT_PUBLISHED) - len(NO_CHECK) and copies.set_aside == []
    assert [data.published_day(e) for e in copies.manifest] == sorted(data.published_day(e) for e in copies.manifest)
    assert data.published_day(world["final"]) == LAST
    assert T("2026-10-17 12:00:00") < world["end"] <= T("2026-10-18 08:30:00")                       # 08:30 on the day of publication, or the file's last event if that is earlier


def test_a_copy_that_was_changed_or_lost_stops_everything(world, tmp_path):
    import shutil
    broken = tmp_path / "store"
    shutil.copytree(world["store"], broken)
    victim = sorted((broken / "snapshots").glob("*.gz"))[3]
    victim.write_bytes(victim.read_bytes()[:-20] + b"x" * 20)
    with pytest.raises(data.StoreProblem, match="missing or changed"):
        data.open_store(broken)
    victim.unlink()
    with pytest.raises(data.StoreProblem, match="missing or changed"):
        data.open_store(broken)
    with pytest.raises(data.StoreProblem, match="holds no copy"):
        data.open_store(tmp_path / "nothing here")


def test_no_final_copy_before_its_day(world):
    with pytest.raises(data.StoreProblem, match="no copy published on or after 02 March 2027"):
        data.final_copy(world["copies"], date(2027, 3, 2))


def test_a_copy_reads_through_the_product_s_adapter_like_the_file_it_was_made_from(world, tmp_path):
    copies, final = world["copies"], world["final"]
    from_copy, _ = data.new_system_cases(copies, final, tmp_path / "scratch")
    from_file, _ = adapt_new_system(world["root"] / f"city-{LAST}.csv")
    pd.testing.assert_frame_equal(from_copy, from_file)
    assert not list((tmp_path / "scratch").iterdir())                                # the full-layout file is gone again


def test_the_table_is_the_product_s_own_for_a_period_in_development(world):
    copies, final, prep = world["copies"], world["final"], world["prep"]
    cases, _ = adapt_new_system(world["root"] / f"city-{LAST}.csv")
    theirs = prepare(data.combine(cases), development_end=world["end"])
    pd.testing.assert_frame_equal(prep.features, theirs.features)
    pd.testing.assert_frame_equal(prep.outcomes, theirs.outcomes)
    pd.testing.assert_frame_equal(prep.cases, theirs.cases)
    assert data.EXPIRED_AFTER_HOURS == EXPIRED_AFTER_HOURS == 96.0


# ---- the calendar of publications ---------------------------------------------------------------------------------------------------------

def test_each_day_is_told_apart(world):
    days = data.calendar(world["copies"], FIRST, LAST).set_index("day")
    assert days.loc["2026-10-05"].tolist()[:3] == ["yes", "yes", "as expected"]
    assert days.loc["2026-10-07", "city_published"] == "yes" and days.loc["2026-10-07", "same_day_copy"] == "no"          # fetched the next morning
    for day in NOT_PUBLISHED:
        assert days.loc[day.isoformat(), "city_published"] == "no" and days.loc[day.isoformat(), "schema"] == "no copy"
    assert days.loc["2026-10-11", "city_published"].startswith("not known")
    assert data.same_day_copies(world["copies"], FIRST, LAST) == 14 - len(NOT_PUBLISHED) - len(NO_CHECK) - len(FETCHED_NEXT_DAY)


def test_a_request_filed_on_a_day_without_a_file_uses_the_last_one_there_was(world):
    prep, state = world["prep"], world["state"]
    opened_all = pd.to_datetime(prep.cases["opened_at"])
    rows = np.flatnonzero(((opened_all >= "2026-10-06") & (opened_all < "2026-10-17")).to_numpy())
    opened = opened_all.iloc[rows].reset_index(drop=True)
    days = data.calendar(world["copies"], date(2026, 10, 5), date(2026, 10, 17))
    scheduled = information_cutoff(opened)
    used = data.cutoff_used(opened, days)
    on_the_9th = scheduled == T("2026-10-09 08:30")
    assert on_the_9th.any() and (used[on_the_9th] == T("2026-10-08 08:30")).all()
    three_missed = scheduled == T("2026-10-15 08:30")
    assert three_missed.any() and (used[three_missed] == T("2026-10-12 08:30")).all()                  # 13, 14 and 15 October had no file
    not_checked = scheduled == T("2026-10-11 08:30")
    assert (used[not_checked] == scheduled[not_checked]).all()                                          # a day nobody looked at is not treated as missing
    assert (used[~(on_the_9th | three_missed | (scheduled == T("2026-10-13 08:30")) | (scheduled == T("2026-10-14 08:30")))] ==
            scheduled[~(on_the_9th | three_missed | (scheduled == T("2026-10-13 08:30")) | (scheduled == T("2026-10-14 08:30")))]).all()

    features, not_answered = data.inputs_at(prep, state, rows, used)
    untouched = (used == scheduled).to_numpy()
    pd.testing.assert_frame_equal(features[untouched].reset_index(drop=True), prep.features.iloc[rows[untouched]].reset_index(drop=True))
    assert list(features.dtypes) == list(prep.features.dtypes)

    # What a service holding only the file of 8 October would have computed for the requests of the 9th, built independently from that day's own view.
    here = np.flatnonzero(on_the_9th.to_numpy())
    cutoff = T("2026-10-08 08:30")
    view = as_of(prep.cases, cutoff)
    old_state = build_state(view, daily_cutoffs(view["opened_at"].min(), cutoff), valid_until=cutoff)
    requests = pd.DataFrame({"service": prep.cases["service_raw"].astype("object").iloc[rows[here]].to_numpy(), "neighborhood": prep.cases["neighborhood"].astype("object").iloc[rows[here]].to_numpy(),
                             "opened_at": opened.iloc[here].to_numpy()})
    pd.testing.assert_frame_equal(features.iloc[here].reset_index(drop=True), build_features(requests, old_state, live=True), check_dtype=False)
    assert (features["state_age_hours"].iloc[here] > 27.5).all() and (features["state_age_hours"].iloc[here] <= 51.5).all()

    age = features["state_age_hours"].to_numpy()
    assert (not_answered == (age > 96.0)).all() and not_answered.any() and not_answered.sum() < three_missed.sum() + 1
    assert set(np.flatnonzero(not_answered)) <= set(np.flatnonzero(three_missed.to_numpy()))            # only after three days without a file


def test_the_counting_curve_of_such_a_request_is_the_one_of_the_older_morning(world):
    prep = world["prep"]
    opened_all = pd.to_datetime(prep.cases["opened_at"])
    rows = np.flatnonzero(((opened_all >= "2026-10-06") & (opened_all < "2026-10-17")).to_numpy())
    opened = opened_all.iloc[rows].reset_index(drop=True)
    days = data.calendar(world["copies"], date(2026, 10, 5), date(2026, 10, 17))
    used = data.cutoff_used(opened, days)
    where = np.zeros(len(prep.cases), dtype="int64")
    plain = recipes.counting_curves(prep, rows, where)
    replayed = recipes.counting_curves(prep, rows, where, counted_at=data.counted_at(opened, used))
    scheduled = information_cutoff(opened)
    same = (used == scheduled).to_numpy()
    for name in recipes.COUNTING:
        np.testing.assert_allclose(replayed[name][same], plain[name][same])
    service = prep.cases["service_raw"].astype("object").iloc[rows].to_numpy()
    late = np.flatnonzero((scheduled == T("2026-10-09 08:30")).to_numpy() & (service == "Illegal Parking"))
    day_before = np.flatnonzero((scheduled == T("2026-10-08 08:30")).to_numpy() & (service == "Illegal Parking"))
    np.testing.assert_allclose(replayed["reference"][late], np.repeat(plain["reference"][day_before[:1]], len(late), axis=0))
    assert not np.allclose(plain["reference"][late[0]], plain["reference"][day_before[0]])            # the scheduled morning would have given another curve


# ---- what the daily copies say about the file -------------------------------------------------------------------------------------------------

def test_what_changed_between_a_case_s_first_copy_and_the_final_file(world):
    changed = data.first_copy_against_final(world["copies"], world["final"], T("2026-10-05"), T("2026-10-17 23:59:59")).set_index("field")
    assert changed.loc["assigned_team", "cases_that_differ"] == 14 and changed.loc["service_name", "cases_that_differ"] == 0
    assert changed["cases_compared"].nunique() == 1 and changed["cases_compared"].iloc[0] > 100


def channel_store(tmp_path, changed: int, of: int = 4000):
    """Two days of an invented file with ``of`` open cases, of which ``changed`` have another channel on the second day."""
    store = tmp_path / f"store{changed}"
    for number, day in enumerate(("2026-10-05", "2026-10-06")):
        rows = [new_row(f"BCS-{k:08d}", f"2026-10-0{1 + k % 3} 10:00:00.000+00", report_source="Constituent Call" if number and k < changed else "BOS311") for k in range(of)]
        raw = write_csv(tmp_path / f"channel-{changed}-{day}.csv", NEW_SYSTEM_COLUMNS, rows)
        collect.keep_copy(store, raw, {"sha256": collect.file_sha256(raw), "size_bytes": raw.stat().st_size}, {"last_modified": f"{day}T14:00:00"},
                          datetime.fromisoformat(f"{day}T16:00:00+00:00"), "collected")
    return data.open_store(store)


@pytest.mark.parametrize("changed, within, written", [(0, True, 0.0), (3, True, "held back by the small-group rule"), (4, True, "held back by the small-group rule"),
                                                      (5, False, "held back by the small-group rule"), (40, False, 0.01)])
def test_a_channel_that_changes_between_two_copies_is_measured_on_the_cases_open_on_the_earlier_day(tmp_path, changed, within, written):
    out = data.channel_changes(channel_store(tmp_path, changed), date(2026, 10, 5), date(2026, 10, 6), evaluate.MAX_CHANNEL_CHANGE)
    assert out["pairs_of_daily_copies_compared"] == 1 and out["channel_change_within_the_limit"] is within
    assert out["largest_share_of_open_cases_whose_channel_changed"] == written                          # a share from 1 to 10 cases is never written


def test_with_no_two_copies_nothing_is_said_about_the_channel(world):
    out = data.channel_changes(world["copies"], date(2027, 1, 1), date(2027, 1, 31), evaluate.MAX_CHANNEL_CHANGE)
    assert out == {"pairs_of_daily_copies_compared": 0, "channel_change_within_the_limit": "not checked", "largest_share_of_open_cases_whose_channel_changed": "not checked"}


# ---- street or open space ---------------------------------------------------------------------------------------------------------------------

def square(west, south, size=0.02, properties=None):
    ring = [[west, south], [west + size, south], [west + size, south + size], [west, south + size], [west, south]]
    return {"type": "Feature", "properties": properties or {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def test_place_is_read_from_the_copy_s_coordinates_and_a_missing_point_is_its_own_group(world):
    prep = world["prep"]
    inside = data.place_codes(world["copies"], world["final"], prep.cases["case_id"], [square(-71.07, 42.29)])
    outside = data.place_codes(world["copies"], world["final"], prep.cases["case_id"], [square(-70.0, 41.0)])
    number = prep.cases["case_id"].str.slice(4).astype(int).to_numpy()
    assert (inside[number % 10 == 0] == 2).all() and (inside[number % 10 != 0] == 1).all()
    assert (outside[number % 10 == 0] == 2).all() and (outside[number % 10 != 0] == 0).all()


def test_the_polygon_fingerprint_sees_shapes_and_nothing_else(tmp_path):
    a, b = square(-71.07, 42.29, properties={"name": "one"}), square(-71.2, 42.4, properties={"name": "two"})
    assert data.geometry_hash([a, b]) == data.geometry_hash([dict(b, properties={"name": "renamed"}), a])
    assert data.geometry_hash([a, b]) != data.geometry_hash([a, square(-71.2, 42.4001)])
    other = tmp_path / "layer.geojson"
    other.write_text(json.dumps({"type": "FeatureCollection", "features": [a, b]}), encoding="utf-8")
    with pytest.raises(data.StoreProblem, match="not the copy of 23 December 2026"):
        data.frozen_layer(other)
    facts = data.is_the_frozen_layer(other)
    assert facts["same_bytes"] is False and facts["same_polygons"] is False and facts["features"] == 2
    assert len(data.OPEN_SPACE_SHA256) == 64 and len(data.OPEN_SPACE_POLYGONS) == 64


# ---- the recipes are the protocol's, and the steps refuse what they should --------------------------------------------------------------------------

def test_the_recipe_files_are_those_of_the_protocol_commit(tmp_path):
    assert frozen.verify() == []
    listed = frozen.listed()
    assert len(listed) >= 70 and "b311/models.py" in listed and "benchmarks/request_signals/counting.py" in listed
    import shutil
    for path in ("b311/models.py", "benchmarks/request_signals/counting.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frozen.ROOT / path, tmp_path / path)
    (tmp_path / "b311/models.py").write_text((tmp_path / "b311/models.py").read_text(encoding="utf-8").replace("n_rounds: int = 400", "n_rounds: int = 401"), encoding="utf-8")
    wrong = frozen.verify(tmp_path)
    assert "b311/models.py: differs from the protocol commit" in wrong and "benchmarks/request_signals/counting.py: differs from the protocol commit" not in wrong
    assert sum(line.endswith("missing") for line in wrong) == len(listed) - 2
    assert frozen.blob_id(b"a\r\nb\r\n") == frozen.blob_id(b"a\nb\n")                                # a Windows checkout gives the same fingerprint


def test_trees_fitted_from_rows_on_disk_are_the_trees_fitted_from_the_same_rows_in_memory(world, tmp_path):
    prep = world["prep"]
    x = prep.features.iloc[:900].reset_index(drop=True).assign(from_legacy_system=0.0)
    y = prep.outcomes.iloc[:900].reset_index(drop=True)
    x.to_parquet(tmp_path / "x.parquet", index=False); y.to_parquet(tmp_path / "y.parquet", index=False)
    in_memory = recipes.trees_to_text(recipes.fit_frames(x, y, rounds=5, threads=1))
    from_disk = recipes.trees_to_text(recipes.fit_frames(pd.read_parquet(tmp_path / "x.parquet"), pd.read_parquet(tmp_path / "y.parquet"), rounds=5, threads=1))
    assert in_memory["text"] == from_disk["text"] and in_memory["meta"] == from_disk["meta"]
    again = recipes.trees_from_text(in_memory["text"], in_memory["meta"])
    features = prep.features.iloc[900:1000].reset_index(drop=True).assign(from_legacy_system=0.0)
    np.testing.assert_allclose(again.predict_cif(features), recipes.fit_frames(x, y, rounds=5, threads=1).predict_cif(features))
    with pytest.raises(ValueError, match="do not match"):
        recipes.trees_from_text(in_memory["text"], {**in_memory["meta"], "feature_columns": in_memory["meta"]["feature_columns"][:-1]})


def test_the_protocol_s_run_is_refused_before_2_march_2027(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collect, "utc_now", lambda: datetime(2027, 3, 1, 23, 0, tzinfo=timezone.utc))
    code = run.main(["tables", "--mode", "protocol", "--store", str(world["store"]), "--legacy", str(tmp_path), "--work", str(tmp_path / "work")])
    assert code == 2 and "may not run before 02 March 2027" in capsys.readouterr().out
    monkeypatch.setattr(collect, "utc_now", lambda: datetime(2027, 3, 2, 15, 0, tzinfo=timezone.utc))
    code = run.main(["tables", "--mode", "protocol", "--store", str(world["store"]), "--legacy", str(tmp_path), "--work", str(tmp_path / "work")])
    assert code == 2 and "no copy published on or after 02 March 2027" in capsys.readouterr().out          # the day has come and the file has not
    assert not (tmp_path / "work" / "tables").exists()
    assert run.main(["fit", "--mode", "protocol", "--work", str(tmp_path / "work"), "--which", "refit", "--rounds", "20"]) == 2
    assert "400 rounds" in capsys.readouterr().out


def test_nothing_is_scored_without_a_run_on_record_and_no_run_begins_without_forecasts(tmp_path, capsys):
    assert run.main(["begin", "--mode", "rehearsal", "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out")]) == 2
    assert "no forecasts to score yet" in capsys.readouterr().out
    assert run.main(["score", "--mode", "rehearsal", "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out")]) == 2
    assert "No run is in progress" in capsys.readouterr().out
    assert not (tmp_path / "out" / "evaluation_log.jsonl").exists()


def test_a_changed_recipe_file_stops_the_first_step(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(frozen, "verify", lambda root=None: ["b311/models.py: differs from the protocol commit"])
    code = run.main(["tables", "--mode", "rehearsal", "--store", str(world["store"]), "--legacy", str(tmp_path), "--work", str(tmp_path / "work")])
    assert code == 2 and "not the one of the protocol commit" in capsys.readouterr().out
