"""The daily copy of the City's file: a real run against a server on this computer, with every failure the collector has to survive.

Nothing here reaches the City. The catalog and the file are served from 127.0.0.1 by the test, and every case is invented.
"""
import csv
import gzip
import io
import json
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from benchmarks.request_signals.daily_collection import collect

ADDRESS = "1 Invented Way"
COMMENT = "an invented closing comment"


def invented_rows(n=1200, closed=600, start=datetime(2026, 12, 1, 8, 0, 0), team="Invented Team A"):
    rows = []
    for i in range(n):
        opened = start + timedelta(minutes=17 * i)
        is_closed = i < closed
        rows.append({"case_id": f"BCS-{i:08d}", "open_date": opened.strftime("%Y-%m-%d %H:%M:%S") + ".123+00", "case_topic": "Invented topic",
                     "service_name": "Invented Service" if i % 3 else "Other Invented Service", "assigned_department": "Invented Department",
                     "assigned_team": team, "case_status": "Closed" if is_closed else "In progress", "closure_reason": "Resolved" if is_closed else "",
                     "closure_comments": COMMENT if is_closed else "", "close_date": (opened + timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S") + "+00" if is_closed else "",
                     "target_close_date": (opened + timedelta(days=3)).strftime("%Y-%m-%d %H:%M:%S") + ".123+00", "on_time": "ONTIME" if is_closed else "",
                     "report_source": "Call" if i % 2 else "BOS311", "full_address": f"{ADDRESS}, Boston", "street_number": "1", "street_name": "Invented Way",
                     "zip_code": "02101", "neighborhood": "Invented Hill", "public_works_district": "1", "city_council_district": "1", "fire_district": "1",
                     "police_district": "A1", "ward": "1", "precinct": "0101", "submitted_photo": "", "closed_photo": "", "longitude": "-71.0", "latitude": "42.3"})
    return rows


def as_csv(rows, columns=None, extra=None) -> bytes:
    columns = list(columns or collect.EXPECTED_COLUMNS)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns + ([extra] if extra else []))
    for row in rows:
        writer.writerow([row[c] for c in columns] + (["something new"] if extra else []))
    return out.getvalue().encode("utf-8")


class City:
    """A stand-in for the City's catalog and file, on this computer."""

    def __init__(self):
        self.body = as_csv(invented_rows())
        self.modified = "2026-12-24T15:00:00.000000"
        self.name = "tmp0001.csv"
        self.plan = {"catalog": [], "file": []}            # what the next requests of each kind get, in order; empty means success
        self.hits = {"catalog": 0, "file": 0}
        self.file_host = None
        self.stale_name_once = None                         # the first catalog answer names a file that is already gone
        self.redirect_to = None                             # where the file address redirects, as the City's does to its storage
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                kind = "catalog" if self.path.startswith("/catalog") else "file"
                outer.hits[kind] += 1
                step = outer.plan[kind].pop(0) if outer.plan[kind] else "ok"
                if isinstance(step, int) and not (step == 403 and kind == "file"):
                    self.send_response(step)
                    if step == 429:
                        self.send_header("Retry-After", "120")
                    self.end_headers()
                    return
                if kind == "catalog":
                    listed, outer.stale_name_once = (outer.stale_name_once or outer.name), None
                    host = outer.file_host or f"http://127.0.0.1:{outer.port}"
                    payload = {"success": True, "result": {"name": "311-service-requests", "license_title": "Invented licence", "accrual_periodicity": "R/P1D",
                                                           "metadata_modified": outer.modified,
                                                           "resources": [{"id": "r1", "name": "311 Service Requests - New System", "format": "CSV",
                                                                          "url": f"{host}/file/{listed}", "last_modified": outer.modified},
                                                                         {"id": "r2", "name": "311 Service Requests - 2026", "format": "CSV", "url": f"{host}/file/old.csv",
                                                                          "last_modified": outer.modified}]}}
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                    return
                if not self.path.endswith("/" + outer.name):
                    self.send_response(404); self.end_headers()
                    return
                if outer.redirect_to and self.path.startswith("/file/"):
                    self.send_response(302); self.send_header("Location", outer.redirect_to.format(port=outer.port, name=outer.name)); self.end_headers()
                    return
                if step == 403:
                    body = b'<?xml version="1.0"?><Error><Code>SignatureDoesNotMatch</Code><Message>invented</Message></Error>'
                    self.send_response(403); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                    return
                body = outer.body
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[: len(body) // 2] if step == "cut" else body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def catalog_url(self):
        return f"http://127.0.0.1:{self.port}/catalog"

    def publish(self, rows, modified, name):
        self.body, self.modified, self.name = as_csv(rows), modified, name

    def close(self):
        self.server.shutdown(); self.server.server_close()


class Clock:
    def __init__(self, moment):
        self.moment, self.sleeps = moment, []

    def now(self):
        return self.moment

    def sleep(self, seconds):
        self.sleeps.append(seconds)


REVIEWED = (collect.ACKNOWLEDGED_ADDITIONAL_COLUMNS, collect.ACKNOWLEDGED_DISCARDED_COLUMNS_MISSING)       # as the code stands, before any test replaces them


@pytest.fixture(autouse=True)
def nothing_reviewed(monkeypatch):
    """Every test runs with nothing reviewed, whatever a person has set in the code to close an alert."""
    monkeypatch.setattr(collect, "ACKNOWLEDGED_ADDITIONAL_COLUMNS", 0)
    monkeypatch.setattr(collect, "ACKNOWLEDGED_DISCARDED_COLUMNS_MISSING", [])


@pytest.fixture
def city():
    c = City()
    yield c
    c.close()


def at(day, hour, minute=0):
    """A UTC moment given as a Boston winter wall-clock time."""
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc) + timedelta(hours=5)


def go(store, city, clock, **kwargs):
    return collect.run(store, catalog_url=city.catalog_url, allowed_hosts=("127.0.0.1",), now=clock.now, sleep=clock.sleep, **kwargs)


def manifest(store):
    return collect.read_lines(store / "manifest.jsonl")


# ---- a collection, and a collection of the same file ------------------------------------------------------------------------

def test_the_first_run_keeps_a_reduced_copy_and_records_where_it_came_from(tmp_path, city):
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "kept" and entry["network_errors"] == []
    (record,) = manifest(tmp_path)
    assert record["rows"] == 1200 and record["source"]["catalog_last_modified"] == city.modified and record["source"]["published_at_utc"] == "2026-12-24T15:00:00Z"
    assert record["published_boston_date"] == "2026-12-24" and record["retrieved_at_utc"] == "2026-12-24T16:00:00Z"
    assert len(record["full_file"]["sha256"]) == 64 and record["full_file"]["size_bytes"] == len(city.body)
    assert record["coverage"]["last_event"] is not None and record["coverage"]["closed_cases"] == 600
    assert record["validation"]["problems"] == [] and record["validation"]["duplicate_case_numbers"] == 0
    copy = tmp_path / "snapshots" / record["copy"]["file"]
    assert collect.file_sha256(copy) == record["copy"]["sha256"]
    assert not (tmp_path / "tmp").exists() and not (tmp_path / "lock").exists()


def test_the_copy_holds_no_address_no_comment_and_no_photo_link(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    copy = tmp_path / "snapshots" / manifest(tmp_path)[0]["copy"]["file"]
    text = gzip.open(copy, "rt", encoding="utf-8").read()
    header = text.splitlines()[0].split(",")
    assert header == collect.KEPT_COLUMNS and set(collect.DROPPED_COLUMNS).isdisjoint(header)
    assert ADDRESS not in text and COMMENT not in text and "Invented Way" not in text
    assert "BCS-00000007" in text and len(text.splitlines()) == 1201


def test_the_same_file_twice_gives_the_same_copy_byte_for_byte(tmp_path, city):
    a, b = tmp_path / "a", tmp_path / "b"
    go(a, city, Clock(at(24, 11))); go(b, city, Clock(at(24, 13)))
    assert manifest(a)[0]["copy"]["sha256"] == manifest(b)[0]["copy"]["sha256"]


def test_a_second_run_sees_the_same_publication_and_downloads_nothing(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    downloads = city.hits["file"]
    entry = go(tmp_path, city, Clock(at(24, 13)))
    assert entry["outcome"] == "unchanged, by the catalog" and city.hits["file"] == downloads and len(manifest(tmp_path)) == 1


def test_once_an_evening_the_file_is_downloaded_anyway_and_compared_by_hash(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    go(tmp_path, city, Clock(at(25, 11)))                                 # the next morning: nothing new
    first = go(tmp_path, city, Clock(at(25, 19)))
    second = go(tmp_path, city, Clock(at(25, 22)))
    assert first["outcome"] == "unchanged, checked by hash" and second["outcome"] == "unchanged, by the catalog"
    assert city.hits["file"] == 2 and len(manifest(tmp_path)) == 1


def test_a_file_replaced_without_a_new_catalog_time_is_still_caught_in_the_evening(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    city.body = as_csv(invented_rows(n=1300))                              # new content, same catalog time
    assert go(tmp_path, city, Clock(at(25, 11)))["outcome"] == "unchanged, by the catalog"
    assert go(tmp_path, city, Clock(at(25, 19)))["outcome"] == "kept" and len(manifest(tmp_path)) == 2


# ---- one day against the next ------------------------------------------------------------------------------------------------

def test_the_next_day_s_copy_is_compared_with_the_one_before_and_with_the_first(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    rows = invented_rows()
    last_event = max(collect.parse_file_time(r["open_date"]) for r in rows)
    for r in rows[600:640]:
        r["case_status"], r["close_date"] = "Closed", "2026-12-25 07:00:00+00"                  # 40 open cases are closed
    for r in rows[:3]:
        r["case_status"], r["close_date"] = "In progress", ""                                     # 3 closed cases are open again
    for r in rows[700:725]:
        r["assigned_team"] = "Invented Team B"                                                    # 25 cases change team
    for r in rows[800:812]:
        r["service_name"] = "Renamed Service"                                                     # 12 change service
    rows = rows[:1190]                                                                             # 10 cases are gone
    new = [{**rows[5], "case_id": f"BCS-9{i:07d}", "open_date": (last_event + timedelta(hours=1 + i)).strftime("%Y-%m-%d %H:%M:%S") + "+00"} for i in range(30)]
    late = [{**rows[5], "case_id": f"BCS-8{i:07d}", "open_date": (last_event - timedelta(hours=1 + i)).strftime("%Y-%m-%d %H:%M:%S") + "+00"} for i in range(7)]
    city.publish(rows + new + late, "2026-12-25T15:10:00.000000", "tmp0002.csv")
    assert go(tmp_path, city, Clock(at(25, 11)))["outcome"] == "kept"
    second = manifest(tmp_path)[1]
    seen = second["compared_with_previous"]
    assert seen["cases_added"] == 37 and seen["added_but_opened_before_the_earlier_copy_ended"] == 7 and seen["cases_gone"] == 10
    assert seen["cases_in_both"] == 1190 and seen["open_then_closed"] == 40 and seen["closed_then_open"] == 3
    assert seen["cases_with_a_changed_field"]["assigned_team"] == 25 and seen["cases_with_a_changed_field"]["service_name"] == 12
    assert seen["cases_with_a_changed_field"]["report_source"] == 0 and seen["cases_with_a_changed_field"]["open_date"] == 0
    assert "compared_with_reference" not in second                         # the copy before it is the first copy

    city.publish(rows + new + late, "2026-12-26T15:10:00.000000", "tmp0003.csv")
    city.body = as_csv((rows + new + late)[:-1])
    go(tmp_path, city, Clock(at(26, 11)))
    third = manifest(tmp_path)[2]
    assert third["compared_with_previous"]["cases_gone"] == 1 and third["compared_with_reference"]["cases_gone"] == 10
    assert third["compared_with_reference"]["reference_copy"] == manifest(tmp_path)[0]["copy"]["file"]


# ---- failures it recovers from -----------------------------------------------------------------------------------------------

def test_two_server_errors_then_success(tmp_path, city):
    city.plan["file"] = [500, 503]
    clock = Clock(at(24, 11))
    entry = go(tmp_path, city, clock)
    assert entry["outcome"] == "kept" and [e["error"] for e in entry["network_errors"]] == ["HTTP 500", "HTTP 503"]
    assert clock.sleeps == [20, 60] and city.hits["file"] == 3 and len(manifest(tmp_path)) == 1


def test_a_download_cut_short_is_not_kept_and_is_tried_again(tmp_path, city):
    city.plan["file"] = ["cut"]
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "kept" and len(entry["network_errors"]) == 1
    assert manifest(tmp_path)[0]["rows"] == 1200


def test_a_server_that_asks_to_wait_is_obeyed(tmp_path, city):
    city.plan["catalog"] = [429]
    clock = Clock(at(24, 11))
    assert go(tmp_path, city, clock)["outcome"] == "kept" and clock.sleeps == [120]


def test_a_file_address_that_went_stale_is_looked_up_again(tmp_path, city):
    city.stale_name_once = "gone.csv"                                      # the City replaced the file between the two requests
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "kept" and [e["error"] for e in entry["network_errors"]] == ["HTTP 404"]
    assert city.hits["catalog"] == 2                                       # the address was looked up again before the second try


def test_four_failures_end_the_run_and_the_next_run_succeeds(tmp_path, city):
    city.plan["catalog"] = [500, 500, 500, 500]
    clock = Clock(at(24, 11))
    entry = go(tmp_path, city, clock)
    assert entry["outcome"] == "failed" and "failed 4 times" in entry["reason"] and clock.sleeps == [20, 60, 180]
    assert manifest(tmp_path) == [] and not (tmp_path / "lock").exists()
    assert go(tmp_path, city, Clock(at(24, 13)))["outcome"] == "kept"


def test_access_refused_stops_at_once_and_asks_for_attention(tmp_path, city):
    city.plan["catalog"] = [403]
    clock = Clock(at(24, 11))
    entry = go(tmp_path, city, clock)
    assert entry["outcome"] == "stopped: access refused" and city.hits["catalog"] == 1 and clock.sleeps == []
    assert "refused access" in (tmp_path / "ATTENTION.txt").read_text(encoding="utf-8")
    go(tmp_path, city, Clock(at(24, 13)))
    assert not (tmp_path / "ATTENTION.txt").exists()                        # a later success clears the flag


def test_three_failed_runs_in_a_row_ask_for_attention(tmp_path, city):
    for hour in (10, 12, 15):
        city.plan["catalog"] = [500] * 4
        go(tmp_path, city, Clock(at(24, hour)))
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["runs_failed_in_a_row"] == 3 and any("3 runs failed" in a for a in status["needs_attention"])


def test_a_file_from_another_host_is_not_fetched(tmp_path, city):
    city.file_host = "https://example.invalid"
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "failed" and "not a host this collector reads" in entry["reason"] and city.hits["file"] == 0


def test_the_redirect_to_the_file_storage_is_followed(tmp_path, city):
    city.redirect_to = "http://127.0.0.1:{port}/storage/{name}"
    entry = collect.run(tmp_path, catalog_url=city.catalog_url, allowed_hosts=("127.0.0.1",), now=Clock(at(24, 11)).now, sleep=lambda s: None,
                        storage_hosts=("127.0.0.1",))
    assert entry["outcome"] == "kept" and city.hits["file"] == 2 and manifest(tmp_path)[0]["rows"] == 1200


def test_a_redirect_to_any_other_host_is_not_followed(tmp_path, city):
    city.redirect_to = "https://example.invalid/storage/{name}"
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "failed" and "not a host this collector reads" in entry["reason"] and manifest(tmp_path) == []


def test_a_refusal_by_the_storage_carries_its_reason(tmp_path, city):
    city.plan["file"] = [403]
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "stopped: access refused" and "SignatureDoesNotMatch" in entry["reason"] and city.hits["file"] == 1


def test_a_default_port_is_dropped_and_any_other_is_kept():
    assert collect.drop_default_port("https://s3.amazonaws.com:443/bucket/a.csv?X-Sig=abc") == "https://s3.amazonaws.com/bucket/a.csv?X-Sig=abc"
    assert collect.drop_default_port("http://127.0.0.1:80/a") == "http://127.0.0.1/a"
    for same in ("https://s3.amazonaws.com/bucket/a.csv?x=1", "https://s3.amazonaws.com:8443/a", "http://127.0.0.1:443/a"):
        assert collect.drop_default_port(same) == same


def test_the_storage_hosts_are_amazon_s_and_nothing_wider():
    for good in ("https://s3.amazonaws.com/a", "https://bucket.s3.us-east-1.amazonaws.com/a"):
        collect.check_url(good, collect.STORAGE_HOSTS)
    for bad in ("https://amazonaws.com.example.org/a", "https://evilamazonaws.com/a", "http://s3.amazonaws.com/a"):
        with pytest.raises(collect.CollectionFailed):
            collect.check_url(bad, collect.STORAGE_HOSTS)


def test_a_run_that_finds_another_in_progress_leaves_its_download_alone(tmp_path, city):
    clock = Clock(at(24, 11))
    (tmp_path / "tmp").mkdir(parents=True); (tmp_path / "tmp" / "download.csv").write_text("the other run's download")
    (tmp_path / "lock").write_text(json.dumps({"pid": 1, "at": clock.now().timestamp() - 60}))
    entry = go(tmp_path, city, clock)
    assert entry["outcome"] == "skipped: another run is in progress" and (tmp_path / "tmp" / "download.csv").exists() and (tmp_path / "lock").exists()


def test_a_lock_left_by_a_run_that_died_is_taken_over(tmp_path, city):
    clock = Clock(at(24, 11))
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "lock").write_text(json.dumps({"pid": 1, "at": clock.now().timestamp() - 3 * 3600}))
    assert go(tmp_path, city, clock)["outcome"] == "kept"


# ---- the City changes its columns ----------------------------------------------------------------------------------------------

def test_a_lost_or_renamed_column_keeps_nothing_and_sets_nothing_aside(tmp_path, city):
    for number, columns in enumerate(([c for c in collect.EXPECTED_COLUMNS if c != "assigned_team"],
                                      ["a_secret_new_name" if c == "close_date" else c for c in collect.EXPECTED_COLUMNS],
                                      list(collect.EXPECTED_COLUMNS) + ["case_id"])):
        store = tmp_path / f"store{number}"
        rows = [dict(row, a_secret_new_name=row["close_date"]) for row in invented_rows()]
        city.body = as_csv(rows, columns=columns)
        entry = go(store, city, Clock(at(24, 11)))
        assert entry["outcome"] == "failed" and entry["reason"].startswith("Unexpected City schema: ")
        assert "a_secret_new_name" not in entry["reason"]
        assert manifest(store) == [] and list((store / "snapshots").glob("*")) == []
        assert not (store / "quarantine").exists() and not list(store.rglob("*.csv"))
        assert "Unexpected City schema" in (store / "ATTENTION.txt").read_text(encoding="utf-8")
    assert "assigned_team" in go(tmp_path / "again", city_with(city, [c for c in collect.EXPECTED_COLUMNS if c != "assigned_team"]), Clock(at(24, 11)))["reason"]


def city_with(city, columns):
    city.body = as_csv(invented_rows(), columns=columns)
    return city


def test_an_added_column_is_ignored_completely_and_the_copy_is_kept(tmp_path, city):
    city.body = as_csv(invented_rows(), extra="brand_new_field")
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "kept"
    record = manifest(tmp_path)[0]
    assert record["schema"] == {"status": "additional columns ignored", "additional_columns": 1, "acknowledged_additional_columns": 0,
                                "discarded_columns_missing": [], "acknowledged_discarded_columns_missing": [], "reordered": False}
    assert record["full_file"]["columns"] == collect.EXPECTED_COLUMNS and "new_columns" not in record["validation"]
    copy = gzip.open(tmp_path / "snapshots" / record["copy"]["file"], "rt", encoding="utf-8").read()
    assert copy.splitlines()[0].split(",") == collect.KEPT_COLUMNS and "something new" not in copy
    everything = "".join(path.read_text(encoding="utf-8") for path in tmp_path.iterdir() if path.is_file())
    assert "brand_new_field" not in everything and "something new" not in everything          # neither its name nor a value, in the manifest, the logs or the status
    assert not (tmp_path / "quarantine").exists() and not list(tmp_path.rglob("*.csv"))
    assert collect.schema_needs_review(record) and (tmp_path / "ATTENTION.txt").exists()


def test_columns_in_another_order_give_the_same_copy(tmp_path, city):
    plain = go(tmp_path / "plain", city, Clock(at(24, 11)))
    city.body = as_csv(invented_rows(), columns=list(reversed(collect.EXPECTED_COLUMNS)))
    moved = go(tmp_path / "moved", city, Clock(at(24, 11)))
    assert plain["outcome"] == moved["outcome"] == "kept"
    first, second = manifest(tmp_path / "plain")[0], manifest(tmp_path / "moved")[0]
    assert second["schema"]["reordered"] is True and second["schema"]["additional_columns"] == 0 and not collect.schema_needs_review(second)
    assert gzip.open(tmp_path / "plain" / "snapshots" / first["copy"]["file"], "rb").read() == gzip.open(tmp_path / "moved" / "snapshots" / second["copy"]["file"], "rb").read()
    assert not (tmp_path / "moved" / "ATTENTION.txt").exists()


def test_an_added_column_stops_asking_for_a_look_once_it_is_acknowledged(tmp_path, city, monkeypatch):
    city.body = as_csv(invented_rows(), extra="brand_new_field")
    go(tmp_path, city, Clock(at(24, 11)))
    assert (tmp_path / "ATTENTION.txt").exists()
    monkeypatch.setattr(collect, "ACKNOWLEDGED_ADDITIONAL_COLUMNS", 1)
    go(tmp_path, city, Clock(at(24, 13)))
    assert not (tmp_path / "ATTENTION.txt").exists()


def test_the_reviewed_state_in_the_code_is_well_formed():
    added, gone = REVIEWED
    assert type(added) is int and added >= 0
    assert type(gone) is list and len(set(gone)) == len(gone) and set(gone) <= set(collect.DROPPED_COLUMNS)


def test_only_the_22_kept_columns_are_required(tmp_path, city):
    plain = go(tmp_path / "plain", city, Clock(at(24, 11)))
    wanted = gzip.open(tmp_path / "plain" / "snapshots" / manifest(tmp_path / "plain")[0]["copy"]["file"], "rb").read()
    for number, gone in enumerate((["closed_photo"], ["closure_comments", "full_address"], sorted(collect.DROPPED_COLUMNS))):
        store = tmp_path / f"without{number}"
        city.body = as_csv(invented_rows(), columns=[c for c in collect.EXPECTED_COLUMNS if c not in gone])
        entry = go(store, city, Clock(at(24, 11)))
        assert entry["outcome"] == "kept" and entry["validation"]["problems"] == []
        record = manifest(store)[0]
        assert record["schema"]["status"] == "discarded columns missing" and record["schema"]["additional_columns"] == 0
        assert record["schema"]["discarded_columns_missing"] == [c for c in collect.EXPECTED_COLUMNS if c in gone]
        assert collect.discarded_columns_missing(record) == sorted(gone) and collect.schema_needs_review(record)
        assert gzip.open(store / "snapshots" / record["copy"]["file"], "rb").read() == wanted       # the copy is what it would have been, byte for byte
        assert (store / "ATTENTION.txt").exists()
    assert plain["outcome"] == "kept" and len(collect.KEPT_COLUMNS) == 22


def test_every_kept_column_is_required(tmp_path, city):
    for number, name in enumerate(collect.KEPT_COLUMNS):
        store = tmp_path / f"store{number}"
        city.body = as_csv(invented_rows(n=30, closed=10), columns=[c for c in collect.EXPECTED_COLUMNS if c not in (name, "closed_photo")])
        entry = go(store, city, Clock(at(24, 11)))
        assert entry["outcome"] == "failed"
        assert entry["reason"] == f"Unexpected City schema: columns missing or renamed: {name}. Nothing was kept and no raw file was set aside."
        assert manifest(store) == [] and list((store / "snapshots").glob("*")) == []


def test_a_removed_never_stored_column_stops_asking_for_a_look_once_it_is_reviewed(tmp_path, city, monkeypatch):
    city.body = as_csv(invented_rows(), columns=[c for c in collect.EXPECTED_COLUMNS if c != "closed_photo"])
    go(tmp_path, city, Clock(at(24, 11)))
    assert (tmp_path / "ATTENTION.txt").exists()
    monkeypatch.setattr(collect, "ACKNOWLEDGED_DISCARDED_COLUMNS_MISSING", ["closed_photo"])
    go(tmp_path, city, Clock(at(24, 13)))
    assert not (tmp_path / "ATTENTION.txt").exists()


def test_a_renamed_never_stored_column_is_one_gone_and_one_ignored(tmp_path, city):
    columns = ["a_secret_new_name" if c == "closure_comments" else c for c in collect.EXPECTED_COLUMNS]
    city.body = as_csv([dict(row, a_secret_new_name=row["closure_comments"]) for row in invented_rows()], columns=columns)
    entry = go(tmp_path, city, Clock(at(24, 11)))
    record = manifest(tmp_path)[0]
    assert entry["outcome"] == "kept" and record["schema"]["status"] == "additional columns ignored"
    assert record["schema"]["additional_columns"] == 1 and record["schema"]["discarded_columns_missing"] == ["closure_comments"]
    everything = "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir() if p.is_file())
    copy = gzip.open(tmp_path / "snapshots" / record["copy"]["file"], "rt", encoding="utf-8").read()
    assert "a_secret_new_name" not in everything + copy and COMMENT not in everything + copy


def shifted(body: bytes, k: int = 700) -> bytes:
    """In one row, open a quote at the start of close_date that the quoted address of the same row closes. Read loosely the row
    keeps its number of fields and pieces of the address stand in four kept columns."""
    lines = body.split(b"\n")
    cells = [c.replace(",", " ") for c in next(csv.reader([lines[k + 1].decode("utf-8")]))]
    cells[collect.EXPECTED_COLUMNS.index("close_date")] = '"' + cells[collect.EXPECTED_COLUMNS.index("close_date")]
    cells[collect.EXPECTED_COLUMNS.index("full_address")] = '"1 SECRETROAD, APT SECRET2, SECRETTOWN, MA, 02118"'
    lines[k + 1] = ",".join(cells).encode("utf-8")
    return b"\n".join(lines)


def test_a_quotation_mark_out_of_place_keeps_nothing(tmp_path, city):
    city.body = shifted(city.body)
    loose = list(csv.reader(io.StringIO(city.body.decode("utf-8"))))
    assert {len(row) for row in loose} == {len(collect.EXPECTED_COLUMNS)}                       # read loosely, every row has the right number of fields
    moved = [loose[701][collect.EXPECTED_COLUMNS.index(name)] for name in ("close_date", "target_close_date", "on_time", "report_source")]
    assert sum("SECRET" in value for value in moved) == 3                                       # and pieces of the address stand in kept columns
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "failed"
    assert entry["reason"] == "Unexpected City schema: the file could not be read as comma-separated text. Nothing was kept and no raw file was set aside."
    assert manifest(tmp_path) == [] and list((tmp_path / "snapshots").glob("*")) == []
    assert "SECRET" not in "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir() if p.is_file())


def test_a_kept_field_that_runs_over_a_line_or_is_far_too_long_keeps_nothing(tmp_path, city):
    for number, value in enumerate(("Invented Hill\nand a second line", "x" * (collect.MAX_KEPT_FIELD + 1))):
        store = tmp_path / f"store{number}"
        rows = invented_rows()
        rows[700]["neighborhood"] = value
        city.body = as_csv(rows)
        entry = go(store, city, Clock(at(24, 11)))
        assert entry["outcome"] == "failed"
        assert entry["reason"] == (f"Unexpected City schema: a value of neighborhood runs over a line or is longer than {collect.MAX_KEPT_FIELD} characters. "
                                   "Nothing was kept and no raw file was set aside.")
        assert manifest(store) == [] and list((store / "snapshots").glob("*")) == []
    rows = invented_rows()
    rows[700]["closure_comments"] = "a first line\nand a second, " + "long " * 500                # a never-stored column may hold anything
    city.body = as_csv(rows)
    assert go(tmp_path / "comment", city, Clock(at(24, 11)))["outcome"] == "kept"


def test_a_file_that_is_not_utf8_text_keeps_nothing(tmp_path, city):
    city.body = city.body.replace(b"Invented Hill", b"Invented H\xffll", 1)
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "failed"
    assert entry["reason"] == "Unexpected City schema: the file is not UTF-8 text. Nothing was kept and no raw file was set aside."
    assert manifest(tmp_path) == [] and list((tmp_path / "snapshots").glob("*")) == []


def test_a_broken_row_leaves_no_half_written_copy(tmp_path, city):
    city.body = city.body + b"BCS-99999999,only,three\n"
    entry = go(tmp_path, city, Clock(at(24, 11)))
    assert entry["outcome"] == "failed" and manifest(tmp_path) == []
    assert list((tmp_path / "snapshots").glob("*")) == []


def test_things_worth_a_look_are_noted_and_the_copy_is_still_kept(tmp_path, city):
    rows = invented_rows()
    rows[10]["case_id"] = rows[11]["case_id"]
    rows[12]["case_status"] = "A Status Never Seen"
    city.body = as_csv(rows)
    go(tmp_path, city, Clock(at(24, 11)))
    notes = " | ".join(manifest(tmp_path)[0]["validation"]["notes"])
    assert "1 repeated case numbers" in notes and "A Status Never Seen" in notes
    city.publish(invented_rows(n=1100), "2026-12-25T15:00:00.000000", "tmp0002.csv")
    go(tmp_path, city, Clock(at(25, 11)))
    assert "down from 1200" in " | ".join(manifest(tmp_path)[1]["validation"]["notes"])


def test_a_file_whose_last_event_is_old_is_noted(tmp_path, city):
    entry = go(tmp_path, city, Clock(at(30, 11)))
    assert any("more than 48 hours" in n for n in entry["validation"]["notes"])


# ---- coverage ---------------------------------------------------------------------------------------------------------------------

def test_each_day_is_told_apart_kept_not_published_not_run(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))                                  # the 24th: kept
    go(tmp_path, city, Clock(at(25, 11)))                                  # the 25th: ran, nothing new
    #                                                                        the 26th and 27th: the computer was off
    city.publish(invented_rows(n=1250), "2026-12-28T15:00:00.000000", "tmp0005.csv")
    go(tmp_path, city, Clock(at(28, 11)))                                  # the 28th, first day of the window: kept
    city.plan["catalog"] = [500] * 4
    go(tmp_path, city, Clock(at(29, 11)))                                  # the 29th: the only run failed
    status = collect.write_status(tmp_path, at(30, 9))
    states = {d["boston_date"]: d["state"] for d in status["days"]}
    assert states == {"2026-12-24": "kept", "2026-12-25": "no new publication seen", "2026-12-26": "no run", "2026-12-27": "no run", "2026-12-28": "kept",
                      "2026-12-29": "every run failed", "2026-12-30": "no run yet"}
    assert status["window"] == {"first": "2026-12-28", "last": "2027-02-21", "days_so_far": 2, "days_with_a_copy": 1, "days_the_city_did_not_publish": 0, "days_lost": 1}
    assert any("2026-12-29" in a for a in status["needs_attention"])


def test_a_publication_fetched_the_next_morning_still_counts_for_its_own_day(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    city.publish(invented_rows(n=1250), "2026-12-28T15:00:00.000000", "tmp0005.csv")
    go(tmp_path, city, Clock(at(29, 8)))                                   # the file of the 28th, fetched before the 29th's replaced it
    status = collect.write_status(tmp_path, at(29, 9))
    assert {d["boston_date"]: d["state"] for d in status["days"]}["2026-12-28"] == "kept"


def test_a_late_publication_is_flagged_in_the_afternoon(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    go(tmp_path, city, Clock(at(25, 15)))
    assert collect.write_status(tmp_path, at(25, 15, 5))["todays_publication_is_late"] is True
    assert collect.write_status(tmp_path, at(25, 9))["todays_publication_is_late"] is False


def test_the_disk_estimate_comes_from_the_copies_kept(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    disk = collect.write_status(tmp_path, at(24, 12))["disk"]
    size = manifest(tmp_path)[0]["copy"]["size_bytes"]
    assert disk == {"bytes_used": size, "typical_copy_bytes": size, "estimate_for_the_56_days_bytes": size * 56}


def test_verify_notices_a_copy_that_changed_or_went_missing(tmp_path, city):
    go(tmp_path, city, Clock(at(24, 11)))
    assert collect.verify(tmp_path) == []
    copy = tmp_path / "snapshots" / manifest(tmp_path)[0]["copy"]["file"]
    copy.write_bytes(copy.read_bytes() + b"x")
    assert "hash differs" in collect.verify(tmp_path)[0]
    copy.unlink()
    assert "missing" in collect.verify(tmp_path)[0]


# ---- a file already on this computer, and reading a copy back ---------------------------------------------------------------------

def test_a_file_on_this_computer_can_be_taken_in_as_the_reference(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_bytes(as_csv(invented_rows()))
    store = tmp_path / "store"
    record = collect.import_file(store, raw, "2026-12-22T14:48:42.213351", True, "an invented note", now=lambda: at(24, 11))
    assert record["reference"] is True and record["how"].startswith("imported") and record["published_boston_date"] == "2026-12-22" and raw.exists()
    with pytest.raises(collect.CollectionFailed):
        collect.import_file(store, raw, "2026-12-22T14:48:42.213351", True, "again", now=lambda: at(24, 11))


def test_a_copy_written_back_out_reads_the_same_through_the_product_s_own_reader(tmp_path, city):
    from b311.adapters.new_system import adapt_new_system

    go(tmp_path, city, Clock(at(24, 11)))
    original = tmp_path / "original.csv"
    original.write_bytes(city.body)
    back = tmp_path / "back.csv"
    assert collect.materialize(tmp_path / "snapshots" / manifest(tmp_path)[0]["copy"]["file"], back) == 1200
    a, _ = adapt_new_system(original, enforce_clock_checks=False)
    b, _ = adapt_new_system(back, enforce_clock_checks=False)
    import pandas as pd
    pd.testing.assert_frame_equal(a, b)


# ---- small things -------------------------------------------------------------------------------------------------------------------

def test_the_boston_clock_agrees_with_the_time_zone_database():
    from zoneinfo import ZoneInfo

    moment = datetime(2026, 1, 1, tzinfo=timezone.utc)
    while moment < datetime(2028, 1, 1, tzinfo=timezone.utc):
        assert collect.boston(moment) == moment.astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None), moment
        moment += timedelta(minutes=30)


def test_the_window_is_the_protocol_s_56_days():
    assert (collect.WINDOW_LAST - collect.WINDOW_FIRST).days + 1 == 56


def test_only_https_on_the_city_s_host_is_read():
    collect.check_url("https://data.boston.gov/api/3/action/package_show?id=x", collect.ALLOWED_HOSTS)
    for bad in ("http://data.boston.gov/x", "https://data.boston.gov.example.org/x", "https://example.org/x", "file:///c:/x"):
        with pytest.raises(collect.CollectionFailed):
            collect.check_url(bad, collect.ALLOWED_HOSTS)


def test_the_client_says_what_it_is_and_avoids_the_word_the_city_s_server_rejects():
    name = collect.USER_AGENT.lower()
    assert "research" in name and "boston311" in name and "mozilla" not in name
    assert "collector" not in name                         # answered with 502 by data.boston.gov on 23 December 2026, whatever was asked


def test_the_collector_needs_nothing_but_the_standard_library():
    import ast
    import sys

    tree = ast.parse(Path(collect.__file__).read_text(encoding="utf-8"))
    used = {(n.names[0].name if isinstance(n, ast.Import) else n.module).split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))}
    assert all(name in sys.stdlib_module_names or name == "__future__" for name in used), used


def test_what_is_dropped_and_what_is_kept():
    assert set(collect.DROPPED_COLUMNS) == {"closure_comments", "full_address", "street_number", "street_name", "submitted_photo", "closed_photo"}
    assert set(collect.KEPT_COLUMNS) | set(collect.DROPPED_COLUMNS) == set(collect.EXPECTED_COLUMNS)
    from b311.raw_schema import NEW_SYSTEM_COLUMNS
    assert collect.EXPECTED_COLUMNS == NEW_SYSTEM_COLUMNS
