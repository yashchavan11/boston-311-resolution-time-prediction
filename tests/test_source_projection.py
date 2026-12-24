"""The stream and adapter boundaries, using invented CSV bytes only."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import tempfile

import pandas as pd
import pytest

from b311.adapters import adapt_new_system
from b311.adapters.common import read_raw
from b311.adapters.projected_snapshot import ProjectionError, project_new_system
from b311.clock import ClockError
from b311.raw_schema import (
    NEW_SYSTEM_ADAPTER_COLUMNS, NEW_SYSTEM_ARCHIVE_COLUMNS, NEW_SYSTEM_COLUMNS, NEW_SYSTEM_EXCLUDED_COLUMNS,
)
from b311.schema import column_names, validate
from tests.test_adapters import new_row


MARKER = "NEVER-DECODE-OR-KEEP"
EXTRA = "unapproved_heading"
APPROVED = (
    "case_id", "open_date", "case_topic", "service_name", "assigned_department", "assigned_team", "case_status", "closure_reason",
    "close_date", "target_close_date", "on_time", "report_source", "zip_code", "neighborhood", "public_works_district",
    "city_council_district", "fire_district", "police_district", "ward", "precinct", "longitude", "latitude",
)


def records(count=44):
    for i in range(count):
        row = new_row(f"BCS-{i:08d}", "2026-11-20 08:15:00.123456+00", "2026-11-21 09:00:00+00" if i % 2 else "",
                      service_name='A "quoted", fictional café', on_time="N", precinct="17")
        for name in NEW_SYSTEM_EXCLUDED_COLUMNS + (EXTRA, "_id"):
            row[name] = f'{MARKER}, "part one"\r\npart two'
        yield row


def encode(rows, columns=NEW_SYSTEM_COLUMNS, header=None, quoting=csv.QUOTE_MINIMAL):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\r\n", quoting=quoting)
    writer.writerow(columns if header is None else header)
    for row in rows:
        writer.writerow([row.get(c, "") for c in columns])
    return out.getvalue().encode("utf8")


def projected(data, step=0):
    destination = io.BytesIO()
    source = (data[i:i+step] for i in range(0, len(data), step)) if step else io.BytesIO(data)
    facts = project_new_system(source, destination)
    assert not destination.closed
    result = destination.getvalue()
    assert facts["source_sha256"] == hashlib.sha256(data).hexdigest() and facts["source_size_bytes"] == len(data)
    assert facts["sha256"] == hashlib.sha256(result).hexdigest() and facts["size_bytes"] == len(result)
    assert facts["header"] == facts["columns"] == list(APPROVED) and facts["ragged_rows"] == 0
    assert all(token not in json.dumps(facts) for token in (MARKER, EXTRA, "café"))
    assert MARKER.encode() not in result and EXTRA.encode() not in result
    return result, facts


def refused(data, match=None):
    out = io.BytesIO()
    with pytest.raises(ProjectionError, match=match) as failure:
        project_new_system(data, out)
    assert not out.getvalue()
    assert MARKER not in str(failure.value) and EXTRA not in str(failure.value)
    return failure.value


def test_projection_is_the_fixed_approved_archive_and_normalization_is_smaller():
    assert tuple(NEW_SYSTEM_ARCHIVE_COLUMNS) == APPROVED
    assert tuple(NEW_SYSTEM_ADAPTER_COLUMNS) == tuple(c for c in APPROVED if c not in {"on_time", "precinct"})
    assert set(NEW_SYSTEM_COLUMNS) - set(APPROVED) == set(NEW_SYSTEM_EXCLUDED_COLUMNS)
    with pytest.raises(ValueError, match="approved adapter projection"):
        read_raw("no-file-is-needed.csv", NEW_SYSTEM_COLUMNS)
    with pytest.raises(ValueError, match="approved adapter projection"):
        read_raw("no-file-is-needed.csv", ["closure_comments"])


@pytest.mark.parametrize("step", [0, 1, 2, 3, 4, 7, 17, 128, 512])
@pytest.mark.parametrize("quoting", [csv.QUOTE_MINIMAL, csv.QUOTE_ALL])
def test_chunking_bom_quotes_and_field_order_never_change_the_projection(step, quoting):
    rows = list(records(12))
    columns = NEW_SYSTEM_COLUMNS + [EXTRA, "_id"]
    random.Random(7).shuffle(columns)
    header = [" " + c.upper() + " " for c in columns]
    source = b"\xef\xbb\xbf" + encode(rows, columns, header, quoting=quoting).rstrip(b"\r\n")
    data, facts = projected(source, step)
    expected = encode(rows, APPROVED).replace(b"\r\n", b"\n")
    assert data == expected
    assert facts["row_count"] == 12
    assert facts["schema"] == {"retained_columns": 22, "dropped_columns": list(NEW_SYSTEM_EXCLUDED_COLUMNS),
                              "additional_columns": 1, "discarded_columns_missing": [], "reordered": True, "needs_review": True}


def test_reapplying_projection_preserves_only_approved_bytes():
    raw = encode(records())
    data, facts = projected(raw)
    assert not facts["schema"]["needs_review"]
    again, second = projected(data)
    assert data == again and second["source_sha256"] == facts["sha256"]
    assert second["schema"]["discarded_columns_missing"] == list(NEW_SYSTEM_EXCLUDED_COLUMNS)
    assert second["schema"]["needs_review"]


def test_ignored_fields_do_not_enter_the_utf8_decoder(tmp_path):
    raw = encode(records(), NEW_SYSTEM_COLUMNS + [EXTRA])
    invalid_excluded = raw.replace(MARKER.encode(), b"\xff")
    assert projected(invalid_excluded, 11)[0] == projected(raw)[0]
    path = tmp_path / "synthetic.csv"
    path.write_bytes(invalid_excluded)
    cases, _ = adapt_new_system(path)
    assert len(cases) == 44
    refused(raw.replace("café".encode(), b"caf\xff"))


def test_the_normalizer_never_materializes_unneeded_columns(tmp_path):
    rows = list(records())
    rows[0]["latitude"] = ""
    rows[0]["on_time"] = rows[0]["precinct"] = MARKER
    full = tmp_path / "full.csv"
    full.write_bytes(encode(rows, NEW_SYSTEM_COLUMNS + [EXTRA]))
    raw = read_raw(full, NEW_SYSTEM_ADAPTER_COLUMNS)
    assert tuple(raw.columns) == NEW_SYSTEM_ADAPTER_COLUMNS
    assert set(raw["latitude"].dropna()) == set(raw["longitude"].dropna()) == {"present"}
    assert not raw.astype(str).apply(lambda series: series.str.contains(MARKER).any()).any()
    cases, report = adapt_new_system(full)
    assert cases.has_submitted_photo.isna().all() and pd.api.types.is_bool_dtype(cases.has_submitted_photo)
    assert not bool(cases.has_coordinates.iat[0]) and bool(cases.has_coordinates.iat[1])
    assert list(cases) == column_names() and validate(cases)["rows"] == len(rows)
    assert MARKER not in str(report) and MARKER not in cases.to_csv(index=False)
    reduced = tmp_path / "approved.csv"
    reduced.write_bytes(encode(rows, APPROVED))
    second, second_report = adapt_new_system(reduced)
    pd.testing.assert_frame_equal(cases, second)
    assert report == second_report


@pytest.mark.parametrize("missing", APPROVED)
def test_any_missing_retained_column_fails_before_output(missing):
    refused(encode(records(), [c for c in NEW_SYSTEM_COLUMNS if c != missing]), "layout")


@pytest.mark.parametrize("missing", NEW_SYSTEM_EXCLUDED_COLUMNS)
def test_removed_discarded_columns_are_counted_and_never_reintroduced(missing):
    data, facts = projected(encode(records(), [c for c in NEW_SYSTEM_COLUMNS if c != missing]))
    assert data == projected(encode(records()))[0]
    assert facts["schema"]["discarded_columns_missing"] == [missing]
    assert facts["schema"]["needs_review"]


@pytest.mark.parametrize("extra", ["case_id", " OPEN_DATE ", "submitted_photo", EXTRA])
def test_even_a_duplicate_excluded_heading_stops_the_file(extra):
    columns = NEW_SYSTEM_COLUMNS + [EXTRA, extra]
    refused(encode(records(), columns), "layout")


@pytest.mark.parametrize("column", ["case_status", "closure_reason"])
@pytest.mark.parametrize("closed", [False, True])
def test_unknown_codes_are_rejected_even_on_open_rows_without_exposing_values(tmp_path, column, closed):
    rows = list(records())
    rows[-1 if closed else -2][column] = MARKER
    data = encode(rows)
    refused(data, "Unrecognized")
    path = tmp_path / "untrusted.csv"
    path.write_bytes(data)
    for checks in (True, False):
        with pytest.raises(ProjectionError, match="Unrecognized") as failure:
            adapt_new_system(path, enforce_clock_checks=checks)
        assert MARKER not in str(failure.value) and not any(c.isdigit() for c in str(failure.value))


@pytest.mark.parametrize("column", ["open_date", "close_date", "target_close_date"])
def test_time_label_changes_are_rejected_without_disclosing_counts_or_input(tmp_path, column):
    rows = list(records())
    rows[-1][column] = "2026-11-20 09:00:00-05"
    raw = encode(rows)
    refused(raw, "time format")
    path = tmp_path / "invented.csv"
    path.write_bytes(raw)
    with pytest.raises(ClockError, match=column) as caught:
        adapt_new_system(path, source_file=MARKER)
    assert MARKER not in str(caught.value) and "-05" not in str(caught.value)


def test_daylight_saving_keeps_wall_digits_and_the_utc_timeline(tmp_path):
    rows = list(records())
    rows[1].update(open_date="2026-03-08 01:30:00+00", close_date="2026-03-08 03:30:00+00")
    data, _ = projected(encode(rows))
    path = tmp_path / "approved.csv"
    path.write_bytes(data)
    cases, _ = adapt_new_system(path)
    assert cases.opened_at.iat[1].hour == 1
    assert cases.closed_at_utc.iat[1] - cases.opened_at_utc.iat[1] == pd.Timedelta(hours=1)


def test_shifted_large_file_stops_before_the_first_write():
    rows = list(records(5100))
    for row in rows:
        row["open_date"] = "2026-11-20 02:30:00+00"
    refused(encode(rows), "profile")


def test_adapter_refuses_malformed_time_or_identity_without_reporting_a_case(tmp_path):
    path = tmp_path / "fixture.csv"
    for column, value in (("open_date", ""), ("open_date", "bad+00"), ("close_date", "bad+00"),
                          ("target_close_date", "bad+00"), ("case_id", ""), ("case_id", next(records())["case_id"])):
        rows = list(records())
        rows[-1][column] = value
        path.write_bytes(encode(rows))
        with pytest.raises((ValueError, ClockError)) as failure:
            adapt_new_system(path)
        assert not any(c.isdigit() for c in str(failure.value))


def test_ragged_broken_quoted_or_duplicate_rows_never_commit_a_prefix():
    raw = encode(records())
    for tail in (b'x,y\n', b'"broken', b'unquoted"mark', b'"closed"suffix', b'\x00'):
        refused(iter([raw, tail]))
    rows = list(records())
    rows[-1]["case_id"] = rows[0]["case_id"]
    refused(encode(rows), "identifier")
    rows[-1]["case_id"] = MARKER
    refused(encode(rows), "identifier")
    for value in ("a\nb", "a\rb", "a\x00b", "x" * 501):
        rows = list(records())
        rows[-1]["neighborhood"] = value
        refused(encode(rows))
    refused(encode(records(10)), "minimum")


def test_bad_source_or_sink_never_echoes_transport_text():
    def interrupted():
        yield encode(records())
        raise OSError(MARKER)
    refused(interrupted(), "stream")
    class Broken(io.BytesIO):
        def write(self, data):
            raise OSError(MARKER)
    class Short(io.BytesIO):
        def write(self, data):
            return len(data) - 1
    for sink in (Broken(), Short(), io.BytesIO(b"prior")):
        with pytest.raises(ProjectionError) as failure:
            project_new_system(encode(records()), sink)
        assert MARKER not in str(failure.value)
        assert sink.getvalue() in (b"", b"prior")


def test_report_withholds_small_cells_and_never_names_new_labels(tmp_path):
    rows = list(records())
    rows[-1].update(neighborhood=MARKER, report_source=MARKER, closure_reason="Noted")
    path = tmp_path / "invented.csv"
    path.write_bytes(encode(rows))
    _, report = adapt_new_system(path)
    assert MARKER not in json.dumps(report)
    assert not report["closure_class"] and not report["unmapped_channel"] and not report["unmapped_neighborhood"]
    assert {"unmapped_channel", "unmapped_neighborhood", "closure_class"} <= set(report["withheld_fields"])
    for row in rows[:12]:
        row.update(neighborhood=MARKER, report_source=MARKER)
    path.write_bytes(encode(rows))
    _, report = adapt_new_system(path)
    assert MARKER not in json.dumps(report) and report["unmapped_channel"] == {"unmapped": 13}


def test_equivalent_approved_rows_can_have_different_source_hashes():
    raw = encode(records())
    a, before = projected(raw)
    b, after = projected(raw.replace(MARKER.encode(), b"second fictional value"))
    assert a == b and before["sha256"] == after["sha256"]
    assert before["source_sha256"] != after["source_sha256"]


def test_randomized_transport_matches_a_standard_writer_on_only_the_approved_fields():
    rng = random.Random(461)
    for _ in range(32):
        rows = list(records(12 + rng.randrange(20)))
        columns = list(APPROVED) + [name for name in NEW_SYSTEM_EXCLUDED_COLUMNS if rng.randrange(2)] + [EXTRA]
        rng.shuffle(columns)
        for row in rows:
            row["service_name"] = "".join(rng.choice(' Aβ中aê✓",.🎈') for _ in range(rng.randrange(61)))
            row[EXTRA] = "".join(rng.choice(' Aβ中aê✓",.🎈\n\r') for _ in range(rng.randrange(221)))
        source = encode(rows, columns, quoting=rng.choice([csv.QUOTE_ALL, csv.QUOTE_MINIMAL]))
        if rng.randrange(2):
            source = b"\xef\xbb\xbf" + source
        if rng.randrange(2):
            source = source[:-2]

        def chunks():
            start = 0
            while start < len(source):
                size = rng.randint(1, 41)
                yield source[start:start + size]
                start += size

        out = io.BytesIO()
        facts = project_new_system(chunks(), out)
        assert out.getvalue() == encode(rows, APPROVED).replace(b"\r\n", b"\n")
        assert facts["source_sha256"] == hashlib.sha256(source).hexdigest()


def test_spool_rollover_receives_only_prevalidated_columns(monkeypatch):
    writes = bytearray()

    class TinySpool(tempfile.SpooledTemporaryFile):
        def __init__(self, *args, **kwargs):
            super().__init__(max_size=256, mode="w+b")

        def write(self, data):
            writes.extend(data)
            return super().write(data)

    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", TinySpool)
    raw = encode(records(120), NEW_SYSTEM_COLUMNS + [EXTRA])
    approved, _ = projected(raw)
    assert bytes(writes) == approved and MARKER.encode() not in writes
    writes.clear()
    refused(iter([raw, b'"incomplete']))
    assert MARKER.encode() not in writes
