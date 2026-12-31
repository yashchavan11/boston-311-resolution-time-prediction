"""Stream the new-system CSV through the reviewed column policy.

Only the header and selected fields are decoded. Excluded fields contribute
to the source digest and CSV structure, never to the reduced buffer. A
malformed record stops the file before any output reaches the caller.
"""
from __future__ import annotations

import codecs
import csv
import hashlib
import io
import re
import tempfile
from datetime import datetime
from typing import BinaryIO, Iterable, Iterator

import numpy as np
import pandas as pd

from b311.clock import ClockError, MIN_ROWS_FOR_PROFILE, check_clock_profile, check_daily_utc
from b311.closure import _NEW_SYSTEM_REASONS
from b311.raw_schema import (
    DATASTORE_ROW_ID, NEW_SYSTEM_ADAPTER_COLUMNS, NEW_SYSTEM_ARCHIVE_COLUMNS,
    NEW_SYSTEM_COLUMNS, NEW_SYSTEM_EXCLUDED_COLUMNS,
)

PROJECTION_VERSION = 1
UTC_PROJECTION_VERSION = 2
KNOWN_STATUSES = frozenset({"Closed", "In progress", "Needs Reallocation", "Create", "Submit", "Error"})
_CLOCK = re.compile(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d{1,9})?\+00", re.ASCII)
_CASE = re.compile(r"BCS-\d{6,}", re.ASCII)
_STRUCTURE = re.compile(rb'[,"\r\n\x00]')
_CHUNK = 256 * 1024
_MAX_CHARS = 500  # Same retained-field limit as the private collector.
_MAX_COLUMNS = 1024
_LAYOUT = "The new-system CSV structure or text encoding is invalid."
_SCHEMA = "The new-system column layout is ambiguous or lacks approved fields."
_CLOCK_ERROR = "The new-system time format or Boston filing-hour profile changed."


class ProjectionError(ValueError):
    """Every public error message is fixed and independent of input values."""


def _chunks(source: BinaryIO | Iterable[bytes], origin: dict) -> Iterator[bytes]:
    digest = hashlib.sha256()
    size = 0
    prefix = bytearray()
    try:
        if hasattr(source, "read"):
            chunks = iter(lambda: source.read(_CHUNK), b"")
        elif isinstance(source, (bytes, bytearray, memoryview)):
            chunks = (source,)
        else:
            chunks = iter(source)
        for chunk in chunks:
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError
            if not chunk:
                continue
            digest.update(chunk)
            size += len(chunk)
            if len(prefix) < 3:
                take = min(len(chunk), 3 - len(prefix))
                prefix.extend(chunk[:take])
                chunk = chunk[take:]
                if len(prefix) == 3 and prefix != codecs.BOM_UTF8:
                    yield bytes(prefix)
            if chunk:
                yield chunk
        if 0 < len(prefix) < 3:
            yield bytes(prefix)
    except Exception:
        raise ProjectionError("The new-system input stream could not be read.") from None
    origin.update(source_sha256=digest.hexdigest(), source_size_bytes=size)


def _records(chunks: Iterable[bytes], selected: set[int]):
    """Strict comma/quote framing, including CRLF and quotes split across chunks.

    The first record supplies the header. The caller sets the projected
    column positions before asking for the next record. An excluded field
    has no buffer, even if it spans many chunks or contains line breaks.
    """
    start, plain, quoted, after_quote = range(4)
    state, header, skip_lf = start, True, False
    row, field = [], bytearray()

    def finish_field():
        if field is None:
            return None
        try:
            value = field.decode("utf-8")
        except UnicodeDecodeError:
            raise ProjectionError(_LAYOUT) from None
        if len(value) > _MAX_CHARS:
            raise ProjectionError(_LAYOUT)
        return value

    for chunk in chunks:
        view, offset = memoryview(chunk), 0
        for marker in _STRUCTURE.finditer(chunk):
            pos = marker.start()
            char = chunk[pos]
            if skip_lf:
                skip_lf = False
                if pos == offset and char == 10:
                    offset = pos + 1
                    continue
            if pos > offset:
                if state == after_quote:
                    raise ProjectionError(_LAYOUT)
                if state == start:
                    state = plain
                if field is not None:
                    if len(field) + pos - offset > 4 * _MAX_CHARS:
                        raise ProjectionError(_LAYOUT)
                    field.extend(view[offset:pos])
            offset = pos + 1
            if char == 0:
                raise ProjectionError(_LAYOUT)
            if char == 34:  # A quote starts, ends or escapes a quoted field.
                if state == start:
                    state = quoted
                elif state == quoted:
                    state = after_quote
                elif state == after_quote:
                    state = quoted
                    if field is not None:
                        field.append(char)
                else:
                    raise ProjectionError(_LAYOUT)
            elif state == quoted:
                if field is not None:
                    if char != 44:  # Newlines are legal only inside a discarded field.
                        raise ProjectionError(_LAYOUT)
                    field.append(char)
            else:
                row.append(finish_field())
                if len(row) > _MAX_COLUMNS:
                    raise ProjectionError(_LAYOUT)
                if char != 44:
                    yield row
                    row, header, skip_lf = [], False, char == 13
                state = start
                field = bytearray() if header or len(row) in selected else None
            if field is not None and len(field) > 4 * _MAX_CHARS:
                raise ProjectionError(_LAYOUT)
        if offset < len(chunk):
            skip_lf = False
            if state == after_quote:
                raise ProjectionError(_LAYOUT)
            if state == start:
                state = plain
            if field is not None:
                if len(field) + len(chunk) - offset > 4 * _MAX_CHARS:
                    raise ProjectionError(_LAYOUT)
                field.extend(view[offset:])
    if state == quoted:
        raise ProjectionError(_LAYOUT)
    if row or state != start:
        row.append(finish_field())
        yield row


def _rows(source, columns, facts):
    selected = set()
    records = _records(_chunks(source, facts), selected)
    header = [name.strip().lstrip("\ufeff").lower() for name in next(records, [])]
    required = set(NEW_SYSTEM_ARCHIVE_COLUMNS)
    expected = set(NEW_SYSTEM_COLUMNS)
    dropped = set(NEW_SYSTEM_EXCLUDED_COLUMNS)
    if (len(required) != 22 or required & dropped or required | dropped != expected
            or not set(columns) <= required or not required <= set(header)
            or len(set(header)) != len(header) or "" in header):
        raise ProjectionError(_SCHEMA)
    positions = [header.index(name) for name in columns]
    selected.update(positions)
    additional = len(set(header) - expected - {DATASTORE_ROW_ID})
    missing = [name for name in NEW_SYSTEM_EXCLUDED_COLUMNS if name not in header]
    facts["schema"] = {
        "retained_columns": len(columns),
        "dropped_columns": [name for name in NEW_SYSTEM_EXCLUDED_COLUMNS if name in header],
        "additional_columns": additional,
        "discarded_columns_missing": missing,
        "reordered": [name for name in header if name in expected] != [name for name in NEW_SYSTEM_COLUMNS if name in header],
        "needs_review": bool(additional or missing),
    }
    status, reason = (header.index(name) for name in ("case_status", "closure_reason"))
    width = len(header)
    del header
    for row in records:
        if len(row) != width:
            raise ProjectionError(_LAYOUT)
        if row[status].strip() and row[status].strip() not in KNOWN_STATUSES:
            raise ProjectionError("Unrecognized new-system case status. Review the source vocabulary.")
        if row[reason].strip() and row[reason].strip().lower() not in _NEW_SYSTEM_REASONS:
            raise ProjectionError("Unrecognized new-system closure category. Review the source vocabulary.")
        yield [row[i] for i in positions]


def adapter_rows(source: BinaryIO):
    """Give the normalizer presence flags instead of coordinate values."""
    coordinates = [NEW_SYSTEM_ADAPTER_COLUMNS.index(c) for c in ("longitude", "latitude")]
    for row in _rows(source, NEW_SYSTEM_ADAPTER_COLUMNS, {}):
        for position in coordinates:
            row[position] = "present" if row[position] else ""
        yield row


def _validated_hour(value, *, required=False):
    if not value and not required:
        return None
    try:
        if _CLOCK.fullmatch(value):
            return datetime.fromisoformat(value[:-3]).hour
    except ValueError:
        pass
    raise ProjectionError(_CLOCK_ERROR)


def project_new_system(source: BinaryIO | Iterable[bytes], destination: BinaryIO, *,
                       daily_utc: bool = False) -> dict:
    """Validate and copy the approved projection to an empty binary stream.

    Both streams remain owned by the caller. The source can be a reader or
    an iterator of byte chunks. Only reduced records can enter temporary
    storage. The caller must reject a failed destination, enforce transport
    length against source_size_bytes and apply snapshot-level row checks.
    """
    if type(daily_utc) is not bool:
        raise ProjectionError(_CLOCK_ERROR)
    version = UTC_PROJECTION_VERSION if daily_utc else PROJECTION_VERSION
    columns = list(NEW_SYSTEM_ARCHIVE_COLUMNS)
    facts = {"projection_version": version, "header": columns, "columns": list(columns), "ragged_rows": 0}
    index = {name: columns.index(name) for name in columns}
    seen, hours = set(), bytearray()
    utc_hours = []
    try:
        if getattr(destination, "seekable", lambda: False)():
            position = destination.tell()
            length = destination.seek(0, io.SEEK_END)
            destination.seek(position)
            if position or length:
                raise ValueError
    except Exception:
        raise ProjectionError("The output must be an empty binary stream.") from None
    try:
        with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b") as staged:
            with io.TextIOWrapper(staged, encoding="utf-8", newline="") as text:
                writer = csv.writer(text, lineterminator="\n")
                writer.writerow(columns)
                for row in _rows(source, columns, facts):
                    identity = row[index["case_id"]]
                    if not _CASE.fullmatch(identity) or identity in seen:
                        raise ProjectionError("A new-system identifier is malformed or repeated.")
                    seen.add(identity)
                    opened = row[index["open_date"]]
                    hours.append(_validated_hour(opened, required=True))
                    if daily_utc:
                        # Keep the date fields unchanged. Only the
                        # diagnostic profile needs the date and hour here.
                        utc_hours.append(datetime.fromisoformat(opened[:13]))
                    for field in ("close_date", "target_close_date"):
                        _validated_hour(row[index[field]])
                    writer.writerow(row)
                if len(hours) < 11:
                    raise ProjectionError("The new-system file is below the minimum reportable size.")
                if daily_utc:
                    check_daily_utc(pd.Series(pd.to_datetime(utc_hours, utc=True)))
                elif len(hours) >= MIN_ROWS_FOR_PROFILE:
                    opened = pd.Timestamp("2000-01-01") + pd.to_timedelta(np.frombuffer(hours, dtype="uint8"), unit="h")
                    check_clock_profile(pd.Series(opened), "new_system")
                text.flush()
                staged.seek(0)
                digest, size = hashlib.sha256(), 0
                while block := staged.read(_CHUNK):
                    try:
                        written = destination.write(block)
                    except Exception:
                        raise ProjectionError("The reduced stream could not be written.") from None
                    if written != len(block):
                        raise ProjectionError("The reduced stream was not written completely.")
                    digest.update(block)
                    size += len(block)
                facts.update(row_count=len(hours), sha256=digest.hexdigest(), size_bytes=size)
    except ClockError:
        raise ProjectionError(_CLOCK_ERROR) from None
    except ProjectionError:
        raise
    except Exception:
        raise ProjectionError("The reduced file could not be prepared.") from None
    return facts
