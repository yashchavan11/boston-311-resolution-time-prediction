"""Deterministic filing relay tests. No server, real transport, model or publication."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.message import Message
from email.utils import format_datetime
import hashlib
import io
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from deploy.reader import filing


UTC = timezone.utc
BASE = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
NOW = BASE + timedelta(minutes=21, seconds=5)
LABELS = (
    "Construction Debris", "Dead Animal General", "Domestic Animal Issue", "Fallen Tree or Branches",
    "Illegal Dumping or Disposal", "Illegal Graffiti", "Illegal Parking", "Illegally Blocked Sidewalk",
    "Improper Trash Storage", "Litter & Debris", "Missed Waste Pick-up", "Needle Pickup", "Other",
    "Overflowing Trash", "Park Groundskeeping", "Pothole", "Pruning Request", "Sidewalk Repair",
    "Sticker Request", "Street Light Outage", "Trash Placed Out Early", "Utility Contractor Complaints",
    "Wild Animal Issue",
)


def grid(*, source=-31, start=0, end=60):
    def stamp(minutes):
        return (BASE + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows = {name: ["x"] * ((end-start)//5) for name in LABELS}
    rows["Pothole"][:] = ["f1-3"] * len(rows["Pothole"])
    rows["Sticker Request"][:] = ["h3"] * len(rows["Sticker Request"])
    return dict(schema=1, source_utc=stamp(source), start_utc=stamp(start), end_utc=stamp(end), services=rows)


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


BODY = wire(grid())


class Response(io.BytesIO):
    def __init__(self, raw, now):
        super().__init__(raw)
        self.status = 200
        self.headers = Message()
        self.headers["Date"] = format_datetime(now, usegmt=True)
        self.headers["Content-Type"] = "application/json; charset=utf-8"
        self.headers["Content-Length"] = str(len(raw))


class Invented:
    def setUp(self):
        self.now, self.tick = NOW, 10.
        self.enterContext(patch.object(filing, "_now", side_effect=lambda: self.now))
        self.enterContext(patch.object(filing, "time", SimpleNamespace(monotonic=lambda: self.tick)))
        # Replace both the connection and the certificate loader before creating a Board.
        self.context = self.enterContext(patch.object(filing.ssl, "SSLContext"))
        self.https = self.enterContext(patch.object(filing.http.client, "HTTPSConnection"))
        self.conn = self.https.return_value
        self.board = filing.Board()
        self.prepare()

    def prepare(self, data=BODY, *, seconds=0, status=200, stamp=None, **headers):
        self.advance(seconds)
        response = Response(data if isinstance(data, bytes) else wire(data), stamp or self.now)
        response.status = status
        for name, value in headers.items():
            del response.headers[name]
            if value is not None:
                response.headers[name] = value
        self.conn.getresponse.return_value = response
        return response

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)
        self.tick += seconds

    def refused(self, board=None):
        with self.assertRaisesRegex(ValueError, "^Filing board unavailable$"):
            (board or self.board).get()


class Delivery(Invented, unittest.TestCase):
    def test_fixed_transport_shared_cache_and_no_secret_context(self):
        self.assertEqual(self.board.get(), BODY)
        self.advance(29)
        self.assertEqual(self.board.get(), BODY)
        self.https.assert_called_once_with("yashchavan11.github.io", timeout=4, context=self.context.return_value)
        self.context.assert_called_once_with(filing.ssl.PROTOCOL_TLS_CLIENT)
        self.context.return_value.load_default_certs.assert_called_once_with(filing.ssl.Purpose.SERVER_AUTH)
        self.conn.request.assert_called_once()
        args, kwargs = self.conn.request.call_args
        self.assertEqual(args, ("GET", "/boston-311-state/decisions.json"))
        self.assertEqual(set(kwargs), {"headers"})
        self.assertEqual(set(kwargs["headers"]), {"Accept", "Accept-Encoding", "Cache-Control", "User-Agent"})
        self.assertEqual(kwargs["headers"]["Accept-Encoding"], "identity")
        self.conn.close.assert_called_once()
        self.prepare(seconds=1)
        self.assertEqual(self.board.get(), BODY)
        self.assertEqual(self.conn.request.call_count, 2)

    def test_optional_pin_is_independent_and_exact(self):
        for wrong in ("", "0"*64, "g"*64, "f"*63, 2):
            with self.assertRaises(ValueError):
                filing.Board(expected_digest=wrong)
        self.https.assert_not_called()
        pin = hashlib.sha256(BODY).hexdigest()
        self.assertEqual(filing.Board(expected_digest=pin).get(), BODY)
        self.prepare(grid(source=-25))
        self.refused(filing.Board(expected_digest=pin))

    def test_duplicate_noncanonical_unknown_and_oversize_documents(self):
        wrong_name = grid()
        wrong_name["services"]["Unknown"] = wrong_name["services"].pop("Pothole")
        bad_row = grid()
        bad_row["services"]["Pothole"].pop()
        empty = grid()
        for row in empty["services"].values():
            row[:] = ["x"] * len(row)
        for raw in (b"", b"[]", b"\xff", b"x"*(filing.LIMIT+1), b"["*1600+b"]"*1600,
                    BODY+b"\n", json.dumps(grid()).encode(), BODY.replace(b'"schema":1', b'"schema":1,"schema":1'),
                    BODY.replace(b'"Pothole":', b'"Pothole":[],"Pothole":'), wire(dict(grid(), extra="fixture")),
                    wire(dict(grid(), schema=True)), wire(dict(grid(), schema=1.0)), wire(dict(grid(), schema=2)),
                    wire(empty), wire(bad_row), wire(wrong_name), wire(dict(grid(), services=[]))):
            with self.subTest(size=len(raw)):
                self.prepare(raw)
                self.refused(filing.Board())

    def test_display_vocabulary_including_duration_fallback(self):
        for name, token in (("Pothole", "h1"), ("Illegal Graffiti", "f1-4"), ("Other", "d1"),
                            ("Sticker Request", "h20"), ("Sticker Request", "d0"), ("Sticker Request", "d14"),
                            ("Pothole", "f1-11"), ("Pothole", "f2-5"), ("Pothole", "f3-01"), ("Pothole", 1)):
            data = grid()
            data["services"][name][-1] = token
            self.prepare(data)
            self.refused(filing.Board())
        data = grid()
        for name in ("Improper Trash Storage", "Missed Waste Pick-up", "Needle Pickup",
                     "Sticker Request", "Trash Placed Out Early"):
            data["services"][name][:8] = ["h0", "h19", "d1", "d13", "w2", "f1-0", "f3-10", "f7-4"]
        self.prepare(data)
        self.assertEqual(self.board.get(), wire(data))

    def test_utc_and_grid_horizon(self):
        for data in (grid(start=25), grid(end=20), grid(source=1), grid(start=2, end=62), grid(source=-2101),
                     dict(grid(), source_utc="2026-12-26T11:29:01Z"), dict(grid(), end_utc="2026-12-26T13:00:00+00:00"),
                     dict(grid(), end_utc="2026-02-30T13:00:00Z"), dict(grid(), end_utc="2026-12-26T13:01:00Z")):
            self.prepare(data)
            self.refused(filing.Board())
        data = grid(source=-2100)
        self.prepare(data)
        self.assertEqual(self.board.get(), wire(data))

    def test_no_redirect_no_cookie_no_invalid_headers(self):
        for status in (204, 301, 302, 304, 307, 404, 500):
            self.prepare(status=status)
            self.refused(filing.Board())
        for key, value in (("Content-Encoding", "gzip"), ("Content-Type", "text/html"), ("Location", "/other"),
                           ("Set-Cookie", "unwanted"), ("Content-Range", "partial"), ("Content-Length", "4"),
                           ("Content-Length", str(filing.LIMIT+1)), ("Transfer-Encoding", "chunked"),
                           ("Date", None), ("Date", "invalid"), ("Age", "129600"), ("Age", "-1")):
            self.prepare(**{key: value})
            self.refused(filing.Board())
        for header in ("Date", "Content-Type", "Content-Length", "Age"):
            response = self.prepare(Age="0")
            response.headers[header] = response.headers[header]
            self.refused(filing.Board())
        self.assertEqual(self.conn.close.call_count, self.conn.request.call_count)
        self.prepare(**{"Content-Length": None, "Transfer-Encoding": "chunked"})
        self.assertEqual(self.board.get(), BODY)

    def test_cdn_clocks_original_restamped_and_split_slots(self):
        for delta in (0, -120):
            self.prepare(stamp=self.now + timedelta(seconds=delta), Age="120")
            self.assertEqual(filing.Board().get(), BODY)
        for delta in (31, -31):
            self.prepare(stamp=self.now + timedelta(seconds=delta))
            self.refused(filing.Board())
        self.advance(225)  # 12:24:50. Both clocks are plausible but they span a slot.
        self.prepare(Age="20")
        self.refused(filing.Board())
        self.prepare(stamp=self.now+timedelta(seconds=8))
        self.assertEqual(self.board.get(), BODY)
        self.prepare(seconds=2, status=503)
        self.refused()

    def test_expiry_is_exclusive_even_with_fresh_cache(self):
        self.advance(234)
        self.prepare(grid(end=25))
        self.assertEqual(self.board.get(), wire(grid(end=25)))
        self.prepare(grid(end=25), seconds=1)
        self.refused()

    def test_bad_clocks_late_or_failed_reads_do_not_revive_cache(self):
        self.assertEqual(self.board.get(), BODY)
        self.tick -= .5
        self.refused()
        self.advance(1)
        self.now -= timedelta(seconds=2)
        self.refused()
        self.prepare(seconds=31, status=502)
        self.refused()
        self.refused()
        self.assertEqual(self.conn.request.call_count, 2)
        self.conn.getresponse.side_effect = OSError("invented diagnostic")
        self.advance(4)
        self.refused()
        self.assertEqual(self.conn.close.call_count, 3)
        self.conn.getresponse.side_effect = None
        response = self.prepare(seconds=4)
        response.read = Mock(side_effect=lambda n: (self.advance(9), BODY)[1])
        self.refused()

    def test_regressed_cutoff_or_start_blocks_even_after_failed_fetch(self):
        self.prepare(grid(start=5))
        self.board.get()
        self.prepare(seconds=31, status=500)
        self.refused()
        self.prepare(grid(source=-32, start=10), seconds=5)
        self.refused()
        self.prepare(grid(source=-21, start=0), seconds=5)
        self.refused()
        valid = grid(source=-21, start=10)
        self.prepare(valid, seconds=5)
        self.assertEqual(self.board.get(), wire(valid))

    def test_same_release_conflict_is_sticky_until_new_source(self):
        self.board.get()
        conflict = grid()
        conflict["services"]["Pothole"][0] = "x"
        self.prepare(conflict, seconds=31)
        self.refused()
        self.prepare(seconds=5)
        self.refused()
        self.prepare(grid(start=5), seconds=5)
        self.refused()
        replacement = grid(source=-20, start=5)
        self.prepare(replacement, seconds=5)
        self.assertEqual(self.board.get(), wire(replacement))

    def test_same_source_may_shorten_or_withhold_but_not_restore(self):
        self.board.get()
        held = grid(start=5, end=55)
        held["services"]["Pothole"][4] = "x"
        self.prepare(held, seconds=31)
        self.assertEqual(self.board.get(), wire(held))
        self.prepare(grid(start=10, end=55), seconds=31)
        self.refused()

    def test_same_source_cannot_extend_or_change_future_answer(self):
        changed = grid(start=5)
        changed["services"]["Pothole"][-1] = "f7-3"
        for candidate in (grid(start=5, end=65), changed):
            self.prepare()
            board = filing.Board()
            board.get()
            self.prepare(candidate, seconds=31)
            self.refused(board)

    def test_same_source_shift_compares_aligned_slots(self):
        original = grid()
        original["services"]["Pothole"][5] = "x"
        self.prepare(original)
        self.board.get()
        shifted = grid(start=5)
        shifted["services"]["Pothole"][4] = "x"
        self.prepare(shifted, seconds=31)
        self.assertEqual(self.board.get(), wire(shifted))

    def test_clock_jump_invalidates_cache_and_requires_new_proof(self):
        self.board.get()
        self.now += timedelta(seconds=6)
        self.refused()
        self.prepare(status=503)
        self.refused()
        self.assertEqual(self.conn.request.call_count, 2)
        self.prepare(seconds=5)
        self.assertEqual(self.board.get(), BODY)

    def test_sync_single_flight(self):
        started, finish = threading.Event(), threading.Event()
        original = self.conn.getresponse.return_value
        def blocked():
            started.set()
            if not finish.wait(3):
                raise TimeoutError
            return original
        self.conn.getresponse.side_effect = blocked
        with ThreadPoolExecutor(max_workers=1) as pool:
            active = pool.submit(self.board.get)
            try:
                self.assertTrue(started.wait(2))
                self.refused()
            finally:
                finish.set()
            self.assertEqual(active.result(timeout=2), BODY)
            self.assertEqual(self.conn.request.call_count, 1)


class AsyncDelivery(Invented, unittest.IsolatedAsyncioTestCase):
    async def test_worker_cache_shutdown_and_no_custom_bytes(self):
        normal = filing.BoardReader()
        try:
            self.assertEqual(await normal.read(), BODY)
            self.assertEqual(await normal.read(), BODY)
            self.assertEqual(self.conn.request.call_count, 1)
        finally:
            normal.close()
        with self.assertRaises(ValueError):
            await normal.read()
        for raw in (b"unreviewed", b"[]", wire(grid(end=20))):
            reader = filing.BoardReader(lambda: raw)
            try:
                with self.assertRaises(ValueError):
                    await reader.read()
            finally:
                reader.close()

    async def test_fast_refusal_retains_slot_through_disconnect(self):
        start, finish = threading.Event(), threading.Event()
        def blocked():
            start.set()
            if not finish.wait(3):
                raise TimeoutError
            return BODY
        reader = filing.BoardReader(blocked)
        try:
            live = asyncio.create_task(reader.read())
            self.assertTrue(await asyncio.to_thread(start.wait, 2))
            with self.assertRaises(ValueError):
                await reader.read()
            live.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await live
            with self.assertRaises(ValueError):
                await reader.read()
        finally:
            finish.set()
            reader.close()

    async def test_deadline_and_error_sanitizing(self):
        def slow():
            self.advance(9)
            return BODY
        for callback in (slow, Mock(side_effect=RuntimeError("fake diagnostic body"))):
            reader = filing.BoardReader(callback)
            try:
                with self.assertRaisesRegex(ValueError, "^Filing board unavailable$"):
                    await reader.read()
            finally:
                reader.close()

    async def test_timeout_keeps_single_slot_until_worker_exits(self):
        started, release = threading.Event(), threading.Event()

        def blocked():
            started.set()
            if not release.wait(3):
                raise TimeoutError
            return BODY

        callback = Mock(side_effect=blocked)
        reader = filing.BoardReader(callback)
        try:
            with patch.object(filing, "DEADLINE", .08):
                with self.assertRaises(ValueError):
                    await reader.read()
            self.assertTrue(started.is_set())
            with self.assertRaises(ValueError):
                await reader.read()
            callback.assert_called_once_with()
        finally:
            release.set()
            reader.close()
