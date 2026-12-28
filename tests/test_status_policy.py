"""Invented labels and in-memory SQLite only. Every worker opens its own connection."""
import contextlib
import io
import json
import sqlite3
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone

from deploy.status.policy import Ledger, MAX_ATTEMPTS, Reply, Sample, UNAVAILABLE, Witness, rehearse


def utc(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


# Dec 27 in Boston, even though UTC has already rolled over.
NOW = utc("2026-12-28T04:42:30")
ACTION = dict(action="check_status", permission=True, label="fiction-A", filed="2026-12-27")
ITEM = Sample("fiction-A", NOW-7200, NOW-300, "open", public=True, blocked=False)
OK = Reply(200, ITEM, issued=NOW)


class Shared:
    """A disposable transaction fixture. The witness is independent of the mutable row."""
    def __init__(self):
        self.uri = f"file:status-{id(self)}?mode=memory&cache=shared"
        self.db = self.connect()
        self.db.execute("CREATE TABLE gate (row TEXT NOT NULL)")
        self.db.execute("CREATE TABLE witness (version INTEGER NOT NULL)")
        self.db.execute("INSERT INTO gate VALUES (?)", (json.dumps(asdict(Ledger(NOW, (), False, 0, False))),))
        self.db.execute("INSERT INTO witness VALUES (0)")
        self.tick = self.heartbeat = NOW

    def connect(self):
        return sqlite3.connect(self.uri, isolation_level=None, uri=True)

    def advance(self, delta):
        self.tick = self.heartbeat = NOW + delta

    def ledger(self, db=None):
        raw, = (db or self.db).execute("SELECT row FROM gate").fetchone()
        fields = json.loads(raw)
        fields["attempts"] = tuple(fields["attempts"])
        return Ledger(**fields)


class Worker:
    def __init__(self, shared, bad_ack=None):
        self.shared = shared
        self.bad_ack = bad_ack
        self.transactions = 0

    def transact(self, edit):
        self.transactions += 1
        with contextlib.closing(self.shared.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            version, = db.execute("SELECT version FROM witness").fetchone()
            before = self.shared.ledger(db)
            witness = Witness(self.shared.tick, self.shared.heartbeat, version)
            changed = edit(before, witness)
            db.execute("UPDATE gate SET row=?", (json.dumps(asdict(changed)),))
            db.execute("UPDATE witness SET version=version+1")
            db.commit()
        return before if self.bad_ack == self.transactions else changed


class StatusPolicy(unittest.TestCase):
    def setUp(self):
        self.shared = Shared()
        self.addCleanup(self.shared.db.close)

    def ask(self, reply=OK, *, form=ACTION, worker=None, clock=None):
        return rehearse(form, reply, store=worker or Worker(self.shared), clock=clock or (lambda: self.shared.tick))

    def later(self, seconds, reply=OK):
        self.shared.advance(seconds)
        return self.ask(replace(reply, issued=self.shared.tick))

    def test_explicit_action_before_store(self):
        worker = Worker(self.shared)
        malformed = [None, [], {}, dict(ACTION, other=True), dict(ACTION, action="preview"),
                     dict(ACTION, label="fiction-A/extra"), dict(ACTION, label=["fiction-A"]),
                     dict(ACTION, permission=False), dict(ACTION, permission=1), dict(ACTION, permission="yes"),
                     dict(ACTION, filed="2026-12-28"), dict(ACTION, filed="2026-02-29"),
                     dict(ACTION, filed="2026-1-2")]
        self.assertEqual([self.ask(form=x, worker=worker) for x in malformed], [UNAVAILABLE]*len(malformed))
        self.shared.advance(100*86400)
        for day in ("2026-11-23", "2026-12-22", "2026-12-28", "2027-01-20", "2027-02-21"):
            self.assertEqual(self.ask(form=dict(ACTION, filed=day), worker=worker), UNAVAILABLE)
        self.assertEqual(worker.transactions, 0)

    def test_status_only_and_conservative_clock(self):
        for i, (patch, expected) in enumerate([
            ({}, "open"), ({"status": "closed"}, "closed"), ({"status": "closed", "transferred": True}, "transferred"),
            ({"reopened": True}, "reopened"),
        ]):
            self.shared.advance(i*4)
            value = self.ask(replace(OK, sample=replace(ITEM, **patch), age=60))
            self.assertEqual(asdict(value), dict(status=expected, as_of_utc="2026-12-28T04:41Z"))
        self.assertEqual(self.later(60, replace(OK, sample=replace(ITEM, status="transferred"))).status, "transferred")
        self.assertEqual(self.later(64, replace(OK, sample=replace(ITEM, status="reopened"))).status, "reopened")
        self.assertNotIn(ACTION["label"], self.shared.db.execute("SELECT row FROM gate").fetchone()[0])

    def test_wrong_identity_or_unverified_record_has_one_generic_failure(self):
        cases = [dict(label="fiction-B"), dict(public=1), dict(public=False), dict(blocked=True), dict(blocked=None),
                 dict(status="unknown"), dict(status="closed", reopened=True), dict(reopened="no"),
                 dict(transferred=True, reopened=True), dict(opened=NOW-86400), dict(opened=True),
                 dict(updated=NOW-7201), dict(updated=False)]
        for i, patch in enumerate(cases):
            with self.subTest(i=i):
                self.assertEqual(self.later(i*60, replace(OK, sample=replace(ITEM, **patch))), UNAVAILABLE)
        self.assertEqual(len(self.shared.ledger().attempts), len(cases))

    def test_protected_actual_day_with_permitted_claim(self):
        self.shared.advance(3600)
        hidden = Sample("fiction-A", NOW+1800, None, "open", True, False)
        self.assertEqual(self.ask(Reply(200, hidden, issued=self.shared.tick)), UNAVAILABLE)
        self.assertEqual(len(self.shared.ledger().attempts), 1)

    def test_timing_and_freshness(self):
        for i, patch in enumerate([
            dict(issued=NOW-180, age=90), dict(issued=NOW-91), dict(age=91), dict(age=-1), dict(age=False),
            dict(issued=None), dict(issued=NOW+900), dict(sample=replace(ITEM, updated=NOW+900)),
            dict(sample=replace(ITEM, opened=NOW+900, updated=None)),
            dict(age=90, sample=replace(ITEM, updated=NOW+9*60))
        ]):
            self.shared.advance(i*60)
            reply = replace(replace(OK, issued=self.shared.tick), **patch)
            self.assertEqual(self.ask(reply), UNAVAILABLE)

    def test_global_rolling_and_total_budget_consumes_failures(self):
        for i in range(20):
            self.assertEqual(self.later(i*60, Reply(503)), UNAVAILABLE)
        self.assertEqual(self.later(1200), UNAVAILABLE)
        self.assertEqual(len(self.shared.ledger().attempts), 20)
        for i in range(MAX_ATTEMPTS-20):
            self.assertEqual(self.later(3600 + i*60).status, "open")
        self.assertEqual(self.later(86400), UNAVAILABLE)
        self.assertEqual(len(self.shared.ledger().attempts), MAX_ATTEMPTS)

    def test_minute_and_spacing_across_new_workers(self):
        self.assertEqual(self.ask().status, "open")
        self.assertEqual(self.later(2), UNAVAILABLE)
        for delta in (3, 6, 9):
            self.assertEqual(self.later(delta).status, "open")
        self.assertEqual(self.later(59), UNAVAILABLE)
        self.assertEqual(self.later(60).status, "open")

    def test_shared_retry_after_and_auth_stop(self):
        self.assertEqual(self.ask(Reply(429, retry_after=130)), UNAVAILABLE)
        self.assertEqual(self.later(129), UNAVAILABLE)
        self.assertEqual(self.later(130, Reply(429)), UNAVAILABLE)
        self.assertEqual(self.later(1029), UNAVAILABLE)
        self.assertEqual(self.later(1030, Reply(403)), UNAVAILABLE)
        self.assertEqual(self.later(86400), UNAVAILABLE)
        self.assertTrue(self.shared.ledger().stopped)
        self.assertEqual(len(self.shared.ledger().attempts), 3)

    def test_uncertain_cooldown_does_not_rearm(self):
        self.assertEqual(self.ask(Reply(429, retry_after=True)), UNAVAILABLE)
        self.assertEqual(self.later(86400), UNAVAILABLE)
        self.assertTrue(self.shared.ledger().stopped)

    def test_concurrent_worker_cannot_pass_a_pending_debit(self):
        pending, finish = threading.Event(), threading.Event()
        reads = iter(range(3))

        def clock():
            if next(reads) == 1:
                pending.set()
                if not finish.wait(5):
                    raise TimeoutError
            return self.shared.tick

        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.ask, clock=clock)
            try:
                self.assertTrue(pending.wait(5))
                self.assertEqual(self.later(4), UNAVAILABLE)
            finally:
                finish.set()
            self.assertEqual(first.result(timeout=5).status, "open")
        self.assertEqual(self.shared.ledger().attempts, (NOW,))

    def test_interrupted_debit_stays_blocked(self):
        self.assertEqual(self.ask(worker=Worker(self.shared, bad_ack=1)), UNAVAILABLE)
        self.assertTrue(self.shared.ledger().pending)
        self.assertEqual(self.later(86400), UNAVAILABLE)

    def test_failed_settlement_acknowledgment_suppresses_status(self):
        self.assertEqual(self.ask(worker=Worker(self.shared, bad_ack=2)), UNAVAILABLE)
        self.assertEqual(self.shared.ledger().attempts, (NOW,))

    def test_numeric_substitution_in_commit_acknowledgment(self):
        class BadReceipt(Worker):
            def transact(self, edit):
                committed = super().transact(edit)
                return replace(committed, pending=int(committed.pending))
        self.assertEqual(self.ask(worker=BadReceipt(self.shared)), UNAVAILABLE)
        self.assertTrue(self.shared.ledger().pending)

    def test_malformed_shared_history_never_bootstraps(self):
        self.shared.advance(65)
        self.shared.db.execute("UPDATE witness SET version=4")
        for ticks in ((NOW+3, NOW), (NOW, NOW+1), (NOW, NOW+60), (False, NOW)):
            # Two completed debits. The final tick may not exceed the last write.
            damaged = Ledger(NOW+30, ticks, False, 0, False)
            self.shared.db.execute("UPDATE gate SET row=?", (json.dumps(asdict(damaged)),))
            self.assertEqual(self.ask(), UNAVAILABLE)
            self.assertEqual(self.shared.ledger(), damaged)

    def test_heartbeat_expires_while_attempt_is_pending(self):
        def clock():
            if self.shared.ledger().pending:
                self.shared.tick += 2
            return self.shared.tick
        self.shared.tick = NOW+29
        self.assertEqual(self.ask(clock=clock), UNAVAILABLE)
        self.assertTrue(self.shared.ledger().pending)
        self.assertEqual(self.later(120), UNAVAILABLE)

    def test_invalid_or_redirected_projection_cannot_produce_status(self):
        for i, reply in enumerate((Reply(302, ITEM, NOW), Reply(404), Reply(200),
                                   replace(OK, sample=[ITEM, ITEM]))):
            self.assertEqual(self.later(i*60, reply), UNAVAILABLE)
        self.assertEqual(len(self.shared.ledger().attempts), 4)

    def test_stale_store_regression_and_version_mismatch(self):
        self.shared.tick += 31
        self.assertEqual(self.ask(), UNAVAILABLE)
        self.shared.heartbeat = self.shared.tick+1
        self.assertEqual(self.ask(), UNAVAILABLE)
        self.assertEqual(self.later(60).status, "open")
        self.assertEqual(self.later(59), UNAVAILABLE)
        self.shared.db.execute("UPDATE witness SET version=0")
        self.assertEqual(self.later(120), UNAVAILABLE)
        self.assertEqual(len(self.shared.ledger().attempts), 1)

    def test_inflight_clock_rollback_leaves_debit_pending(self):
        self.assertEqual(self.ask(clock=iter((NOW, NOW-1)).__next__), UNAVAILABLE)
        self.assertTrue(self.shared.ledger().pending)

    def test_response_deadline(self):
        self.assertEqual(self.ask(clock=iter((NOW, NOW, NOW+13)).__next__), UNAVAILABLE)
        self.assertEqual(self.shared.ledger().attempts, (NOW,))

    def test_settlement_delay_never_moves_status_forward_or_renews_freshness(self):
        for delta, patch, expected in ((0, dict(age=31), "2026-12-28T04:41Z"),
                                       (4, dict(age=89), None),
                                       (8, dict(issued=NOW+9), None)):
            self.shared.advance(delta)
            t = self.shared.tick
            reply = replace(replace(OK, issued=t), **patch)
            result = self.ask(reply, clock=iter((t, t, t+2)).__next__)
            self.assertEqual(result.as_of_utc, expected)

    def test_unavailable_or_missing_store_no_local_fallback(self):
        class Failed:
            def transact(self, edit):
                raise RuntimeError("fixture error that must not escape")
        logs = io.StringIO()
        with contextlib.redirect_stdout(logs), contextlib.redirect_stderr(logs):
            self.assertEqual(self.ask(worker=Failed()), UNAVAILABLE)
            self.shared.db.execute("DELETE FROM gate")
            self.assertEqual(self.ask(), UNAVAILABLE)
        self.assertEqual(logs.getvalue(), "")
