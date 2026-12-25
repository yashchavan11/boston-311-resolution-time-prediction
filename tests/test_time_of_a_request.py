"""A visitor asks about now. Only the operator may ask about another time.

An independent review of the staging fixes (24 December 2026) found that
the public estimate route took a time of up to 36 hours either side of
now, and that this one parameter did two things nobody intended:

1. Every five-minute step that is asked about needs its own table of
   answers, computed one at a time, 11.5 seconds each on the free host. A
   visitor could ask for a different step with every request and, from
   inside the rate limit, queue ten minutes of work in one minute. Every
   other visitor waited behind it.
2. No forecast is shown once the City's data is 96 hours old. Asked about
   36 hours ago, the same service gave a forecast, because the data was
   younger then.

The page never sent that parameter. It now needs the administrator token.

The same review found that the first answer of *every* step is the slow
one, not only the first after a start. So the service now computes the
next step's table shortly before the step begins, and a table that exists
is handed out without waiting for one that is being computed.
"""

import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.bundle import load_bundle
from b311.serving import app as service_module
from b311.serving.app import WARM_AHEAD_SECONDS, create_app
from b311.serving.predictor import Predictor
from tests.test_serving import CUTOFF, NOW, TOKEN, bundle_dir, world  # noqa: F401 - fixtures

ASK = "/api/v1/predictions"
OPERATOR = {"X-Admin-Token": TOKEN}
STEP = pd.Timedelta(minutes=5)
CHECKED_AT = (CUTOFF + pd.Timedelta(hours=4)).floor("5min")      # the release check asks one question of every bundle it loads, at this time


def steps_ready(app) -> set:
    """The time steps whose answers exist, leaving out the one the release check made."""
    return set(app.state.service.predictor._tables) - {CHECKED_AT}


def service_at(bundle_dir, moment=NOW, **settings):
    app = create_app(bundle_dir, admin_token=TOKEN, rate_limit_per_minute=1000, now=lambda: moment, warm_in_background=False, **settings)
    return app, TestClient(app)


def stamp(moment) -> str:
    return pd.Timestamp(moment).strftime("%Y-%m-%dT%H:%M:%S")


class TestOnlyTheOperatorChoosesTheTime:
    def test_a_visitor_who_names_a_time_is_refused_and_nothing_is_computed(self, bundle_dir):
        app, client = service_at(bundle_dir)
        tables = set(app.state.service.predictor._tables)
        answer = client.get(ASK, params={"service": "Pothole", "at": stamp(NOW - pd.Timedelta(hours=3))})
        assert answer.status_code == 403
        assert answer.json()["error"]["code"] == "time_needs_token" and answer.json()["error"]["field"] == "at"
        assert set(app.state.service.predictor._tables) == tables, "no table was computed for the time that was asked about"
        assert "time_refused" not in client.get("/admin/metrics", headers=OPERATOR).json()["counters"]
        counters = app.state.metrics.snapshot()["counters"]
        assert counters["time_refused"] == 1 and "answer_supported" not in counters

    def test_the_present_moment_needs_no_token(self, bundle_dir):
        _, client = service_at(bundle_dir)
        answer = client.get(ASK, params={"service": "Pothole"})
        assert answer.status_code == 200 and answer.json()["request"]["asked_at_boston_time"] == stamp(NOW)

    def test_the_operator_can_ask_about_another_time(self, bundle_dir):
        _, client = service_at(bundle_dir)
        earlier = NOW - pd.Timedelta(hours=3)
        answer = client.get(ASK, params={"service": "Pothole", "at": stamp(earlier)}, headers=OPERATOR)
        assert answer.status_code == 200 and answer.json()["request"]["asked_at_boston_time"] == stamp(earlier)
        from b311.serving.public import prediction
        assert answer.json()["estimate"] == prediction(Predictor(load_bundle(bundle_dir)).predict("Pothole", None, earlier))["estimate"]
        assert answer.json()["diagnostic"] is True and not answer.json()["current_forecasts_withheld"]
        assert "answer" not in answer.json() and "next" not in answer.json()
        assert answer.json()["closure_kinds"] is answer.json()["what_happened_so_far"] is answer.json()["evidence"] is None
        private = client.get(ASK, params={"service": "Pothole", "at": stamp(earlier)},
                             headers={**OPERATOR, "Origin": "https://elsewhere.example"})
        assert private.status_code == 200 and private.headers["cache-control"] == "no-store"
        assert "access-control-allow-origin" not in private.headers

    @pytest.mark.parametrize("token", ["", "wrong", TOKEN + "x", TOKEN[:-1]])
    def test_a_wrong_token_is_no_token(self, bundle_dir, token):
        _, client = service_at(bundle_dir)
        answer = client.get(ASK, params={"service": "Pothole", "at": stamp(NOW - STEP)}, headers={"X-Admin-Token": token})
        assert answer.status_code == 403 and answer.json()["error"]["code"] == "time_needs_token"

    def test_a_service_without_an_administrator_token_accepts_no_time_at_all(self, bundle_dir):
        client = TestClient(create_app(bundle_dir, admin_token="", now=lambda: NOW, warm_in_background=False))
        assert client.get(ASK, params={"service": "Pothole", "at": stamp(NOW - STEP)}, headers={"X-Admin-Token": ""}).status_code == 403
        assert client.get(ASK, params={"service": "Pothole"}).status_code == 200

    @pytest.mark.parametrize("headers", [{}, OPERATOR])
    def test_a_time_that_cannot_be_read_is_still_called_that(self, bundle_dir, headers):
        _, client = service_at(bundle_dir)
        for at in ("yesterday-ish", "2026-11-20T13:00:00+00:00", "2026-12-25T13:00:00"):
            answer = client.get(ASK, params={"service": "Pothole", "at": at}, headers=headers)
            assert answer.status_code == 422 and answer.json()["error"]["code"] == "invalid_time"

    def test_one_visitor_inside_the_limit_cannot_queue_work_for_everyone(self, bundle_dir, monkeypatch):
        # What the review measured: 54 requests in a minute, each for another five-minute step, none refused, and an
        # ordinary visitor got nothing for two minutes.
        app, client = service_at(bundle_dir)
        computed = []
        real = Predictor.forecast

        def counting(self, requests, *args, **kwargs):
            computed.append(len(requests))
            return real(self, requests, *args, **kwargs)
        monkeypatch.setattr(Predictor, "forecast", counting)
        refused = [client.get(ASK, params={"service": "Pothole", "at": stamp(NOW - n * STEP)}).status_code for n in range(1, 55)]
        assert refused == [403] * 54
        assert client.get(ASK, params={"service": "Pothole"}).status_code == 200, "an ordinary visitor is answered"
        assert computed == [], "and from the table that was already there: 54 requests led to no computation at all"

    def test_the_96_hour_rule_cannot_be_walked_around_by_asking_about_the_past(self, bundle_dir):
        much_later = CUTOFF + pd.Timedelta(hours=100)
        _, client = service_at(bundle_dir, moment=much_later)
        today = client.get(ASK, params={"service": "Pothole"}).json()
        assert today["status"] == "unavailable" and today["estimate"] is None and today["data_age_hours"] == 100.0
        back_then = client.get(ASK, params={"service": "Pothole", "at": stamp(much_later - pd.Timedelta(hours=36))})
        assert back_then.status_code == 403 and "estimate" not in back_then.json(), "36 hours back the data was 64 hours old, and a forecast would be shown"
        # The operator can still ask what the service said then, and is told how old the data was at that time.
        diagnosis = client.get(ASK, params={"service": "Pothole", "at": stamp(much_later - pd.Timedelta(hours=36))}, headers=OPERATOR).json()
        assert diagnosis["status"] == "supported" and diagnosis["data_age_hours"] == 64.0 and diagnosis["data_is_stale"] is True
        assert diagnosis["current_forecasts_withheld"] and diagnosis["diagnostic"]
        assert "answer" not in diagnosis and "next" not in diagnosis
        assert client.get(ASK, params={"service": "Pothole"}, headers=OPERATOR).json()["estimate"] is None


class TestATableThatExistsNeverWaitsForOneBeingComputed:
    def predictor(self, bundle_dir) -> Predictor:
        return Predictor(load_bundle(bundle_dir))

    def test_a_lookup_does_not_wait_for_the_computation_of_another_step(self, bundle_dir, monkeypatch):
        predictor = self.predictor(bundle_dir)
        ready, slow = pd.Timestamp(NOW).floor("5min"), pd.Timestamp(NOW).floor("5min") + STEP
        predictor.table_at(ready)
        entered, release = threading.Event(), threading.Event()
        real = predictor.forecast

        def held_up(requests, *args, **kwargs):
            entered.set()
            assert release.wait(20), "the test forgot to release the computation"
            return real(requests, *args, **kwargs)
        monkeypatch.setattr(predictor, "forecast", held_up)
        computing = threading.Thread(target=predictor.table_at, args=(slow,))
        computing.start()
        try:
            assert entered.wait(10), "the computation of the next step began"
            started = time.perf_counter()
            answer = predictor.predict("Pothole", None, NOW)
            waited = time.perf_counter() - started
            assert answer["status"] == "supported" and waited < 1.0, f"a lookup waited {waited:.2f} s behind a computation that had not finished"
        finally:
            release.set()
            computing.join(20)
        assert slow in predictor._tables

    def test_the_same_new_step_asked_for_twice_is_computed_once(self, bundle_dir, monkeypatch):
        predictor = self.predictor(bundle_dir)
        step = pd.Timestamp(NOW).floor("5min")
        calls, entered, release = [], threading.Event(), threading.Event()
        real = predictor.forecast

        def held_up(requests, *args, **kwargs):
            calls.append(1)
            entered.set()
            assert release.wait(20)
            return real(requests, *args, **kwargs)
        monkeypatch.setattr(predictor, "forecast", held_up)
        answers = []
        askers = [threading.Thread(target=lambda: answers.append(predictor.table_at(step))) for _ in range(6)]
        for asker in askers:
            asker.start()
        assert entered.wait(10)
        time.sleep(0.2)                       # the other five have arrived and are waiting their turn
        release.set()
        for asker in askers:
            asker.join(20)
        assert len(calls) == 1 and len(answers) == 6 and all(answer is answers[0] for answer in answers)

    def test_tables_are_computed_one_at_a_time(self, bundle_dir, monkeypatch):
        predictor = self.predictor(bundle_dir)
        base = pd.Timestamp(NOW).floor("5min")
        running, most, guard = [0], [0], threading.Lock()
        real = predictor.forecast

        def watched(requests, *args, **kwargs):
            with guard:
                running[0] += 1
                most[0] = max(most[0], running[0])
            time.sleep(0.05)
            try:
                return real(requests, *args, **kwargs)
            finally:
                with guard:
                    running[0] -= 1
        monkeypatch.setattr(predictor, "forecast", watched)
        askers = [threading.Thread(target=predictor.table_at, args=(base + n * STEP,)) for n in range(4)]
        for asker in askers:
            asker.start()
        for asker in askers:
            asker.join(30)
        assert most[0] == 1 and all(base + n * STEP in predictor._tables for n in range(4))

    def test_a_computation_that_fails_holds_nobody_up_afterwards(self, bundle_dir, monkeypatch):
        predictor = self.predictor(bundle_dir)
        step = pd.Timestamp(NOW).floor("5min")
        real, failures = predictor.forecast, [RuntimeError("no table today")]

        def failing_once(requests, *args, **kwargs):
            if failures:
                raise failures.pop()
            return real(requests, *args, **kwargs)
        monkeypatch.setattr(predictor, "forecast", failing_once)
        with pytest.raises(RuntimeError):
            predictor.table_at(step)
        assert step not in predictor._tables
        assert predictor.predict("Pothole", None, NOW)["status"] == "supported", "the next request computes the table itself"


class TestTheNextStepIsReadyBeforeItBegins:
    def test_early_in_a_step_only_that_step_is_computed(self, bundle_dir):
        early = pd.Timestamp("2026-11-20 13:00:10")
        app, _ = service_at(bundle_dir, moment=early)
        assert steps_ready(app) == {pd.Timestamp("2026-11-20 13:00")}
        assert app.state.service.steps_computed_ahead == 1

    def test_near_the_end_of_a_step_the_next_one_is_computed_too(self, bundle_dir):
        late = pd.Timestamp("2026-11-20 13:05") - pd.Timedelta(seconds=WARM_AHEAD_SECONDS - 10)
        app, client = service_at(bundle_dir, moment=late)
        assert steps_ready(app) == {pd.Timestamp("2026-11-20 13:00"), pd.Timestamp("2026-11-20 13:05")}
        board = client.get("/admin/dashboard", headers=OPERATOR).json()["service"]
        assert board["steps_computed_ahead"] == 2 and board["first_answers_computed_in_seconds"] is not None

    def test_a_service_that_starts_just_before_a_step_spares_its_first_visitor_two_computations(self, bundle_dir, monkeypatch):
        # The review saw 84 seconds where one table took 46: the visitor arrived just after a boundary that followed a start.
        just_before = pd.Timestamp("2026-11-20 13:04:55")
        app, _ = service_at(bundle_dir, moment=just_before)
        computed = []
        real = Predictor.forecast
        monkeypatch.setattr(Predictor, "forecast", lambda self, requests, *a, **k: (computed.append(1), real(self, requests, *a, **k))[1])
        answer = app.state.service.predictor.predict("Pothole", None, pd.Timestamp("2026-11-20 13:05:02"))
        assert answer["status"] == "supported" and computed == [], "the first visitor of the new step is answered by a lookup"

    def test_the_loop_computes_one_table_for_each_step_and_sleeps_in_between(self, bundle_dir):
        app, _ = service_at(bundle_dir, moment=NOW)
        service = app.state.service
        clock = {"now": pd.Timestamp("2026-11-20 13:00:10")}
        sleeps = []

        class Stop:
            def is_set(self):
                return len(sleeps) >= 6

            def wait(self, seconds):
                sleeps.append(round(seconds, 1))
                clock["now"] += pd.Timedelta(seconds=seconds)
        service.keep_warm(lambda: clock["now"], Stop())
        # 13:00:10 -> half a second past 13:03:30, which is 90 s before 13:05 -> half a second past 13:05 -> past 13:08:30 -> ...
        assert sleeps == [200.5, 90.0, 210.0, 90.0, 210.0, 90.0]
        assert steps_ready(app) == {pd.Timestamp(f"2026-11-20 13:{minute:02d}") for minute in (0, 5, 10, 15)}
        assert service.steps_computed_ahead == 4, "13:00 at the start, then one table for each of the three steps that followed"

    def test_a_table_that_cannot_be_computed_stops_neither_the_loop_nor_the_service(self, bundle_dir, monkeypatch):
        app, client = service_at(bundle_dir, moment=NOW)
        service = app.state.service
        monkeypatch.setattr(service.predictor, "table_at", lambda step: (_ for _ in ()).throw(RuntimeError("no table today")))
        service.warm(pd.Timestamp("2026-11-20 14:00:10"), in_background=False)       # another step than the one computed at the start: must not raise
        assert service.steps_computed_ahead == 1 and client.get("/healthz").status_code == 200

    def test_the_loop_runs_in_the_real_service_and_in_no_test_unless_asked(self, bundle_dir, monkeypatch):
        quiet = create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW, warm_in_background=False)
        assert not any(thread.name == "warm-ahead" and thread.is_alive() for thread in threading.enumerate())
        app = create_app(bundle_dir, admin_token=TOKEN, now=lambda: NOW, warm_in_background=False, keep_warm=True)
        try:
            assert any(thread.name == "warm-ahead" for thread in threading.enumerate())
        finally:
            app.state.stop_warming.set()
        assert quiet.state.stop_warming is not app.state.stop_warming
        started = {}
        monkeypatch.setattr(service_module, "create_app", lambda bundle, **settings: started.update(settings) or "the app")
        monkeypatch.setattr("uvicorn.run", lambda app, **settings: started.update(ran=app))
        monkeypatch.setattr(sys, "argv", ["b311.serving.app", "--bundle", str(bundle_dir)])
        assert service_module.main() == 0 and started == {"keep_warm": True, "ran": "the app"}
