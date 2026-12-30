"""Synthetic contract and two-hop checks for the inactive intake options."""
import asyncio
import csv
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from deploy.resident import app, assemble, protocol, worker
from tests.test_guide_trial import live
from tests.test_live_forecast import Fixture, NOW, SIZE, form, wire


def request(*, area=0, age=900, text=False, consent=None):
    body = form(age, text if consent is None else consent, [worker.WORDS.index("hole")] if text else [])
    return [protocol.RESIDENT_VERSION, *body[1:], area]


def parsed(**kwargs):
    return protocol.validate(protocol.compact(request(**kwargs)), NOW, SIZE)


class Candidate(Fixture):
    def __init__(self, *, rules=None, curve=(.44, .89, .97)):
        self.resident_rules = rules
        self.optional = self
        self.curve = curve
        self.calls = []

    def predict(self, obs, age, *, use_words=False, area=None):
        self.calls.append((use_words, area))
        if self.curve is None:
            return None
        return {"used_text": bool(obs.words), "used_area": area is not None, "first_day": age < 3600,
                "probabilities": self.curve}


def rules(value):
    flags = bytearray(len(protocol.SERVICES))
    flags[protocol.SERVICES.index("Pothole")] = value
    return bytes(flags)


def test_no_default_activation_or_user_provided_approval():
    model = Candidate()
    assert worker.forecast(model, parsed()) == worker.LIMITED
    assert worker.forecast(model, parsed(area=1)) == worker.LIMITED
    assert not model.calls
    assert "v2" not in assemble.catalog()
    assert not assemble.catalog(v2=True)["v2"]["areas"]
    with pytest.raises(protocol.Invalid):
        assemble.catalog(areas=True)
    assert protocol.RESIDENT_VERSION != protocol.VERSION


def test_only_reviewed_dictionary_names_are_available():
    source = Path(__file__).resolve().parents[1] / "b311/mappings/neighborhood.csv"
    with source.open(encoding="utf8", newline="") as f:
        reviewed = sorted(row["neighborhood"] for row in csv.DictReader(f) if
                          row["source_system"] == "new_system" and row["confidence"] == "high"
                          and row["neighborhood_group"] != "Unspecified" and row["raw"] != "Boston")
    assert len(reviewed) == 25 and tuple(reviewed) == protocol.NEIGHBORHOODS
    cfg = assemble.catalog(v2=True, areas=True, area_services=tuple(range(len(protocol.SERVICES))))
    assert cfg["v2"] == {"version": protocol.RESIDENT_VERSION, "areas": tuple(reviewed),
                              "services": tuple(range(len(protocol.SERVICES)))}
    assert "Boston" not in reviewed


@pytest.mark.parametrize("area", [None, -1, True, False, 1.0, "11", "Allston", [], {}, 26, 100])
def test_unknown_or_noncanonical_location_is_rejected(area):
    with pytest.raises(protocol.Invalid):
        parsed(area=area)


def test_wire_contract_has_no_downgrade_or_age_expansion():
    for name in (0, 25):
        for sec in (0, 1, 119, 120, 299, 300, 3599):
            body = request(area=name, age=sec)
            assert parsed(area=name, age=sec).data() == protocol.compact(body)
    for raw in (request(age=-1), request(age=3600, area=1), request(age=2592001), request(area=1)[:-1],
                [protocol.VERSION, *request()[1:]], [*request(), 0], request(text=True, consent=False)):
        with pytest.raises(protocol.Invalid):
            protocol.validate(protocol.compact(raw), NOW, SIZE)
    for date in ("2026-11-23", "2026-12-09", "2026-12-22"):
        from datetime import datetime, timezone
        t = int(datetime.fromisoformat(date + "T12:00").replace(tzinfo=timezone.utc).timestamp())
        value = request()
        value[2] = t // 300
        with pytest.raises(protocol.Invalid):
            protocol.validate(protocol.compact(value), t + 900, SIZE)


@pytest.mark.parametrize("text,area,flag", [
    (False, 0, worker.DAY), (True, 0, worker.DAY_TEXT),
    (False, 1, worker.AREA_DAY), (True, 1, worker.AREA_DAY_TEXT),
])
def test_each_early_path_needs_its_own_shorter_permission(text, area, flag):
    f = parsed(area=area, text=text)
    other = Candidate(rules=rules(31 ^ flag))
    assert worker.forecast(other, f) == worker.LIMITED
    model = Candidate(rules=rules(flag | (worker.AREA if area else 0)))
    answer = worker.forecast(model, f)
    assert answer == {"method": "language" if text else "structured",
                      "state": "ready", "days": 1, "tenth": 4, "area": bool(area)}
    assert model.calls == [(text, "Allston" if area else None)]
    assert b"Allston" not in protocol.compact(answer)
    assert b"hole" not in protocol.compact(answer)
    model.curve = (.44, .62, .68)
    assert worker.forecast(model, f)["days"] == 7
    model.curve = None
    assert worker.forecast(model, f) == worker.LIMITED


def test_underflow_and_missing_text_cannot_activate_a_shorter_answer():
    c = Candidate(rules=rules(31))
    assert worker.forecast(c, parsed(consent=True)) == worker.LIMITED
    c.curve = (.004, .04, .049)
    assert worker.forecast(c, parsed()) == worker.LIMITED
    c.curve = (.979, .98, .99)
    assert worker.forecast(c, parsed()) == worker.LIMITED
    c.curve = (.55, .59, .94)
    assert worker.forecast(c, parsed())["tenth"] == 9
    assert worker.forecast(Candidate(rules=rules(worker.DAY)), parsed(area=2)) == worker.LIMITED


def test_legacy_and_extended_response_shapes_cannot_be_confused():
    old = protocol.validate(protocol.compact(form()), NOW, SIZE)
    f = parsed()
    good = dict(method="structured", state="ready", tenth=4, area=False, days=1)
    body = protocol.compact(good)
    assert protocol.checked_answer(body, f) == body
    with pytest.raises(protocol.Invalid):
        protocol.checked_answer(body, old)
    for patch0 in (dict(days=True), dict(days=3), dict(days=1.), dict(area=0), dict(area=True),
                   dict(tenth=10), dict(method="language"), dict(exact=0.43)):
        with pytest.raises(protocol.Invalid):
            protocol.checked_answer(protocol.compact({**good, **patch0}), f)


def test_purpose_signature_covers_rule_bytes_and_dictionary():
    args = ("a"*64, "b"*64, "c"*64, worker.contract_hash())
    legacy = worker.release_document(*args)
    extended = worker.release_document(*args, rules=rules(1), heads=b"z" * 64)
    assert json.loads(extended)["resident_schema"] == protocol.RESIDENT_SCHEMA
    assert extended != legacy and extended != worker.release_document(*args, rules=rules(4), heads=b"z" * 64)
    assert json.loads(legacy)["version"] == 1 and json.loads(extended)["version"] == 2
    with pytest.raises(protocol.Invalid):
        worker.release_document(*args, rules=rules(4))
    with pytest.raises(protocol.Invalid):
        worker.release_document(*args, heads=b"z" * 64)
    for bad in (rules(8), rules(16), rules(32), b"", rules(1)[:-1], list(rules(1))):
        with pytest.raises(protocol.Invalid):
            worker.release_document(*args, rules=bad, heads=b"z" * 64)


def test_extended_request_runs_through_both_services_with_legacy_compatibility(capsys):
    async def run():
        loop = asyncio.get_running_loop()
        private = worker.Resident(lambda: worker.approve_model(Candidate(rules=rules(31))))

        def invoke(f):
            target = wire(private, "/v1/forecast", f.data())
            code, data, _ = asyncio.run_coroutine_threadsafe(target, loop).result(timeout=5)
            assert code == 200
            return data

        assets = assemble.build(v2=True, areas=True, area_services=tuple(range(len(protocol.SERVICES))))
        public = app.Reader({"/catalog.js": (app.MEDIA["catalog.js"], assets["catalog.js"])}, Mock(), invoke, SIZE)
        try:
            async with live(private):
                for body, days in [(form(), None), (request(), 1), (request(text=True, area=25), 1)]:
                    status, raw, _ = await wire(public, "/v1/forecast", protocol.compact(body))
                    assert status == 200 and json.loads(raw).get("days") == days
                    assert b"Roxbury" not in raw and b"hole" not in raw
                status, _, _ = await wire(public, "/v1/forecast", protocol.compact(request(area=26)))
                assert status == 400
        finally:
            public.board.close()
            public.pool.shutdown()
    with patch("time.time", return_value=NOW):
        asyncio.run(run())
    output = capsys.readouterr()
    assert not output.err
    events = [json.loads(line) for line in output.out.splitlines()]
    assert len(events) == 1 and set(events[0]) == {"event", "elapsed_ms"}
    assert events[0]["event"] == "startup_ok" and type(events[0]["elapsed_ms"]) is int

def test_unsupported_area_and_missing_terms_do_not_earn_a_shortcut():
    class ZeroWeight(Candidate):
        def predict(self, *args, **kwargs):
            return {**super().predict(*args, **kwargs), "used_area": False}

    model = ZeroWeight(rules=rules(worker.AREA | worker.AREA_DAY_TEXT))
    assert worker.forecast(model, parsed(area=1, text=True)) == worker.LIMITED
    for area, use, consent, method in ((1, True, True, "language"), (0, False, True, "missing")):
        f = parsed(area=area, text=use, consent=consent)
        value = dict(state="ready", days=1, method=method, tenth=4, area=False)
        with pytest.raises(protocol.Invalid):
            protocol.checked_answer(protocol.compact(value), f)
        assert protocol.checked_answer(protocol.compact({**value, "days": 7}), f)


def test_area_permission_alone_allows_only_ordinary_weekly_answers():
    model = Candidate(rules=rules(worker.AREA), curve=(.21, .56, .72))
    for text, consent in ((False, False), (False, True), (True, True)):
        answer = worker.forecast(model, parsed(area=3, text=text, consent=consent))
        assert answer["days"] == 7 and answer["area"] is True
    model.curve = (.5, .7, .99)
    assert worker.forecast(model, parsed(area=3, text=True)) == worker.LIMITED


def test_reader_rolls_back_before_forwarding_unsupported_features():
    async def run():
        for options, body in (({}, request()),
                              ({"v2": True}, request(area=1)),
                              ({"v2": True, "areas": True, "area_services": (0,)}, request(area=1))):
            offered = assemble.catalog(**options)
            headers = b"const residentConfig=" + protocol.compact(offered) + b";\n"
            assets = {"/catalog.js": (app.MEDIA["catalog.js"], headers)}
            fn = Mock(return_value=protocol.compact(worker.LIMITED))
            reader = app.Reader(assets, Mock(), fn, SIZE)
            try:
                status, _, _ = await wire(reader, "/v1/forecast", protocol.compact(body))
                assert status == 400
                fn.assert_not_called()
                status, _, _ = await wire(reader, "/v1/forecast", protocol.compact(form()))
                assert status == 200 and fn.call_count == 1
                if options:
                    status, _, _ = await wire(reader, "/v1/forecast", protocol.compact(request()))
                    assert status == 200 and fn.call_count == 2
            finally:
                reader.board.close()
                reader.pool.shutdown()
    with patch("time.time", return_value=NOW):
        asyncio.run(run())


@pytest.mark.parametrize("idx", [(0, 0), (-1,), (True,), (99,), (4, 0), (), None, ("4",)])
def test_noncanonical_service_permissions_are_rejected(idx):
    with pytest.raises(protocol.Invalid):
        assemble.catalog(v2=True, areas=True, area_services=idx)

@pytest.mark.parametrize("age", [3600, 86400, 259200, 259201, 2592000])
def test_older_opted_in_requests_get_only_valid_weekly_estimates(age):
    model = Candidate(rules=rules(31), curve=(.08, .16, .23))
    f = parsed(age=age, text=True)
    reply = worker.forecast(model, f)
    assert reply == {"method": "remaining-language", "state": "ready", "days": 7, "area": False, "tenth": 2}
    for patch0 in ({"days": 1}, {"area": True}, {"method": "remaining"}):
        with pytest.raises(protocol.Invalid):
            protocol.checked_answer(protocol.compact({**reply, **patch0}), f)
    model.curve = (.12, .53, .97)
    assert worker.forecast(model, f) == worker.LIMITED
    with pytest.raises(protocol.Invalid):
        parsed(age=age, area=1)


def test_before_five_is_a_separate_edition_only():
    for age in (0, 10, 299):
        f = parsed(age=age, text=True)
        assert worker.forecast(Candidate(rules=rules(2)), f)["days"] == 1
        with pytest.raises(protocol.Invalid):
            protocol.validate(protocol.compact(form(age)), NOW, SIZE)
