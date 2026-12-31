"""Cross the actual two ASGI interfaces on invented observations. No network or case data."""
import asyncio
from datetime import datetime, timezone, timedelta
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from deploy.resident import app, protocol, worker
from deploy.reader import gateway
from b311.resident_lab import domain
from b311.resident_lab.answers import answer
from tests.test_guide_trial import live


NOW = int(datetime(2027, 2, 10, 16, 37, tzinfo=timezone.utc).timestamp())
PUBLIC = b"boston311waits.web.app"
SIZE = len(worker.WORDS)


class Fixture:
    ref = SimpleNamespace(roster=protocol.SERVICES)
    roster = frozenset(protocol.SERVICES)
    meta = {"method": {"intake": "adaptive", "remaining": "incumbent"}, "cutoff": "2026-11-22 08:30"}

    def forecast(self, obs, method, allow_words=False):
        assert obs.service == "Pothole" and obs.state == "open"
        assert bool(obs.words) <= allow_words
        return dict(reason="ready", method="adaptive" if allow_words else "incumbent",
                    used_text=bool(obs.words), week=.27 if method == "remaining" else .51)


def form(age=330, consent=False, terms=()):
    return [protocol.VERSION, protocol.SERVICES.index("Pothole"), (NOW - age) // 300, age, consent, list(terms)]


async def wire(server, path, data=b"", *, origin=PUBLIC, host=PUBLIC, query=b"", extra=(), method="POST", scheme=b"https"):
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode()),
               (b"host", host), (b"origin", scheme + b"://" + origin), *extra]
    sent = []
    start = True

    async def receive():
        nonlocal start
        if start:
            start = False
            return {"type": "http.request", "body": data}
        await asyncio.Event().wait()

    async def send(event):
        sent.append(event)

    await server(dict(type="http", method=method, path=path, raw_path=path.encode(), query_string=query,
                      headers=headers), receive, send)
    assert len(sent) == 2
    out = dict(sent[0]["headers"])
    assert b"no-store" in out[b"cache-control"] and b"set-cookie" not in out and b"access-control-allow-origin" not in out
    return sent[0]["status"], sent[1]["body"], out


def test_offline_guide_stays_local_with_identical_protocol_and_invented_answers():
    from benchmarks.service import invented_guide
    from deploy.reader import filing

    async def check():
        server = invented_guide.walkthrough()
        address = b"127.0.0.1:8771"
        options = dict(host=address, origin=address, scheme=b"http")
        try:
            for asset in app.MEDIA:
                path = "/" if asset == "index.html" else "/" + asset
                status, raw, headers = await wire(server, path, method="GET", **options)
                assert status == 200
                assert b"connect-src 'self';" in headers[b"content-security-policy"]
                assert b"open311/v2/requests/" not in headers[b"content-security-policy"] + raw
                if asset == "index.html":
                    assert b"Invented reports and fixed answers" in raw
                    assert b'<select id="reference"' in raw and b'<input id="reference"' not in raw
                    assert b"All numbers are invented" in raw and b"historical patterns" not in raw
                    assert b"5\xe2\x80\x9359 minutes" not in raw
                if asset == "beta.js":
                    assert b"Fixed example" in raw and b"City records through" not in raw
                    assert b"Illustration only" in raw
                if asset == "app.js":
                    assert b"makeReader(fetch" not in raw and b"const checkCity=async" in raw
            status, grid, _ = await wire(server, "/decisions.json", method="GET", **options)
            assert status == 200 and set(json.loads(grid)["services"][filing.HELD]) == {"x"}
            assert (await wire(server, "/v1/example", b'{"example":"road"}', **options))[0] == 200
            with patch("time.time", return_value=NOW):
                for age, consent, words, expected in ((1200, True, (2,), "language"),
                                                      (1300, False, (), "structured"),
                                                      (43000, False, (), "remaining")):
                    body = protocol.compact(form(age, consent, words))
                    status, raw, _ = await wire(server, "/v1/forecast", body, **options)
                    assert status == 200 and json.loads(raw)["method"] == expected
                    assert (await wire(server, "/v1/forecast", body))[0] == 400
                for age, area, expected in ((120, 2, "language"), (14400, 0, "remaining-language")):
                    body = protocol.compact([protocol.RESIDENT_VERSION, *form(age, True, [2])[1:], area])
                    status, raw, _ = await wire(server, "/v1/forecast", body, **options)
                    assert status == 200 and json.loads(raw) == dict(
                        method=expected, state="ready", days=7, area=False, tenth=5 if age == 120 else 3)
                later_area = [protocol.RESIDENT_VERSION, *form(3600)[1:], 2]
                assert (await wire(server, "/v1/forecast", protocol.compact(later_area), **options))[0] == 400
            assert (await wire(server, "/case", method="GET", **options))[0] == 404
        finally:
            async def end():
                return {"type": "lifespan.shutdown"}

            async def closed(message):
                assert message["type"] == "lifespan.shutdown.complete"

            await server({"type": "lifespan"}, end, closed)

    with patch.object(gateway, "forward", side_effect=AssertionError("cloud transport")), \
         patch.object(filing, "_download", side_effect=AssertionError("remote board")):
        asyncio.run(check())


def test_wire_preserves_approved_model_result_on_every_path(capsys):
    async def main():
        loop = asyncio.get_running_loop()
        private = worker.Resident(lambda: worker.approve_model(Fixture()))
        seen = []

        def invoke(features):
            seen.append(features.data())
            task = wire(private, "/v1/forecast", features.data())
            code, raw, _ = asyncio.run_coroutine_threadsafe(task, loop).result(timeout=4)
            assert code == 200
            return raw

        public = app.Reader({}, Mock(), invoke, SIZE)
        try:
            async with live(private):
                for body, route in ((form(300), "structured"), (form(3599, True), "missing"),
                                    (form(800, True, [worker.WORDS.index("deep"), worker.WORDS.index("hole")]), "language"),
                                    (form(3600), "remaining"), (form(720 * 3600), "remaining")):
                    # Winter status inputs are reserved for this production-only pathway.
                    with pytest.raises(domain.Refused):
                        domain.check_date(protocol.at(body[2]*300).date(), protocol.at(NOW))
                    raw = protocol.compact(body)
                    code, result, _ = await wire(public, "/v1/forecast", raw)
                    assert code == 200 and seen[-1] == raw
                    assert json.loads(result) == dict(method=route, state="ready", tenth=3 if route=="remaining" else 5)
                    assert b"Pothole" not in result and b"deep" not in result
                assert len(seen) == 5
        finally:
            public.board.close()
            public.pool.shutdown()

    with patch("time.time", return_value=NOW):
        asyncio.run(main())
    logged = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["event"] for row in logged] == ["startup_ok"]


@pytest.mark.parametrize("age", [300, 800, 3599, 3600, 43200, 86400, 259200, 259201, 864000, 2592000])
def test_existing_private_decisions_are_unchanged_on_historical_development_examples(age):
    # A generated time outside either protected cohort or today's deployment.
    end = datetime(2027, 5, 7, 18, 34, 30, tzinfo=timezone.utc)
    opened = end - timedelta(seconds=age)
    form_data = form(age)
    form_data[2] = int(opened.timestamp()) // 300
    payload = protocol.validate(protocol.compact(form_data), int(end.timestamp()), SIZE)
    same = answer(domain.Observation("Pothole", opened, end, "open", source="example"), True, Fixture(), now=end)
    assert worker.forecast(Fixture(), payload)["tenth"] == same["tenth"]


def test_no_arbitrary_callers_or_free_values():
    async def main():
        call = Mock()
        public = app.Reader({}, call, call, SIZE)
        try:
            raw = protocol.compact(form())
            for other in (b"about:blank", b"boston311waits.web.app.invalid", b"unknown.invalid"):
                assert (await wire(public, "/v1/forecast", raw, origin=other))[0] == 400
            for hdr in ((b"host", PUBLIC), (b"origin", b"https://" + PUBLIC), (b"content-encoding", b"gzip"),
                        (b"content-length", b"1"), (b"sec-fetch-site", b"cross-site")):
                assert (await wire(public, "/v1/forecast", raw, extra=[hdr]))[0] == 400
            for bad in (b"{}", b"[]", b'{"id":"test"}', b'"deep hole"', b"x"*2000, b" " + raw,
                        raw.replace(b"false", b"1"), raw.replace(b"false", b"true ") + b"x",
                        protocol.compact(form(299)), protocol.compact(form(600,False,[3])),
                        protocol.compact(form(600,True,[SIZE])), protocol.compact(form(3600,True)),
                        protocol.compact(form(600,True,[4]*231)), protocol.compact(form(720*3600+1))):
                assert (await wire(public,"/v1/forecast",bad))[0] == 400
            assert (await wire(public, "/v1/forecast", raw, query=b"other"))[0] == 404
            assert (await wire(public, "/case", raw))[0] == 404
            call.assert_not_called()
        finally:
            public.board.close()
            public.pool.shutdown()
    with patch("time.time",return_value=NOW):
        asyncio.run(main())


def test_clock_and_holdout_are_independently_checked():
    for d in ("2026-11-23", "2026-12-01", "2026-12-22"):
        t = int(datetime.fromisoformat(d+"T15:00:00+00:00").timestamp())
        with pytest.raises(protocol.Invalid):
            protocol.validate(protocol.compact([protocol.VERSION, 3, t//300, 600, False, []]), t+600, SIZE)
    for shift in (-3600, 3600):
        with pytest.raises(protocol.Invalid):
            protocol.validate(protocol.compact(form()), NOW+shift, SIZE)


def test_worker_abstains_on_support_failure_and_unreliable_extreme():
    fixture = Fixture()
    request = protocol.validate(protocol.compact(form()), NOW, SIZE)
    for result in (dict(reason="support"),dict(reason="ready",method="incumbent",used_text=False,week=.99)):
        fixture.forecast = Mock(return_value=result)
        assert worker.forecast(fixture, request) == {"state":"limited"}
    for response in (dict(state="ready",method="language",tenth=2),
                     dict(state="ready",method="structured",tenth=10),
                     dict(state="ready",method="structured",tenth=4,extra=0)):
        with pytest.raises(protocol.Invalid):
            protocol.checked_answer(protocol.compact(response), request)


def test_distinct_purpose_and_vocabulary_are_bound():
    digest=worker.contract_hash()
    data=worker.release_document("a"*64, "b"*64, "c"*64, digest)
    assert json.loads(data)["purpose"]=="resident-features-v1"
    assert len(set(worker.WORDS)) == len(worker.WORDS)
    assert not set(protocol.SERVICES).intersection(domain.HELD_SERVICES)
    assert not any(c in worker.WORDS for c in ("address","phone","contact","photo","name","resolved","closed"))
    assert worker.release_document("b"*64,"b"*64,"c"*64,digest) != data
    with pytest.raises(protocol.Invalid):
        protocol.checked_vocabulary(worker.WORDS[::-1])
    changed=form()
    changed[0] += 1
    with pytest.raises(protocol.Invalid):
        protocol.validate(protocol.compact(changed), NOW, SIZE)


def test_board_and_status_are_independent_of_model_admission():
    class Board:
        async def read(self):
            return b'{"fixture":1}'
        def close(self):
            pass
    async def main():
        never=Mock()
        public=app.Reader({"/":(b"text/html",b"guide")},never,never,SIZE,board=Board())
        try:
            public.queued=4
            assert (await wire(public,"/decisions.json",method="GET"))[0]==200
            code,raw,h=await wire(public,"/",method="GET")
            assert code==200 and raw==b"guide" and b"https://311.boston.gov/open311/v2/requests/" in h[b"content-security-policy"]
            assert (await wire(public,"/v1/forecast",protocol.compact(form())))[0]==429
            never.assert_not_called()
        finally:
            public.pool.shutdown()
    with patch("time.time",return_value=NOW):
        asyncio.run(main())
