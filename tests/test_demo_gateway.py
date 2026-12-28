"""Tests for the standalone reader with generated data and no network."""
import asyncio
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import threading
from unittest.mock import Mock, patch

import pytest

from b311.resident_lab.answers import iso
from b311.resident_lab.examples import EXAMPLES, EXAMPLE_CLOCK, UTC
from b311.resident_lab.trial import CHECKS
from deploy.reader import gateway as web
from deploy.reader import package


HOST = b"b311-demo-web-fictional.us-east4.run.app"
ORIGIN = b"https://" + HOST
WORKER = "https://b311-guide-trial-fictional.us-east4.run.app"
ROOT = Path(__file__).resolve().parents[1]


def invented(label):
    """Construct the contracted synthetic schema without a trained model."""
    service, state, hours, _ = EXAMPLES[label]
    reason, moment, tenth, text = CHECKS[label]
    when = EXAMPLE_CLOCK if hours <= 72 else datetime(2026, 11, 10, 18, tzinfo=UTC)
    filed = when - timedelta(hours=hours)
    start = (filed if moment == "intake" else when) if moment else None
    record = dict(source="example", status=state, service=service, opened=iso(filed), checked=iso(when),
                  updated=None, elapsedMinutes=int((when - filed).total_seconds() // 60), reason=reason,
                  start=iso(start) if start else None, until=iso(start + timedelta(days=7)) if start else None,
                  tenth=tenth, method={"intake": "adaptive", "remaining": "incumbent"}.get(moment),
                  moment=moment, usedText=text)
    return web.serialize(record)


async def request(app, body=b'{"example":"road"}', *, method="POST", path="/v1/example",
                  extra=(), origin=ORIGIN, query=b"", raw=None, declared=None, disconnect=None):
    sent = []
    headers = [(b"content-length", declared or str(len(body)).encode()), (b"host", HOST),
               (b"content-type", b"application/json"), *extra]
    if origin:
        headers.append((b"origin", origin))

    first = True

    async def receive():
        nonlocal first
        if not first:
            await (disconnect or asyncio.Event()).wait()
            return {"type": "http.disconnect"}
        first = False
        return {"type": "http.request", "body": body}

    async def send(message):
        sent.append(message)

    await app({"type": "http", "method": method, "path": path, "query_string": query,
               "raw_path": path.encode() if raw is None else raw, "headers": headers}, receive, send)
    if disconnect and disconnect.is_set():
        assert not sent
        return None
    assert len(sent) == 2
    h = dict(sent[0]["headers"])
    assert b"no-store" in h[b"cache-control"] and h[b"referrer-policy"] == b"no-referrer"
    assert b"frame-ancestors 'none'" in h[b"content-security-policy"]
    assert b"set-cookie" not in h and b"access-control-allow-origin" not in h
    return sent[0]["status"], sent[1]["body"]


def test_real_assets_and_health_do_not_wake_the_model():
    async def scenario():
        folder = ROOT / "deploy/guide/web"
        hashes = {k: hashlib.sha256((folder / k).read_bytes()).hexdigest() for k in web.MEDIA}
        static = web.pages(folder, hashes)
        assert len(static) == 14
        server = web.Gateway(static, Mock())
        for path, (_, expected) in static.items():
            assert await request(server, path=path, method="GET") == (200, expected)
        for path in ("/healthz", "/readyz"):
            assert (await request(server, path=path, method="GET"))[0] == 200
        for path in ("/api", "/case", "/manual", "/open311", "/model.sealed", "/web-pins.json", "/v1/example"):
            assert (await request(server, path=path, method="GET"))[0] == 404
        server.worker.assert_not_called()
        with pytest.raises(ValueError):
            web.pages(folder, dict(hashes, **{"guide.js": "changed"}))

    asyncio.run(scenario())


def test_only_a_validated_example_can_reach_the_worker(capsys):
    async def scenario():
        assert set(EXAMPLES) == set(CHECKS) == set(web.PINS)
        server = web.Gateway({}, Mock(side_effect=invented))
        for body in (b'{"example":"road","words":"fictional-token"}', b'{}', b'{"example":"unknown"}',
                     b'{"example":"road","example":"road"}', b'{"example":"Road"}', b'{"example": null}',
                     b'{"example":"road"}\n', b'{"example":"road"}' * 4):
            assert (await request(server, body))[0] == 400
        for hdr in ((b"transfer-encoding", b"chunked"), (b"content-encoding", b"gzip"),
                    (b"content-length", b"18"), (b"host", HOST), (b"content-type", b"application/json"),
                    (b"sec-fetch-site", b"cross-site"), (b"origin", ORIGIN)):
            assert (await request(server, extra=[hdr]))[0] == 400
        for kw in ({"origin": b"https://example.invalid"}, {"origin": None}, {"declared": b"5"}):
            assert (await request(server, **kw))[0] == 400
        for kw in ({"query": b"fictional-token"}, {"raw": b"/v1/%65xample"}, {"path": "/case"}, {"method": "OPTIONS"}):
            assert (await request(server, **kw))[0] == 404
        server.worker.assert_not_called()
        for label in EXAMPLES:
            code, result = await request(server, web.serialize({"example": label}),
                                         extra=[(b"cookie", b"fictional-token")])
            assert code == 200
            server.worker.assert_called_with(label)
            assert set(json.loads(result)) == web.FIELDS
        assert server.worker.call_count == 10
        server.pool.shutdown()

    asyncio.run(scenario())
    lines = capsys.readouterr()
    assert not lines.err and "fictional-token" not in lines.out
    assert all(set(json.loads(row)) == {"event", "elapsed_ms"} for row in lines.out.splitlines())


def test_changed_answers_and_worker_failures_never_become_estimates(capsys):
    async def scenario():
        record = json.loads(invented("road"))
        worker = Mock(side_effect=[invented("street"), b"{}", b"x" * 2049,
                                   web.serialize(dict(record, tenth=1)), web.serialize(dict(record, source="city")),
                                   web.serialize(dict(record, extra="fictional-token")),
                                   b'{"tenth":5,' + invented("road")[1:], TimeoutError("fictional-token")])
        server = web.Gateway({}, worker)
        for _ in range(8):
            assert await request(server) == (503, web.UNAVAILABLE)
        server.pool.shutdown()

    asyncio.run(scenario())
    captured = capsys.readouterr()
    assert "fictional-token" not in str(captured)


def test_invocation_has_no_visitor_control_of_host_path_headers_or_credentials():
    with patch.object(web.http.client, "HTTPConnection") as meta, patch.object(web.http.client, "HTTPSConnection") as model:
        for host in (WORKER + "/extra", WORKER + ".invalid", "https://other.run.app", "http://127.0.0.1"):
            with pytest.raises(ValueError):
                web.invoke(host, "road")
        with pytest.raises(ValueError):
            web.invoke(WORKER, "unknown")
        meta.assert_not_called()
        model.assert_not_called()
        credential = meta.return_value.getresponse.return_value
        credential.status = 200
        credential.read.return_value = b"x." + b"y" * 110 + b".z"
        credential.getheader.return_value = "Google"
        response = model.return_value.getresponse.return_value
        response.status = 200
        response.getheader.side_effect = {"Content-Type": web.JSON.decode()}.get
        response.read.return_value = invented("road")
        assert web.invoke(WORKER, "road") == invented("road")
        meta.assert_called_once_with("metadata.google.internal", timeout=2.)
        model.assert_called_once_with(WORKER.removeprefix("https://"), timeout=44.)
        args = model.return_value.request.call_args.args
        assert args[:3] == ("POST", "/v1/example", b'{"example":"road"}')
        assert set(args[3]) == {"Content-Type", "Authorization"}
        response.status = 302
        with pytest.raises(ValueError):
            web.invoke(WORKER, "road")
        credential.status = 302
        with pytest.raises(ValueError):
            web.invoke(WORKER, "road")
        assert model.call_count == 2


def test_per_worker_pressure_bounds_and_rollback_of_clock():
    current = [0.]
    cap = web.Admission(lambda: current[0])
    for i in range(10):
        current[0] = i * 60.
        assert all(cap.allow() for _ in range(36))
        assert not cap.allow()
    current[0] = 600.
    assert not cap.allow()
    current[0] = 10.
    assert not cap.allow()
    current[0] = 3600.
    assert cap.allow()


def test_cancel_and_overload_cannot_spawn_parallel_inferences():
    async def scenario():
        began, finish = threading.Event(), threading.Event()

        def slow(label):
            began.set()
            assert finish.wait(6)
            return invented(label)

        server = web.Gateway({}, Mock(side_effect=slow))
        try:
            tasks = [asyncio.create_task(request(server)) for _ in range(4)]
            assert await asyncio.to_thread(began.wait, 3)
            assert server.queued == 4
            tasks[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[0]
            assert await request(server) == (429, web.BUSY)
            assert server.worker.call_count == 1
            finish.set()
            assert all(code == 200 for code, _ in await asyncio.gather(*tasks[1:]))
            assert server.queued == 0
        finally:
            finish.set()
            server.pool.shutdown()

    asyncio.run(scenario())


def test_abandoned_selections_give_way_to_the_last_choice():
    async def scenario():
        began, finish = threading.Event(), threading.Event()

        def cold(label):
            began.set()
            assert finish.wait(6)
            return invented(label)

        worker = Mock(side_effect=cold)
        server = web.Gateway({}, worker)
        first = asyncio.Event()
        current = asyncio.create_task(request(server, disconnect=first))
        try:
            assert await asyncio.to_thread(began.wait, 3)
            first.set()
            assert await current is None and server.queued == 1
            for _ in range(6):
                abandoned = asyncio.Event()
                abandoned.set()
                assert await request(server, disconnect=abandoned) is None
            assert worker.call_count == 1
            finish.set()
            assert (await request(server, b'{"example":"tree"}'))[0] == 200
            assert [c.args[0] for c in worker.call_args_list] == ["road", "tree"]
        finally:
            finish.set()
            server.pool.shutdown()

    asyncio.run(scenario())


def test_no_model_or_training_files_in_the_reader():
    approved = {k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in package.FILES}
    seen = set()
    for target, reader, size in package.reader_members(ROOT, approved):
        with reader:
            assert len(reader.read()) == size
        seen.add(target)
    assert seen == {"opt/guide/" + k for k in ("start.py", "gateway.py", "web-pins.json")} | {
        "opt/guide/web/" + k for k in web.MEDIA}
    with pytest.raises(ValueError):
        list(package.reader_members(ROOT, dict(approved, extra="unexpected")))
    assert package.DISTRIBUTIONS == {"h11", "click", "uvicorn"}
