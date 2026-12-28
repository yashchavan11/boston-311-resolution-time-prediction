"""ASGI safety checks. No cloud, socket, model weights or real request data."""
import asyncio
from contextlib import asynccontextmanager
import io
import json
import threading
from unittest.mock import Mock, patch

import pytest

from b311.resident_lab import trial
from deploy.guide import image


async def ask(app, method="GET", path="/readyz", body=b"", headers=None, query=b"", raw=None):
    opts = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    scope = {"type": "http", "method": method, "path": path,
             "raw_path": path.encode() if raw is None else raw, "query_string": query,
             "headers": opts if headers is None else headers}
    sent = []

    async def receive():
        return {"type": "http.request", "body": body}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    assert len(sent) == 2 and sent[0]["type"] == "http.response.start"
    h = dict(sent[0]["headers"])
    assert b"no-store" in h[b"cache-control"]
    assert h[b"referrer-policy"] == b"no-referrer"
    assert b"access-control-allow-origin" not in h and b"set-cookie" not in h
    assert b"fictional-token" not in sent[1]["body"]
    return sent[0]["status"], json.loads(sent[1]["body"])


@asynccontextmanager
async def live(app):
    events, output = asyncio.Queue(), asyncio.Queue()
    background = asyncio.create_task(app({"type": "lifespan"}, events.get, output.put))
    assert (await ask(app))[0] == 503
    await events.put({"type": "lifespan.startup"})
    assert (await output.get())["type"] == "lifespan.startup.complete"
    assert (await ask(app))[0] == 200
    try:
        yield
    finally:
        await events.put({"type": "lifespan.shutdown"})
        assert (await output.get())["type"] == "lifespan.shutdown.complete"
        await background
        assert (await ask(app))[0] == 503


def test_failed_warmup_never_reports_ready(capsys):
    async def scenario():
        app = trial.Trial(initialize=Mock(side_effect=RuntimeError("fictional-token")))
        events, out = asyncio.Queue(), asyncio.Queue()
        await events.put({"type": "lifespan.startup"})
        await app({"type": "lifespan"}, events.get, out.put)
        assert await out.get() == {"type": "lifespan.startup.failed", "message": "Guide not ready"}
        assert (await ask(app))[0] == 503

    asyncio.run(scenario())
    assert "fictional-token" not in str(capsys.readouterr())


def test_trial_rejects_all_external_inputs_before_dispatch(capsys):
    async def scenario():
        app = trial.Trial(object)
        good = b'{"example":"road"}'
        async with live(app):
            with patch.object(trial, "compute", return_value={"source": "example"}) as route:
                for hidden in ("/case", "/manual", "/options", "/docs", "/file", "/openapi.json", "/decisions.json"):
                    assert (await ask(app, "POST", hidden, good))[0] == 404
                assert (await ask(app, "POST", "/v1/example", good, query=b"fictional-token"))[0] == 404
                assert (await ask(app, "POST", "/v1/example", good, raw=b"/v1/%65xample"))[0] == 404
                for form in (b'{}', b'{"example":"road","words":"fictional-token"}', b'{"example":null}',
                             b'{"example":"road","example":"park"}', b'{"example":"missing"}',
                             b'[{"example":"road"}]', b'{"example":"ROAD"}', b'{"example":"road"}'*6):
                    assert (await ask(app, "POST", "/v1/example", form))[0] == 400
                mime = (b"content-type", b"application/json")
                n = (b"content-length", str(len(good)).encode())
                for headers in ([], [mime], [mime, mime, n], [mime, n, n], [mime, (b"content-length", b"2")],
                                [mime, n, (b"content-encoding", b"gzip")], [mime, n, (b"transfer-encoding", b"chunked")]):
                    assert (await ask(app, "POST", "/v1/example", good, headers))[0] == 400
                route.assert_not_called()
                for name in trial.EXAMPLES:
                    code, value = await ask(app, "POST", "/v1/example", json.dumps({"example": name}).encode())
                    assert (code, value) == (200, {"source": "example"})
                    assert route.call_args.args[-1] == name

    asyncio.run(scenario())
    captured = capsys.readouterr()
    assert "fictional-token" not in str(captured)
    assert all(set(json.loads(line)) == {"event", "elapsed_ms"} for line in captured.out.splitlines())


def test_failed_prediction_revokes_readiness(capsys):
    async def scenario():
        app = trial.Trial(object)
        async with live(app):
            with patch.object(trial, "compute", side_effect=ValueError("fictional-token")):
                assert (await ask(app, "POST", "/v1/example", b'{"example":"road"}'))[0] == 503
                assert (await ask(app))[0] == 503

    asyncio.run(scenario())
    assert "fictional-token" not in str(capsys.readouterr())


def test_disconnected_caller_does_not_free_busy_worker():
    async def scenario():
        app = trial.Trial(object)
        began, finish = threading.Event(), threading.Event()

        def slow(*_):
            began.set()
            assert finish.wait(5.)
            return {"source": "example"}

        async with live(app):
            with patch.object(trial, "compute", side_effect=slow) as route:
                data = b'{"example":"street"}'
                first = asyncio.create_task(ask(app, "POST", "/v1/example", data))
                try:
                    assert await asyncio.to_thread(began.wait, 2.)
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                    assert (await ask(app, "POST", "/v1/example", data))[0] == 429
                    assert route.call_count == 1
                finally:
                    finish.set()
                    if app.running:
                        await app.running

    asyncio.run(scenario())


def test_cloud_package_cannot_include_unreviewed_siblings_or_symlinks(tmp_path):
    assert "b311/resident_lab/sources.py" not in image.SOURCE
    assert "b311/resident_lab/service.py" not in image.SOURCE
    assert "b311/resident_lab/installed.py" not in image.SOURCE
    for name in ("../up", "dir//file", "/etc/passwd", "data/../sample", "untrusted\\name"):
        with pytest.raises(ValueError):
            image.checked_path(name)
    dst = tmp_path / "test.tar.gz"
    digest, count = image.layer([("opt/guide/fake", io.BytesIO(b"generated"), 9)], dst)
    assert count == image.verify_layer(dst, digest, {"opt/guide/fake"}) == 1
    with pytest.raises(ValueError):
        image.verify_layer(dst, digest, {"opt/guide/changed"})
    with pytest.raises(ValueError):
        list(image.reviewed_sources(tmp_path, {"other.py": "untrusted"}))
    with pytest.raises(ValueError):
        image.layer([("opt/guide/../fake", io.BytesIO(b"generated"), 9)], tmp_path / "bad.tar.gz")
    assert "GUIDE_DIGEST" not in image.FLAGS and "GUIDE_VERIFIER" not in image.FLAGS


def test_container_does_not_silently_bind_outside_a_managed_revision(monkeypatch):
    monkeypatch.delenv("K_SERVICE", raising=False)
    with patch("uvicorn.run") as run, pytest.raises(ValueError):
        trial.main()
    run.assert_not_called()
