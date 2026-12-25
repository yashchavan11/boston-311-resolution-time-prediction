"""The resident pages in a real browser, against the service on an invented city. Off unless asked for.

    B311_BROWSER_TESTS=1 python -m pytest tests/test_pages_in_a_browser.py -q

It starts the service with late answers for one issue type, drives headless
Chrome (or Edge) through tests/browser/pages.e2e.js, and stops the service.
It needs Node 22 or later and a Chrome-family browser, and no package.

It is not part of the ordinary run because it starts two programs and
takes about half a minute. What it checks is what tests without a browser
cannot: that the page is wired to its logic. A late answer is never drawn
against a newer question, the request number stays out of the address and
the browser's storage, nothing is wider than a phone's screen, and the
keyboard alone gets an answer. Only the local invented fixture is permitted.
"""

import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
SLOW_SECONDS = 2


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.skipif(os.environ.get("B311_BROWSER_TESTS") != "1", reason="set B311_BROWSER_TESTS=1 to drive a real browser")
@pytest.mark.skipif(NODE is None, reason="needs Node.js 22 or later")
def test_the_pages_work_in_a_real_browser():
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    service = subprocess.Popen([sys.executable, "-I", "-B", "-W", "ignore", str(ROOT / "benchmarks" / "service" / "invented_city.py"), "serve", "--port", str(port),
                                "--slow", f"Pothole={SLOW_SECONDS}"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        ready = False
        for _ in range(120):
            if service.poll() is not None:
                break
            try:
                with urllib.request.urlopen(base + "/readyz", timeout=2) as reply:
                    ready = reply.status == 200
                    break
            except OSError:
                time.sleep(0.5)
        assert ready, "the service on the invented city did not start: " + (service.stderr.read().decode("utf-8", "replace")[-2000:] if service.poll() is not None else "no answer")
        done = subprocess.run([NODE, str(ROOT / "tests" / "browser" / "pages.e2e.js"), "--base", base, "--slow-seconds", str(SLOW_SECONDS)],
                              cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        if done.returncode == 2:
            pytest.skip(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "no browser or too old a Node")
        assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
        assert re.search(r"^(\d+) of \1 checks passed", done.stdout, flags=re.M), done.stdout[-2000:]
    finally:
        service.terminate()
        try:
            service.wait(timeout=20)
        except subprocess.TimeoutExpired:
            service.kill()
