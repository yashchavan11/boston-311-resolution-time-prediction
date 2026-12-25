"""Runs the page's own tests (tests/js) as part of the suite, so that ``pytest tests/`` covers the page's logic too.

The page's logic is JavaScript (b311/serving/static/core.js) and is tested
with Node's built-in test runner, which needs no package. Those tests hold
the promise that the answer on the screen always belongs to the question on
the screen, and that the page accepts only named examples in an invented
preview. Where Node is not installed the test is skipped, and says so.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="needs Node.js (any version with the built-in test runner, 20 or later)")
def test_the_page_logic_passes_its_own_tests():
    files = sorted(str(path) for path in (ROOT / "tests" / "js").glob("*.test.js"))
    assert files, "the page's tests are missing"
    done = subprocess.run([NODE, "--test", *files], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
    passed, failed = re.search(r"\bpass (\d+)", done.stdout), re.search(r"\bfail (\d+)", done.stdout)
    assert passed and int(passed.group(1)) >= 20 and failed and int(failed.group(1)) == 0, done.stdout[-2000:]
