"""Run a command that must refuse, and check that it refused for the expected reason.

    python benchmarks/service/expect_refusal.py "The first command to run is start" -- python -m b311.ops.hosted load

The command must end with a status other than 0 and must say the expected
words. A command that fails for any other reason does not count as the
refusal: that would hide a real fault behind an expected one.
"""

from __future__ import annotations

import os
import subprocess
import sys


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv or argv.index("--") != 1 or len(argv) < 3:
        raise SystemExit('usage: expect_refusal.py "<words the refusal must contain>" -- <command> [arguments]')
    expected, command = argv[0], argv[2:]
    child = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}       # an expected refusal is not shown as an error on the summary page
    done = subprocess.run(command, capture_output=True, text=True, env=child)
    said = (done.stdout + done.stderr).strip()
    print("\n".join("    | " + line for line in said.splitlines()[-12:]))
    shown = " ".join(command[-3:])
    if done.returncode == 0:
        raise SystemExit(f"'{shown}' was expected to refuse and went ahead instead")
    if expected not in said:
        raise SystemExit(f"'{shown}' failed, but not with the expected refusal ({expected!r}). It said: {said[-600:]}")
    print(f"refused as expected: {expected}")
    return 0


if __name__ == "__main__":
    import _annotate
    _annotate.run("Expected refusal", main)
