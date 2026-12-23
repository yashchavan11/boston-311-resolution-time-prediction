"""Show why a check failed on the run's summary page.

A run's log can be read only after signing in to GitHub. Its annotations
can be read by anyone who can see the run. So a check that fails says why
in an annotation as well as in the log. Outside GitHub this prints nothing
extra.
"""

import os
import sys
import traceback


def say(title: str, text: str) -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::error title={title}::" + str(text).replace("%", "%25").replace("\r", "").replace("\n", "%0A")[:1800], flush=True)


def run(title: str, main) -> None:
    """Run ``main`` and exit with its status. Any failure is also shown as an annotation."""
    try:
        code = main()
    except SystemExit as stop:
        code = stop.code
    except Exception as problem:  # noqa: BLE001 - reported, then the script fails
        traceback.print_exc()
        say(title, f"{type(problem).__name__}: {problem}")
        raise SystemExit(1) from None
    if code in (0, None):
        raise SystemExit(0)
    if not isinstance(code, int):
        print(code, file=sys.stderr)
        say(title, str(code))
        raise SystemExit(1)
    raise SystemExit(code)
