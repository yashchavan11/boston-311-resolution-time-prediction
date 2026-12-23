"""Show why a check failed on the run's summary page.

A run's log can be read only after signing in to GitHub. Its annotations
can be read by anyone who can see the run. So a check that fails says why
in an annotation as well as in the log. Outside GitHub this prints nothing
extra.

The annotation goes to standard error, because several checks print a
report as JSON on standard output that the next step reads. A step whose
failure is expected and only informative sets B311_NO_ANNOTATIONS=1.
"""

import os
import sys
import traceback


def _title(text: str) -> str:
    """A title as GitHub's annotation syntax needs it: a comma or a colon would end it early."""
    return str(text).replace("%", "%25").replace("\r", "").replace("\n", " ").replace(":", "%3A").replace(",", "%2C")


def _body(text: str) -> str:
    return str(text).replace("%", "%25").replace("\r", "").replace("\n", "%0A")[:1800]


def say(title: str, text: str) -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("B311_NO_ANNOTATIONS") != "1":
        print(f"::error title={_title(title)}::{_body(text)}", file=sys.stderr, flush=True)


def note(title: str, text: str) -> None:
    """A result worth showing on the run's summary page. Printed as plain text outside GitHub."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::notice title={_title(title)}::{_body(text)}", flush=True)
    else:
        print(f"{title}: {text}", flush=True)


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
