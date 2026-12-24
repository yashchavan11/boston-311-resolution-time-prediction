"""Open the separately hosted front end in a real browser and check that it can talk to the API.

The pages are plain files on one address. The API is on another. The
browser enforces two rules between them: the API must allow other pages to
read it (CORS), and the page's own content security policy must allow that
one API address. This opens the page in headless Chrome, lets it load the
list of issue types from the API, and reads the page back. The page writes
the state it reached on its main element, and that is what is checked.

    python benchmarks/service/check_front_end.py --page http://127.0.0.1:8080/ --api http://127.0.0.1:7860

Standard library only. It needs Chrome or Chromium on the machine. It
fails when no browser is found, so a missing browser is never reported as
a pass.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

CANDIDATES = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]


def find_browser() -> str | None:
    for name in [os.environ.get("CHROME", "")] + CANDIDATES:
        if name and (shutil.which(name) or os.path.isfile(name)):
            return shutil.which(name) or name
    return None


def rendered(browser: str, url: str, seconds: int) -> str:
    with tempfile.TemporaryDirectory() as profile:
        done = subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-first-run", f"--user-data-dir={profile}",
                               f"--virtual-time-budget={seconds * 1000}", "--dump-dom", url], capture_output=True, timeout=seconds + 120)
    return done.stdout.decode("utf-8", errors="replace")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", required=True, help="address of the front end")
    parser.add_argument("--api", required=True, help="address the front end was built to talk to")
    parser.add_argument("--seconds", type=int, default=20)
    parser.add_argument("--api-is-down", action="store_true", help="the API is stopped: the page must still appear and must say that the service is waking up")
    args = parser.parse_args(argv)
    browser = find_browser()
    if browser is None:
        raise SystemExit("no Chrome or Chromium was found on this machine, so the page was not checked")
    page = rendered(browser, args.page, args.seconds)
    # The page writes what it reached on its main element: "ready" once the lists of issue types arrived from the API,
    # "waking" while it waits for a sleeping API, "failed" when it gave up.
    main = re.search(r'<main[^>]*id="main"[^>]*>', page)
    state = re.search(r'data-state="([^"]*)"', main.group(0)) if main else None
    issue_types = re.search(r'data-issue-types="(\d+)"', main.group(0)) if main else None
    status = re.search(r'<div[^>]*id="reported-status"[^>]*>(.*?)</div>', page, flags=re.S)
    policy = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)"', page)
    words = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page))
    facts = {
        "page": args.page, "api": args.api, "browser": os.path.basename(browser),
        "state the page reached": state.group(1) if state else None,
        "issue types loaded from the API": int(issue_types.group(1)) if issue_types else None,
        "status line": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", status.group(1))).strip() if status else None,
        "the page's policy allows this API and no other": bool(policy) and f"connect-src 'self' {args.api};" in policy.group(1),
        "the page says it is independent of the City": "Not run by or affiliated with the City of Boston" in words,
    }
    print(json.dumps(facts, indent=1))
    if args.api_is_down:
        heading = "When will my 311 request be closed?" in words
        waking = (facts["status line"] or "").startswith("The estimate service is waking up")
        if not (heading and waking and facts["the page says it is independent of the City"] and "boston.gov/departments/boston-311" in page):
            raise SystemExit(f"With the API stopped the page must still appear, say the service is waking up and offer the City's own service. Status line: {facts['status line']!r}")
        print(f"::notice title=Front end while the API is down::in {facts['browser']}, the page still appeared, said \"{facts['status line']}\" and kept the link to the City's own service")
        return 0
    problems = []
    if not main:
        problems.append("the page's main element is missing")
    if facts["state the page reached"] != "ready":
        problems.append(f"the page did not become ready (it reached {facts['state the page reached']!r}): the browser blocked the request to the API, or the API did not answer")
    if (facts["issue types loaded from the API"] or 0) < 3:
        problems.append("the list of issue types did not arrive from the API")
    if facts["status line"] and "waking up" in facts["status line"]:
        problems.append(f"the page shows a status message: {facts['status line']!r}")
    if not facts["the page's policy allows this API and no other"]:
        problems.append("the page's content security policy does not name this API")
    if not facts["the page says it is independent of the City"]:
        problems.append("the independence notice is missing")
    if problems:
        raise SystemExit("The front end did not work: " + "; ".join(problems))
    print(f"::notice title=Front end hosted apart::in {facts['browser']}, the page at {args.page} loaded {facts['issue types loaded from the API']} issue types from the API at {args.api} "
          "across origins, under a policy that allows that address only")
    return 0


if __name__ == "__main__":
    import _annotate
    _annotate.run("Front end", main)
