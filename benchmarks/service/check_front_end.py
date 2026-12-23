"""Open the separately hosted front end in a real browser and check that it can talk to the API.

The pages are plain files on one address. The API is on another. The
browser enforces two rules between them: the API must allow other pages to
read it (CORS), and the page's own content security policy must allow that
one API address. This opens the page in headless Chrome, lets it load the
list of issue types from the API, and reads the page back.

    python benchmarks/service/check_front_end.py --page http://127.0.0.1:8080/ --api http://127.0.0.1:7860

Standard library only. It needs Chrome or Chromium on the machine. It exits
with status 3 when no browser is found, so a missing browser is never
reported as a pass.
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
        print("no Chrome or Chromium was found on this machine", file=sys.stderr)
        return 3
    page = rendered(browser, args.page, args.seconds)
    select = re.search(r'<select[^>]*id="neighborhood-select"[^>]*>(.*?)</select>', page, flags=re.S)
    button = re.search(r'<button[^>]*id="submit-button"[^>]*>', page)
    status = re.search(r'<[^>]*id="status"[^>]*>(.*?)</', page, flags=re.S)
    policy = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)"', page)
    facts = {
        "page": args.page, "api": args.api, "browser": os.path.basename(browser),
        "neighborhoods loaded from the API": len(re.findall(r"<option", select.group(1))) - 1 if select else None,
        "the button is usable": bool(button) and "disabled" not in button.group(0),
        "status line": re.sub(r"<[^>]+>", "", status.group(1)).strip() if status else None,
        "the page's policy allows this API and no other": bool(policy) and f"connect-src 'self' {args.api};" in policy.group(1),
        "the page says it is independent of the City": "Not run by or affiliated with the City of Boston" in re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", page)),
    }
    print(json.dumps(facts, indent=1))
    if args.api_is_down:
        heading = "When will Boston close my 311 case?" in page
        waking = (facts["status line"] or "").startswith("The estimate service is waking up")
        if not (heading and waking and facts["the page says it is independent of the City"] and "Go to Boston 311" in page):
            print(f"FAILED: with the API stopped the page must still appear, say the service is waking up and offer the City's own service. Status line: {facts['status line']!r}", file=sys.stderr)
            return 1
        print(f"::notice title=Front end while the API is down::in {facts['browser']}, the page still appeared, said \"{facts['status line']}\" and kept the link to the City's own service")
        return 0
    problems = []
    if not select or not button:
        problems.append("the form is not on the page")
    if (facts["neighborhoods loaded from the API"] or 0) < 5:
        problems.append("the list of neighborhoods did not arrive from the API: the browser blocked the request, or the API did not answer")
    if not facts["the button is usable"]:
        problems.append("the button is still disabled")
    if facts["status line"]:
        problems.append(f"the page shows a status message: {facts['status line']!r}")
    if not facts["the page's policy allows this API and no other"]:
        problems.append("the page's content security policy does not name this API")
    if not facts["the page says it is independent of the City"]:
        problems.append("the independence notice is missing")
    if problems:
        print("FAILED: " + "; ".join(problems), file=sys.stderr)
        return 1
    print(f"::notice title=Front end hosted apart::in {facts['browser']}, the page at {args.page} loaded {facts['neighborhoods loaded from the API']} neighborhoods from the API at {args.api} "
          "across origins, under a policy that allows that address only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
