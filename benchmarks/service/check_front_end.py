"""Open the separately hosted front end in a real browser and check that it can talk to the API.

The pages are plain files on one address. The API is on another. The
browser enforces two rules between them: the API must allow other pages to
read it (CORS), and the page's own content security policy must allow that
one API address. This opens the page in headless Chrome, lets it load the
list of issue types from the API, and reads the page back.

    python benchmarks/service/check_front_end.py --page http://127.0.0.1:8080/ --api http://127.0.0.1:7860

Standard library only. It needs Chrome or Chromium on the machine. It
fails when no browser is found, so a missing browser is never reported as
a pass.
"""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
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
        done = subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}",
                               f"--virtual-time-budget={seconds * 1000}", "--dump-dom", url], capture_output=True, timeout=seconds + 120)
    if done.returncode:
        raise SystemExit("The browser did not finish the page check.")
    return done.stdout.decode("utf-8", errors="replace")


class ResidentPage(HTMLParser):
    """Read only named controls, fixed copy and the policy. No arbitrary page text in diagnostics."""

    def __init__(self, page):
        super().__init__()
        self.nodes, self.policies, self.words = {}, [], []
        self.ambiguous = False
        self.feed(page)
        self.close()

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "meta" and fields.get("http-equiv", "").lower() == "content-security-policy":
            self.policies.append(fields.get("content", ""))
        name = fields.get("id")
        if name:
            self.ambiguous |= name in self.nodes
            self.nodes[name] = fields

    def handle_data(self, data):
        self.words.append(data.strip())

    def visible(self, name):
        return name in self.nodes and "hidden" not in self.nodes[name]


def check_page(page, api, *, down=False):
    """Separate static readiness, a sleeping API and a fully paired filing page."""
    parsed = ResidentPage(page)
    main = parsed.nodes.get("main", {})
    state = main.get("data-state")
    policies = [[part.split() for part in content.split(";") if part.strip()] for content in parsed.policies]
    origins = [words for policy in policies for words in policy if words[0].lower() == "connect-src"]
    words = " ".join(" ".join(parsed.words).split())
    link = parsed.nodes.get("official-tracker", {})
    controls = all(parsed.visible(key) for key in ("main", "reported", "reported-ask", "reported-off",
                                                   "mode-reported", "mode-planning", "official-tracker"))
    facts = {
        "unique page controls": not parsed.ambiguous,
        "one approved API origin": len(policies) == 1 and origins == [["connect-src", "'self'", api]],
        "independence notice": "An independent project, not the City of Boston." in words,
        "direct tracker": controls and link.get("href") == "https://311.boston.gov/"
                          and {"noopener", "noreferrer"} <= set(link.get("rel", "").split()),
        "no example or manual entry": all(key in parsed.nodes and not parsed.visible(key) for key in
                                          ("sample-area", "describe-form", "no-number")) and "reference-input" not in parsed.nodes,
    }
    if down:
        facts["still starting"] = (state == "waking" and "The estimate service is waking up." in words
                                    and "data-resident-interface" not in main and not parsed.visible("planning-form"))
    else:
        facts["compatible catalog"] = (state == "ready" and main.get("data-resident-interface") == "filing-1"
                                       and bool(re.fullmatch(r"[1-9][0-9]{0,4}", main.get("data-issue-types", ""))))
        facts["filing form ready"] = (parsed.visible("planning-form") and parsed.visible("service-input")
                                      and "disabled" not in parsed.nodes["service-input"])
    return facts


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
    facts = check_page(page, args.api, down=args.api_is_down)
    print(json.dumps(facts, indent=1))
    problems = [item for item, ok in facts.items() if not ok]
    if problems:
        raise SystemExit("Front end check failed for " + ", ".join(problems))
    print("The tracker is available while estimates start." if args.api_is_down else
          "The resident page loaded the filing catalog and keeps example controls off.")
    return 0


if __name__ == "__main__":
    import _annotate
    _annotate.run("Front end", main)
