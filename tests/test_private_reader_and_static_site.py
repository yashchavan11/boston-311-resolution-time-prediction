"""Two pieces of the hosted setup that touch secrets and the open web.

The operator page reads the monitoring summary from private storage with a
read-only token. The token must reach GitHub's API and no other host. The
front end can be built as plain files for a separate static host. The
address written into those files must be a plain address and nothing else.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.ops.publish import UntrustedBundle
from b311.serving.fetch import Refresher, private_release_reader
from tests.fake_github import API, CDN, FakeGitHub

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "token-for-tests"


class TestThePrivateReader:
    """What the operator page uses to read the monitoring summary. The service holds a token that can only read."""

    def reader(self, github, token=TOKEN):
        return private_release_reader(github.repository, "service-state", token, opener=github, plain_opener=github.cdn)

    def github(self, **files):
        github = FakeGitHub()
        github.new_release("service-state")
        for name, data in files.items():
            github.put("service-state", name.replace("__", "."), data)
        github.read_only = True
        return github

    def test_it_reads_the_summary_and_the_token_never_leaves_github_s_api(self):
        github = self.github(monitoring__json=b'{"alerts": []}')
        assert json.loads(self.reader(github)("monitoring.json", 1000)) == {"alerts": []}
        assert github.hosts_that_saw_the_token() == [API]
        assert github.cdn_calls == [(f"{CDN}/signed/102", None)], "the signed address is fetched without the token"

    def test_a_file_that_is_not_there_or_is_too_large_is_refused(self):
        read = self.reader(self.github(monitoring__json=b"x" * 500))
        with pytest.raises(FileNotFoundError):
            read("something-else.json", 1000)
        with pytest.raises(UntrustedBundle):
            read("monitoring.json", 100)

    def test_an_expired_token_is_an_error_the_page_can_show_without_showing_the_token(self):
        read = self.reader(self.github(monitoring__json=b"{}"), token="ghp_an-expired-token-0123456789")
        with pytest.raises(UntrustedBundle) as refused:
            read("monitoring.json", 1000)
        assert "ghp_an-expired-token-0123456789" not in str(refused.value) and "has not expired" in str(refused.value)

    def test_it_needs_a_repository_and_a_token(self):
        for repository, token in (("", TOKEN), ("no-slash", TOKEN), ("someone/state", "")):
            with pytest.raises(ValueError):
                private_release_reader(repository, "service-state", token)


class TestAServiceWithNoBundleTriesAgainSoon:
    def test_the_wait_is_short_until_a_bundle_is_loaded_and_normal_after(self, tmp_path):
        waits, loaded = [], []

        class Stop:
            def wait(self, seconds):
                waits.append(seconds)
                if len(waits) == 2:
                    loaded.append("bundle-1")
                return len(waits) > 3

        refresher = Refresher(lambda name, limit: b"", b"k" * 32, tmp_path, lambda folder: {}, lambda: loaded[0] if loaded else None, interval_seconds=600.0)
        refresher.stop = Stop()
        refresher.check = lambda: False
        refresher.start(); refresher.thread.join(timeout=5)
        assert waits == [20.0, 20.0, 600.0, 600.0]


SH = shutil.which("sh")


@pytest.mark.skipif(SH is None, reason="needs a POSIX shell")
class TestTheStaticFrontEnd:
    def build(self, tmp_path, **env):
        import os
        return subprocess.run([SH, "deploy/build_static_site.sh", str(tmp_path / "site")], cwd=ROOT, capture_output=True, text=True,
                              env={**os.environ, "B311_API_HOST": "", "B311_API_BASE": "", "B311_LOCAL_TEST": "", **env})

    def test_it_builds_the_pages_pointed_at_the_api(self, tmp_path):
        done = self.build(tmp_path, B311_API_HOST="boston-311-api.onrender.com")
        assert done.returncode == 0, done.stderr
        site = tmp_path / "site"
        assert sorted(p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file()) == \
            ["index.html", "methodology/index.html", "static/app.js", "static/config.js", "static/core.js", "static/methodology.js", "static/styles.css"]
        assert 'apiBase: "https://boston-311-api.onrender.com"' in (site / "static" / "config.js").read_text(encoding="utf-8")
        for page in (site / "index.html", site / "methodology" / "index.html"):
            text = page.read_text(encoding="utf-8")
            assert "connect-src 'self' https://boston-311-api.onrender.com;" in text and "script-src 'self'" in text
            assert text.index("Content-Security-Policy") < text.index("<script"), "the policy comes before any script"
            said = " ".join(text.split())
            assert '<strong class="brand-note">An independent project, not the City of Boston.</strong>' in said
            assert 'rel="noopener noreferrer"' in said and "boston.gov/departments/boston-311" in said
        assert not (site / "ops.html").exists() and not (site / "static" / "ops.js").exists(), "the operator page stays on the API's own address"

    def test_the_same_scripts_are_served_by_the_api_and_by_the_static_site(self, tmp_path):
        assert self.build(tmp_path, B311_API_HOST="boston-311-api.onrender.com").returncode == 0
        for name in ("core.js", "app.js", "methodology.js", "styles.css"):
            assert (tmp_path / "site" / "static" / name).read_bytes() == (ROOT / "b311" / "serving" / "static" / name).read_bytes()

    def test_static_tracker_works_without_a_model_and_only_a_validated_catalog_can_signal_ready(self, tmp_path):
        from benchmarks.service.check_front_end import check_page

        api = "https://example.org"
        done = self.build(tmp_path, B311_API_BASE=api)
        assert done.returncode == 0
        page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
        assert check_page(page, api)["direct tracker"] and not all(check_page(page, api).values())
        starting = page.replace('data-state="loading"', 'data-state="waking"').replace(
            'id="reported-status" class="status" aria-live="polite" aria-atomic="true"></div>',
            'id="reported-status" class="status"><p>The estimate service is waking up.</p></div>')
        ready = page.replace('data-state="loading"', 'data-state="ready" data-issue-types="25" data-resident-interface="filing-1"')
        ready = ready.replace('id="planning-form" novalidate autocomplete="off" hidden', 'id="planning-form"')
        assert all(check_page(starting, api, down=True).values())
        assert all(check_page(ready, api).values())
        for bad in (ready.replace("filing-1", "older"), ready.replace('id="reported-off"', 'id="reported-off" hidden'),
                    ready.replace('id="sample-area" hidden', 'id="sample-area"'), ready.replace("example.org;", "example.org https://other.example;"),
                    ready.replace('id="service-input"', 'id="service-input" disabled'), ready.replace("noopener", "other"),
                    ready.replace('id="main"', 'id="other"'), ready.replace("https://311.boston.gov/", "https://other.example/")):
            assert not all(check_page(bad, api).values())
        assert not all(check_page(starting, api).values()) and not all(check_page(ready, api, down=True).values())

    @pytest.mark.parametrize("base", ['https://x.example"; alert(1); //', "https://x.example/path", "http://x.example", "javascript:alert(1)", "https://x.example y", ""])
    def test_anything_but_a_plain_https_address_is_refused(self, tmp_path, base):
        done = self.build(tmp_path, B311_API_BASE=base)
        assert done.returncode != 0 and not (tmp_path / "site" / "static" / "config.js").exists()

    def test_the_pages_load_their_address_before_their_logic(self):
        for name, script in (("index.html", "app.js"), ("methodology.html", "methodology.js")):
            text = (ROOT / "b311" / "serving" / "static" / name).read_text(encoding="utf-8")
            assert text.index("/static/config.js") < text.index(f"/static/{script}")
        index = (ROOT / "b311" / "serving" / "static" / "index.html").read_text(encoding="utf-8")
        assert index.index("/static/config.js") < index.index("/static/core.js") < index.index("/static/app.js"), "the page's logic is loaded before the script that uses it"
        assert "window.B311_CONFIG" in (ROOT / "b311" / "serving" / "static" / "app.js").read_text(encoding="utf-8")


class TestThePageWaitsForASleepingService:
    """The behaviour is exercised without a browser in tests/js/core.test.js. These pin the pieces that must not be removed by accident."""

    STATIC = ROOT / "b311" / "serving" / "static"
    CORE = (STATIC / "core.js").read_text(encoding="utf-8")
    PAGE = (STATIC / "app.js").read_text(encoding="utf-8")

    def test_every_request_has_a_time_limit_and_retries_have_an_end(self):
        assert "deps.attemptMs || 15000" in self.CORE and "deps.patienceMs || 100000" in self.CORE
        assert "controller.abort()" in self.CORE and "waited > patienceMs" in self.CORE

    def test_the_states_a_visitor_can_meet_each_have_words(self):
        for words in ("The estimate service is waking up", "You appear to be offline", "did not answer", "Too many requests came from this connection", "Try again",
                      "The lookup is not available right now", "Check another request"):
            assert words in self.PAGE, words

    def test_a_host_s_own_waiting_page_is_not_mistaken_for_an_answer(self):
        assert '"not-json"' in self.CORE and "502" in self.CORE and "503" in self.CORE and "504" in self.CORE

    def test_fields_and_answers_are_cleared_on_page_restore(self):
        both = self.PAGE + self.CORE
        assert all(key not in both for key in ("localStorage", "sessionStorage", "document.cookie"))
        assert 'addEventListener("pagehide", clearVisit)' in self.PAGE
        assert 'addEventListener("pageshow"' in self.PAGE and "event.persisted" in self.PAGE
        assert "lists.cancel(); extras.cancel();" in self.PAGE

    def test_the_page_has_only_named_examples_and_no_reference_input(self):
        assert 'return { method: "POST", path: "/lookups", body: { sample: question.sample, request_id: id } };' in self.CORE
        assert "pushState" not in self.PAGE + self.CORE and "replaceState" not in self.PAGE + self.CORE
        index = (self.STATIC / "index.html").read_text(encoding="utf-8")
        assert 'id="reference-input"' not in index and 'id="sample-list"' in index
        assert "question.reference" not in self.PAGE + self.CORE

    def test_text_from_the_service_is_never_inserted_as_html(self):
        for source in (self.PAGE, self.CORE):
            assert "innerHTML" not in source and "outerHTML" not in source and "insertAdjacentHTML" not in source and "document.write" not in source


class TestHiddenMeansHidden:
    def test_the_hidden_attribute_wins_over_button_styles(self):
        # Found in a browser: the example button, hidden until the list says the example is supported, was showing anyway.
        css = (ROOT / "b311" / "serving" / "static" / "styles.css").read_text(encoding="utf-8")
        assert "[hidden] { display: none !important; }" in css
