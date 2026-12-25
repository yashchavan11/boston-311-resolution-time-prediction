"""Rules for the workflow files, the image and the repository, checked by reading them.

Three kinds of mistake are ruled out here because each has a quiet way of
going wrong:

* a key that ends up somewhere readable: in a script's text, on a command
  line, in the log, in the image or in Git;
* a check that can fail while its step passes. Two were found in this
  project's own workflows: a chain of tests joined by "&&", and a check
  piped into another command without pipefail;
* a switch meant for rehearsals that reaches the real jobs.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
KEYS = ("B311_STORE_KEY", "B311_BUNDLE_KEY", "B311_MATCH_SALT", "B311_ADMIN_TOKEN", "B311_STATE_TOKEN", "B311_STATE_READ_TOKEN", "B311_HEARTBEAT_URL", "B311_ALERT_WEBHOOK")
GIT = shutil.which("git")


def scripts(text: str):
    """The text of every ``run:`` in a workflow file."""
    lines, i = text.splitlines(), 0
    while i < len(lines):
        match = re.match(r"^(\s*)(- )?run: ?(.*)$", lines[i])
        i += 1
        if not match:
            continue
        indent = len(match.group(1)) + (2 if match.group(2) else 0)
        if match.group(3).strip() in ("|", ">", "|-", ">-"):
            block = []
            while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent):
                block.append(lines[i]); i += 1
            yield "\n".join(block)
        else:
            yield match.group(3)


def step(text: str, name: str) -> str:
    start = text.index(f"- name: {name}")
    end = text.find("\n      - name:", start + 1)
    return text[start:end if end != -1 else len(text)]


def test_the_script_reader_finds_every_script():
    sample = "    steps:\n      - name: a\n        run: echo one\n      - run: |\n          echo two\n          echo three\n\n      - name: b\n        run: >\n          echo four\n"
    assert list(scripts(sample)) == ["echo one", "          echo two\n          echo three\n", "          echo four"]
    assert sum(len(list(scripts(path.read_text(encoding="utf-8")))) for path in WORKFLOWS) >= 30


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
class TestEveryWorkflow:
    def test_nothing_is_pasted_into_a_script(self, path):
        # An expression inside a script is replaced before the shell sees it. A key would become part of the script's text, and a form field could become a command.
        for script in scripts(path.read_text(encoding="utf-8")):
            assert "${{" not in script, f"{path.name}: values reach a script as environment variables, never inside its text"

    def test_keys_and_tokens_reach_a_step_as_environment_variables_only(self, path):
        for line in path.read_text(encoding="utf-8").splitlines():
            code = line.split(" #", 1)[0]
            if line.lstrip().startswith("#") or "${{" not in code or ("secrets." not in code and "github.token" not in code):
                continue
            assert re.fullmatch(r"\s+[A-Z][A-Z0-9_]*: \$\{\{ (secrets\.[A-Z0-9_]+|github\.token) \}\}\s*", code), f"{path.name}: {line.strip()!r}"

    def test_no_script_can_show_a_key(self, path):
        for script in scripts(path.read_text(encoding="utf-8")):
            assert not re.search(r"set -[a-wyz]*x|set -o xtrace|\bprintenv\b|^\s*env\s*(\||$)|--passphrase[ =]", script, flags=re.M), f"{path.name}: a script could print or expose a key"
            for key in KEYS:
                # Two uses of a key's NAME are harmless: handing it to a container by name ("-e NAME", no value), and the rehearsal's loop that makes throwaway keys.
                rest = re.sub(rf"-e {key}(?=\s|$)|for name in [^\n]*", "", script)
                assert key not in rest, f"{path.name}: {key} is used inside a script"

    def test_a_step_that_did_not_run_is_never_taken_for_one_that_ended_well(self, path):
        # GitHub counts a missing value as equal to '0'. A condition that compares a step's output with a number-like text
        # is therefore true for a step that was skipped. Seen on 24 December 2026, in the staging refresh: a run that had
        # decided there was nothing to do went on to the step that stores the state.
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip().startswith("if:"):
                continue
            for step, text in re.findall(r"steps\.([\w-]+)\.outputs\.[\w-]+\s*[!=]=\s*'([^']*)'", line):
                if re.fullmatch(r"\d*", text):
                    assert f"steps.{step}.outcome == 'success'" in line, f"{path.name}: the condition must also ask whether the step ran: {line.strip()}"

    def test_a_failing_command_in_a_pipe_fails_its_step(self, path):
        # GitHub's default shell has no pipefail: "check | tee file" passes when the check fails. Naming bash turns pipefail on.
        assert re.search(r"^defaults:\n  run:\n    shell: bash$", path.read_text(encoding="utf-8"), flags=re.M), f"{path.name} must set the default shell to bash"

    def test_no_chain_of_commands_stands_in_for_a_check(self, path):
        # Under "bash -e", in "A && B" a failing A does not stop the script. Checks are written as "if ...; then ...; exit 1; fi".
        for script in scripts(path.read_text(encoding="utf-8")):
            for line in script.splitlines():
                if "&&" in line:
                    assert re.match(r"\s*(if|elif|while) ", line), f"{path.name}: {line.strip()!r}"

    def test_the_run_s_token_is_not_left_on_disk_and_actions_are_pinned(self, path):
        text = path.read_text(encoding="utf-8")
        uses = re.findall(r"uses: (\S+)", text)
        assert uses and all(re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", action) for action in uses), f"{path.name}: every action is pinned to a commit"
        for found in re.finditer(r"uses: actions/checkout@[0-9a-f]{40}[^\n]*\n((?:\s+[\w-]+:.*\n)+)", text):
            assert "persist-credentials: false" in found.group(1)
        assert text.count("actions/checkout@") == text.count("persist-credentials: false")

    def test_a_check_that_sends_a_burst_to_a_running_service_starts_by_hand_only(self, path):
        # Found by the independent review of 24 December 2026: merging the branch that held such a check would by itself have
        # sent 385 requests to live staging, before the code under test was deployed to it.
        text = path.read_text(encoding="utf-8")
        if "two_visitors.py" not in text:
            return
        triggers = re.search(r"^on:\n((?:[ #].*\n|\n)+)", text, flags=re.M).group(1)
        assert re.findall(r"^  (\w+):", triggers, flags=re.M) == ["workflow_dispatch"], f"{path.name} must not start by itself"

    def test_nothing_is_committed_or_pushed(self, path):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"git (commit|push|tag)|gh release (create|upload)|gh pr ", text)


class TestTheScheduledJobs:
    TEXT = (ROOT / ".github" / "workflows" / "jobs.yml").read_text(encoding="utf-8")

    def test_the_only_destination_is_the_existing_private_store(self):
        for switch in ("B311_STATE_DRAFT", "B311_PUBLIC_DRAFT", "B311_LOCAL_TEST", "B311_STATE_RELEASE",
                       "B311_PUBLIC_RELEASE", "--skip-refresh", "rehearsal-"):
            assert switch not in self.TEXT
        assert "contents: read" in self.TEXT and "contents: write" not in self.TEXT
        assert "github.token" not in self.TEXT
        publish = step(self.TEXT, "Publish the signed bundle")
        assert "B311_PUBLIC_REPO: ${{ vars.B311_STATE_REPO }}" in publish
        assert "B311_PUBLIC_TOKEN: ${{ secrets.B311_STATE_TOKEN }}" in publish
        assert "B311_STORE_KEY" not in publish and "B311_BUNDLE_KEY" not in publish
        assert "B311_ADMIN_TOKEN" not in publish and "B311_MATCH_SALT" not in publish
        assert self.TEXT.count("B311_PUBLIC_TOKEN:") == 1

    def test_the_command_runs_without_the_storage_token_and_without_the_store_key(self):
        command = step(self.TEXT, "Run the command")
        assert "B311_BUNDLE_KEY" in command and "B311_MATCH_SALT" in command
        assert "B311_STATE_TOKEN" not in command and "B311_STORE_KEY" not in command and "github.token" not in command

    def test_a_status_request_reads_only(self):
        assert "default: status" in self.TEXT and "queue: max" in self.TEXT
        assert "vars.B311_JOBS_ENABLED == 'true'" in self.TEXT
        assert "if: env.INPUT_COMMAND == 'start'" in step(self.TEXT, "Verify an initial empty destination")
        status = step(self.TEXT, "Read status without any remote write")
        assert "if: env.INPUT_COMMAND == 'status'" in status and "secrets." not in status
        assert "if: env.INPUT_COMMAND != 'status'" in step(self.TEXT, "Run the command")
        assert "if: steps.command.outcome == 'success'" in step(self.TEXT, "Classify the command result")

    def test_persistence_and_publication_depend_on_positive_evidence(self):
        order = [self.TEXT.index("python -m b311.ops." + action) for action in
                 ("hosted check-setup", "hosted load", "hosted run", "job_checks classify", "hosted save-output",
                  "job_checks save", "job_checks publish", "job_checks archive", "job_checks verify", "job_checks heartbeat")]
        assert order == sorted(order)
        for name in ("Save and independently restore state", "Store only the classified private receipt"):
            fragment = step(self.TEXT, name)
            assert "if: steps.gate.outcome == 'success'" in fragment
            assert '["persist","publish","incident"]' in fragment
        assert "if: steps.saved.outcome == 'success' && steps.gate.outputs.disposition == 'publish'" in step(self.TEXT, "Publish the signed bundle")
        assert "exit_code != '1'" not in self.TEXT
        archive = step(self.TEXT, "Verify a clean download")
        assert "if: steps.uploaded.outcome == 'success'" in archive
        assert "B311_STATE_READ_TOKEN" in archive and "B311_BUNDLE_RELEASE: service-data" in archive
        assert "B311_STATE_TOKEN" not in archive and "B311_PUBLIC_TOKEN" not in archive and "B311_STORE_KEY" not in archive
        assert "if: steps.archive.outcome == 'success'" in step(self.TEXT, "Confirm the loaded model")

    def test_the_watchdog_hears_only_of_a_confirmed_daily_run(self):
        watchdog = step(self.TEXT, "Tell the outside watchdog")
        assert "steps.checked.outcome == 'success' && steps.checked.outputs.confirmed && env.INPUT_COMMAND == 'daily'" in watchdog
        assert "CONFIRMED_DAY: ${{ steps.checked.outputs.confirmed }}" in watchdog and "always()" not in watchdog
        assert "B311_HEARTBEAT_URL" in watchdog and "B311_BUNDLE_KEY" not in watchdog
        verifier = step(self.TEXT, "Confirm the loaded model")
        assert "secrets." not in verifier and "B311_SERVICE_URL" in verifier
        report = step(self.TEXT, "Report")
        assert "OUTCOME: ${{ job.status }}" in report and "incident)" in report and "exit 1" in report


@pytest.mark.parametrize("file", ["staging.yml", "staging-site.yml"])
class TestPublicRehearsals:
    def test_manual_invented_data_only(self, file):
        text = (ROOT / ".github" / "workflows" / file).read_text(encoding="utf-8")
        assert text.split("on:\n", 1)[1].split("\npermissions:", 1)[0].strip() == "workflow_dispatch:"
        assert "permissions:\n  contents: read" in text and "write" not in text
        assert "github.token" not in text and "secrets." not in text and "vars." not in text
        assert len(list(scripts(text))) >= 4
        for block in scripts(text):
            for line in block.splitlines():
                command = line.strip()
                if not command or command in ("python -m pip install -r requirements/dev.txt", "python -m pip check"):
                    continue
                assert command.startswith("python -m pytest -q tests/")
                for name in command.split()[4:]:
                    assert re.fullmatch(r"tests/test_[a-z_]+\.py", name)
                    assert (ROOT / name).is_file()
        assert "workflows_and_keys" not in text

    def test_retired_staging_mutations_are_unreachable(self, file):
        text = (ROOT / ".github" / "workflows" / file).read_text(encoding="utf-8")
        for unsafe in ("rehearsal_storage", "cleanup", "stand-in", "staging-data", "staging-state",
                       "b311.ops.hosted", "rm -", "deploy/", "INPUT_COMMAND", "B311_", "workflow_call", "schedule:"):
            assert unsafe not in text


class TestNoKeyInGitOrInTheImage:
    @pytest.mark.skipif(GIT is None, reason="needs git")
    def test_no_key_file_is_tracked(self):
        tracked = subprocess.run([GIT, "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
        assert len(tracked) > 100
        suspicious = [name for name in tracked if re.search(r"(^|/)(match_salt|\.env[^/]*|id_rsa[^/]*)$|\.(pem|key|gpg|p12|pfx)$", name)]
        assert suspicious == []
        assert not any(name.startswith(("data/ops/", "data/snapshots/", "bundles/", "outputs/")) for name in tracked), "local stores and outputs are never tracked"

    @pytest.mark.skipif(GIT is None, reason="needs git")
    def test_the_key_on_this_machine_is_in_no_tracked_file(self):
        salt_file = ROOT / "data" / "ops" / "match_salt"
        if not salt_file.exists():
            pytest.skip("this machine holds no key file")
        salt = salt_file.read_bytes().strip()
        assert len(salt) >= 32
        tracked = subprocess.run([GIT, "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
        for name in tracked:
            path = ROOT / name
            if path.is_file() and path.stat().st_size < 20_000_000:
                assert salt not in path.read_bytes(), f"the key behind the stored forecasts is in {name}"

    def test_git_and_the_image_builder_ignore_where_keys_and_data_live(self):
        ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        for rule in ("data/ops/", "data/snapshots/", "bundles/", "outputs/", ".env"):
            assert rule in ignored
        rules = [line.strip() for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#")]
        assert rules[:2] == ["**", "!requirements/serving.txt"]
        assert len(rules) == len(set(rules))
        static = {"app.js", "config.js", "core.js", "styles.css", "index.html", "methodology.html",
                  "methodology.js", "ops.js", "ops.html"}
        policy = {"b311/release_floor.json", "b311/serving/display_checks.json",
                  "b311/mappings/channel.csv", "b311/mappings/service_legacy_to_new.csv",
                  "b311/mappings/neighborhood.csv", "b311/reference/city_transition_schedule.csv"}
        files = {line[1:] for line in rules[2:]}
        assert all(line.startswith("!b311/") and (ROOT / line[1:]).is_file()
                   and re.fullmatch(r"!b311/[a-zA-Z0-9_/]+[.][a-z]+", line) for line in rules[2:])
        assets = {"b311/serving/static/" + f for f in static}
        assert {path for path in files if not path.endswith(".py")} == assets | policy
        assert {path for path in files if "/static/" in path} == assets
        assert {"b311/__init__.py", "b311/serving/app.py", "b311/serving/identity.py"} <= files

    def test_the_image_copies_code_only(self):
        copies = re.findall(r"^COPY (.+)$", (ROOT / "Dockerfile").read_text(encoding="utf-8"), flags=re.M)
        assert copies == ["requirements/serving.txt requirements/serving.txt", "b311 b311"]
        assert "ARG " not in (ROOT / "Dockerfile").read_text(encoding="utf-8") and not re.search(r"ENV \w*(KEY|TOKEN|SALT|SECRET)", (ROOT / "Dockerfile").read_text(encoding="utf-8"))

    def test_every_package_is_pinned_to_an_exact_version(self):
        files = sorted((ROOT / "requirements").glob("*.txt"))
        assert [f.name for f in files] == ["dev.txt", "jobs.txt", "serving.txt"]
        for path in files:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.split("#", 1)[0].strip()
                assert not line or line.startswith("-r ") or re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[A-Za-z0-9_.+!\-]+", line), f"{path.name}: {line!r} is not an exact pin"

    @pytest.mark.parametrize("blueprint", ["render.yaml", "deploy/render.staging.yaml"])
    def test_on_the_host_requests_are_counted_per_visitor_and_the_pages_build_without_python(self, blueprint):
        text = (ROOT / blueprint).read_text(encoding="utf-8")
        assert re.search(r"- key: B311_CLIENT_ADDRESS_HEADER\n\s+value: cf-connecting-ip", text), "count requests by the address the host's edge states"
        assert re.search(r'- key: B311_TRUSTED_PROXY_HOPS\n\s+value: "1"', text), "the cautious fallback stays: never a guessed number of proxies"
        assert re.search(r'- key: SKIP_INSTALL_DEPS\n\s+value: "true"', text), "the static site is plain files and must not install the Python stack"
        assert "B311_RATE_LIMIT" not in text, "the limit itself is not loosened in a blueprint"

    def test_the_hosting_blueprint_holds_no_secret_value(self):
        text = (ROOT / "render.yaml").read_text(encoding="utf-8")
        for key in ("B311_BUNDLE_KEY", "B311_ADMIN_TOKEN", "B311_STATE_READ_TOKEN", "B311_STATE_REPO"):
            assert re.search(rf"- key: {key}\n\s+sync: false", text), f"{key} must be typed into the host's dashboard, not written in the file"
        assert "plan: free" in text and text.count("- type: web") == 2

    def test_no_long_random_value_sits_in_a_configuration_file(self):
        for path in [ROOT / "render.yaml", ROOT / "Dockerfile", ROOT / "deploy" / "build_static_site.sh", *WORKFLOWS]:
            text = path.read_text(encoding="utf-8")
            assert not re.search(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", text), f"{path.name} holds something that looks like a key"
            assert not re.search(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}", text), f"{path.name} holds something that looks like a GitHub token"


class TestTheStagingSite:
    """A real copy on real hosts, before anything is announced. It must not be able to touch what is public or what is real."""

    TEXT = (ROOT / ".github" / "workflows" / "staging-site.yml").read_text(encoding="utf-8")
    BLUEPRINT = (ROOT / "deploy" / "render.staging.yaml").read_text(encoding="utf-8")

    def test_the_public_repo_only_checks_invented_examples(self):
        assert "test_public.py" in self.TEXT and "test_service_probe.py" in self.TEXT
        assert "test_private_reader_and_static_site.py" in self.TEXT
        assert "B311_STATE_REPO" not in self.TEXT and "B311_PUBLIC_REPO" not in self.TEXT
        assert "github.token" not in self.TEXT and "contents: read" in self.TEXT


    def test_the_staging_services_read_the_private_bundle_and_stay_out_of_search_engines(self):
        assert "B311_BUNDLE_RELEASE\n        value: staging-data" in self.BLUEPRINT and "B311_STATE_RELEASE\n        value: staging-state" in self.BLUEPRINT
        assert "B311_BUNDLE_URL" not in self.BLUEPRINT, "staging never reads the public release"
        assert self.BLUEPRINT.count('B311_NOINDEX\n        value: "1"') == 2 and "X-Robots-Tag" in self.BLUEPRINT
        assert "Staging copy. Not the public site." in self.BLUEPRINT and self.BLUEPRINT.count("plan: free") == 1
        for key in ("B311_BUNDLE_KEY", "B311_ADMIN_TOKEN", "B311_STATE_READ_TOKEN", "B311_STATE_REPO"):
            assert re.search(rf"- key: {key}\n\s+sync: false", self.BLUEPRINT)
