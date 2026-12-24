"""Tests for running the jobs on a machine that starts empty every time.

The state must survive the trip through one archive, an archive from
somewhere else must not be able to write outside two folders, old bundles
must be pruned without losing the ones still needed, and what a person
types into a form must reach the job as arguments, never as shell text.
"""

import io
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.ops import hosted, predictions as prediction_log
from b311.ops.pipeline import active_pointer, bootstrap, daily, read_registry
from b311.ops.store import OpsStore
from tests.test_ops_pipeline import SALT, noon_utc, snapshot_on
from tests.test_target_and_features import cases_from, history_rows

T = pd.Timestamp


def tree(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestTheStateArchive:
    def test_what_is_packed_comes_back_and_what_is_not_needed_stays_behind(self, tmp_path):
        ops, snapshots = tmp_path / "ops", tmp_path / "snapshots"
        write(ops / "registry" / "cases.parquet", "registry"); write(ops / "predictions" / "index.jsonl", "{}\n")
        write(ops / "bundles" / "ACTIVE.json", "{}"); write(ops / "bundles" / "b1" / "model.txt", "tree")
        write(ops / "locks" / "daily_refresh.lock", "held by a run that died")
        write(ops / "bundles" / ".staging-20270101T000000" / "state.json", "half written")
        write(ops / "monitoring" / ".latest.json.abc.tmp", "half written")
        write(snapshots / "runs" / "20270101T140000Z" / "manifest.json", '{"rows": 1}'); write(snapshots / "LATEST", "20270101T140000Z")
        write(snapshots / "blobs" / "ab" / "abcdef", "forty megabytes of raw City data")
        write(snapshots / "runs" / "20270101T140000Z" / "catalog.json", "unreviewed catalog fields")
        write(snapshots / "runs" / "20270101T140000Z" / "leftover.csv", "unreviewed columns")
        result = hosted.pack_state(tmp_path / "state.tar.gz", ops, snapshots)
        assert result["files"] == 6
        ops2, snapshots2 = tmp_path / "fresh" / "ops", tmp_path / "fresh" / "snapshots"
        assert hosted.unpack_state(tmp_path / "state.tar.gz", ops2, snapshots2)["files"] == 6
        assert sorted(tree(ops2)) == ["bundles/ACTIVE.json", "bundles/b1/model.txt", "predictions/index.jsonl", "registry/cases.parquet"]
        assert tree(ops2)["bundles/b1/model.txt"] == b"tree"
        assert sorted(tree(snapshots2)) == ["LATEST", "runs/20270101T140000Z/manifest.json"], "manifests travel, raw files do not"

    def test_the_loop_carries_on_after_the_trip(self, tmp_path):
        world = cases_from(tmp_path, history_rows(days=95) + history_rows(days=95, service="Street Light Outage", neighborhood="Roxbury", id_base=50000))
        first = OpsStore(tmp_path / "machine-1" / "ops")
        bootstrap(first, snapshot_on(world, 0), salt=SALT, now_utc=noon_utc(0), model_version="counting-v1", recipe="service_curve_daily")
        daily(first, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1), trigger="simulation")
        hosted.pack_state(tmp_path / "state.tar.gz", first.root, tmp_path / "machine-1" / "snapshots")
        hosted.unpack_state(tmp_path / "state.tar.gz", tmp_path / "machine-2" / "ops", tmp_path / "machine-2" / "snapshots")
        second = OpsStore(tmp_path / "machine-2" / "ops")
        assert active_pointer(second) == active_pointer(first) and len(read_registry(second)) == len(read_registry(first))
        before = len(prediction_log.read_all(second, verify=True))
        again = daily(second, snapshot_on(world, 1), salt=SALT, now_utc=noon_utc(1) + pd.Timedelta(minutes=5), trigger="simulation")
        assert len(prediction_log.read_all(second, verify=True)) == before, "the same snapshot delivered again on the new machine changes nothing"
        daily(second, snapshot_on(world, 2), salt=SALT, now_utc=noon_utc(2), trigger="simulation")
        assert len(prediction_log.read_all(second, verify=True)) > before and again["in_service"]["bundle_id"]

    @pytest.mark.parametrize("name", ["../escape.txt", "ops/../../escape.txt", "elsewhere/file.txt", "snapshots/blobs/ab/raw.csv", "ops", "/etc/passwd"])
    def test_an_archive_cannot_write_outside_the_two_folders(self, tmp_path, name):
        with tarfile.open(tmp_path / "bad.tar.gz", "w:gz") as archive:
            data = b"x"
            info = tarfile.TarInfo(name); info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        with pytest.raises(ValueError):
            hosted.unpack_state(tmp_path / "bad.tar.gz", tmp_path / "ops", tmp_path / "snapshots")
        assert not (tmp_path / "escape.txt").exists() and not (tmp_path.parent / "escape.txt").exists()

    def test_links_in_an_archive_are_refused(self, tmp_path):
        with tarfile.open(tmp_path / "bad.tar.gz", "w:gz") as archive:
            info = tarfile.TarInfo("ops/registry/cases.parquet"); info.type = tarfile.SYMTYPE; info.linkname = "/etc/passwd"
            archive.addfile(info)
        with pytest.raises(ValueError):
            hosted.unpack_state(tmp_path / "bad.tar.gz", tmp_path / "ops", tmp_path / "snapshots")

    def test_the_state_is_only_unpacked_onto_an_empty_machine(self, tmp_path):
        write(tmp_path / "src" / "registry" / "cases.parquet")
        hosted.pack_state(tmp_path / "state.tar.gz", tmp_path / "src", tmp_path / "none")
        write(tmp_path / "ops" / "registry" / "cases.parquet", "a store that is already here")
        with pytest.raises(ValueError):
            hosted.unpack_state(tmp_path / "state.tar.gz", tmp_path / "ops", tmp_path / "snapshots")
        assert (tmp_path / "ops" / "registry" / "cases.parquet").read_text(encoding="utf-8") == "a store that is already here"


class TestPruning:
    NOW = T("2027-03-01 15:00")

    def store(self, tmp_path, current="c", previous="p"):
        ops = tmp_path / "ops"
        activations = {"old": "2027-01-10T15:00:00Z", "recent": "2027-02-25T15:00:00Z", "p": "2027-02-27T15:00:00Z", "c": "2027-02-28T15:00:00Z", "kept-for-rollback-but-old": "2026-12-01T15:00:00Z"}
        for name in list(activations) + ["never-in-service"]:
            write(ops / "bundles" / name / "model.txt", "nine megabytes")
        write(ops / "bundles" / "history.jsonl", "".join(json.dumps({"folder": n, "bundle_id": n, "activated_at_utc": t}) + "\n" for n, t in activations.items()))
        pointer = {"current": {"folder": current} if current else None, "previous": {"folder": previous} if previous else None}
        write(ops / "bundles" / "ACTIVE.json", json.dumps(pointer))
        return ops

    def test_old_bundles_go_and_the_ones_still_needed_stay(self, tmp_path):
        ops = self.store(tmp_path)
        result = hosted.prune(ops, tmp_path / "snapshots", now_utc=self.NOW)
        assert sorted(result["bundles_removed"]) == ["kept-for-rollback-but-old", "never-in-service", "old"]
        assert sorted(p.name for p in (ops / "bundles").iterdir() if p.is_dir()) == ["c", "p", "recent"]
        assert len((ops / "bundles" / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 5, "the record of what was in service is never pruned"

    def test_the_bundle_kept_for_rollback_stays_however_old(self, tmp_path):
        ops = self.store(tmp_path, previous="kept-for-rollback-but-old")
        hosted.prune(ops, tmp_path / "snapshots", now_utc=self.NOW)
        assert (ops / "bundles" / "kept-for-rollback-but-old" / "model.txt").exists()

    def test_a_store_with_nothing_in_service_is_left_alone(self, tmp_path):
        ops = self.store(tmp_path, current=None, previous=None)
        assert hosted.prune(ops, tmp_path / "snapshots", now_utc=self.NOW)["bundles_removed"] == []

    def test_only_recent_manifests_are_kept_and_the_latest_always(self, tmp_path):
        ops, snapshots = self.store(tmp_path), tmp_path / "snapshots"
        names = [f"2027{m:02d}{d:02d}T140000Z" for m in (1, 2) for d in range(1, 29)]
        for name in names:
            write(snapshots / "runs" / name / "manifest.json", "{}")
        write(snapshots / "LATEST", names[0])                      # an old one that is still the latest, for the test
        result = hosted.prune(ops, snapshots, now_utc=self.NOW, keep_manifests=45)
        kept = sorted(p.name for p in (snapshots / "runs").iterdir())
        assert len(kept) == 46 and names[0] in kept and kept[1:] == names[-45:] and len(result["manifests_removed"]) == 10


class TestTheFormNeverReachesAShell:
    def test_the_default_is_the_daily_job_with_publishing(self):
        assert hosted.argv_from_environment({}) == ["daily"]
        assert hosted.argv_from_environment({"B311_PUBLISH_DIR": "published"}) == ["daily", "--publish", "published"]

    def test_each_field_is_one_argument_whatever_it_holds(self):
        reason = 'off by 12 points; $(rm -rf /) && echo "quoted" `id` \n second line'
        argv = hosted.argv_from_environment({"INPUT_COMMAND": "limit", "INPUT_SERVICE": "Illegal Parking", "INPUT_REASON": reason, "INPUT_BY": "Yash Chavan"})
        assert argv == ["limit", "--service", "Illegal Parking", "--reason", reason.strip(), "--by", "Yash Chavan"]

    def test_a_missing_required_field_stops_the_run(self):
        with pytest.raises(SystemExit) as stop:
            hosted.argv_from_environment({"INPUT_COMMAND": "rollback"})
        assert "reason" in str(stop.value)

    def test_an_unknown_command_stops_the_run(self):
        with pytest.raises(SystemExit):
            hosted.argv_from_environment({"INPUT_COMMAND": "daily; curl example.org | sh"})

    def test_commands_that_do_not_change_the_bundle_do_not_publish(self):
        assert hosted.argv_from_environment({"INPUT_COMMAND": "status", "B311_PUBLISH_DIR": "published"}) == ["status"]
        assert hosted.argv_from_environment({"INPUT_COMMAND": "approve", "INPUT_NAME": "v2", "INPUT_BY": "Yash", "B311_PUBLISH_DIR": "out"}) == \
            ["approve", "--name", "v2", "--by", "Yash", "--publish", "out"]

    def test_every_command_the_form_offers_exists_and_takes_the_arguments_it_is_given(self):
        from b311.ops import cli
        filled = {"INPUT_RECIPE": "service_curve_daily", "INPUT_MODEL_VERSION": "v1", "INPUT_NAME": "v2", "INPUT_BY": "Yash", "INPUT_REASON": "a reason",
                  "INPUT_SERVICE": "Pothole", "INPUT_BUNDLE_ID": "some-id", "B311_PUBLISH_DIR": "published"}
        for name in hosted.COMMANDS:
            argv = hosted.argv_from_environment(dict(filled, INPUT_COMMAND=name))
            parsed = cli.build_parser().parse_args(argv)          # exits with an error on any argument the command does not take
            assert parsed.command == name
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["status", "--publish", "published"])      # the check above does catch an argument that is not accepted


class TestTheWorkflowFiles:
    """The workflow form and the helper must offer the same commands and fields, or a command is silently unreachable."""

    JOBS = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "jobs.yml"

    def test_the_form_omits_only_training_that_requires_a_development_store(self):
        import re
        text = self.JOBS.read_text(encoding="utf-8")
        options = re.search(r"options: \[([^\]]+)\]", text).group(1)
        assert {name.strip() for name in options.split(",")} == set(hosted.COMMANDS) - {"train-candidate"}
        assert "train-candidate" not in text
        inputs = set(re.findall(r"^      (\w+):\n        description:", text, flags=re.MULTILINE))
        fields = {field for spec in hosted.COMMANDS.values() for field, _, _ in spec}
        assert fields <= inputs, f"the form has no field for {sorted(fields - inputs)}"
        for field in fields:
            assert f"INPUT_{field.upper()}: ${{{{ inputs.{field} }}}}" in text, f"the field {field} is not handed to the job"

    def test_no_form_field_is_pasted_into_a_shell_command(self):
        import re
        text = self.JOBS.read_text(encoding="utf-8")
        for block in re.findall(r"run: \|\n((?:          .*\n|\n)+)", text):
            assert "inputs." not in block, "form fields must reach the job as environment variables, never inside the script text"

    def test_scheduled_jobs_never_commit_and_only_run_from_the_default_branch(self):
        text = self.JOBS.read_text(encoding="utf-8")
        assert "git commit" not in text and "git push" not in text
        assert "if: github.ref == 'refs/heads/main'" in text and 'timezone: "America/New_York"' in text
