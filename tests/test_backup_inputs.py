"""The backup of the evaluation inputs and the matching salt, tried on invented files with an invented passphrase.

Needs bash and gpg. Where either is missing the tests are skipped: the script is for the operator's own shell.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "backup_inputs.sh"


def _usable() -> bool:
    if not (shutil.which("bash") and SCRIPT.exists()):
        return False
    try:
        return subprocess.run(["bash", "-c", "gpg --version && tar --version && sha256sum --version"], capture_output=True, timeout=60).returncode == 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _usable(), reason="bash with gpg, tar and sha256sum is needed")
SALT = "invented-salt-" + "0123456789abcdef" * 3


def posix(path: Path) -> str:
    """A path as the bash on this machine wants it (Git Bash reads C:/..., and so does every other bash for its own paths)."""
    return str(path).replace("\\", "/")


def run(*arguments, passphrase="an invented passphrase"):
    env = {**os.environ, "B311_TEST_PASSPHRASE": passphrase}
    done = subprocess.run(["bash", posix(SCRIPT), *arguments], capture_output=True, text=True, env=env, timeout=300)
    return done.returncode, done.stdout + done.stderr


@pytest.fixture()
def project(tmp_path):
    root = tmp_path / "project"
    (root / "data" / "snapshots" / "runs" / "invented").mkdir(parents=True)
    (root / "data" / "snapshots" / "blobs").mkdir(parents=True)
    (root / "data" / "ops").mkdir(parents=True)
    (root / "data" / "snapshots" / "runs" / "invented" / "manifest.json").write_text('{"invented": true}', encoding="utf-8")
    (root / "data" / "snapshots" / "blobs" / "aaaa.csv").write_text("case_id,service\n" + "\n".join(f"INVENTED-{i},x" for i in range(5000)), encoding="utf-8")
    (root / "data" / "snapshots" / "blobs" / "a file with spaces.csv").write_text("x\n1\n", encoding="utf-8")
    (root / "data" / "ops" / "match_salt").write_text(SALT, encoding="utf-8")
    return root


def made(project, tmp_path):
    code, said = run("make", posix(project), posix(tmp_path / "out"))
    assert code == 0, said
    return next((tmp_path / "out").glob("*.tar.gz.gpg")), next((tmp_path / "out").glob("*.contents.txt")), said


def test_the_archive_opens_and_everything_in_it_matches(project, tmp_path):
    archive, contents, said = made(project, tmp_path)
    assert "Packing 4 files" in said
    code, said = run("check", posix(project), posix(archive))
    assert code == 0 and "All 4 files match the list, and the salt is the one in the project folder." in said


def test_nothing_about_the_salt_is_written_outside_the_archive(project, tmp_path):
    archive, contents, said = made(project, tmp_path)
    listing = contents.read_text(encoding="utf-8")
    assert SALT not in listing and SALT not in said and SALT.encode() not in archive.read_bytes()
    assert listing.strip().splitlines()[-1] == f"data/ops/match_salt  {len(SALT)} bytes (listed by size only)"
    assert b"INVENTED-17" not in archive.read_bytes()                                   # encrypted, not merely packed


def test_a_wrong_passphrase_a_damaged_file_and_a_changed_salt_are_each_caught(project, tmp_path):
    archive, contents, _ = made(project, tmp_path)
    code, said = run("check", posix(project), posix(archive), passphrase="another passphrase")
    assert code == 1 and "did not open" in said
    cut = tmp_path / "out" / "cut.tar.gz.gpg"
    cut.write_bytes(archive.read_bytes()[: len(archive.read_bytes()) // 2])
    shutil.copyfile(contents, tmp_path / "out" / "cut.contents.txt")
    code, said = run("check", posix(project), posix(cut))
    assert code == 1 and "did not open" in said
    (project / "data" / "ops" / "match_salt").write_text("another salt", encoding="utf-8")
    code, said = run("check", posix(project), posix(archive))
    assert code == 1 and "The salt in the archive is not the one in the project folder." in said


def test_an_archive_of_the_same_day_is_never_replaced(project, tmp_path):
    archive, _, _ = made(project, tmp_path)
    before = archive.read_bytes()
    code, said = run("make", posix(project), posix(tmp_path / "out"))
    assert code == 1 and "left alone" in said and archive.read_bytes() == before


def test_a_folder_that_is_not_the_project_is_refused(tmp_path):
    code, said = run("make", posix(tmp_path), posix(tmp_path / "out"))
    assert code == 2 and "does not hold" in said
