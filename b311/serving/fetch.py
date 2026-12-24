"""Let the running service pick up a newly published bundle, safely.

The service checks the signed pointer every few minutes. A change, a
failed check or a periodic audit triggers a fresh download. It verifies
the archive and manifest, unpacks the bundle into a fresh folder and
runs the release check before activation. If any step fails
the service keeps answering from the bundle it had, and remembers the
error for the operator.

A service that has just started has no bundle to keep. If it cannot use
the newest publication then, it looks at a second pointer, the fallback,
which the scheduled job publishes for exactly this case, and applies the
same checks to it. It goes on looking at the newest publication and moves
to it as soon as that can be used. A service that already answers never
moves to the fallback: what it has is at least as new.

Downloading a bundle is the only network call the service ever makes.
Answering a request never waits for it.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from b311.ops.publish import FALLBACK, MAX_ARCHIVE_BYTES, POINTER, POINTER_FIELDS, UntrustedBundle, strict_json, unpack, verify_pointer

Reader = Callable[[str, int], bytes]
AUDIT_SECONDS = 6 * 60 * 60
_MODEL_FIELDS = {"model_version", "recipe", "data_cutoff"}


def http_reader(base_url: str, timeout: float = 30.0) -> Reader:
    base = base_url.rstrip("/")
    if not base.startswith("https://"):
        raise ValueError("bundles are only fetched over https")

    def read(name: str, limit: int) -> bytes:
        request = urllib.request.Request(f"{base}/{name}", headers={"User-Agent": "b311-service", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https only, address set by the operator
            data = response.read(limit + 1)
        if len(data) > limit:
            raise UntrustedBundle(f"{name} is larger than allowed")
        return data
    return read


def private_release_reader(repository: str, release: str, token: str, timeout: float = 30.0, opener=None, plain_opener=None, sleep=time.sleep,
                           *, require_private: bool = False) -> Reader:
    """Read a file attached to a release of a PRIVATE GitHub repository, with a read-only token.

    Used for the monitoring summary, which is kept out of public storage.
    The token is sent to GitHub's API for that repository and nowhere else
    (see b311/github_releases.py).
    """
    from b311.github_releases import NoSuchFile, ReleaseStore, StorageError
    store = ReleaseStore(repository, release, token, timeout=timeout, opener=opener, plain_opener=plain_opener, sleep=sleep, user_agent="b311-service")
    if require_private:
        if repository.casefold().endswith("/boston-311-research") or not store.is_private():
            raise UntrustedBundle("the private publication destination could not be verified")
        initial = store.find()
        if not initial:
            raise UntrustedBundle("the requested release is missing")

    def read(name: str, limit: int) -> bytes:
        try:
            if require_private:
                matches = [r["id"] for r in store.releases() if r.get("tag_name") == release]
                files = [a for a in store.files() if a["name"] == name]
                if matches != [initial["id"]] or len(files) != 1:
                    raise UntrustedBundle("the publication is ambiguous or changed")
            return store.read(name, limit)
        except NoSuchFile as missing:
            raise FileNotFoundError(str(missing)) from None
        except StorageError as refused:
            raise UntrustedBundle(str(refused)) from None
    return read


def folder_reader(folder: Path) -> Reader:
    def read(name: str, limit: int) -> bytes:
        data = (Path(folder) / name).read_bytes()
        if len(data) > limit:
            raise UntrustedBundle(f"{name} is larger than allowed")
        return data
    return read


def _pointer(reader: Reader, key: bytes, name: str) -> dict:
    if name not in (POINTER, FALLBACK):
        raise UntrustedBundle("unknown pointer")
    raw = reader(name, 64 * 1024)
    if len(raw) > 64 * 1024:
        raise UntrustedBundle("oversized pointer")
    try:
        pointer = strict_json(raw)
    except (ValueError, RecursionError):
        raise UntrustedBundle("invalid pointer JSON") from None
    if not isinstance(pointer, dict) or set(pointer) not in (POINTER_FIELDS, POINTER_FIELDS - _MODEL_FIELDS):
        raise UntrustedBundle("invalid pointer fields")
    verify_pointer(pointer, key)
    # The historical archive name predates the hash suffix. Only those
    # two names belong to this signed identity. Neither is a cache path.
    stem = "bundle-" + pointer["bundle_id"].replace("+", "_")
    if (not re.fullmatch(r"[A-Za-z0-9_.-]+", stem)
            or pointer["archive"] not in (f"{stem}.tar.gz", f"{stem}-{pointer['archive_sha256'][:12]}.tar.gz")
            or (set(pointer) != POINTER_FIELDS and pointer["archive"] != f"{stem}.tar.gz")
            or type(pointer["archive_bytes"]) is not int or not 0 < pointer["archive_bytes"] <= MAX_ARCHIVE_BYTES):
        raise UntrustedBundle("the archive metadata disagrees with the pointer")
    return pointer


def _download(reader, key, name, pointer, target, *, check_release):
    """Always read the named archive. Recheck the pointer before accepting it."""
    data = reader(pointer["archive"], MAX_ARCHIVE_BYTES)
    unpack(data, pointer, target)
    manifest = strict_json((target / "manifest.json").read_bytes())
    if (len(data) != pointer["archive_bytes"]
            or any(pointer[field] != manifest[field] for field in _MODEL_FIELDS if field in pointer)):
        raise UntrustedBundle("the archive metadata disagrees with its contents")
    if check_release:
        # A new load runs these checks while constructing its predictor.
        # An unchanged ID or a standalone proof must run them here instead.
        from b311.bundle import load_bundle
        from b311.serving.predictor import Predictor, release_check
        release_check(Predictor(load_bundle(target, pointer["manifest_sha256"])))
    if _pointer(reader, key, name) != pointer:
        raise UntrustedBundle("the publication changed during verification")


def verify_active_release(expected_bundle_id: str, *, env: Optional[Mapping[str, str]] = None) -> bool:
    """Private job proof. Use only the service's read-only reader and verifier.

    No fallback, local cache, service process or uploader credential can
    satisfy this check. The caller gets only the outcome, never diagnostics.
    """
    if not isinstance(expected_bundle_id, str) or not re.fullmatch(r"[A-Za-z0-9_.+-]{1,150}", expected_bundle_id):
        return False
    env = os.environ if env is None else env
    try:
        repository, release = env["B311_STATE_REPO"], env["B311_BUNDLE_RELEASE"]
        token, key = env["B311_STATE_READ_TOKEN"], env["B311_BUNDLE_KEY"]
        if not all(isinstance(value, str) and value.strip() for value in (repository, release, token, key)):
            return False
        reader = private_release_reader(repository, release, token, require_private=True)
        key = key.encode("utf-8")
        pointer = _pointer(reader, key, POINTER)
        if pointer["bundle_id"] != expected_bundle_id:
            return False
        with tempfile.TemporaryDirectory() as scratch:
            _download(reader, key, POINTER, pointer, Path(scratch), check_release=True)
        return True
    except (Exception, SystemExit):
        return False


def _fetch_pointer(reader, key, work_dir, current_id, name, pointer):
    if pointer["bundle_id"] == current_id:
        with tempfile.TemporaryDirectory() as scratch:
            _download(reader, key, name, pointer, Path(scratch), check_release=True)
        return None
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(dir=work_dir, prefix="bundle-"))
    try:
        _download(reader, key, name, pointer, target, check_release=False)
        return target
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


def fetch_once(reader: Reader, key: bytes, work_dir: Path, current_bundle_id: Optional[str], pointer_name: str = POINTER,
               not_this_one: Optional[str] = None) -> Optional[Path]:
    """Verify the publication. Return the folder only when a load is needed.

    A bundle an operator just left stays blocked until publication changes.
    """
    pointer = _pointer(reader, key, pointer_name)
    if pointer["bundle_id"] == not_this_one:
        return None
    return _fetch_pointer(reader, key, work_dir, current_bundle_id, pointer_name, pointer)


class Refresher:
    """Checks for a new bundle on a timer, in its own thread."""

    def __init__(self, reader: Reader, key: bytes, work_dir: Path, load: Callable[[Path], Dict[str, Any]], current_id: Callable[[], Optional[str]],
                 interval_seconds: float = 600.0, on_error: Optional[Callable[[str], None]] = None,
                 left_by_the_operator: Callable[[], Optional[str]] = lambda: None,
                 on_verified: Optional[Callable[[str, str, Optional[str]], None]] = None):
        self.reader, self.key, self.work_dir, self.load, self.current_id = reader, key, Path(work_dir), load, current_id
        self.interval, self.on_error, self.left_by_the_operator = interval_seconds, on_error or (lambda _message: None), left_by_the_operator
        self.retry_seconds = 20.0
        self.on_verified = on_verified
        self._verified = None
        self._audit_at = 0.0
        self._checking = threading.Lock()
        self.stop = threading.Event()
        self.thread: Optional[threading.Thread] = None
        # "on_fallback" is None while the service answers from the newest publication, or has no bundle at all.
        # Otherwise it says since when it answers from the fallback, and what was wrong with the newest publication.
        self.last_result: Dict[str, Any] = {"checked": 0, "loaded": 0, "last_error": None, "on_fallback": None, "fallback_error": None}

    def check(self) -> bool:
        """Explicit checks read the archive. Only healthy timer polls may reuse a recent proof."""
        with self._checking:
            return self._check(background=threading.current_thread() is self.thread)

    def _check(self, *, background: bool) -> bool:
        self.last_result["checked"] += 1
        try:
            pointer = _pointer(self.reader, self.key, POINTER)
            wanted, current = pointer["bundle_id"], self.current_id()
            if wanted == self.left_by_the_operator():
                return False  # the operator's hold is not evidence of recovery
            if (background and current == wanted and self._verified == pointer and time.monotonic() < self._audit_at
                    and self.last_result["last_error"] is None and self.last_result["on_fallback"] is None
                    and self.left_by_the_operator() is None):
                return False
            folder = _fetch_pointer(self.reader, self.key, self.work_dir, current, POINTER, pointer)
            if folder is not None:
                if wanted == self.left_by_the_operator():
                    shutil.rmtree(folder, ignore_errors=True)
                    return False
                self._load(folder)
                self.last_result["loaded"] += 1
            if self.current_id() != wanted:
                raise UntrustedBundle("the verified publication is not the serving bundle")
            if self.on_verified is not None:
                self.on_verified(wanted, pointer["manifest_sha256"], self.last_result["last_error"])
            self._verified, self._audit_at = pointer, time.monotonic() + AUDIT_SECONDS
            self.last_result.update(last_error=None, on_fallback=None, fallback_error=None)
            return folder is not None
        except Exception as exc:  # noqa: BLE001 - whatever goes wrong, keep serving what we have
            problem = f"{type(exc).__name__}: {exc}"
        loaded_the_fallback = False
        if self.current_id() is None:
            # Nothing to keep serving. Use the bundle the job published for this case, under the same checks.
            try:
                self._load(fetch_once(self.reader, self.key, self.work_dir, None, pointer_name=FALLBACK))
                self.last_result["loaded"] += 1
                self.last_result.update(on_fallback={"since_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "the_newest_publication_failed_with": problem},
                                        fallback_error=None)
                loaded_the_fallback = True
            except Exception as exc:  # noqa: BLE001 - no fallback either: the service stays without a bundle and tries again soon
                self.last_result["fallback_error"] = f"{type(exc).__name__}: {exc}"
        # The reason stays on record while it lasts, also when the fallback is answering: the newest publication is still unusable.
        self.last_result["last_error"] = problem
        self.on_error(problem)
        return loaded_the_fallback

    def _load(self, folder):
        before = self.current_id()
        try:
            self.load(folder)
        except Exception:
            if self.current_id() == before:
                shutil.rmtree(folder, ignore_errors=True)
            raise

    def start(self) -> None:
        def loop() -> None:
            # With no bundle loaded yet (the first fetch failed), try again soon instead of waiting a whole interval.
            while not self.stop.wait(self.interval if self.current_id() is not None else min(self.interval, self.retry_seconds)):
                self.check()
        self.thread = threading.Thread(target=loop, name="bundle-refresher", daemon=True)
        self.thread.start()
