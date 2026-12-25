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
import stat
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional

from b311.bundle import sha256_file
from b311.ops.publish import ALLOWED_FILES, FALLBACK, MAX_ARCHIVE_BYTES, POINTER, POINTER_FIELDS, UntrustedBundle, strict_json, unpack, verify_pointer

Reader = Callable[[str, int], bytes]
AUDIT_SECONDS = 6 * 60 * 60
_MODEL_FIELDS = {"model_version", "recipe", "data_cutoff"}
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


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
    if require_private and repository.casefold().endswith("/boston-311-research"):
        raise UntrustedBundle("the research archive is not a publication destination")
    initial = None

    def read(name: str, limit: int) -> bytes:
        nonlocal initial
        try:
            if require_private:
                # Recheck on every use, including after the service has
                # been asleep. A temporary outage is handled by the reader
                # retry loop. Constructing an unused dashboard never calls out.
                if not store.is_private():
                    raise UntrustedBundle("the private publication destination could not be verified")
                if initial is None:
                    initial = store.find()
                if not initial:
                    raise UntrustedBundle("the requested release is missing")
                matches = [r["id"] for r in store.releases() if r.get("tag_name") == release]
                files = [a for a in store.files() if a["name"] == name]
                if matches != [initial["id"]] or len(files) != 1:
                    raise UntrustedBundle("the publication is ambiguous or changed")
            data = store.read(name, limit)
            if require_private and (store.find() != initial or len(data) != files[0]["size"]):
                raise UntrustedBundle("the release or file changed during download")
            return data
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


def _identity(path: Path, *, directory: bool):
    """Use filesystem identity, never a name pattern, to recognize an owned path."""
    info = path.lstat()
    if (not info.st_ino or getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
            or (directory and not stat.S_ISDIR(info.st_mode))
            or (not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1))):
        raise OSError("Cannot establish cache ownership")
    if directory:
        return info.st_dev, info.st_ino
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _Extraction:
    """One private, newly created directory. Its in-memory record dies with the reader."""

    def __init__(self, parent: Path):
        self.pid = os.getpid()
        self.parent = parent.resolve(strict=True)
        self.parent_id = _identity(self.parent, directory=True)
        self.folder = Path(tempfile.mkdtemp(dir=self.parent, prefix="bundle-"))
        self.folder_id = _identity(self.folder, directory=True)
        self.files = {}

    def _owned(self):
        return (self.pid == os.getpid() and self.parent.resolve(strict=True) == self.parent
                and _identity(self.parent, directory=True) == self.parent_id
                and _identity(self.folder, directory=True) == self.folder_id)

    def record(self, manifest, pointer):
        # Called directly after unpack validated this exact set against the
        # signed manifest, before reader or service callbacks regain control.
        hashes = {name: metadata["sha256"] for name, metadata in manifest["files"].items()}
        hashes["manifest.json"] = pointer["manifest_sha256"]
        if (not self._owned() or not hashes.keys() <= ALLOWED_FILES
                or {p.name for p in self.folder.iterdir()} != hashes.keys()):
            raise UntrustedBundle("unexpected cache contents")
        self.files = {name: (_identity(self.folder / name, directory=False), digest) for name, digest in hashes.items()}

    def unchanged(self, *, all_hashes):
        if not self._owned() or {p.name for p in self.folder.iterdir()} != self.files.keys():
            return False
        for name, (identity, digest) in self.files.items():
            path = self.folder / name
            if _identity(path, directory=False) != identity:
                return False
            if (all_hashes or name == "manifest.json") and sha256_file(path) != digest:
                return False
        return True

    def discard(self):
        """Abandon uncertain entries in place. Never walk or recursively remove a cache."""
        try:
            # Validate all members before touching any of them. An extra file,
            # edited member, link, renamed folder or process change vetoes cleanup.
            if not self.unchanged(all_hashes=True):
                return
            for name, (identity, _) in self.files.items():
                path = self.folder / name
                if not self._owned() or _identity(path, directory=False) != identity:
                    return
                path.unlink()
            if self._owned():
                self.folder.rmdir()
        except (OSError, RuntimeError):
            # Cache reclamation must never report a valid activation as failed.
            return


def _download(reader, key, name, pointer, target, *, check_release, extraction=None):
    """Always read the named archive. Recheck the pointer before accepting it."""
    data = reader(pointer["archive"], MAX_ARCHIVE_BYTES)
    unpack(data, pointer, target)
    manifest = strict_json((target / "manifest.json").read_bytes())
    if extraction is not None:
        extraction.record(manifest, pointer)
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
    # The final pointer read can block. Require the same local manifest and
    # files before handing them to load_bundle, which rechecks member hashes.
    if extraction is not None and not extraction.unchanged(all_hashes=False):
        raise UntrustedBundle("the local cache changed during verification")
    return manifest


def _cold_active(expected_bundle_id, env, *, expected=None):
    """Only return metadata from a stable, freshly verified private ACTIVE."""
    if not isinstance(expected_bundle_id, str) or not re.fullmatch(r"[A-Za-z0-9_.+-]{1,150}", expected_bundle_id):
        return None
    env = os.environ if env is None else env
    try:
        repository, release = env["B311_STATE_REPO"], env["B311_BUNDLE_RELEASE"]
        token, key = env["B311_STATE_READ_TOKEN"], env["B311_BUNDLE_KEY"]
        if not all(isinstance(value, str) and value.strip() for value in (repository, release, token, key)):
            return None
        reader = private_release_reader(repository, release, token, require_private=True)
        key = key.encode("utf-8")
        pointer = _pointer(reader, key, POINTER)
        if pointer["bundle_id"] != expected_bundle_id:
            return None
        if expected is not None:
            from b311.ops.publish import pointer_digest
            if pointer_digest(pointer) != pointer_digest(expected):
                return None
        with tempfile.TemporaryDirectory() as scratch:
            manifest = _download(reader, key, POINTER, pointer, Path(scratch), check_release=True)
        return pointer, manifest
    except (Exception, SystemExit):
        return None


def verify_active_release(expected_bundle_id: str, *, env: Optional[Mapping[str, str]] = None) -> bool:
    """Cold archive integrity only. A historical archive can pass without a current source."""
    return _cold_active(expected_bundle_id, env) is not None


def verified_active_source(expected, *, resource_id: str, published_utc, now_utc, env=None):
    """Private current-publication proof or None. Never emit the receipt."""
    from b311.ops import source_evidence
    env = os.environ if env is None else env
    try:
        if any(env.get(k) for k in ("B311_PUBLIC_TOKEN", "B311_STATE_TOKEN", "B311_STORE_KEY")):
            return None
        if type(expected) is not dict or set(expected) != POINTER_FIELDS:
            return None
        verified = _cold_active(expected["bundle_id"], env, expected=expected)
        if verified is None:
            return None
        pointer, manifest = verified
        proof = source_evidence.from_manifest(manifest, pointer["manifest_sha256"], now_utc=now_utc)
        if proof.resource_id != resource_id or proof.published_utc != source_evidence.utc(published_utc):
            return None
        return proof
    except (Exception, SystemExit):
        return None


def _fetch_pointer(reader, key, work_dir, current_id, name, pointer, *, owned=None):
    if pointer["bundle_id"] == current_id:
        with tempfile.TemporaryDirectory() as scratch:
            _download(reader, key, name, pointer, Path(scratch), check_release=True)
        return None
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    extraction = _Extraction(Path(work_dir))
    try:
        _download(reader, key, name, pointer, extraction.folder, check_release=False, extraction=extraction)
        if owned is not None:
            owned[extraction.folder] = extraction
        return extraction.folder
    except Exception:
        extraction.discard()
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
                 on_verified: Optional[Callable[[str, str, Optional[str]], None]] = None,
                 protected_folders: Optional[Callable[[], Iterable[Path]]] = None):
        self.reader, self.key, self.work_dir, self.load, self.current_id = reader, key, Path(work_dir), load, current_id
        self.interval, self.on_error, self.left_by_the_operator = interval_seconds, on_error or (lambda _message: None), left_by_the_operator
        self.retry_seconds = 20.0
        self.on_verified = on_verified
        self.protected_folders = protected_folders
        self._session = None
        self._owned: Dict[Path, _Extraction] = {}
        self._recent = ()
        self._fallback = None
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

    def _fetch(self, current, name, pointer):
        if self.protected_folders is None or pointer["bundle_id"] == current:
            return _fetch_pointer(self.reader, self.key, self.work_dir, current, name, pointer)
        # The configured root may contain unrelated files, older sessions
        # or another worker. Never scan it or adopt anyone else's children.
        if self._session is None:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            root = Path(tempfile.mkdtemp(dir=self.work_dir.resolve(strict=True), prefix="reader-"))
            self._session = (root, os.getpid(), _identity(root, directory=True))
        root, pid, identity = self._session
        if os.getpid() != pid or root.resolve(strict=True) != root or _identity(root, directory=True) != identity:
            raise UntrustedBundle("the reader cache changed")
        return _fetch_pointer(self.reader, self.key, root, current, name, pointer, owned=self._owned)

    def _retire(self, folder, *, rejected=False):
        """Keep both live slots, the last two loads and the most recent fallback.

        A service can promote, roll back and reload between separate polls.
        A missing or inconsistent snapshot cannot authorize eviction.
        """
        if self.protected_folders is None:
            return
        try:
            if not rejected:
                self._recent = (folder, *self._recent[:1])
            protected = {Path(p).resolve(strict=True) for p in self.protected_folders()}
            if rejected:
                candidates = [folder] if folder not in protected and folder in self._owned else []
            elif folder not in protected or self.left_by_the_operator() is not None:
                return
            else:
                keep = protected.union(self._recent, (self._fallback,))
                candidates = [p for p in self._owned if p not in keep]
            for old in candidates:
                self._owned.pop(old).discard()
        except Exception:  # noqa: BLE001 - an uncertain cache is left alone
            return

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
            folder = self._fetch(current, POINTER, pointer)
            if folder is not None:
                if wanted == self.left_by_the_operator():
                    self._retire(folder, rejected=True)
                    return False
                self._load(folder)
                self.last_result["loaded"] += 1
            if self.current_id() != wanted:
                raise UntrustedBundle("the verified publication is not the serving bundle")
            if self.on_verified is not None:
                self.on_verified(wanted, pointer["manifest_sha256"], self.last_result["last_error"])
            self._verified, self._audit_at = pointer, time.monotonic() + AUDIT_SECONDS
            self.last_result.update(last_error=None, on_fallback=None, fallback_error=None)
            if folder is not None:
                self._retire(folder)
            return folder is not None
        except Exception as exc:  # noqa: BLE001 - whatever goes wrong, keep serving what we have
            problem = f"{type(exc).__name__}: {exc}"
        loaded_the_fallback = False
        if self.current_id() is None:
            # Nothing to keep serving. Use the bundle the job published for this case, under the same checks.
            try:
                fallback = _pointer(self.reader, self.key, FALLBACK)
                folder = self._fetch(None, FALLBACK, fallback)
                self._load(folder)
                self._fallback = folder
                self._retire(folder)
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
                self._retire(folder, rejected=True)
            raise

    def start(self) -> None:
        def loop() -> None:
            # With no bundle loaded yet (the first fetch failed), try again soon instead of waiting a whole interval.
            while not self.stop.wait(self.interval if self.current_id() is not None else min(self.interval, self.retry_seconds)):
                self.check()
        self.thread = threading.Thread(target=loop, name="bundle-refresher", daemon=True)
        self.thread.start()
