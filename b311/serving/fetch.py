"""Let the running service pick up a newly published bundle, safely.

The service looks at a pointer file every few minutes. When the pointer
names a bundle it does not have, it downloads the archive, checks the
signature and both hashes, unpacks it into a fresh folder, runs the
release check, and only then starts answering from it. If any step fails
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

import json
import shutil
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from b311.ops.publish import FALLBACK, MAX_ARCHIVE_BYTES, POINTER, UntrustedBundle, unpack, verify_pointer

Reader = Callable[[str, int], bytes]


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


def private_release_reader(repository: str, release: str, token: str, timeout: float = 30.0, opener=None, plain_opener=None, sleep=time.sleep) -> Reader:
    """Read a file attached to a release of a PRIVATE GitHub repository, with a read-only token.

    Used for the monitoring summary, which is kept out of public storage.
    The token is sent to GitHub's API for that repository and nowhere else
    (see b311/github_releases.py).
    """
    from b311.github_releases import NoSuchFile, ReleaseStore, StorageError
    store = ReleaseStore(repository, release, token, timeout=timeout, opener=opener, plain_opener=plain_opener, sleep=sleep, user_agent="b311-service")

    def read(name: str, limit: int) -> bytes:
        try:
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


def fetch_once(reader: Reader, key: bytes, work_dir: Path, current_bundle_id: Optional[str], pointer_name: str = POINTER,
               not_this_one: Optional[str] = None) -> Optional[Path]:
    """Download and verify the bundle a pointer names if it differs from the one in use. Returns its folder, or None.

    ``not_this_one`` is a bundle an operator has just left. The pointer
    goes on naming it until the job publishes again, and fetching it would
    undo what the operator did.
    """
    pointer = json.loads(reader(pointer_name, 64 * 1024).decode("utf-8"))
    verify_pointer(pointer, key)
    if pointer["bundle_id"] in (current_bundle_id, not_this_one):
        return None
    target = Path(work_dir) / pointer["archive"].removesuffix(".tar.gz")
    if target.exists():
        shutil.rmtree(target)
    try:
        return unpack(reader(pointer["archive"], MAX_ARCHIVE_BYTES), pointer, target)
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


class Refresher:
    """Checks for a new bundle on a timer, in its own thread."""

    def __init__(self, reader: Reader, key: bytes, work_dir: Path, load: Callable[[Path], Dict[str, Any]], current_id: Callable[[], Optional[str]],
                 interval_seconds: float = 600.0, on_error: Optional[Callable[[str], None]] = None,
                 left_by_the_operator: Callable[[], Optional[str]] = lambda: None):
        self.reader, self.key, self.work_dir, self.load, self.current_id = reader, key, Path(work_dir), load, current_id
        self.interval, self.on_error, self.left_by_the_operator = interval_seconds, on_error or (lambda _message: None), left_by_the_operator
        self.retry_seconds = 20.0
        self.stop = threading.Event()
        self.thread: Optional[threading.Thread] = None
        # "on_fallback" is None while the service answers from the newest publication, or has no bundle at all.
        # Otherwise it says since when it answers from the fallback, and what was wrong with the newest publication.
        self.last_result: Dict[str, Any] = {"checked": 0, "loaded": 0, "last_error": None, "on_fallback": None, "fallback_error": None}

    def check(self) -> bool:
        """One check. True if a bundle was loaded."""
        self.last_result["checked"] += 1
        try:
            folder = fetch_once(self.reader, self.key, self.work_dir, self.current_id(), not_this_one=self.left_by_the_operator())
            if folder is not None:
                self.load(folder)
                self.last_result["loaded"] += 1
            # Loaded, or already in use: either way the service now answers from what the newest publication names.
            self.last_result.update(last_error=None, on_fallback=None, fallback_error=None)
            return folder is not None
        except Exception as exc:  # noqa: BLE001 - whatever goes wrong, keep serving what we have
            problem = f"{type(exc).__name__}: {exc}"
        loaded_the_fallback = False
        if self.current_id() is None:
            # Nothing to keep serving. Use the bundle the job published for this case, under the same checks.
            try:
                self.load(fetch_once(self.reader, self.key, self.work_dir, None, pointer_name=FALLBACK))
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

    def start(self) -> None:
        def loop() -> None:
            # With no bundle loaded yet (the first fetch failed), try again soon instead of waiting a whole interval.
            while not self.stop.wait(self.interval if self.current_id() is not None else min(self.interval, self.retry_seconds)):
                self.check()
        self.thread = threading.Thread(target=loop, name="bundle-refresher", daemon=True)
        self.thread.start()
