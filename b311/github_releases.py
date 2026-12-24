"""Files attached to one release of one GitHub repository, through GitHub's API.

Two parts of the project keep files this way:

* the scheduled jobs keep their state, the monitoring summary and their own
  output on a release of a PRIVATE repository, written with a token that
  can reach that one repository and nothing else;
* the same jobs attach the signed model bundle to a release of the public
  repository, which is where the web service fetches it.

The standard library is all this needs. Three rules are built in:

1. The token is sent to GitHub's API host and to GitHub's upload host, for
   this repository only. GitHub answers a download with a redirect to a
   signed address on another host. That address is fetched without the
   token.
2. A file is never replaced in place when losing it would matter. The
   caller writes a new name and removes old names afterwards, so a failed
   upload leaves the earlier file as it was.
3. Nothing raised from here carries the token.

GitHub's listings can lag a few seconds behind a change: a release that was
just created, or a file that was just uploaded, may not be listed yet. Seen
on 23 December 2026, when a release created by one call was missing from
the listing made right after it. So this object remembers what it created,
uploaded and removed itself, and after creating a release it waits until
the listing shows it, because later steps will look for it there.
"""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"
API_VERSION = "2026-03-10"            # GitHub answers 410 Gone for a version it has retired; see _call
REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
RELEASE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,150}$")
CHUNK = 1024 * 1024


class StorageError(RuntimeError):
    """The storage answered in a way that stops the job."""


class NotReachable(StorageError):
    """The repository cannot be read: a wrong name, or a token that is missing, expired or not allowed."""


class NoSuchFile(StorageError, FileNotFoundError):
    """The release has no complete file of that name."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):          # stop here, so the next request can be made without the token
        return None


class ReleaseStore:
    """The files of one release. ``draft=True`` keeps a release this object creates unpublished (used by rehearsals)."""

    def __init__(self, repository: str, release: str, token: str, *, draft: bool = False, timeout: float = 60.0, opener=None, plain_opener=None,
                 sleep: Callable[[float], None] = time.sleep, user_agent: str = "b311"):
        if not REPOSITORY.match(repository or ""):
            raise ValueError("the repository must be written as owner/name")
        if not RELEASE.match(release or ""):
            raise ValueError("the release name may hold letters, digits, dots, dashes and underscores only")
        if not (token or "").strip():
            raise ValueError("a token is needed")
        self.repository, self.release, self.draft, self.timeout = repository, release, draft, timeout
        self._token = token.strip()
        self._with_token = opener or urllib.request.build_opener(_NoRedirect)
        self._without_token = plain_opener or urllib.request.build_opener()
        self._sleep, self._agent = sleep, user_agent
        self._use_version = True
        self._known: Optional[Dict[str, Any]] = None       # the release, once this object has found or created it
        self._mine: Dict[int, Dict[str, Any]] = {}         # files uploaded by this object, which a listing may not show yet
        self._gone: set = set()                            # files removed by this object, which a listing may still show
        self.listing_lag_seconds: Optional[float] = None   # how long a new release took to appear in the listing

    def __repr__(self) -> str:                             # never show the token
        return f"ReleaseStore({self.repository!r}, {self.release!r})"

    # -- one request ------------------------------------------------------------
    def _ours(self, url: str) -> bool:
        lowered = url.lower()
        return any(lowered.startswith(f"{host}/repos/{self.repository.lower()}/") or lowered == f"{host}/repos/{self.repository.lower()}" for host in (API, UPLOADS))

    def _call(self, method: str, url: str, *, accept: str = "application/vnd.github+json", data: Any = None, headers: Optional[Dict[str, str]] = None,
              tries: int = 3, stream_to=None, limit: Optional[int] = None) -> Tuple[int, bytes, Dict[str, str]]:
        """One call to GitHub with the token. Returns (status, body, headers). 3xx, 4xx and 5xx are returned, not raised."""
        if not self._ours(url):
            raise StorageError("refusing to send the token anywhere but this repository on GitHub's API")
        attempt, last = 0, None
        while attempt < tries:
            send = {"Authorization": f"Bearer {self._token}", "Accept": accept, "User-Agent": self._agent, **(headers or {})}
            if self._use_version:
                send["X-GitHub-Api-Version"] = API_VERSION
            body = data() if callable(data) else data
            if stream_to is not None:                      # a second try starts the file again
                stream_to.seek(0); stream_to.truncate()
            try:
                request = urllib.request.Request(url, data=body, headers=send, method=method)
                try:
                    with self._with_token.open(request, timeout=self.timeout) as response:
                        status, answer_headers = getattr(response, "status", 200), dict(response.headers or {})
                        content = _drain(response, stream_to, limit)
                except urllib.error.HTTPError as answer:
                    status, answer_headers = answer.code, dict(answer.headers or {})
                    try:
                        content = answer.read(1024 * 1024) if answer.fp is not None else b""
                    except Exception:  # noqa: BLE001 - an unreadable error body is still an error status
                        content = b""
                finally:
                    if hasattr(body, "close"):
                        body.close()
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as problem:
                last, attempt = problem, attempt + 1
                if attempt < tries:
                    self._sleep(2.0 * attempt)
                continue
            if status == 410 and self._use_version:
                self._use_version = False                  # this API version was retired: ask again without naming one
                continue
            if status in (500, 502, 503, 504) and attempt + 1 < tries:
                attempt += 1
                self._sleep(2.0 * attempt)
                continue
            return status, content, {k.lower(): v for k, v in answer_headers.items()}
        raise StorageError(f"GitHub could not be reached ({type(last).__name__ if last else 'no answer'}) for {method} {_shown(url)}")

    def _fail(self, what: str, status: int, body: bytes) -> StorageError:
        said = ""
        try:
            answer = json.loads(body.decode("utf-8"))
            said = str(answer.get("message", ""))[:160]
            details = ["/".join(str(e.get(k)) for k in ("field", "code", "message") if e.get(k)) for e in (answer.get("errors") or []) if isinstance(e, dict)]
            if details:                                    # which field GitHub objected to. Field names and codes, never values
                said += ": " + "; ".join(details[:3])[:200]
        except Exception:  # noqa: BLE001
            pass
        if status in (401, 403, 404):
            return NotReachable(f"{what}: GitHub answered {status}{' (' + said + ')' if said else ''}. The repository cannot be reached with this token. "
                                "Check the repository name, and that the token has not expired and is allowed to use Contents there.")
        return StorageError(f"{what}: GitHub answered {status}{' (' + said + ')' if said else ''}")

    def is_private(self) -> bool:
        """Does GitHub say that this repository is private? Anything but a clear yes counts as no."""
        status, body, _ = self._call("GET", f"{API}/repos/{self.repository}")
        if status in (401, 403, 404):
            raise self._fail("checking repository privacy", status, b"")
        try:
            info = json.loads(body.decode("utf-8"))
            return (status == 200 and info.get("private") is True
                    and info.get("full_name", "").casefold() == self.repository.casefold())
        except (ValueError, AttributeError):
            return False

    # -- the release --------------------------------------------------------------
    def releases(self) -> List[Dict[str, Any]]:
        """Every release the token can list, newest first as GitHub gives them."""
        found: List[Dict[str, Any]] = []
        for page in range(1, 6):
            status, body, _ = self._call("GET", f"{API}/repos/{self.repository}/releases?per_page=100&page={page}")
            if status != 200:
                raise self._fail("listing the releases", status, body)
            batch = json.loads(body.decode("utf-8"))
            found.extend(batch)
            if len(batch) < 100:
                break
        return found

    def find(self, patience: float = 0.0) -> Optional[Dict[str, Any]]:
        """The release, or None. Found by listing, which also finds a release that was never published.

        ``patience`` is how long to keep looking, for a release that should be there but may not be listed yet.
        """
        if self._known is not None:
            return self._known
        waited = 0.0
        while True:
            for release in self.releases():
                if release.get("tag_name") == self.release:
                    self._known = release
                    return release
            if waited >= patience:
                return None
            self._sleep(2.0); waited += 2.0

    def ensure(self, title: str, notes: str) -> Dict[str, Any]:
        """The release, created if it is not there."""
        found = self.find()
        if found is not None:
            return found
        wanted: Dict[str, Any] = {"tag_name": self.release, "name": title, "body": notes, "draft": self.draft, "prerelease": False}
        if not self.draft:
            wanted["make_latest"] = "false"                # a data release must never be shown as the repository's latest release
        payload = json.dumps(wanted).encode("utf-8")
        status, body, _ = self._call("POST", f"{API}/repos/{self.repository}/releases", data=payload, headers={"Content-Type": "application/json"}, tries=1)
        if status == 422:
            # A release with this name exists after all: the listing had not caught up with it. Look again, with patience.
            found = self.find(patience=30.0)
            if found is not None:
                return found
        if status != 201:
            raise self._fail("creating the release", status, body)
        created = json.loads(body.decode("utf-8"))
        # Later steps, and later runs, find the release by listing. Wait until the listing shows it, so that none of them
        # takes it for missing and creates a second one.
        waited = 0.0
        while True:
            if any(release.get("id") == created.get("id") for release in self.releases()):
                self._known, self.listing_lag_seconds = created, waited
                return created
            if waited >= 60.0:
                self._call("DELETE", f"{API}/repos/{self.repository}/releases/{int(created['id'])}")   # nothing is left that cannot be found again
                raise StorageError("a release was created but the listing still did not show it after 60 seconds, so it was removed again")
            self._sleep(2.0); waited += 2.0

    def delete_release(self) -> bool:
        """Remove the release and every file on it. Used by rehearsals to leave nothing behind."""
        found = self.find()
        if found is None:
            return False
        self.delete_release_by_id(int(found["id"]))
        return True

    def delete_release_by_id(self, release_id: int) -> None:
        status, body, _ = self._call("DELETE", f"{API}/repos/{self.repository}/releases/{int(release_id)}")
        if status not in (204, 404):
            raise self._fail("deleting the release", status, body)
        if self._known is not None and self._known.get("id") == release_id:
            self._known, self._mine, self._gone = None, {}, set()

    # -- its files ----------------------------------------------------------------
    def _all(self, release: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        release = release if release is not None else self.find()
        if release is None:
            return []
        found: List[Dict[str, Any]] = []
        for page in range(1, 11):
            status, body, _ = self._call("GET", f"{API}/repos/{self.repository}/releases/{int(release['id'])}/assets?per_page=100&page={page}")
            if status == 404 and page == 1 and release is self._known:
                # The release this object remembered is gone. A process that lives for days (the web service) must notice
                # when a release was deleted and made again under the same name, so it forgets and looks once more.
                self._known, self._mine, self._gone = None, {}, set()
                return self._all()
            if status != 200:
                raise self._fail("listing the files", status, body)
            batch = json.loads(body.decode("utf-8"))
            found.extend(batch)
            if len(batch) < 100:
                break
        # What this object did itself is true whether or not the listing has caught up with it.
        listed = {int(asset["id"]): asset for asset in found}
        for asset_id, asset in self._mine.items():
            listed.setdefault(asset_id, asset)
        return [asset for asset_id, asset in listed.items() if asset_id not in self._gone]

    def files(self) -> List[Dict[str, Any]]:
        """Complete files only. The id lets a writer replace just the asset it inspected."""
        return [{"name": a["name"], "id": int(a["id"]), "size": int(a.get("size") or 0),
                 "created_at": a.get("created_at") or ""} for a in self._all() if a.get("state") == "uploaded"]

    def names(self) -> List[str]:
        return sorted(f["name"] for f in self.files())

    def _asset(self, name: str) -> Dict[str, Any]:
        for asset in self._all():
            if asset.get("name") == name and asset.get("state") == "uploaded":
                return asset
        raise NoSuchFile(f"{name} is not on the release {self.release!r}")

    def download(self, name: str, target: Path, limit: int) -> int:
        """Write one file to ``target``. Refuses a file larger than ``limit`` or shorter than GitHub says it is."""
        asset = self._asset(name)
        size = int(asset.get("size") or 0)
        if size > limit:
            raise StorageError(f"{name} is larger than allowed")
        url = str(asset.get("url") or "")
        if not url.lower().startswith(f"{API}/repos/{self.repository.lower()}/releases/assets/"):
            raise StorageError("the release lists a file outside the repository")
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as handle:
            status, _, headers = self._call("GET", url, accept="application/octet-stream", stream_to=handle, limit=limit)
        if status in (301, 302, 303, 307, 308):
            location = headers.get("location", "")
            if not location.startswith("https://"):
                raise StorageError("GitHub redirected the download to an address that is not https")
            written = self._fetch_plain(location, target, limit)
        elif status == 200:
            written = target.stat().st_size
        else:
            target.unlink(missing_ok=True)
            raise self._fail(f"downloading {name}", status, b"")
        if written != size:
            target.unlink(missing_ok=True)
            raise StorageError(f"{name} arrived as {written} bytes where GitHub lists {size}")
        return written

    def _fetch_plain(self, location: str, target: Path, limit: int) -> int:
        last: Optional[BaseException] = None
        for attempt in range(3):
            try:
                with open(target, "wb") as handle:
                    with self._without_token.open(urllib.request.Request(location, headers={"User-Agent": self._agent}), timeout=self.timeout) as response:
                        _drain(response, handle, limit)
                return target.stat().st_size
            except StorageError:
                raise
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as problem:
                last = problem
                self._sleep(2.0 * (attempt + 1))
        raise StorageError(f"the download did not finish ({type(last).__name__})")

    def read(self, name: str, limit: int, work_dir: Optional[Path] = None) -> bytes:
        """One small file, as bytes."""
        import tempfile
        with tempfile.TemporaryDirectory(dir=work_dir) as folder:
            target = Path(folder) / "file"
            self.download(name, target, limit)
            return target.read_bytes()

    def upload(self, name: str, source: Union[Path, bytes], *, replace: bool = False, title: Optional[str] = None,
               notes: str = "", replace_id: Optional[int] = None) -> Dict[str, Any]:
        """Attach one file. With ``replace`` an existing file of that name is removed first; without it, it is an error.

        The release is created only when a ``title`` for it is given.
        """
        if not FILE_NAME.match(name):
            raise ValueError(f"{name!r} is not a plain file name")
        release = self.ensure(title, notes) if title else self.find()
        if release is None:
            raise StorageError(f"the release {self.release!r} does not exist")
        base = str(release.get("upload_url") or "").split("{", 1)[0]
        if not base.lower().startswith(f"{UPLOADS}/repos/{self.repository.lower()}/releases/"):
            raise StorageError("the release names an upload address outside the repository")
        size = len(source) if isinstance(source, (bytes, bytearray)) else Path(source).stat().st_size
        existing = [a for a in self._all(release) if a.get("name") == name]
        complete = [a for a in existing if a.get("state") == "uploaded"]
        if replace_id is not None and (not replace or [int(a["id"]) for a in complete] != [replace_id]):
            raise StorageError("the asset changed during publication, so it was left in place")
        if complete and not replace:
            raise StorageError(f"{name} is already on the release and was not to be replaced")
        if any(a.get("state") not in ("uploaded", "starter") for a in existing):
            raise StorageError("the release has a file with unknown upload status")
        for asset in existing:                              # a complete one being replaced, or a stub left by a failed upload
            self._delete_asset(asset)
        problem = "no attempt was made"
        for attempt in range(3):
            body = (lambda: bytes(source)) if isinstance(source, (bytes, bytearray)) else (lambda: open(source, "rb"))
            try:
                status, answer, _ = self._call("POST", f"{base}?name={urllib.parse.quote(name)}", data=body, tries=1,
                                               headers={"Content-Type": "application/octet-stream", "Content-Length": str(size)})
            except StorageError as failed:
                status, answer, problem = 0, b"", str(failed)
            if status == 201:
                asset = json.loads(answer.decode("utf-8"))
                if asset.get("state") == "uploaded" and int(asset.get("size") or -1) == size:
                    self._mine[int(asset["id"])] = asset
                    return {"name": name, "size": size, "created_at": asset.get("created_at") or ""}
                problem = "GitHub stored a file of a different size"
            elif status in (401, 403, 404):
                raise self._fail(f"uploading {name}", status, answer)
            elif status == 422:
                # GitHub says a file of this name is there, though the listing did not show one.
                raise StorageError(f"{name} is already on the release and was not to be replaced")
            elif status:
                problem = str(self._fail(f"uploading {name}", status, answer))
            for leftover in [a for a in self._all(release) if a.get("name") == name]:
                # A response can be lost after GitHub accepted the complete upload.
                # Never delete a complete asset to retry a POST with an unknown outcome.
                if leftover.get("state") != "starter" or int(leftover.get("size") or 0):
                    raise StorageError("upload outcome uncertain, leaving stored file for the next verification")
                self._delete_asset(leftover)
            self._sleep(3.0 * (attempt + 1))
        raise StorageError(f"{name} could not be uploaded: {problem}")

    def _delete_asset(self, asset: Dict[str, Any]) -> None:
        status, body, _ = self._call("DELETE", f"{API}/repos/{self.repository}/releases/assets/{int(asset['id'])}")
        if status not in (204, 404):
            raise self._fail(f"removing {asset.get('name')}", status, body)
        self._gone.add(int(asset["id"]))
        self._mine.pop(int(asset["id"]), None)

    def delete(self, name: str) -> bool:
        removed = False
        for asset in self._all():
            if asset.get("name") == name:
                self._delete_asset(asset); removed = True
        return removed


def _drain(response, stream_to, limit: Optional[int]) -> bytes:
    """Read an answer: into ``stream_to`` in pieces if given, otherwise into memory. Stops with an error past ``limit``."""
    if stream_to is None:
        data = response.read((limit + 1) if limit is not None else 64 * 1024 * 1024)
        if limit is not None and len(data) > limit:
            raise StorageError("the answer is larger than allowed")
        return data
    total = 0
    while True:
        piece = response.read(CHUNK)
        if not piece:
            return b""
        total += len(piece)
        if limit is not None and total > limit:
            raise StorageError("the file is larger than allowed")
        stream_to.write(piece)


def _shown(url: str) -> str:
    return url.split("?", 1)[0]
