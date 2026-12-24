"""A stand-in for the parts of GitHub's release API that the project uses, kept in memory.

It behaves the way GitHub's documentation describes: a release is found by
listing, a file is uploaded to a second host, a download is answered with
a redirect to a signed address on a third host, a file name can be used
once, and a failed upload can leave an empty stub behind. It also records
which host saw the token, which is the point of several tests.
"""

import io
import json
import re
import urllib.error
import urllib.parse

API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"
CDN = "https://release-assets.example-cdn.test"


class Answer(io.BytesIO):
    def __init__(self, data=b"", status=200, headers=None):
        super().__init__(data)
        self.status, self.headers = status, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def refuse(url, status, message="", headers=None):
    return urllib.error.HTTPError(url, status, message, headers or {}, io.BytesIO(json.dumps({"message": message}).encode()))


class FakeGitHub:
    def __init__(self, repository="someone/state", token="token-for-tests", redirect=True):
        self.repository, self.token, self.redirect = repository, token, redirect
        self.releases = {}              # id -> {"id", "tag_name", "name", "draft", "assets": {asset id -> asset}}
        self.content = {}               # asset id -> bytes
        self.calls = []                 # (host, method, path, saw the token)
        self.cdn_calls = []             # (url, authorization header)
        self.read_only = False          # a token that may read but not write
        self.sees_drafts = True
        self.private = False            # what GitHub says about the repository
        self.failing_uploads = 0        # the next N uploads fail and leave an empty stub
        self.network_down = 0           # the next N calls fail at the network
        self.retired_versions = set()   # API versions answered with 410 Gone
        self.listing_lag = 0            # a new release is missing from this many listings after it was created
        self.file_lag = 0               # a new file is missing from this many listings of files after it was uploaded
        self.versions_seen = []
        self._next = 100
        self._clock = 0
        self.cdn = _Cdn(self)

    # -- helpers for tests ------------------------------------------------------
    def new_release(self, tag, draft=False, hidden_for=0):
        self._next += 1
        self.releases[self._next] = {"id": self._next, "tag_name": tag, "name": tag, "draft": draft, "assets": {}, "hidden_for": hidden_for}
        return self._next

    def put(self, tag, name, data, state="uploaded"):
        release = next(r for r in self.releases.values() if r["tag_name"] == tag)
        self._next += 1; self._clock += 1
        release["assets"][self._next] = {"id": self._next, "name": name, "size": len(data), "state": state,
                                         "created_at": f"2027-01-01T00:{self._clock // 60:02d}:{self._clock % 60:02d}Z", "hidden_for": 0}
        self.content[self._next] = bytes(data)
        return self._next

    def names(self, tag):
        release = next((r for r in self.releases.values() if r["tag_name"] == tag), None)
        return sorted(a["name"] for a in release["assets"].values()) if release else []

    def data(self, tag, name):
        release = next(r for r in self.releases.values() if r["tag_name"] == tag)
        return self.content[next(a["id"] for a in release["assets"].values() if a["name"] == name)]

    def hosts_that_saw_the_token(self):
        return sorted({host for host, _, _, saw in self.calls if saw})

    # -- the API ----------------------------------------------------------------
    def _asset_json(self, asset):
        return {**{k: v for k, v in asset.items() if k != "hidden_for"}, "url": f"{API}/repos/{self.repository}/releases/assets/{asset['id']}"}

    def _release_json(self, release):
        return {"id": release["id"], "tag_name": release["tag_name"], "name": release["name"], "draft": release["draft"],
                "upload_url": f"{UPLOADS}/repos/{self.repository}/releases/{release['id']}/assets{{?name,label}}",
                "assets": [self._asset_json(a) for a in release["assets"].values() if a["hidden_for"] <= 0]}

    def open(self, request, timeout=None):
        url = request.full_url
        parts = urllib.parse.urlsplit(url)
        host, path, query = f"{parts.scheme}://{parts.netloc}", parts.path, urllib.parse.parse_qs(parts.query)
        authorization = request.get_header("Authorization")
        self.calls.append((host, request.get_method(), path, authorization is not None))
        self.versions_seen.append(request.get_header("X-github-api-version"))
        if self.network_down > 0:
            self.network_down -= 1
            raise urllib.error.URLError("the network is down")
        if request.get_header("X-github-api-version") in self.retired_versions:
            raise refuse(url, 410, "This API version is no longer supported")
        if authorization != f"Bearer {self.token}":
            raise refuse(url, 401, "Bad credentials")
        prefix = f"/repos/{self.repository}".lower()
        if path.lower() == prefix and request.get_method() == "GET":
            return Answer(json.dumps({"full_name": self.repository, "private": self.private}).encode())
        if not path.lower().startswith(prefix + "/"):
            raise refuse(url, 404, "Not Found")
        rest, method = path[len(prefix):], request.get_method()
        writes = method in ("POST", "DELETE", "PATCH")
        if writes and self.read_only:
            raise refuse(url, 403, "Resource not accessible by personal access token")

        if host == UPLOADS:
            match = re.fullmatch(r"/releases/(\d+)/assets", rest)
            if not match or method != "POST" or int(match.group(1)) not in self.releases:
                raise refuse(url, 404, "Not Found")
            release, name = self.releases[int(match.group(1))], query["name"][0]
            body = request.data.read() if hasattr(request.data, "read") else bytes(request.data or b"")
            if int(request.get_header("Content-length")) != len(body):
                raise refuse(url, 400, "Content-Length does not match the body")
            if any(a["name"] == name for a in release["assets"].values()):
                raise refuse(url, 422, "Validation Failed: already_exists")
            if self.failing_uploads > 0:
                self.failing_uploads -= 1
                self._next += 1
                release["assets"][self._next] = {"id": self._next, "name": name, "size": 0, "state": "starter", "created_at": "2027-01-01T00:00:00Z", "hidden_for": 0}
                raise refuse(url, 502, "Bad Gateway")
            asset_id = self.put(release["tag_name"], name, body)
            release["assets"][asset_id]["hidden_for"] = self.file_lag
            return Answer(json.dumps(self._asset_json(release["assets"][asset_id])).encode(), 201)

        if host != API:
            raise refuse(url, 404, "Not Found")
        if rest == "/releases" and method == "GET":
            page = int(query.get("page", ["1"])[0])
            visible = [r for r in self.releases.values() if (self.sees_drafts or not r["draft"]) and r["hidden_for"] <= 0]
            for release in self.releases.values():           # the listing catches up a little with every call
                release["hidden_for"] -= 1
            return Answer(json.dumps([self._release_json(r) for r in visible[(page - 1) * 100:page * 100]]).encode())
        if rest == "/releases" and method == "POST":
            wanted = json.loads(request.data.decode("utf-8"))
            if any(r["tag_name"] == wanted["tag_name"] and not r["draft"] for r in self.releases.values()) and not wanted.get("draft"):
                raise urllib.error.HTTPError(url, 422, "Unprocessable", {}, io.BytesIO(json.dumps(
                    {"message": "Validation Failed", "errors": [{"resource": "Release", "code": "already_exists", "field": "tag_name"}]}).encode()))
            self.last_created = wanted
            release_id = self.new_release(wanted["tag_name"], draft=bool(wanted.get("draft")), hidden_for=self.listing_lag)
            return Answer(json.dumps(self._release_json(self.releases[release_id])).encode(), 201)
        match = re.fullmatch(r"/releases/(\d+)", rest)
        if match and method == "DELETE":
            release = self.releases.pop(int(match.group(1)), None)
            if release is None:
                raise refuse(url, 404, "Not Found")
            return Answer(b"", 204)
        match = re.fullmatch(r"/releases/(\d+)/assets", rest)
        if match and method == "GET":
            release = self.releases.get(int(match.group(1)))
            if release is None:
                raise refuse(url, 404, "Not Found")
            page = int(query.get("page", ["1"])[0])
            assets = [a for a in release["assets"].values() if a["hidden_for"] <= 0][(page - 1) * 100:page * 100]
            for asset in release["assets"].values():
                asset["hidden_for"] -= 1
            return Answer(json.dumps([self._asset_json(a) for a in assets]).encode())
        match = re.fullmatch(r"/releases/assets/(\d+)", rest)
        if match:
            asset_id = int(match.group(1))
            owner = next((r for r in self.releases.values() if asset_id in r["assets"]), None)
            if owner is None:
                raise refuse(url, 404, "Not Found")
            if method == "DELETE":
                del owner["assets"][asset_id]; self.content.pop(asset_id, None)
                return Answer(b"", 204)
            if method == "GET" and request.get_header("Accept") == "application/octet-stream":
                if self.redirect:
                    raise refuse(url, 302, "Found", {"Location": f"{CDN}/signed/{asset_id}"})
                return Answer(self.content[asset_id])
        raise refuse(url, 404, "Not Found")


class _Cdn:
    """The host a download is redirected to. It must never be shown the token."""

    def __init__(self, github):
        self.github = github
        self.truncate = False

    def open(self, request, timeout=None):
        self.github.cdn_calls.append((request.full_url, request.get_header("Authorization")))
        data = self.github.content[int(request.full_url.rsplit("/", 1)[1])]
        return Answer(data[:-1] if self.truncate else data)
