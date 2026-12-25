"""Evidence shared by the build verifier and the resident service.

This identifies the reviewed program and policy files. It cannot prove the
host, its configuration, a separately served page or continuous availability.
"""
from functools import lru_cache
import hashlib
from pathlib import Path

INTERFACE = "filing-1"
FILES = (
    "bundle.py", "clock.py", "config.py", "features.py", "models.py", "recipes.py", "target.py",
    "open_screens.py", "release_floor.json", "ops/publish.py", "ops/source_evidence.py", "serving/app.py",
    "serving/identity.py", "serving/deployment.py", "serving/display.py", "serving/display_checks.json", "serving/filing.py",
    "serving/fetch.py", "serving/lookup.py", "serving/predictor.py", "serving/public.py",
    "serving/static/app.js", "serving/static/config.js", "serving/static/core.js", "serving/static/index.html",
    "serving/static/ops.html", "serving/static/ops.js",
    "serving/static/methodology.html", "serving/static/methodology.js", "serving/static/styles.css",
)


def source_digest(package: Path) -> str:
    result = hashlib.sha256(INTERFACE.encode("ascii"))
    for relative in FILES:
        path = package / relative
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(package.resolve()):
            raise ValueError("Missing or untrusted serving source")
        content = path.read_bytes().replace(b"\r\n", b"\n")
        result.update(relative.encode("ascii") + b"\0" + hashlib.sha256(content).digest())
    return result.hexdigest()


@lru_cache(maxsize=1)
def serving_digest() -> str:
    return source_digest(Path(__file__).resolve().parents[1])


def data_origin(bundle) -> str:
    meta = bundle.manifest.get("provenance") or {}
    return "example" if (meta.get("invented_resident_preview") is True or meta.get("example_history") is True) else "city"


def identity(bundle) -> dict:
    return {"resident_interface": INTERFACE, "serving_sha256": serving_digest(),
            "manifest_sha256": bundle.manifest_sha256, "data_origin": data_origin(bundle)}
