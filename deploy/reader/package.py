"""Offline, deterministic build of the example reader. No model or cloud operations."""
from __future__ import annotations

import io
from pathlib import Path
import stat
import zipfile

from deploy.guide import image


FILES = ("deploy/reader/gateway.py", "deploy/reader/start.py") + tuple("deploy/guide/web/" + f for f in image.WEB)
DISTRIBUTIONS = {"uvicorn", "h11", "click"}


def server_members(wheels: Path, lock: Path):
    allowed = {name: key for key, name in image.lock_keys(lock).items() if name in DISTRIBUTIONS}
    image.require(set(allowed) == DISTRIBUTIONS and wheels.resolve() == wheels and wheels.is_dir())
    for name in sorted(allowed):
        candidates = list(wheels.glob(name + "-*.whl"))
        image.require(len(candidates) == 1 and image.file_sha(candidates[0]) == allowed[name])
        with zipfile.ZipFile(candidates[0]) as archive:
            for member in archive.infolist():
                path = image.checked_path(member.filename)
                image.require(not stat.S_ISLNK(member.external_attr >> 16))
                image.require(path.parts[0] == name or
                              (path.parts[0].startswith(name + "-") and path.parts[0].endswith(".dist-info")))
                if member.is_dir() or path.suffix == ".pyc" or "__pycache__" in path.parts:
                    continue
                image.require(member.file_size < 2000000)
                yield "opt/guide/python/" + str(path), archive.open(member), member.file_size


def reader_members(root: Path, approved: dict):
    image.require(root.resolve() == root and set(approved) == set(FILES))
    pins = {}
    for filename in FILES:
        dest = filename.removeprefix("deploy/reader/").removeprefix("deploy/guide/")
        if dest.startswith("web/"):
            pins[dest[4:]] = approved[filename]
        yield from image.named_members([("opt/guide/" + dest, root / filename, approved[filename])])
    image.require(set(pins) == set(image.WEB))
    content = image.raw_json(pins)
    yield "opt/guide/web-pins.json", io.BytesIO(content), len(content)


def build(base: Path, wheels: Path, root: Path, new: Path, approved: dict):
    image.require(new.resolve() == new and new.is_dir() and not list(new.iterdir()))
    layers = []
    for key, members in (("libraries", server_members(wheels, root / "deploy/guide/linux.lock")),
                         ("reader", reader_members(root, approved))):
        path = new / (key + ".tar.gz")
        names = []

        def checked():
            for name, stream, size in members:
                names.append(name)
                yield name, stream, size

        digest, count = image.layer(checked(), path)
        image.require(count == len(names) and path.stat().st_size <= 2000000)
        layers.append((path, digest, names))
    return image.assemble_reader(base, new / "image", layers)
