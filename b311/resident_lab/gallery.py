"""The illustrated reader is a fixed, reviewed set of files. No path comes from a visitor."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .ensemble import check


ART = {
    "art/bin.png": "123c9574d47edbbb782bb1936c3baa6d41d3c8059d2421b449df70c4217c0d55",
    "art/graffiti.png": "287394c025e45aea455938885ccb986ad86b47fba386803e4e479cc271ab8ebc",
    "art/overflow.png": "310c5bf22abbc9c3b2ebe3e8bcac911d7cdeb672155d1e97e47763020d6f3375",
    "art/park.png": "334c5ca9dd7cd2978af93335c8432301dfb5155d1a40cbd474f8fe8a9784245c",
    "art/prune.png": "feb64e90ee84baf6174209409cdfdd542e4dcf0f9e6f000beab5436daf83f407",
    "art/road.png": "e472ab11f21d29c8baee785c24ae8e73db1140e05f72ede48cfe5f386809196f",
    "art/rubbish.png": "00e67c43efeaa0e7782875fcd83f9dbfcdf162d3a6f2343f4df93c8e0ea010fd",
    "art/sidewalk.png": "0ac831ebfcacf933e0c9cfbd0c994ee9a2c18518d4181603837ce28bb3d29cb1",
    "art/sign.png": "62ef64a079feb524cb6a0447ef841769174ffb9fa32ce6413838d21c77b71dab",
    "art/street.png": "02df3b798cf14dd08a65bfa329d29f048ff258cd587207b2110f8ed53e12d84d",
    "art/tree.png": "106e24fb0eb39f07d735717325cc4bd15e7dbe7397317f1759983c33a10a2475",
}
MEDIA = {
    "index.html": b"text/html; charset=utf-8",
    "guide.js": b"text/javascript; charset=utf-8",
    "guide.css": b"text/css; charset=utf-8",
    **{key: b"image/png" for key in ART},
}
POLICY = (
    b"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
    b"connect-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'; frame-ancestors 'none'"
)


def assets(folder: Path):
    check(folder.resolve() == folder and folder.is_dir() and not folder.is_symlink())
    check({p.relative_to(folder).as_posix() for p in folder.rglob("*")} == set(MEDIA) | {"art"})
    check((folder / "art").resolve() == folder / "art")
    result = {}
    for name, mime in MEDIA.items():
        p = folder / name
        check(p.is_file() and p.resolve() == p and not p.is_symlink() and p.stat().st_nlink == 1)
        check(0 < p.stat().st_size < 150000)
        raw = p.read_bytes()
        if name in ART:
            check(hashlib.sha256(raw).hexdigest() == ART[name])
        else:
            raw.decode("utf8")
        result["/" if name == "index.html" else "/" + name] = (mime, raw)
    return result
