"""Build the same seven client files for Cloud Run and the short Hosting URL.

No network calls, case inputs, model files or people-specific content. Scene
selection uses a fixed download so it never initiates a type-specific request.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from b311.resident_lab import language
from deploy.resident.artwork import ARTWORK
from deploy.resident.app import MEDIA
from deploy.resident.protocol import (
    RESIDENT_VERSION, NEIGHBORHOODS, SERVICES, VERSION, accept, checked_vocabulary, compact,
)
from deploy.resident.worker import WORDS
from deploy.reader.filing import SERVICES as FILING
from scripts.check_project import SCENES


EXAMPLES = {
    "road": ("Pothole", "Filed 30 min ago", "Deep hole in the road along a crossing."),
    "street": ("Streetlight out", "Open for 12 hours", "A single street lamp went dark by a crosswalk."),
    "bin": ("Missed trash pickup", "Just reported", "A trash bin was missed during the pickup."),
    "park": ("Park upkeep", "Closed", "A park bench has a broken slat."),
    "tree": ("Fallen branch", "Transferred", "A fallen branch blocks the path."),
    "sidewalk": ("Broken sidewalk", "Reopened", "A section of the sidewalk is raised."),
    "rubbish": ("Litter", "Open for hours", "Litter and broken glass on a sidewalk."),
    "prune": ("Tree pruning", "Over a month", "Branches hang low over the sidewalk."),
    "sign": ("Damaged light", "Unclear status", "A light fixture is damaged."),
    "overflow": ("Overflowing bin", "First few minutes", "A public trash bin is overflowing."),
}
SIGN = "M3 22h15M5 22l5-10-2-3 7-6h4m-5 4h6l-1-4M18 11v3m0 3v1"


def catalog(*, v2=False, areas=False, area_services=None):
    by_scene = {row[0]: row[1] for row in ARTWORK.values()}
    by_scene["sign"] = SIGN
    accept(len(by_scene) == len(SCENES) == 24 and set(ARTWORK) == set(FILING))
    examples = {name: dict(name=title, state=state, description=hint, icon=by_scene[name])
                for name, (title, state, hint) in EXAMPLES.items()}
    rules = {name: getattr(language, name).pattern.removeprefix("(?i)") for name in
             ("STOP", "ADMIN", "HINT", "STREET", "EMAIL", "IDENT", "PRIVATE", "NUMBER", "MEDIA_WORDS")}
    checked_vocabulary(WORDS)
    accept(type(v2) is bool and type(areas) is bool and (v2 or not areas))
    config = dict(version=VERSION, services=SERVICES, vocabulary=WORDS, works=sorted(language.PUBLIC_WORKS),
                  patterns=rules, artwork=ARTWORK, examples=examples)
    if area_services is None:
        area_services = ()
    accept(type(area_services) is tuple and bool(area_services) == areas)
    accept(all(type(i) is int and 0 <= i < len(SERVICES) for i in area_services))
    accept(area_services == tuple(sorted(set(area_services))))
    if v2:
        config["v2"] = dict(version=RESIDENT_VERSION, areas=NEIGHBORHOODS if areas else (), services=area_services)
    return config


def read(source):
    path = ROOT / source
    accept(path.resolve() == path and path.is_file() and path.stat().st_nlink == 1)
    return path.read_bytes()


def build(*, v2=False, areas=False, area_services=None):
    artwork = {}
    for filename, digest in SCENES.items():
        raw = read(filename)
        name = Path(filename).stem
        accept(hashlib.sha256(raw).hexdigest() == digest and name not in artwork)
        artwork[name] = base64.b64encode(raw).decode("ascii")
    accept(set(artwork) == {"sign"} | {row[0] for row in ARTWORK.values()})
    result = {
        "beta.js": read("b311/serving/static/beta.js"),
        "resident.css": read("deploy/guide/web/guide.css") + b"\n" + read("deploy/resident/web/resident.css"),
        "index.html": read("deploy/resident/web/index.html"),
        "lookup.js": read("deploy/resident/lookup.js"),
        "app.js": read("deploy/resident/web/app.js"),
        "catalog.js": b"const residentConfig=" + compact(catalog(v2=v2, areas=areas, area_services=area_services)) + b";\n",
        "scenes.js": b"window.residentScenes=Object.freeze(" + compact(artwork) +
                     b");window.dispatchEvent(new Event('scenes-ready'));\n",
    }
    if v2:
        html = result["index.html"].decode("utf8")
        for label, change in (
            ("For open reports filed 5–59 minutes ago.", "For eligible open reports up to 30 days old."),
            ("Available for open reports filed 5–59 minutes ago.", "Choose an open report and its filing time first."),
            ("For open reports 5–59 minutes old,", "For eligible open reports up to 30 days old,"),
            ("For recent reports, you can choose the neighborhood of the issue.",
             "During the first hour, you can choose the neighborhood of the issue."),
            ("In the first hour, the model estimates closure within a week of filing for reports still open at five minutes.",
             "During the first hour, the estimate covers one day or one week from filing."),
        ):
            accept(html.count(label) == 1)
            html = html.replace(label, change)
        result["index.html"] = html.encode("utf8")
    accept(result.keys() == MEDIA.keys())
    for name, raw in result.items():
        accept(0 < len(raw) < (2100000 if name == "scenes.js" else 150000))
        accept(not re.search(rb"(?i)private key|[a-z]:[/\\]users|[A-Za-z_0-9.]+@[A-Za-z_0-9]+[.][a-z]+", raw))
    return result


def write(directory: Path, *, v2=False, areas=False, area_services=None):
    files = build(v2=v2, areas=areas, area_services=area_services)
    accept(directory.resolve() == directory and not directory.exists() and not directory.is_relative_to(ROOT))
    directory.mkdir(mode=0o700)
    for name, data in files.items():
        with (directory / name).open("xb") as dest:
            dest.write(data)
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


if __name__ == "__main__":
    accept(len(sys.argv) == 2 and sys.flags.isolated and sys.dont_write_bytecode)
    print(json.dumps(write(Path(sys.argv[1]).absolute()), sort_keys=True))
