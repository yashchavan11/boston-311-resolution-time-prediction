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
from deploy.resident.protocol import SERVICES, VERSION, accept, checked_vocabulary, compact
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


def catalog():
    by_scene = {row[0]: row[1] for row in ARTWORK.values()}
    by_scene["sign"] = SIGN
    accept(len(by_scene) == len(SCENES) == 24 and set(ARTWORK) == set(FILING))
    examples = {name: dict(name=title, state=state, description=hint, icon=by_scene[name])
                for name, (title, state, hint) in EXAMPLES.items()}
    rules = {name: getattr(language, name).pattern.removeprefix("(?i)") for name in
             ("STOP", "ADMIN", "HINT", "STREET", "EMAIL", "IDENT", "PRIVATE", "NUMBER", "MEDIA_WORDS")}
    checked_vocabulary(WORDS)
    return dict(version=VERSION, services=SERVICES, vocabulary=WORDS, works=sorted(language.PUBLIC_WORKS), patterns=rules,
                artwork=ARTWORK, examples=examples)


def read(source):
    path = ROOT / source
    accept(path.resolve() == path and path.is_file() and path.stat().st_nlink == 1)
    return path.read_bytes()


def build():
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
        "catalog.js": b"const residentConfig=" + compact(catalog()) + b";\n",
        "scenes.js": b"window.residentScenes=Object.freeze(" + compact(artwork) +
                     b");window.dispatchEvent(new Event('scenes-ready'));\n",
    }
    accept(result.keys() == MEDIA.keys())
    for name, raw in result.items():
        accept(0 < len(raw) < (2100000 if name == "scenes.js" else 150000))
        accept(not re.search(rb"(?i)private key|[a-z]:[/\\]users|[A-Za-z_0-9.]+@[A-Za-z_0-9]+[.][a-z]+", raw))
    return result


def write(directory: Path):
    files = build()
    accept(directory.resolve() == directory and not directory.exists() and not directory.is_relative_to(ROOT))
    directory.mkdir(mode=0o700)
    for name, data in files.items():
        with (directory / name).open("xb") as dest:
            dest.write(data)
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


if __name__ == "__main__":
    accept(len(sys.argv) == 2 and sys.flags.isolated and sys.dont_write_bytecode)
    print(json.dumps(write(Path(sys.argv[1]).absolute()), sort_keys=True))
