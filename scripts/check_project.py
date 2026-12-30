"""Offline checks for this distribution. Verify links, input boundaries and review pins."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "b311/mappings/channel.csv": "d7375ac4567ca08bb3563ebf2365cfd5f561bf2b17fb85e3e26514fa5413191e",
    "b311/mappings/neighborhood.csv": "38ef90b68e993bbf55fd317ae50576fe7232ce9dbdb178c2fd210de95de62545",
    "b311/mappings/service_legacy_to_new.csv": "a15fbff46a361d583284c0b39109685357b744029309d81d12884c0864a21a68",
    # These modules were checked for historical small cells in prose as well as behavior.
    "b311/asof.py": "985e9fee767185d4fb05d9d8755cc6a3c042af1723b0814b9829d0a169dde9f5",
    "b311/target.py": "ba51dc6b6d97cc5dcc3688741b06ff6b2c487c5268c48d7a960da94dc8f9d461",
    "b311/release_floor.json": "178c034dc0fcc1489627a5380298bc627e24320bf1fc435df17c3a3d1f723d05",
    "b311/serving/display_checks.json": "f17a34411a4d4c63e2e732f7bf2696e0536e10b5689faf6fd9ad1ee40028df5c",
    "b311/open_method.py": "23c1d9a15e25927bdb507fed4f5b034e684fbe1f07e6e4b05ec81babe3bea37d",
    "b311/open_screens.py": "7be9e1dd64f6c5c80bb8c9fcb747bf7671f629da569da7e083fb5dec4d8c1efb",
    "benchmarks/invented.json": "b9e91b1138c647d8179fe6a9a276aa1e7f5eab0b4b17a3d0c04c52c36f9a0273",
    # Bind the redacted module notes as well as the code they describe.
    "b311/clock.py": "a6df69139b062d83a6cbb2b5b6d7cc2438c768c68fb7150bcd6e4abc02370db7",
    "b311/config.py": "b71fda3b3ca63f147cd54de2c417b65bbbec3e9c9ab3907a4160559873473047",
    "b311/serving/remaining.py": "60cfa2ed0be54f4bd35a03c4846033757097cdf525a518a681b2f43526b18663",
    "b311/serving/open_contract.py": "a17ff7b2ec8f189c098734179f1052315c04ab0f0c80dbf9b7d33587ca799bfd",
    "b311/serving/display.py": "ac5810db267800f8400d860b531677b41d72b96359dee0511cebd952503f5c9a",
    # Admit only these metadata files. Generated measurements stay outside Git.
    "benchmarks/training_signals/.gitattributes": "a79691a93b46e49ce460c26ef22afcc03d6eca1e63bf2edbc20e96159510f6c9",
    "benchmarks/training_signals/.gitignore": "a007414e35f099d279fef1a527209e4aedcd65995e64673dd6af7ea467de07ec",
    "benchmarks/training_signals/ContentResearch/DESIGN.sha256": "14cc22799c0362d2e38ebcffdc16617735ffcc3b104d88f3eb5ca3e19499c244",
    "benchmarks/training_signals/TransferStudy/DESIGN.sha256": "b4b91c45e4a5c9babb487339fb6fb355c79d3f18058c8b5ae05c1f9611604682",
    "benchmarks/training_signals/ChannelPrototype/DESIGN.sha256": "0ea2d58311471c15392d33228f442023f3acf06e36d36722272f3af951df1dbf",
}
TOP = {"README.md", ".dockerignore", ".gitattributes", ".gitignore", "Dockerfile", ".github/workflows/ci.yml"}
TABLES = {"b311/mappings/" + name + ".csv" for name in ("channel", "neighborhood", "service_legacy_to_new")}
# The older filing container excludes this entire package. The isolated
# example worker includes a reviewed subset and never includes a City client.
# List exact file names so a local artifact cannot silently join the distribution.
COMPANION = {"b311/resident_lab/" + name for name in (
    "__init__.py", "answers.py", "conditional.py", "deadlines.py", "ensemble.py", "http_site.py",
    "inputs.py", "installed.py", "panel.html", "predict.py", "resident.css", "resident.js",
    "service.py", "sources.py", "domain.py", "examples.py", "language.py",
    "encoder.py", "array_bert.py", "portable.py", "trial.py", "gallery.py",
    "adjustment.py", "mini.py", "mini_forecast.py",
)}
SCENES = {
    "deploy/resident/art/animal.png": "164149cb5e3a71fda13d54bcdf94b3c4470d821d17676084ba0c47c9f4808e21",
    "deploy/resident/art/blocked.png": "63ed7914c088da14be20c80f0bd620e0c68b64f823ab0988c0117444e8562f4d",
    "deploy/resident/art/debris.png": "552594dc184a6171b9fdbf891577864719ffa8b6db2feb636718b6772d1d7ef0",
    "deploy/resident/art/dog.png": "145505d9894bbc0c9385ceb8d5dab3e35e29a277cfd6e05991a8ed98d768d735",
    "deploy/resident/art/dumping.png": "154162fbf296398368bb3aca5c86699de7c075bc68a6297926b60a9c26d34319",
    "deploy/resident/art/early.png": "8b1cdbdd2399d36e74764e7fadd6e44ff6bd8d5d1337d8b64c7da47cc676f33d",
    "deploy/resident/art/needle.png": "c2aca117ca75dc46655e648b9ad0924e0958abcf93ea6a93132b970ef6c19c77",
    "deploy/resident/art/parking.png": "00993aa1717065b3cb565a57f26ac64294fcc5b4af78ca9d8bc151254c0b655a",
    "deploy/resident/art/skyline.png": "71fca466b9fa31828ec119c9cae922ae9de2b6bb1ea9fd8c493cd76dc6d8b923",
    "deploy/resident/art/sticker.png": "dcbc1343450eb70551671b852a7e7e17a1ae6d8011f6fa417e0c7d8e26d55c2c",
    "deploy/resident/art/storage.png": "3784601977bac39408734d15ece32138c0e0f34231399f6f99832c417079770c",
    "deploy/resident/art/utility.png": "f6facf8a76b163f3ca0a605ba7b5ba83b068ae6248d5b60ddda5e1405dd8d496",
    "deploy/resident/art/wildlife.png": "f8107731abd5d09772cd27227d2484dc6e0a12ae17cce1ad340e7cb85392211d",
    "deploy/guide/web/art/bin.png": "123c9574d47edbbb782bb1936c3baa6d41d3c8059d2421b449df70c4217c0d55",
    "deploy/guide/web/art/graffiti.png": "287394c025e45aea455938885ccb986ad86b47fba386803e4e479cc271ab8ebc",
    "deploy/guide/web/art/overflow.png": "310c5bf22abbc9c3b2ebe3e8bcac911d7cdeb672155d1e97e47763020d6f3375",
    "deploy/guide/web/art/park.png": "334c5ca9dd7cd2978af93335c8432301dfb5155d1a40cbd474f8fe8a9784245c",
    "deploy/guide/web/art/prune.png": "feb64e90ee84baf6174209409cdfdd542e4dcf0f9e6f000beab5436daf83f407",
    "deploy/guide/web/art/road.png": "e472ab11f21d29c8baee785c24ae8e73db1140e05f72ede48cfe5f386809196f",
    "deploy/guide/web/art/rubbish.png": "00e67c43efeaa0e7782875fcd83f9dbfcdf162d3a6f2343f4df93c8e0ea010fd",
    "deploy/guide/web/art/sidewalk.png": "0ac831ebfcacf933e0c9cfbd0c994ee9a2c18518d4181603837ce28bb3d29cb1",
    "deploy/guide/web/art/sign.png": "62ef64a079feb524cb6a0447ef841769174ffb9fa32ce6413838d21c77b71dab",
    "deploy/guide/web/art/street.png": "02df3b798cf14dd08a65bfa329d29f048ff258cd587207b2110f8ed53e12d84d",
    "deploy/guide/web/art/tree.png": "106e24fb0eb39f07d735717325cc4bd15e7dbe7397317f1759983c33a10a2475",
}
TEXT = {".md", ".py", ".js", ".cjs", ".css", ".html", ".sh", ".svg"}
BLOCKED = re.compile(
    r"(?i)(?:-----BEGIN (?:EC |RSA |OPENSSH )?PRIVATE KEY|github_pat_[a-z0-9_]{30,}|gh[pousr]_[a-z0-9_]{28,}"
    r"|(?:^|\b)BCS-[0-9]{6,}\b|[a-z]:[\\/]users[\\/]|https?://[^/\s]+@|https?://hc-ping\.com/)"
)


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def index_entries(listing):
    """Pin each reviewed path to a regular stage-zero blob."""
    entries = {}
    for line in listing.decode("utf-8").rstrip("\0").split("\0"):
        meta, name = line.split("\t", 1)
        mode, oid, stage = meta.split()
        require(mode == "100644" and stage == "0" and name not in entries,
                "Only unambiguous, non-executable source files are distributed")
        require(re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", oid), "Invalid blob identifier")
        approve_path(name)
        entries[name] = oid
    return entries


def inventory():
    if (ROOT / ".git").exists():
        listing = subprocess.run(["git", "--no-optional-locks", "--no-replace-objects",
                                  "ls-files", "--stage", "-z"], cwd=ROOT, check=True,
                                 capture_output=True, timeout=30).stdout
        return index_entries(listing)
    # An extracted source distribution must also account for hidden, ignored
    # and top-level names. Check the ZIP itself separately before extraction.
    entries = {}
    directories = set()
    stack = [ROOT]
    while stack:
        parent = stack.pop()
        for member in parent.iterdir():
            name = member.relative_to(ROOT).as_posix()
            require(not member.is_symlink() and member.resolve() == member, "Unexpected link")
            if member.is_dir():
                require(name.split("/")[0] in {"b311", "tests", "benchmarks", "deploy", "docs",
                                               "scripts", "requirements", ".github"}, "Unexpected directory")
                directories.add(name)
                stack.append(member)
            else:
                require(member.is_file(), "Unexpected special file")
                approve_path(name)
                entries[name] = None
    expected = {str(p) for name in entries for p in PurePosixPath(name).parents if str(p) != "."}
    require(directories == expected, "Unexpected directory in the export")
    return entries


def verify_blob(raw, oid):
    """Use Git's own object representation only to compare the staged and on-disk versions."""
    if oid is not None:
        data = b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw
        value = hashlib.new("sha1" if len(oid) == 40 else "sha256", data, usedforsecurity=False)
        require(value.hexdigest() == oid, "Worktree bytes differ from the index. Review both versions.")


def approve_path(path):
    name = PurePosixPath(path)
    require(len(name.parts) and not name.is_absolute() and ".." not in name.parts
            and path == name.as_posix() and "\\" not in path, "Invalid source path")
    if path in TOP or path in TABLES or path in PINS or path in SCENES or path in {
            "requirements/dev.txt", "requirements/serving.txt", "deploy/guide/linux.lock"}:
        return
    require(name.parts[0] in {"b311", "tests", "docs", "scripts", "deploy", "benchmarks"}
            and name.suffix in TEXT and all(re.fullmatch("[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", p) for p in name.parts),
            "Unexpected source file or raw data. Review the file list privately.")


def heading_ids(text):
    """The linked headings in this distribution use plain, unique labels."""
    titles = re.findall(r"^#{1,6} +(.+)$", text, flags=re.MULTILINE)
    return {re.sub(r"[^\w -]", "", title.strip().lower()).replace(" ", "-") for title in titles}


def check_local_link(source, target, paths):
    require(not target.netloc and not target.query, "Unexpected local link")
    resolved = (source.parent / target.path).resolve() if target.path else source
    require(resolved.is_relative_to(ROOT), "Link outside the project")
    rel = resolved.relative_to(ROOT).as_posix()
    require(rel in paths or any(item.startswith(rel + "/") for item in paths), "Broken documentation link")
    if target.fragment:
        require(rel in paths and resolved.suffix == ".md" and not resolved.is_symlink(), "Invalid heading target")
        require(target.fragment in heading_ids(resolved.read_text(encoding="utf-8")), "Broken heading link")


def check():
    entries = inventory()
    paths = set(entries)
    reviewed = {}
    require(TOP.union(PINS, TABLES, SCENES) <= paths, "Required sources missing")
    require({p for p in paths if p.startswith(("deploy/guide/web/", "deploy/resident/art/"))} ==
            set(SCENES) | {"deploy/guide/web/" + x for x in ("guide.css", "guide.js", "index.html")},
            "Unexpected trial assets")
    require(len({p.casefold() for p in paths}) == len(paths), "Ambiguous paths")
    require({p.relative_to(ROOT).as_posix() for p in (ROOT / "b311/serving/static").rglob("*")}
            == {name for name in paths if name.startswith("b311/serving/static/")},
            "Unexpected browser file or directory. Keep local output separate.")
    context = [line for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
               if line and not line.startswith("#")]
    require({path for path in paths if path.startswith("b311/resident_lab/")} == COMPANION,
            "Unexpected private companion source")
    exact = {path for path in paths if path.startswith(("b311/", "requirements/"))
             and not path.startswith("b311/serving/static/beta.") and path not in COMPANION}
    exact.update({"benchmarks/service/invented_release.py", "tests/__init__.py", "tests/synthetic.py",
                  "tests/worlds.py", "deploy/container_example.py"})
    require(context[:1] == ["**"] and len(context) == len(exact) + 1
            and set(context[1:]) == {"!" + path for path in exact}, "Check the exact container inventory")
    links = 0
    for path in sorted(paths):
        approve_path(path)
        f = ROOT / path
        require(f.is_file() and f.resolve() == f and not f.is_symlink() and f.stat().st_size < 512000,
                "Unverified file or unexpected size")
        data = f.read_bytes()
        require(len(data) < 512000, "Source grew during review")
        verify_blob(data, entries[path])
        reviewed[path] = data
        if path in SCENES:
            require(hashlib.sha256(data).hexdigest() == SCENES[path],
                    "Unreviewed illustration or metadata")
            continue
        raw = data.replace(b"\r\n", b"\n")
        text = raw.decode("utf-8")
        require("\x00" not in text and not BLOCKED.search(text), "Review private source boundaries")
        if path in PINS:
            require(hashlib.sha256(raw).hexdigest() == PINS[path], "Review the changed distribution fingerprint")
        if path in TABLES:
            keys = next(csv.reader(text.lstrip("\ufeff").splitlines()))
            require(not set(keys).intersection({"case_id", "case_key", "description", "address", "open_date"}),
                    "Unexpected mapping fields")
        if path.endswith(".md"):
            for link in re.findall(r"\]\(([^)\s]+)\)", text):
                target = urlsplit(link)
                if target.scheme:
                    require(target.scheme == "https" or (target.scheme == "http" and target.hostname == "127.0.0.1"),
                            "Unverified external link")
                else:
                    check_local_link(f, target, paths)
                links += 1
        if path.endswith(".svg"):
            for node in ET.fromstring(text).iter():
                require(node.tag.split("}")[-1] not in {"script", "foreignObject", "image"}, "Unsafe figure")
                require(all(not k.lower().startswith("on") and (not k.endswith("href") or v.startswith("#"))
                            for k, v in node.attrib.items()), "Unexpected SVG reference")
    policy = json.loads(reviewed["b311/serving/display_checks.json"])
    require(len(set(policy["typical_duration"])) == 5 and len(set(policy["share_sentence"])) == 17
            and "Illegal Graffiti" not in policy["typical_duration"] + policy["share_sentence"], "Display gate changed")
    print(f"Checked {len(paths)} distributed sources, {links} documentation links and {len(PINS)} review pins.")
    return reviewed


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("This check accepts no arguments.")
    check()
