"""Offline assembly of the two resident services from approved immutable parents.

The original CPU model and private web assets stay on the worker. The reader
ships no model, City transport, signing code, secret, training record or key.
The two images share only a numeric request protocol.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import re
import tarfile

from deploy.guide import image as oci


COMMON = {"deploy/resident/protocol.py"}
READER = COMMON | {"deploy/reader/filing.py", "deploy/reader/gateway.py", "deploy/resident/app.py"}
WORKER = COMMON | {
    "deploy/resident/worker.py", "deploy/resident/protected_heads.py", "b311/resident_lab/deadlines.py",
    "b311/resident_lab/mini.py", "b311/resident_lab/mini_forecast.py",
} | set(oci.SOURCE)
START = "deploy/resident/start.py"
ASSETS = {"index.html", "beta.js", "app.js", "lookup.js", "resident.css", "catalog.js", "scenes.js"}
ROLES = {"reader": READER, "worker": WORKER}


def parent_layers(directory: Path, digest, role):
    """Only reuse verified libraries and, for the worker, the original encoder and sealed head."""
    oci.require(role in ROLES and directory.resolve() == directory)
    blobs = directory / "blobs/sha256"
    entry, = json.loads((directory / "index.json").read_bytes())["manifests"]
    oci.require(entry["digest"] == digest and re.fullmatch(r"sha256:[a-f0-9]{64}", digest))
    manifest = json.loads(oci.base_file(blobs, entry).read_bytes())
    cfg = json.loads(oci.base_file(blobs, manifest["config"]).read_bytes())
    oci.require(len(manifest["layers"]) == (6 if role == "reader" else 8))
    oci.require(cfg["config"]["User"] == "10001:10001" and cfg["config"]["Entrypoint"] == oci.COMMAND)
    oci.require(len(cfg["rootfs"]["diff_ids"]) == len(manifest["layers"]))
    result = {}
    for index in ((4,) if role == "reader" else (4, 5, 7)):
        p = oci.base_file(blobs, manifest["layers"][index])
        diffid = cfg["rootfs"]["diff_ids"][index]
        oci.require(re.fullmatch("sha256:[a-f0-9]{64}", diffid))
        with tarfile.open(p, "r|gz") as tar:
            names = {oci.checked_path(member.name).as_posix() for member in tar}
        if index == 4:
            oci.require(all(n.startswith("opt/guide/python/") for n in names))
            oci.require("opt/guide/python/uvicorn/__init__.py" in names)
            if role == "reader":
                oci.require(all(n.split("/")[3].split("-")[0] in ("click", "uvicorn", "h11") for n in names))
            else:
                oci.require("opt/guide/python/native/libgomp.so.1" in names)
        if index == 5:
            oci.require(names == {"opt/guide/bert/" + name for name in
                                 ("model.safetensors", "config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json")})
        if index == 7:
            oci.require(names == {"opt/guide/model.sealed"})
        result[index] = (p, diffid[7:], names)
    flags = dict(v.split("=", 1) for v in cfg["config"]["Env"])
    oci.require(set(flags).isdisjoint({"GUIDE_DIGEST", "GUIDE_VERIFIER", "RESIDENT_PARAMETERS", "RESIDENT_VERIFIER"}))
    if role == "worker":
        oci.require(flags["GUIDE_ENCODER"] == "array-fp32" and flags["HF_HUB_OFFLINE"] == "1")
        flags["GUIDE_PURPOSE"] = "resident-features-v1"
    else:
        oci.require(set(flags) == {"PATH", "LANG", "HOME", "USER", "LOGNAME"})
    return result, dict(flags, RESIDENT_IMAGE=role)


def material(root, web, role, sources, assets, approval):
    oci.require(role in ROLES and set(sources) == ROLES[role] | {START})
    oci.require(root.resolve() == root and web.resolve() == web)
    oci.require(set(assets) == (ASSETS if role == "reader" else set(oci.WEB)))
    oci.require({p.relative_to(web).as_posix() for p in web.rglob("*") if not p.is_dir()} == set(assets))
    entries = [("opt/guide/start.py", root / START, sources[START])]
    entries.extend(("opt/guide/src/" + name, root / name, sources[name]) for name in sorted(ROLES[role]))
    entries.extend(("opt/guide/web/" + name, web / name, assets[name]) for name in sorted(assets))
    yield from oci.named_members(entries)
    if role == "worker":
        from deploy.resident.protected_heads import parts
        parts(approval)
        yield "opt/guide/resident.approval", io.BytesIO(approval), len(approval)
    else:
        oci.require(approval is None)
        pins = oci.raw_json(assets)
        yield "opt/guide/web-pins.json", io.BytesIO(pins), len(pins)


def build(out, base, root, web, role, parent, digest, sources, assets, *,
          approval=None, rehearsal=None, mini_dir=None):
    """Never take a directory of arbitrary inputs or credentials as a Docker context."""
    oci.require(out.resolve() == out and out.is_dir() and not list(out.iterdir()))
    inherited, env = parent_layers(parent, digest, role)
    names = []
    archive = out / "service.tar.gz"

    def code():
        for name, stream, size in material(root, web, role, sources, assets, approval):
            names.append(name)
            yield name, stream, size

    diff, n = oci.layer(code(), archive)
    oci.require(n == len(names) and archive.stat().st_size < 2500000)
    sources_layer = (archive, diff, set(names))
    if role == "reader":
        oci.require(rehearsal is None and approval is None and mini_dir is None)
        layers = [inherited[4], sources_layer]
        titles = ("reader libraries", "integrated service")
    else:
        protected = inherited[7]
        if rehearsal is not None:
            oci.require(type(rehearsal) is bytes and 92 < len(rehearsal) < 20000000)
            name = "opt/guide/model.sealed"
            f = out / "ephemeral.tar.gz"
            diff, n = oci.layer([(name, io.BytesIO(rehearsal), len(rehearsal))], f)
            oci.require(n == 1)
            protected = (f, diff, {name})
        layers = [inherited[4], inherited[5], sources_layer, protected]
        titles = ("CPU libraries", "BERT", "resident inference", "sealed model")
        oci.require((len(approval) > 64) == (mini_dir is not None))
        if mini_dir is not None:
            from b311.resident_lab.mini import FILES, verify_assets
            verify_assets(mini_dir)
            layer = out / "encoder.tar.gz"
            entries = [("opt/guide/mini/" + name, mini_dir / name, value) for name, value in sorted(FILES.items())]
            diff, n = oci.layer(oci.named_members(entries), layer)
            oci.require(n == len(entries) and layer.stat().st_size < 95000000)
            layers.append((layer, diff, {item[0] for item in entries}))
            titles += ("MiniLM L6",)
    oci.require(sum(len(entry[2]) for entry in layers) == len(set.union(*(entry[2] for entry in layers))))
    return oci._layout(base, out / "image", layers, env, titles)
