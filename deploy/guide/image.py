"""Assemble an offline OCI image from a pinned base, CPU wheels and reviewed files.

This program is a library, with no registry client or credential handling. The
runtime never receives the source checkout, signing key, packaging code or
Windows installation. Oversized inputs and unexpected members stop the build.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile
import zipfile

BASE = "139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
OCI = "application/vnd.oci.image."
SOURCE = tuple("b311/" + name + ".py" for name in (
    "__init__", "asof", "clock", "closure", "config", "features", "models", "target",
)) + tuple("b311/resident_lab/" + name + ".py" for name in (
    "__init__", "domain", "examples", "answers", "conditional", "inputs", "ensemble",
    "encoder", "array_bert", "language", "portable", "predict", "trial", "gallery",
))
WEB = ("guide.css", "guide.js", "index.html") + tuple("art/" + k + ".png" for k in (
    "bin", "graffiti", "overflow", "park", "prune", "road", "rubbish", "sidewalk", "sign", "street", "tree",
))
FLAGS = {
    "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": "/tmp",
    "USER": "guide", "LOGNAME": "guide", "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor-guide",
    "LD_LIBRARY_PATH": "/opt/guide/python/torch/lib:/usr/local/lib",
    "HF_HOME": "/tmp/model-cache", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false", "DO_NOT_TRACK": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "-1", "GUIDE_PURPOSE": "private-generated-trial",
}
COMMAND = ["/usr/local/bin/python3", "-I", "-B", "-u", "/opt/guide/start.py"]


def require(ok):
    if not ok:
        raise ValueError("Unexpected build input")


def raw_json(v):
    return json.dumps(v, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def file_sha(path: Path):
    require(path.is_file() and path.resolve() == path and not path.is_symlink())
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def checked_path(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts and name == p.as_posix())
    require("\\" not in name and not re.search(r"[\x00-\x1f]", name) and len(name) < 512)
    return p


def lock_keys(lock):
    hashes = {}
    for row in lock.read_text(encoding="ascii").splitlines():
        if not row or row.startswith("#"):
            continue
        entry = re.fullmatch(r"([a-z0-9.-]+)==([a-z0-9.+]+) --hash=sha256:([a-f0-9]{64})", row)
        require(entry and entry[3] not in hashes)
        hashes[entry[3]] = entry[1]
    require(len(hashes) == len(set(hashes.values())) == 46)
    return hashes


ARRAY_LIBRARIES = frozenset((
    "certifi", "cffi", "charset-normalizer", "click", "cryptography", "filelock", "fsspec", "h11",
    "hf-xet", "huggingface-hub", "idna", "lightgbm", "numpy", "packaging", "pandas", "pycparser",
    "python-dateutil", "pyyaml", "requests", "safetensors", "scipy", "threadpoolctl", "tokenizers",
    "tqdm", "typing-extensions", "tzdata", "urllib3", "uvicorn",
))


def cpu_packages(wheels: Path, lock: Path, *, array=False):
    """Use exact wheel members, avoiding pip-generated launchers and local metadata."""
    allowed = lock_keys(lock)
    require(type(array) is bool and ARRAY_LIBRARIES | {"torch"} <= set(allowed.values()))
    native = set()
    require(wheels.is_dir() and wheels.resolve() == wheels and len(list(wheels.iterdir())) == len(allowed))
    for path in sorted(wheels.iterdir()):
        require(path.name.endswith(".whl"))
        name = allowed.pop(file_sha(path), None)
        require(name)
        if array and name not in ARRAY_LIBRARIES and name != "torch":
            continue
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                p = checked_path(info.filename)
                require(not stat.S_ISLNK(info.external_attr >> 16) and info.file_size < 550_000_000)
                if array and name == "torch":
                    # LightGBM needs OpenMP. Reuse the same reviewed library
                    # and license from the pinned wheel, without importing Torch.
                    if str(p) == "torch/lib/libgomp.so.1":
                        dest = "native/libgomp.so.1"
                    elif str(p).endswith(".dist-info/licenses/LICENSE"):
                        dest = "native/LICENSE"
                    else:
                        continue
                    require(dest not in native and info.file_size > 0)
                    native.add(dest)
                    yield "opt/guide/python/" + dest, archive.open(info), info.file_size
                    continue
                if p.parts[0].endswith(".data"):
                    require(name == "sympy" and p.parts[1] == "data")
                    continue  # Sympy command-line manpage, not a Python module.
                if "__pycache__" in p.parts or p.suffix == ".pyc":
                    continue
                if name == "numpy" and p.parts[:3] == ("numpy", "core", "tests"):
                    continue  # The wheel contains pickled regression fixtures.
                yield "opt/guide/python/" + str(p), archive.open(info), info.file_size
    require(not allowed and (not array or native == {"native/libgomp.so.1", "native/LICENSE"}))


def named_members(files):
    for dest, src, expected in files:
        check = file_sha(src)
        require(check == expected)
        yield dest, src.open("rb"), src.stat().st_size


class Digester:
    def __init__(self, raw):
        self.raw = raw
        self.h = hashlib.sha256()

    def write(self, block):
        self.h.update(block)
        return self.raw.write(block)


def layer(members, target: Path):
    """Deterministic gzip, paths, uid, modes and timestamps. No directory walks over the source."""
    require(not target.exists() and not target.is_symlink())
    names = set()
    total = 0
    with target.open("xb") as out, gzip.GzipFile(filename="", mode="wb", compresslevel=4,
                                                 fileobj=out, mtime=0) as zipped:
        digester = Digester(zipped)
        with tarfile.open(fileobj=digester, mode="w|", format=tarfile.PAX_FORMAT) as pack:
            for name, stream, size in members:
                with stream:
                    p = checked_path(name)
                    require(p.parts[:2] == ("opt", "guide") and name not in names)
                    names.add(name)
                    total += size
                    require(0 <= size < 550_000_000 and total < 2_000_000_000)
                    entry = tarfile.TarInfo(name)
                    entry.mode, entry.size = 0o444, size
                    pack.addfile(entry, stream)
                    require(not stream.read(1))
        require(names)
    return digester.h.hexdigest(), len(names)


def verify_layer(path, diffid, expected_names=None):
    """Check the uncompressed digest and all effective filenames before import."""
    with gzip.open(path, "rb") as raw:
        require(hashlib.file_digest(raw, "sha256").hexdigest() == diffid)
    files = set()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            p = checked_path(member.name)
            require(member.isfile() and member.name not in files and member.mode == 0o444)
            require(p.parts[:2] == ("opt", "guide") and not (set(p.parts) & {".git", "__pycache__"}))
            require(p.suffix not in {".dpapi", ".pemkey", ".pkl", ".pyc", ".parquet", ".joblib", ".sqlite"})
            files.add(member.name)
    if expected_names is not None:
        require(files == set(expected_names))
    return len(files)


def reviewed_sources(root, sha_by_name):
    public = {"deploy/guide/web/" + f for f in WEB}
    require(root.resolve() == root and set(sha_by_name) == set(SOURCE) | {"deploy/guide/start.py"} | public)
    for name in SOURCE:
        yield "opt/guide/src/" + name, root / name, sha_by_name[name]
    yield "opt/guide/start.py", root / "deploy/guide/start.py", sha_by_name["deploy/guide/start.py"]
    for f in WEB:
        name = "deploy/guide/web/" + f
        yield "opt/guide/web/" + f, root / name, sha_by_name[name]


def store_file(blobs, path, kind):
    digest = file_sha(path)
    target = blobs / digest
    require(not target.exists())
    with path.open("rb") as inp, target.open("xb") as out:
        shutil.copyfileobj(inp, out, 1048576)
    require(file_sha(target) == digest)
    return {"mediaType": OCI + kind, "digest": "sha256:" + digest, "size": path.stat().st_size}


def store_bytes(blobs, raw, kind):
    digest = hashlib.sha256(raw).hexdigest()
    target = blobs / digest
    with target.open("xb") as out:
        out.write(raw)
    require(file_sha(target) == digest)
    return {"mediaType": OCI + kind, "digest": "sha256:" + digest, "size": len(raw)}


def base_file(folder, descriptor):
    field = descriptor["digest"]
    require(re.fullmatch("sha256:[a-f0-9]{64}", field))
    path = folder / field[7:]
    require(file_sha(path) == field[7:] and path.stat().st_size == descriptor["size"])
    return path


def assemble(base, new, layers):
    """Build the final single-platform OCI layout. Never embed a signing or runtime key."""
    return _layout(base, new, layers, FLAGS, ("libraries", "encoder", "service", "sealed parameters"))


def assemble_reader(base, new, layers):
    """Separate, model-free image. It includes only a web server, reader and illustrated assets."""
    flags = {name: FLAGS[name] for name in ("PATH", "LANG", "HOME", "USER", "LOGNAME")}
    return _layout(base, new, layers, flags, ("reader libraries", "example reader"))


def assemble_array(base, new, layers):
    """Select one explicit inference path without changing the secret or parameters."""
    require(len(layers) == 4)
    library = set()
    for index, (packed, _, _) in enumerate(layers):
        with tarfile.open(packed, "r|gz") as stream:
            paths = {checked_path(m.name).as_posix() for m in stream}
        if index == 0:
            require(all(p.startswith("opt/guide/python/") for p in paths))
            library = {p.removeprefix("opt/guide/python/") for p in paths}
            require({"native/libgomp.so.1", "native/LICENSE", "tokenizers/__init__.py",
                     "lightgbm/__init__.py", "safetensors/__init__.py", "scipy/__init__.py",
                     "numpy/__init__.py", "pandas/__init__.py", "uvicorn/__init__.py"} <= library)
            require(not any(p.startswith(("torch/", "transformers/", "triton/")) for p in library))
        elif index == 1:
            require(paths == {"opt/guide/bert/" + k for k in
                              ("model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "config.json")})
        elif index == 2:
            require(paths == {"opt/guide/src/" + k for k in SOURCE} |
                    {"opt/guide/web/" + k for k in WEB} | {"opt/guide/start.py"})
        else:
            require(paths == {"opt/guide/model.sealed"})
    flags = {k: v for k, v in FLAGS.items() if k != "TORCHINDUCTOR_CACHE_DIR"}
    flags.update(GUIDE_ENCODER="array-fp32", LD_LIBRARY_PATH="/opt/guide/python/native:/usr/local/lib")
    return _layout(base, new, layers, flags, ("array libraries", "encoder", "service", "sealed parameters"))


def _layout(base, new, layers, flags, titles):
    require(base.resolve() == base and new.parent.resolve() == new.parent and not new.exists())
    require(len(layers) == len(titles))
    before = base / "blobs/sha256"
    require(file_sha(before / BASE) == BASE)
    manifest = json.loads((before / BASE).read_bytes())
    require(manifest["mediaType"] == OCI + "manifest.v1+json")
    cfg = json.loads(base_file(before, manifest["config"]).read_bytes())
    require(cfg["os"] == "linux" and cfg["architecture"] == "amd64")
    require(len(manifest["layers"]) == len(cfg["rootfs"]["diff_ids"]))
    out = new / "blobs/sha256"
    out.mkdir(mode=0o700, parents=True)
    for desc in manifest["layers"]:
        path = base_file(before, desc)
        require(store_file(out, path, "layer.v1.tar+gzip") == desc)
    cfg["config"] = {"Env": [f"{k}={v}" for k, v in flags.items()], "Entrypoint": COMMAND,
                     "WorkingDir": "/opt/guide", "User": "10001:10001", "ExposedPorts": {"8080/tcp": {}}}
    for (packed, diffid, allowed), title in zip(layers, titles):
        verify_layer(packed, diffid, allowed)
        manifest["layers"].append(store_file(out, packed, "layer.v1.tar+gzip"))
        cfg["rootfs"]["diff_ids"].append("sha256:" + diffid)
        cfg.setdefault("history", []).append({"created_by": "install " + title})
    manifest["config"] = store_bytes(out, raw_json(cfg), "config.v1+json")
    manifest.pop("annotations", None)
    entry = store_bytes(out, raw_json(manifest), "manifest.v1+json")
    entry["platform"] = {"architecture": "amd64", "os": "linux"}
    entry["annotations"] = {"org.opencontainers.image.ref.name": "candidate"}
    index = {"schemaVersion": 2, "mediaType": OCI + "index.v1+json", "manifests": [entry]}
    (new / "index.json").write_bytes(raw_json(index))
    (new / "oci-layout").write_bytes(raw_json({"imageLayoutVersion": "1.0.0"}))
    return entry["digest"]
