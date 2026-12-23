"""Fetch the text model once, at a pinned revision, and check every file against a recorded checksum.

    <text environment>/python benchmarks/request_signals/text_model/fetch_model.py            # fetch what model_manifest.json pins
    <text environment>/python benchmarks/request_signals/text_model/fetch_model.py --pin      # first time only: pin the current revision

The model is sentence-transformers/all-MiniLM-L6-v2 from the Hugging Face Hub, under the Apache 2.0
licence. Only the files needed for inference are fetched, and the weights only in the safetensors
format, which holds numbers and no code. The files go to outputs/request_signals/models/ (outside
Git). model_manifest.json, which is in Git, records the revision and the SHA-256 of every file, so
that a later fetch that differs by one byte fails.

This is the only step that uses the network. Everything after it runs offline (encoder.py).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "model_manifest.json"
REPO = "sentence-transformers/all-MiniLM-L6-v2"
TARGET = ROOT / "outputs" / "request_signals" / "models" / "all-MiniLM-L6-v2"
NEEDED = ["config.json", "config_sentence_transformers.json", "modules.json", "sentence_bert_config.json", "1_Pooling/config.json",
          "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_on_disk(folder: Path) -> dict:
    return {name: {"sha256": sha256(folder / name), "bytes": (folder / name).stat().st_size} for name in NEEDED if (folder / name).exists()}


def verify(folder: Path = TARGET, manifest_path: Path = MANIFEST) -> list:
    """Problems found when the files on disk are compared with the manifest. An empty list means they match."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for name, expected in manifest["files"].items():
        path = folder / name
        if not path.exists():
            problems.append(f"{name} is missing")
        elif sha256(path) != expected["sha256"]:
            problems.append(f"{name} does not match its recorded checksum")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pin", action="store_true", help="resolve the current revision and write the manifest (first time only)")
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import HfApi, snapshot_download

    if args.pin:
        if MANIFEST.exists():
            raise SystemExit("model_manifest.json already pins a revision; delete it deliberately to pin another")
        info = HfApi().model_info(REPO)
        revision, licence = info.sha, (info.card_data or {}).get("license") if info.card_data else None
    else:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        revision, licence = manifest["revision"], manifest.get("licence")
    TARGET.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPO, revision=revision, local_dir=str(TARGET), allow_patterns=NEEDED)
    found = files_on_disk(TARGET)
    missing = [name for name in NEEDED if name not in found]
    if missing:
        raise SystemExit(f"not fetched: {missing}")
    if args.pin:
        MANIFEST.write_text(json.dumps({"repository": REPO, "revision": revision, "licence": licence, "weights_format": "safetensors", "files": found},
                                       indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"pinned {REPO} at {revision}; {len(found)} files, {sum(f['bytes'] for f in found.values()) / 1e6:.1f} MB")
        return 0
    problems = verify()
    if problems:
        raise SystemExit("the fetched files do not match the manifest: " + "; ".join(problems))
    print(f"{REPO} at {revision}: {len(found)} files match their recorded checksums")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
