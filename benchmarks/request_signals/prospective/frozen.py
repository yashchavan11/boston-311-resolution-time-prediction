"""The recipes are the code as it stood when the protocol was committed. This checks that they still are.

The protocol says: "No recipe is changed after this commit." ``frozen_recipes.json`` lists every file the
recipes are made of with the fingerprint Git gave it in that commit (d974a8a). ``verify`` computes the same
fingerprint for the files on disk and names any that differ. The evaluation refuses to run if one does.

    python -m benchmarks.request_signals.prospective.frozen            check the files on disk
    python -m benchmarks.request_signals.prospective.frozen --write    rebuild the list from Git (done once, on 23 December 2026)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
LIST = Path(__file__).with_name("frozen_recipes.json")
PROTOCOL_COMMIT = "d974a8a"
PATHS = ["b311", "benchmarks/next_model", "benchmarks/request_signals/counting.py", "benchmarks/request_signals/place.py", "benchmarks/request_signals/pace.py",
         "benchmarks/request_signals/baselines.py", "benchmarks/request_signals/operations.py", "benchmarks/request_signals/place_in_blend.py",
         "benchmarks/request_signals/tree_challenger.py"]


def blob_id(content: bytes) -> str:
    """Git's fingerprint of a file's content. Line endings are read as Git stores them, so a Windows checkout gives the same value."""
    content = content.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\x00" % len(content) + content).hexdigest()


def listed() -> Dict[str, str]:
    return json.loads(LIST.read_text(encoding="utf-8"))["files"]


def verify(root: Path = ROOT) -> List[str]:
    """Every listed file that is missing or differs from the protocol commit. An empty list means the recipes are as they were."""
    wrong = []
    for path, expected in listed().items():
        file = Path(root) / path
        if not file.exists():
            wrong.append(f"{path}: missing")
        elif blob_id(file.read_bytes()) != expected:
            wrong.append(f"{path}: differs from the protocol commit")
    return wrong


def write() -> int:
    lines = subprocess.run(["git", "ls-tree", "-r", PROTOCOL_COMMIT, "--", *PATHS], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    files = {line.split("\t", 1)[1]: line.split()[2] for line in lines}
    LIST.write_text(json.dumps({"protocol_commit": PROTOCOL_COMMIT, "what": "every file the protocol's recipes are made of, with its Git fingerprint in that commit",
                                "files": dict(sorted(files.items()))}, indent=1) + "\n", encoding="utf-8", newline="\n")
    return len(files)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if args.write:
        print(f"{write()} files listed from {PROTOCOL_COMMIT}")                         # safe: a count of code files
    wrong = verify()
    print("the recipes are as they stood at the protocol commit" if not wrong else "\n".join(wrong))   # safe: names of code files
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
