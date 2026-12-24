"""Read only the reviewed UI sources. Never import or start the service."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any, Dict, NamedTuple, Optional
from unittest.mock import patch

import b311

UI = "6bf9cf7eeba9a0ea01b797922d2fe68af8c4d7c3"
PLAN = "fdb02398952ac095855a1c64ec47532d56df153a"
PLAN_FILE = "docs/product/display_replay_plan.md"
PLAN_BLOB = "a97c526b0066d1a96173dfdfe72ac2105f5feb6f"
ROOT = Path(__file__).resolve().parents[2]
BLOBS = {
    "b311/open_screens.py": "bf56701330ed7efab0ff4c1270692d562f14654a",
    "b311/serving/app.py": "3f72b78a03e066c949f30424edf457b6b60f0417",
    "b311/serving/display.py": "cef702e06d4be9eea416f08a2eaef696c896e194",
    "b311/serving/display_checks.json": "0e4f997d757f49f613b34cfcc3b506f36cda7c9b",
}
# The median, quantile and support functions are the same on both branches.
SHARED = {
    "b311/config.py": "c100e513e7bf02a744e02a450cf3944cef9cad7e",
    "b311/target.py": "601a4b64e1eaeabc65a9e3a70b4e780ba229dbf3",
    "b311/features.py": "cc366044b6299e72c736505b7a8fca104b358ac1",
    "b311/evaluate.py": "9439e014f79722d522ad744ffb6421b3c1731556",
}
DEPENDENCIES = {
    "benchmarks/new_modeling/maturity_data.py": "ed34aad8c9192b5da621f342d59715f9b0a5ad7d",
    "benchmarks/new_modeling/maturity_replay.py": "541f3001d6294f8b892aa91ed933de0b4a7b8e44",
    "benchmarks/new_modeling/maturity.py": "efbf40e3b1de002e75820a97bda308601fe154b7",
    "benchmarks/new_modeling/clock_blend.py": "f11befc40192ffc64ccb6dffd6541a97f464c289",
}
EXTRA = "Illegal Dumping or Disposal"
WITHHELD = "Illegal Graffiti"


class GuardError(ValueError):
    """Fixed diagnostics only. No source values are included."""


def require(ok, message):
    if not ok:
        raise GuardError(message)


def verify_blob(raw: bytes, expected: str) -> None:
    head = ("blob " + str(len(raw)) + "\x00").encode("ascii")
    require(hashlib.sha1(head + raw, usedforsecurity=False).hexdigest() == expected, "Unrecognized source revision")


def pinned(checkout: Path, commit: str, name: str, expected: str) -> bytes:
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1", "GIT_TERMINAL_PROMPT": "0"}
    run = subprocess.run(["git", "--no-optional-locks", "-C", str(checkout), "cat-file", "blob", commit + ":" + name],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, env=env)
    require(run.returncode == 0, "Pinned source unavailable")
    verify_blob(run.stdout, expected)
    return run.stdout


def normalized(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def check_sources() -> None:
    pinned(ROOT, PLAN, PLAN_FILE, PLAN_BLOB)
    for path, blob in {**SHARED, **DEPENDENCIES, PLAN_FILE: PLAN_BLOB}.items():
        verify_blob(normalized(ROOT / path), blob)


class Reference(NamedTuple):
    display: ModuleType
    form: Any
    policy: dict

    def mechanical(self) -> dict:
        return {"typical_duration": self.policy["typical_duration"] + [EXTRA],
                "share_sentence": [s for s in self.policy["share_sentence"] if s != EXTRA]}


def _source_module(name: str, verified: bytes) -> ModuleType:
    module = ModuleType(name)
    # Dataclasses resolve annotations by module name during definition.
    with patch.dict(sys.modules, {name: module}):
        exec(compile(verified, name, "exec", dont_inherit=True), module.__dict__)
    return module


def load_reference(checkout: Path) -> Reference:
    """No settings, model artifacts, resident traffic or deployment dependencies."""
    raw = {path: pinned(checkout, UI, path, blob) for path, blob in BLOBS.items()}
    for path, blob in SHARED.items():
        pinned(checkout, UI, path, blob)
    screens = _source_module("_d1_screens", raw["b311/open_screens.py"])
    with patch.object(b311, "open_screens", screens, create=True):
        display = _source_module("_d1_display", raw["b311/serving/display.py"])
    app = ast.parse(raw["b311/serving/app.py"])
    form, = [fn for fn in app.body if isinstance(fn, ast.FunctionDef) and fn.name == "new_request_form"]
    namespace = dict(display=display, Dict=Dict, Any=Any, Optional=Optional)
    exec(compile(ast.Module(body=[form], type_ignores=[]), "_d1_form", "exec"), namespace)
    checks = json.loads(raw["b311/serving/display_checks.json"])
    policy = {key: checks[key] for key in ("typical_duration", "share_sentence")}
    duration, frequency = (set(policy[key]) for key in ("typical_duration", "share_sentence"))
    require(len(duration) == 5 and len(frequency) == 17 and EXTRA in frequency and WITHHELD not in duration | frequency
            and not duration & frequency and screens.VERSION == "0.4.2", "Display policy mismatch")
    return Reference(display, namespace["new_request_form"], policy)
