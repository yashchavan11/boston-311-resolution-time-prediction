"""D4 source admission. Load the approved guard and renderer without importing a running service."""
from __future__ import annotations

import __future__
import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from unittest.mock import patch

import pandas as pd

import b311
from b311 import config
from . import beta_coverage_certificate as proof, d2, reference, run as d1
from .reference import ROOT, WITHHELD, normalized, pinned, require, verify_blob

PLAN = "f39ebbef010fde19d2078054c1e86b7c8c60e267"
PLAN_FILE = "docs/product/beta_coverage_plan.md"
PLAN_BLOB = "42313bda3c609b7d652642af0d8a434f0dc6ee6b"
BASE = "8abc128ecf4c57d821e0e81afb48f0b07be2f9c2"
TARGET = "fd75c54496d93915de074a0cff7d46680432a382"
FOLDER = "benchmarks/resident_display/"
MODULES = ("beta_coverage.py", "beta_coverage_certificate.py", "beta_coverage_source.py", "beta_coverage_run.py")
EARLIER = {"bounds.py": "5dd3f87cdf65622b410836cf7f5b6410809a0068",
           "certificate.py": "d431333b7e84e3e1444cf10cb5f50d56340968e6",
           "d2.py": "78eb1aa7bd661e63ceda02f00d56319dc426b834"}
SHARED = {**reference.SHARED, "b311/clock.py": "1fb55279a5fa451d93ad2d47c02aa1f16b90e3b6",
          "b311/asof.py": "85bfad836d41e102597d574c17a6bf10b16f26f2",
          "b311/release_floor.json": "4a1cead4c7b086073de41471c921d822c5657c73"}
TARGET_FILES = {
    "b311/ops/beta_pages.py": "28202bc72039c78aac772d86d48d06a6dca7d997",
    "b311/release.py": "ff0540de6099d6f4b86595eaf9e83caa23c57bc3",
    "b311/serving/display.py": "8f17a1f8ad24e642db2accaf4690d631af4a429c",
    "b311/serving/filing.py": "c8df5fa225bb244e5fc5e795a298b9bf3f1e17a4",
    "b311/serving/predictor.py": "3622b66d6058a8bcf739c97fbd6eb805592c39c6",
    "b311/serving/display_checks.json": reference.BLOBS["b311/serving/display_checks.json"],
    "b311/open_screens.py": reference.BLOBS["b311/open_screens.py"],
}


@dataclass(frozen=True)
class Integration:
    display: reference.Reference
    listed: frozenset[str]
    eligible: object
    service_options: object
    apply_policy: object
    policy: dict


def _function(raw, name, **context):
    body, = (f for f in ast.parse(raw).body if isinstance(f, ast.FunctionDef) and f.name == name)
    code = compile(ast.Module(body=[body], type_ignores=[]), "_d4_pinned", "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, context)
    return context[name]


def _literal(raw, field):
    entry, = (st for st in ast.parse(raw).body if isinstance(st, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == field for t in st.targets))
    return ast.literal_eval(entry.value)


def integration():
    """Use only the reviewed Git blobs, never another checkout's working files."""
    for path, blob in SHARED.items():
        pinned(ROOT, TARGET, path, blob)
        pinned(ROOT, BASE, path, blob)
        verify_blob(normalized(ROOT / path), blob)
    code = {path: pinned(ROOT, TARGET, path, blob) for path, blob in TARGET_FILES.items()}
    floor = json.loads(normalized(ROOT / "b311/release_floor.json"))
    beta, release = code["b311/ops/beta_pages.py"], code["b311/release.py"]
    require(_literal(beta, "HOLD") == WITHHELD and _literal(code["b311/serving/predictor.py"], "TIME_STEP_MINUTES") == 5
            and floor["forecasts_released"] is True and floor["limited_services"] == [WITHHELD]
            and floor["released_recipe"] == "blend_slot_curve_joint_gbm" and floor["longest_horizon_days"] == 30
            and floor["labelled_horizons"] == [30], "Unrecognized floor")
    screens = reference._source_module("_d4_screens", code["b311/open_screens.py"])
    with patch.object(b311, "open_screens", screens, create=True):
        display = reference._source_module("_d4_display", code["b311/serving/display.py"])
    filing = code["b311/serving/filing.py"]
    form = _function(filing, "new_request_form", display=display)
    checks = json.loads(code["b311/serving/display_checks.json"])
    policy = {key: checks[key] for key in ("typical_duration", "share_sentence")}
    parts = [sorted(group) for group in policy.values()]
    names = frozenset(parts[0] + parts[1])
    identity = hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode("utf-8")).hexdigest()
    require(tuple(map(len, parts)) == (5, 17) and len(names) == 22 and WITHHELD not in names
            and identity == _literal(filing, "DISPLAY_MEMBERSHIP_SHA256")
            and tuple(display.SHARE_DAYS) == (1, 3, 7) and display.SHARE_FROM == .65, "Changed filing decisions")
    ref = reference.Reference(display, form, policy)
    d1.examples(ref)
    shared = dict(pd=pd, SUPPORTED="supported", LIMITED="limited", UNSUPPORTED="unsupported",
                  HORIZON_DAYS=config.HORIZON_DAYS, HEADLINE_HORIZONS=config.HEADLINE_HORIZONS,
                  SUPPORT_FULL_CASES=config.SUPPORT_FULL_CASES, SUPPORT_MONTH_OLD_CASES=config.SUPPORT_MONTH_OLD_CASES,
                  SUPPORT_MIN_CASES=config.SUPPORT_MIN_CASES)
    service_options = _function(release, "service_options", **shared)
    apply_policy = _function(release, "apply_policy", **shared, LIMITED_BY_CHECK=_literal(release, "LIMITED_BY_CHECK"),
                             NO_FORECAST_RELEASED=_literal(release, "NO_FORECAST_RELEASED"))
    eligible = _function(beta, "eligible", SUPPORTED="supported", require=lambda ok: require(ok, "Invalid guard inputs"))
    return Integration(ref, names, eligible, service_options, apply_policy,
                       {**floor, "limited_services": {WITHHELD: None}, "horizon_notes": {"30": "Pending"}})


def check_sources():
    """Public source controls only. No aggregate or case input is opened here."""
    d2.verify_sources()
    pinned(ROOT, PLAN, PLAN_FILE, PLAN_BLOB)
    verify_blob(normalized(ROOT / PLAN_FILE), PLAN_BLOB)
    for name, digest in EARLIER.items():
        path = FOLDER + name
        pinned(ROOT, BASE, path, digest)
        verify_blob(normalized(ROOT / path), digest)
    return integration()


def previous(ui: Path, target):
    """Admit D1's original renderer and exactly the two published D2 payloads."""
    old = reference.load_reference(ui)
    d1.examples(old)
    require(old.policy == target.display.policy and tuple(old.display.SHARE_DAYS) == (1, 3, 7)
            and old.display.SHARE_FROM == .65, "Changed earlier eligibility")
    for name in (*target.listed, WITHHELD, "Unlisted"):
        require(old.form(old.policy, name) == target.display.form(target.display.policy, name),
                "Different ordinary filing membership")
    files = {key: normalized(d2.DEST / key) for key in ("coverage.csv", "duration.csv")}
    require(d1.digest(files) == proof.PRIOR_DIGEST, "Changed earlier release")
    return old


def revision():
    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", "--no-replace-objects", "-C", str(ROOT), *args],
                              env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
                              capture_output=True, check=True, timeout=30, text=True).stdout.strip()

    head = git("rev-parse", "HEAD")
    require(re.fullmatch(r"[a-f0-9]{40}", head) and head != PLAN
            and git("branch", "--show-current") == "research/new-modeling" and not git("status", "--porcelain"),
            "Separate clean D4 source revision required")
    git("merge-base", "--is-ancestor", BASE, PLAN)
    git("merge-base", "--is-ancestor", PLAN, head)
    files = {}
    for name in MODULES:
        path = FOLDER + name
        digest = git("rev-parse", head + ":" + path)
        raw = pinned(ROOT, head, path, digest)
        require((ROOT / path).is_file() and not (ROOT / path).is_symlink()
                and raw == normalized(ROOT / path), "Implementation stamp mismatch")
        files[path] = raw
    return head, d1.digest(files)
