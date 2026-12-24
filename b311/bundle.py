"""The versioned artifact the service runs from.

A bundle is a folder holding everything needed to answer a request, and
nothing that needs to be executed to be read:

``manifest.json``   recipe, versions, provenance, cutoffs and a SHA-256 for every other file
``curves.json``     closing curves from counting (when the recipe has a counting part)
``model.txt``       boosted trees in LightGBM's text format (when the recipe has a tree part)
``legacy.json``     legacy closing curves used as a starting point (one recipe only)
``state.json``      the state of the 311 system at the data cutoff
``options.json``    services and neighborhoods a resident can choose, with what is supported
``evidence.json``   per-service facts shown next to an estimate
``evaluation.json`` measured quality, shown on the methodology page
``open_requests.json`` PRIVATE, and left out unless a build asks for it: what requests did after they had been open for a
                    while (b311/open_method.py). It holds curves for small groups of requests. A bundle that carries it must
                    never be published, and b311/ops/publish.py refuses to pack one

Only text formats are used. Formats such as pickle can run code when
loaded, so a tampered file could take over the server. A bundle is
loaded only if every file matches the hash recorded in its manifest, and
the manifest's own hash can be pinned by the deployment.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from b311 import __version__
from b311.config import HORIZON_DAYS
from b311.features import StateTable, feature_names
from b311.schema import SCHEMA_VERSION
from b311.target import BIN_EDGES_DAYS

BUNDLE_FORMAT = 2
REQUIRED_FILES = ("state.json", "options.json", "evidence.json", "evaluation.json")


class BundleError(RuntimeError):
    """The bundle is missing, incomplete, altered or of an unsupported format."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# State <-> JSON
# ---------------------------------------------------------------------------

def state_to_json(state: StateTable) -> Dict[str, Any]:
    """Keep only the latest valid cutoff: that is all the live service needs."""
    cutoff = state.latest_valid_cutoff()

    def level(table: pd.DataFrame) -> Dict[str, Dict[str, Optional[float]]]:
        rows = table.xs(cutoff, level="cutoff")
        return {str(key): {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for key, row in rows.iterrows()}

    overall = {c: (None if pd.isna(v) else float(v)) for c, v in state.overall.loc[cutoff].items()}
    return {
        "cutoff": str(cutoff), "valid_until": str(state.valid_until), "horizons": [float(h) for h in state.horizons],
        "service": level(state.service), "neighborhood": level(state.neighborhood), "overall": overall,
    }


def state_from_json(payload: Dict[str, Any]) -> StateTable:
    cutoff = pd.Timestamp(payload["cutoff"])

    def level(rows: Dict[str, Dict[str, Optional[float]]]) -> pd.DataFrame:
        frame = pd.DataFrame.from_dict(rows, orient="index").astype("float64")
        frame.index = pd.MultiIndex.from_product([[cutoff], frame.index], names=["cutoff", "key"])
        return frame.sort_index()

    overall = pd.DataFrame([payload["overall"]], index=pd.DatetimeIndex([cutoff], name="cutoff")).astype("float64")
    return StateTable(
        cutoffs=pd.DatetimeIndex([cutoff]), service=level(payload["service"]), neighborhood=level(payload["neighborhood"]),
        overall=overall, valid_until=pd.Timestamp(payload["valid_until"]), horizons=tuple(payload["horizons"]),
    )


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def write_bundle(
    folder: Path,
    *,
    model_version: str,
    recipe: str,
    state: StateTable,
    options: Dict[str, Any],
    evidence: Dict[str, Any],
    evaluation: Dict[str, Any],
    provenance: Dict[str, Any],
    curves: Optional[Dict[str, Any]] = None,
    trees_text: Optional[str] = None,
    trees_meta: Optional[Dict[str, Any]] = None,
    legacy: Optional[Dict[str, Any]] = None,
    open_requests: Optional[Dict[str, Any]] = None,
    created_at_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a bundle atomically: build it in a temporary folder, then rename."""
    folder = Path(folder)
    tmp = folder.with_name(folder.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    _write_json(tmp / "state.json", state_to_json(state))
    _write_json(tmp / "options.json", options)
    _write_json(tmp / "evidence.json", evidence)
    _write_json(tmp / "evaluation.json", evaluation)
    files = list(REQUIRED_FILES)
    if curves is not None:
        _write_json(tmp / "curves.json", curves)
        files.append("curves.json")
    if trees_text is not None:
        (tmp / "model.txt").write_text(trees_text, encoding="utf-8", newline="\n")
        files.append("model.txt")
    if legacy is not None:
        _write_json(tmp / "legacy.json", legacy)
        files.append("legacy.json")
    if open_requests is not None:
        _write_json(tmp / "open_requests.json", open_requests)
        files.append("open_requests.json")
    manifest = {
        "bundle_format": BUNDLE_FORMAT,
        "model_version": model_version,
        "recipe": recipe,
        "package_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": created_at_utc or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_cutoff": str(state.latest_valid_cutoff()),
        "bin_edges_days": [float(e) for e in BIN_EDGES_DAYS],
        "horizons_days": [float(h) for h in HORIZON_DAYS],
        "feature_columns": feature_names(),
        "trees": trees_meta,
        "provenance": provenance,
        "files": {name: {"sha256": sha256_file(tmp / name), "bytes": (tmp / name).stat().st_size} for name in sorted(files)},
    }
    _write_json(tmp / "manifest.json", manifest)
    if folder.exists():
        shutil.rmtree(folder)
    os.replace(tmp, folder)
    return manifest


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@dataclass
class Bundle:
    folder: Path
    manifest: Dict[str, Any]
    manifest_sha256: str
    state: StateTable
    options: Dict[str, Any]
    evidence: Dict[str, Any]
    evaluation: Dict[str, Any]
    curves: Optional[Dict[str, Any]]
    trees_text: Optional[str]
    legacy: Optional[Dict[str, Any]]
    open_requests: Optional[Dict[str, Any]] = None

    @property
    def model_version(self) -> str:
        return self.manifest["model_version"]

    @property
    def recipe(self) -> str:
        return self.manifest["recipe"]

    @property
    def data_cutoff(self) -> pd.Timestamp:
        return pd.Timestamp(self.manifest["data_cutoff"])

    @property
    def bundle_id(self) -> str:
        """Model version plus data cutoff plus the first characters of the manifest hash: unique for every build."""
        return f"{self.model_version}+{self.data_cutoff:%Y%m%dT%H%M}+{self.manifest_sha256[:8]}"


def load_bundle(folder: Path, expected_manifest_sha256: Optional[str] = None) -> Bundle:
    """Load a bundle after checking every file against the manifest."""
    folder = Path(folder)
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise BundleError(f"no manifest in {folder}")
    manifest_hash = sha256_file(manifest_path)
    if expected_manifest_sha256 and manifest_hash != expected_manifest_sha256:
        raise BundleError("the manifest does not match the pinned hash")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BundleError(f"manifest is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("bundle_format") != BUNDLE_FORMAT:
        raise BundleError(f"unsupported bundle format {manifest.get('bundle_format') if isinstance(manifest, dict) else None!r}")
    if str(manifest.get("schema_version", "")).split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise BundleError(f"bundle schema {manifest.get('schema_version')} is not compatible with {SCHEMA_VERSION}")
    listed = manifest.get("files", {})
    for name in REQUIRED_FILES:
        if name not in listed:
            raise BundleError(f"manifest does not list {name}")
    for name, info in listed.items():
        if Path(name).name != name or name.startswith("."):
            raise BundleError(f"illegal file name in manifest: {name!r}")
        path = folder / name
        if not path.is_file():
            raise BundleError(f"{name} is missing")
        if sha256_file(path) != info.get("sha256"):
            raise BundleError(f"{name} does not match its recorded hash")
    if list(manifest.get("bin_edges_days", [])) != [float(e) for e in BIN_EDGES_DAYS]:
        raise BundleError("bundle was built with different time intervals than this code uses")
    if list(manifest.get("feature_columns", [])) != feature_names():
        raise BundleError("bundle was built with a different list of model inputs than this code computes")

    def read(name: str) -> Any:
        try:
            return json.loads((folder / name).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise BundleError(f"{name} is not valid JSON: {exc}") from exc

    try:
        state = state_from_json(read("state.json"))
    except BundleError:
        raise
    except Exception as exc:  # noqa: BLE001 - any malformed state is a bad bundle
        raise BundleError(f"state.json could not be read: {exc}") from exc
    # Every listed file has already passed the hash check. A syntactically
    # invalid optional JSON payload must not disable the independent filing path.
    try:
        open_numbers = read("open_requests.json") if "open_requests.json" in listed else None
    except BundleError:
        open_numbers = None
    return Bundle(
        folder=folder, manifest=manifest, manifest_sha256=manifest_hash, state=state, options=read("options.json"),
        evidence=read("evidence.json"), evaluation=read("evaluation.json"),
        curves=read("curves.json") if "curves.json" in listed else None,
        trees_text=(folder / "model.txt").read_text(encoding="utf-8") if "model.txt" in listed else None,
        legacy=read("legacy.json") if "legacy.json" in listed else None,
        open_requests=open_numbers,
    )
