"""What kind of place is the problem in? Facts about the location that a resident also knows.

The product asks for a neighborhood and nothing finer. But two requests of
the same service in the same neighborhood can go to different crews:
litter on a street goes to Public Works, litter in a park to Parks. A
resident knows which it is, so the product could ask, with one optional
question and without learning an address.

To test whether the answer would matter, an equivalent fact is needed for
past cases. It is taken from the case's published coordinates and two
public City map layers, read once and reduced to a few labels per case:

``in_open_space``     the point lies inside a polygon of the City's Open Space layer
                      (parks, playgrounds, cemeteries, reservations, whoever owns them)
``open_space_type``   the layer's own type of that open space
``trash_day``         the collection day or days of the City's Trash Collection Days layer at that point
``repeat_within_a_day``  an earlier request of the same service came from about the same spot (30 metres)
                      in the 24 hours before

The coordinates are read from the City's file in memory and are not kept:
the table this module writes holds the case number and the labels only,
in ``outputs/request_signals/`` (ignored by Git).

Two cautions, both from the brief.

*A current layer cannot say what was true last year.* Park boundaries move
rarely and collection days change now and then. The layers were read on
the date in their manifest, and the cases tested were opened in the six
months before. The trash-day result in particular is to be read with that.

*A point in a polygon is not a resident's answer.* A request about a
park's edge can be geocoded to the street. Whether "in a park" as a
resident would say it matches the map is checked against something
independent, the team the City assigned, and reported next to every
result.

    python benchmarks/request_signals/place.py fetch     # the two layers, with hashes
    python benchmarks/request_signals/place.py build     # labels per development case
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.snapshot import SnapshotStore
from benchmarks.request_signals import common

FOLDER = common.OUTPUTS / "layers"
LABELS = common.PRIVATE / "place_labels.parquet"
LAYERS = {
    "open_space": "https://data.boston.gov/dataset/66a3324e-066f-4caf-897b-a2b4dcb8bc42/resource/ccc038ce-5602-42d0-b4c6-87f60c116ea3/download/open_space.geojson",
    "trash_collection_days": "https://data.boston.gov/dataset/0a6a2fb6-b2ec-467b-996c-e61d4ba91e61/resource/9d295945-c556-4232-9cd6-1457573e43c4/download/trash_collection_days.geojson",
}
USER_AGENT = "open-data-research-client/1.0"


def fetch(log=print) -> None:
    """Download the layers from Analyze Boston (public domain licence) and record their hashes."""
    import requests
    FOLDER.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in LAYERS.items():
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=180)
        response.raise_for_status()
        body = response.content
        json.loads(body.decode("utf-8"))                     # it must at least be JSON before it replaces anything
        (FOLDER / f"{name}.geojson").write_bytes(body)
        records.append({"layer": name, "url": url, "retrieved_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body),
                        "last_modified_header": response.headers.get("Last-Modified")})
        log(json.dumps(records[-1]))
    (FOLDER / "manifest.json").write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Geometry without a geometry library
# ---------------------------------------------------------------------------

Ring = np.ndarray          # (n, 2) longitude, latitude


def polygons_of(feature: Dict) -> List[Tuple[Ring, List[Ring]]]:
    """The outer ring and the holes of every polygon in one GeoJSON feature."""
    geometry = feature.get("geometry") or {}
    kind, coordinates = geometry.get("type"), geometry.get("coordinates") or []
    parts = [coordinates] if kind == "Polygon" else coordinates if kind == "MultiPolygon" else []
    out = []
    for part in parts:
        if not part:
            continue
        rings = [np.asarray(ring, dtype="float64")[:, :2] for ring in part if len(ring) >= 4]
        if rings:
            out.append((rings[0], rings[1:]))
    return out


def inside_ring(lon: np.ndarray, lat: np.ndarray, ring: Ring) -> np.ndarray:
    """Even-odd rule: is each point inside the ring? Points exactly on an edge may fall either way."""
    x, y = ring[:, 0], ring[:, 1]
    inside = np.zeros(len(lon), dtype=bool)
    j = len(ring) - 1
    for i in range(len(ring)):
        crosses = (y[i] > lat) != (y[j] > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = (x[j] - x[i]) * (lat - y[i]) / (y[j] - y[i]) + x[i]
        inside ^= crosses & (lon < at)
        j = i
    return inside


def locate(lon: np.ndarray, lat: np.ndarray, features: Sequence[Dict], label_of) -> np.ndarray:
    """For each point, the label of the first feature whose polygon holds it, or None. Holes are respected."""
    lon = np.asarray(lon, dtype="float64"); lat = np.asarray(lat, dtype="float64")
    out = np.full(len(lon), None, dtype=object)
    valid = ~(np.isnan(lon) | np.isnan(lat))
    for feature in features:
        label = label_of(feature)
        for outer, holes in polygons_of(feature):
            box = valid & (out == None) & (lon >= outer[:, 0].min()) & (lon <= outer[:, 0].max()) & (lat >= outer[:, 1].min()) & (lat <= outer[:, 1].max())  # noqa: E711
            idx = np.flatnonzero(box)
            if len(idx) == 0:
                continue
            hit = inside_ring(lon[idx], lat[idx], outer)
            for hole in holes:
                hit &= ~inside_ring(lon[idx], lat[idx], hole)
            out[idx[hit]] = label
    return out


def repeats(service: np.ndarray, opened_ns: np.ndarray, lon: np.ndarray, lat: np.ndarray, within_hours: float = 24.0, cell_degrees: float = 0.0003) -> np.ndarray:
    """Is each request a repeat: did an earlier request of the same service come from about the same spot in the hours before?

    "About the same spot" is the same or a neighbouring square of a grid about 30 metres wide. Two residents reporting
    the same car, or one resident reporting it twice, give two requests that are not independent. The flag lets an
    analysis be rerun without them. It is computed from coordinates in memory and only the yes or no is kept.
    """
    out = np.zeros(len(service), dtype=bool)
    valid = ~(np.isnan(lon) | np.isnan(lat))
    gx = np.floor(np.where(valid, lon, 0.0) / cell_degrees).astype("int64"); gy = np.floor(np.where(valid, lat, 0.0) / cell_degrees).astype("int64")
    window = int(within_hours * 3_600_000_000_000)
    last_seen: Dict[tuple, int] = {}
    for i in np.argsort(opened_ns, kind="stable"):
        if not valid[i]:
            continue
        key_service = service[i]
        hit = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                seen = last_seen.get((key_service, gx[i] + dx, gy[i] + dy))
                if seen is not None and opened_ns[i] - seen <= window:
                    hit = True
        out[i] = hit
        last_seen[(key_service, gx[i], gy[i])] = int(opened_ns[i])
    return out


def _first_property(feature: Dict, names: Sequence[str]) -> Optional[str]:
    properties = {str(k).lower(): v for k, v in (feature.get("properties") or {}).items()}
    for name in names:
        value = properties.get(name.lower())
        if value not in (None, ""):
            return str(value).strip()
    return None


def build(log=print) -> pd.DataFrame:
    """Labels per new-system development case. Coordinates are read, used and dropped."""
    store = SnapshotStore(common.data_root() / "snapshots")
    path = store.resource_path(store.load_manifest(DEVELOPMENT_SNAPSHOT), "new_system")
    raw = pd.read_csv(path, dtype=str, usecols=lambda c: c.strip().lower() in ("case_id", "open_date", "latitude", "longitude", "service_name"),
                      encoding="utf-8-sig")
    raw.columns = [c.strip().lower() for c in raw.columns]
    opened = pd.to_datetime(raw["open_date"].str.slice(0, 19), errors="coerce")
    keep = (opened < FINAL_HOLDOUT_START).to_numpy()
    raw = raw[keep].reset_index(drop=True)                                    # development cases only
    opened = opened[keep].reset_index(drop=True)
    lon = pd.to_numeric(raw["longitude"], errors="coerce").to_numpy(); lat = pd.to_numeric(raw["latitude"], errors="coerce").to_numpy()
    spaces = json.loads((FOLDER / "open_space.geojson").read_text(encoding="utf-8"))["features"]
    days = json.loads((FOLDER / "trash_collection_days.geojson").read_text(encoding="utf-8"))["features"]
    log(f"open space polygons: {len(spaces)}; property names: {sorted((spaces[0].get('properties') or {}).keys())[:20]}")
    log(f"trash day polygons: {len(days)}; property names: {sorted((days[0].get('properties') or {}).keys())[:20]}")
    space_type = locate(lon, lat, spaces, lambda f: _first_property(f, ["TypeLong", "TYPELONG", "Type", "TYPE"]) or "open space")
    space_owner = locate(lon, lat, spaces, lambda f: _first_property(f, ["OWNERSHIP", "Ownership", "OWNER", "AgncyJuris", "MANAGER"]) or "unknown")
    trash_day = locate(lon, lat, days, lambda f: _first_property(f, ["TRASHDAY", "TrashDay", "TRASH", "DAY", "PWD_DAY", "Trash_Day"]) or "unknown")
    repeat = repeats(raw["service_name"].fillna("unknown").to_numpy(dtype=object), opened.to_numpy(dtype="datetime64[ns]").astype("int64"), lon, lat)
    table = pd.DataFrame({"case_id": raw["case_id"].str.strip(), "has_point": ~(np.isnan(lon) | np.isnan(lat)), "repeat_within_a_day": repeat,
                          "in_open_space": pd.notna(pd.Series(space_type)).to_numpy(), "open_space_type": space_type, "open_space_owner": space_owner,
                          "trash_day": trash_day})
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(LABELS, index=False)
    log(f"{len(table):,} development cases; with a point {table['has_point'].mean():.3f}; in an open space {table['in_open_space'].mean():.4f}; "
        f"with a trash day {table['trash_day'].notna().mean():.3f}")
    log(f"repeats (an earlier request of the same service within about 30 metres in the 24 hours before): {table['repeat_within_a_day'].mean():.3f}")
    log("open space types: " + str(table["open_space_type"].value_counts().head(12).to_dict()))
    log("open space owners: " + str(table["open_space_owner"].value_counts().head(8).to_dict()))
    log("trash days: " + str(table["trash_day"].value_counts().head(12).to_dict()))
    return table


def load_labels(case_ids: pd.Series) -> pd.DataFrame:
    """The labels of the given cases, in their order. Missing cases get empty labels."""
    table = pd.read_parquet(LABELS).drop_duplicates("case_id").set_index("case_id")
    return table.reindex(case_ids.astype(str).to_numpy()).reset_index(drop=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["fetch", "build"])
    args = parser.parse_args(argv)
    fetch() if args.command == "fetch" else build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
