"""Fetch the two public inputs that are not in the folder of daily copies: the City's legacy yearly files and the Open Space layer.

Both come from the City's open data catalog (data.boston.gov), by the documented catalog call and the download
address it lists. Nothing else is contacted. The requests go through the daily collector's own network code: a
plain GET, redirects followed only to the City's file storage, a bounded number of retries, a stop on refusal.
There is a pause between downloads, so that the whole fetch stays far under ten requests a minute.

    python -m benchmarks.request_signals.prospective.fetch --legacy <folder> [--layer <file>]

The legacy files hold columns the evaluation never reads (address text, closure notes written by staff, photo
links). They are public files of the City. They are kept only for the length of the job that fetched them.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from b311.catalog import LEGACY, parse_catalog
from benchmarks.request_signals.daily_collection import collect
from benchmarks.request_signals.prospective.data import LEGACY_YEARS

OPEN_SPACE_URL = "https://data.boston.gov/dataset/66a3324e-066f-4caf-897b-a2b4dcb8bc42/resource/ccc038ce-5602-42d0-b4c6-87f60c116ea3/download/open_space.geojson"
PAUSE_SECONDS = 10


def legacy_files(folder: Path, years: Sequence[int] = LEGACY_YEARS, sleep=time.sleep, log=print, catalog_url: str = collect.CATALOG_URL,
                 allowed_hosts=collect.ALLOWED_HOSTS, storage_hosts=collect.STORAGE_HOSTS) -> List[Dict[str, Any]]:
    """Download the legacy file of each year into ``folder`` as legacy_<year>.csv. Returns what was fetched: address-free facts only."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    errors: List[Dict[str, Any]] = []

    def read() -> Dict[str, Any]:
        with collect._open(catalog_url, allowed_hosts, collect.TIMEOUT) as response:
            return parse_catalog(json.loads(response.read().decode("utf-8")))

    catalog = collect.attempt(read, "reading the catalog", sleep, errors)
    by_year = {resource.year: resource for resource in catalog["resources"] if resource.family == LEGACY}
    missing = [year for year in years if year not in by_year]
    if missing:
        raise collect.CollectionFailed("the catalog lists no legacy file for " + ", ".join(str(year) for year in missing))
    fetched = []
    for year in years:
        sleep(PAUSE_SECONDS)
        resource = by_year[year]
        target = folder / f"legacy_{year}.csv"
        got = collect.attempt(lambda: collect.download(resource.url, target, allowed_hosts, storage_hosts=storage_hosts), f"downloading the legacy file of {year}", sleep, errors)
        fetched.append({"year": year, "sha256": got["sha256"], "size_bytes": got["size_bytes"], "catalog_last_modified": resource.catalog_last_modified})
        log(f"  legacy {year}: {got['size_bytes'] / 1e6:,.0f} MB")                                       # safe: the size of a public file
    (folder / "legacy_manifest.json").write_text(json.dumps({"fetched_at_utc": collect.stamp(collect.utc_now()), "files": fetched, "network_errors": errors}, indent=1) + "\n",
                                                 encoding="utf-8")
    return fetched


def open_space_layer(target: Path, sleep=time.sleep, url: str = OPEN_SPACE_URL, allowed_hosts=collect.ALLOWED_HOSTS, storage_hosts=collect.STORAGE_HOSTS) -> Dict[str, Any]:
    """Download the City's Open Space layer as it is published now. Whether it is the copy the protocol names is for the caller to check."""
    errors: List[Dict[str, Any]] = []
    return collect.attempt(lambda: collect.download(url, Path(target), allowed_hosts, storage_hosts=storage_hosts), "downloading the Open Space layer", sleep, errors)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--legacy", type=Path, help="folder for the legacy yearly files")
    parser.add_argument("--layer", type=Path, help="where to write the Open Space layer as published now")
    args = parser.parse_args(argv)
    if args.legacy:
        legacy_files(args.legacy)
    if args.layer:
        got = open_space_layer(args.layer)
        print(f"Open Space layer: {got['size_bytes']:,} bytes, sha256 {got['sha256']}")                  # safe: facts about a public file
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
