"""Discover the City of Boston 311 resources at runtime.

The City publishes one CSV per calendar year for the legacy system, plus a
single CSV for the new system. Resource names, download URLs and even the
set of files change over time (the download URL of the live files contains
a temporary filename that changes on every refresh), so nothing here is
hardcoded except the dataset identifier. Everything else is read from the
CKAN catalog each time.

Everything returned by the catalog is treated as data. Names and
descriptions are only ever matched against fixed patterns.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlsplit

import requests

CKAN_BASE = "https://data.boston.gov/api/3/action"
DATASET_ID = "311-service-requests"
USER_AGENT = "boston311-closure-estimator/0.1 (open data research client)"

# Source families. A "family" is a group of files sharing one schema.
LEGACY = "legacy"
NEW_SYSTEM = "new_system"
UNKNOWN_CSV = "unknown_csv"
DOCUMENTATION = "documentation"

_LEGACY_NAME = re.compile(r"^\s*311\s+service\s+requests\s*-\s*(\d{4})\s*$", re.IGNORECASE)
_NEW_SYSTEM_NAME = re.compile(r"new\s+system", re.IGNORECASE)


@dataclass(frozen=True)
class Resource:
    """One file listed in the City's catalog."""

    resource_id: str
    name: str
    family: str
    year: Optional[int]
    format: str
    url: str
    catalog_last_modified: Optional[str]
    catalog_size_bytes: Optional[int]
    datastore_active: bool
    catalog_hash: Optional[str] = None

    @property
    def source_key(self) -> str:
        """Stable short label, e.g. ``legacy_2026`` or ``new_system``."""
        if self.family == LEGACY:
            return f"legacy_{self.year}"
        if self.family == NEW_SYSTEM:
            return "new_system"
        return f"{self.family}_{self.resource_id[:8]}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["source_key"] = self.source_key
        return d


def classify(name: Optional[str], fmt: Optional[str]) -> tuple[str, Optional[int]]:
    """Decide which family a catalog entry belongs to from its name and format."""
    is_csv = (fmt or "").strip().upper() == "CSV"
    if not is_csv:
        return DOCUMENTATION, None
    text = name or ""
    m = _LEGACY_NAME.match(text)
    if m:
        return LEGACY, int(m.group(1))
    if _NEW_SYSTEM_NAME.search(text):
        return NEW_SYSTEM, None
    # A CSV we do not recognise. Never dropped silently: the caller reports it
    # so that a new release from the City is noticed.
    return UNKNOWN_CSV, None


def require_official(url: str) -> None:
    """Check the origin before every hop. Temporary resource paths may change."""
    if (not isinstance(url, str) or not url.isascii() or not url.isprintable()
            or "\\" in url or any(c.isspace() for c in url)):
        raise ValueError("Invalid City resource origin")
    parts = urlsplit(url)
    if (parts.scheme != "https" or parts.netloc.lower() not in {"data.boston.gov", "data.boston.gov:443"}
            or parts.fragment or not parts.path.startswith("/")):
        raise ValueError("Invalid City resource origin")


def city_get(session, url, **options):
    """Follow only bounded, same-origin redirects, validating before sending."""
    for _ in range(4):
        require_official(url)
        response = session.get(url, allow_redirects=False, **options)
        try:
            require_official(response.url)
            if response.status_code == 200:
                return response
            if response.status_code not in (301, 302, 303, 307, 308):
                response.raise_for_status()
                raise ValueError("Expected one complete City response")
            target = response.headers.get("Location")
            if not target or not target.isprintable() or any(c.isspace() for c in target):
                raise ValueError("Invalid City redirect")
            url = urljoin(url, target)
            options.pop("params", None)
        except BaseException:
            response.close()
            raise
        response.close()
    raise ValueError("Too many City redirects")


def parse_catalog(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a raw ``package_show`` response into dataset metadata and resources."""
    if payload.get("success") is not True:
        raise RuntimeError("CKAN reported failure")
    result = payload["result"]
    resources: List[Resource] = []
    for item in result.get("resources", []):
        family, year = classify(item.get("name"), item.get("format"))
        size = item.get("size")
        resources.append(
            Resource(
                resource_id=item["id"] if isinstance(item["id"], str) else "",
                name=(item.get("name") or "").strip(),
                family=family,
                year=year,
                format=(item.get("format") or "").strip(),
                url=str(item.get("url") or ""),
                catalog_last_modified=item.get("last_modified"),
                catalog_size_bytes=int(size) if isinstance(size, (int, float)) else None,
                datastore_active=bool(item.get("datastore_active")),
                catalog_hash=item.get("hash"),
            )
        )
    return {
        "dataset_id": result.get("id"),
        "dataset_name": result.get("name"),
        "title": result.get("title"),
        "license_id": result.get("license_id"),
        "license_title": result.get("license_title"),
        "license_url": result.get("license_url"),
        "is_open": bool(result.get("isopen")),
        "update_frequency": result.get("accrual_periodicity"),
        "metadata_modified": result.get("metadata_modified"),
        "resources": resources,
    }


def fetch_catalog(session: Optional[requests.Session] = None, timeout: float = 60.0) -> Dict[str, Any]:
    """Download the raw catalog entry for the 311 dataset."""
    sess = session or requests.Session()
    from b311.ops.publish import strict_json
    resp = city_get(
        sess,
        f"{CKAN_BASE}/package_show",
        params={"id": DATASET_ID},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    try:
        return strict_json(resp.content)
    finally:
        resp.close()


def data_resources(catalog: Dict[str, Any]) -> List[Resource]:
    """The CSV resources we know how to read, oldest legacy year first."""
    known = [r for r in catalog["resources"] if r.family in (LEGACY, NEW_SYSTEM)]
    return sorted(known, key=lambda r: (r.family != LEGACY, r.year or 0))


def unknown_resources(catalog: Dict[str, Any]) -> List[Resource]:
    """CSV files whose name matches no known pattern. These need a human look."""
    return [r for r in catalog["resources"] if r.family == UNKNOWN_CSV]
