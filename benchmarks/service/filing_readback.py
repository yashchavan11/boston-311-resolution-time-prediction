"""Exercise an isolated, read-only consumer of the generated private filing batch.

The two generations are the writer's independently verified approval. This
reader cannot select the most recent arbitrary object, fall back to Pages,
alter the filing clock, or make the test input eligible for a live request.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re

from deploy.reader import filing as contract


UTC = timezone.utc
SCOPE = "generated-filing-trial-v1"
OBSERVATION = datetime(2026, 10, 21, 19, 30, tzinfo=UTC)
EXPECTED = "3b55c81a716ff14d026b574d21b04ebf573bcb32c3341b5225548d6316e18361"
EXPECTED_PROOF = json.dumps(
    dict(scope=SCOPE, source="2026-10-21T19:00:00Z", grid_sha256=EXPECTED, slots=425),
    sort_keys=True, ensure_ascii=True, separators=(",", ":"),
).encode("ascii")


def require(ok):
    if not ok:
        raise ValueError("Unavailable private test release")


@dataclass(frozen=True, slots=True)
class Release:
    marker: str
    grid: str

    def __post_init__(self):
        for version in (self.marker, self.grid):
            require(type(version) is str and re.fullmatch(r"[1-9][0-9]{0,19}", version))


def rehearse(fetch, release: Release):
    """Strict receipt, exact byte parity and rejection at the real observation time."""
    require(type(release) is Release)
    marker = fetch("published.json", release.marker, len(EXPECTED_PROOF))
    require(type(marker) is bytes and marker == EXPECTED_PROOF)
    raw = fetch("grid.json", release.grid, contract.LIMIT)
    require(type(raw) is bytes and 0 < len(raw) <= contract.LIMIT)
    require(hashlib.sha256(raw).hexdigest() == EXPECTED)
    grid = contract._verified_grid(raw, EXPECTED, OBSERVATION)
    require(grid.start == OBSERVATION and grid.source.strftime(contract.CLOCK) == "2026-10-21T19:00:00Z")
    require(len(grid.rows) == 23 and len(grid.rows[0]) == 425)
    require(all(k == "x" for k in grid.rows[contract.SERVICES.index(contract.HELD)]))
    require(grid.end - grid.source < contract.MAX_AGE)
    for now in (grid.end, datetime.now(UTC)):
        require(now >= grid.end)
        try:
            contract._verified_grid(raw, EXPECTED, now)
        except ValueError:
            continue
        raise ValueError("An expired fixture was accepted")
    return {"scope": "generated-reader-trial-v1", "receipt": True, "expired_refused": True, "grid": EXPECTED}
