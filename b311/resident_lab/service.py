"""Local request controller. No retained requests or request cache."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import threading
import time

from .answers import answer, boolean, manual, must
from .sources import (
    BLOCKED_WINDOWS, HELD_SERVICES, Observation, Refused, SingleCase, UTC,
    BETA_PATH, PAGES, BOSTON, safe_body, connection,
)

# Fixed invented situations. The client gets a choice of issues, never a
# gallery of real records. None of these actions sends a network request.
EXAMPLES = {
    "street": ("Street Light Outage", "open", 12., "A single street lamp went dark by a crosswalk"),
    "road": ("Pothole", "open", .5, "Deep hole in the road along a crossing"),
    "rubbish": ("Litter & Debris", "open", 4., "Litter and broken glass on a sidewalk"),
    "park": ("Park Groundskeeping", "closed", 48., ""),
    "tree": ("Fallen Tree or Branches", "transferred", 10., ""),
    "sidewalk": ("Sidewalk Repair", "reopened", 36., ""),
    "bin": ("Missed Waste Pick-up", "open", .25, "A trash bin was missed during the pickup"),
    "prune": ("Pruning Request", "open", 730., ""),
    "sign": ("Street Light Knockdown", "unknown", 8., ""),
    "overflow": ("Overflowing Trash", "open", .04, "Overflowing bin"),
}
EXAMPLE_CLOCK = datetime(2026, 12, 27, 17, 0, tzinfo=UTC)


class Board:
    """One public, case-free decision grid. The resident's input never enters its address."""

    def __init__(self, enabled=True):
        if type(enabled) is not bool:
            raise ValueError("Use an explicit publication setting.")
        self.enabled = enabled
        self.payload = None
        self.expires = 0.
        self.lock = threading.Lock()

    def get(self) -> bytes:
        if not self.enabled:
            raise Refused()
        with self.lock:
            if time.monotonic() < self.expires:
                if not self.payload:
                    raise Refused()
                return self.payload
            self.payload = None
            self.expires = time.monotonic() + 30
            conn = connection(PAGES, 8)
            try:
                conn.request("GET", BETA_PATH, headers={
                    "User-Agent": "Boston311IndependentLocalReader/1.0 (shared filing guidance)",
                    "Accept": "application/json", "Accept-Encoding": "identity", "Cache-Control": "no-cache",
                })
                response = conn.getresponse()
                body = safe_body(response, datetime.now(UTC), 131072)
                parsed = json.loads(body)
                if not isinstance(parsed, dict) or set(parsed) != {"schema", "source_utc", "start_utc", "end_utc", "services"}:
                    raise Refused()
                # The unchanged beta reader verifies the full vocabulary, time
                # grid, upper age limit and overlapping release consistency.
                self.payload = body
                self.expires = time.monotonic() + 240.
                return body
            except Exception:
                raise Refused() from None
            finally:
                conn.close()


class Guide:
    def __init__(self, model, *, direct=False, board=False):
        if type(direct) is not bool or type(board) is not bool:
            raise ValueError("Use explicit network settings.")
        if isinstance(model, Fictional) and (direct or board):
            raise ValueError("A fictional walkthrough is offline.")
        self.model = model
        self.direct = direct
        self.board = Board(enabled=board)
        self.public = SingleCase(model.roster, model.clean, enabled=direct)

    def analyze(self, path: str, form: dict):
        now = datetime.now(UTC)
        if path == "/case":
            must(form, ("reference", "filed", "permission", "original", "useWords"))
            original = boolean(form["original"])
            use_words = boolean(form["useWords"])
            observation = self.public.check(form["reference"], form["filed"], boolean(form["permission"]),
                                            original, use_words)
            return answer(observation, original, self.model, allow_words=original and use_words)
        if path == "/manual":
            observation = manual(form, self.model.roster, self.model.clean, now)
            return answer(observation, observation.state == "open", self.model,
                          allow_words=bool(form["words"].strip()))
        if path == "/example":
            must(form, ("example",))
            label = form["example"]
            if type(label) is not str or label not in EXAMPLES:
                raise Refused("invalid")
            name, state, hours, description = EXAMPLES[label]
            service = name if name in self.model.roster else None
            # A synthetic older-than-thirty-days example uses a separate simulated
            # clock outside the protected windows, never a City reference or status.
            anchor = EXAMPLE_CLOCK if hours <= 72 else datetime(2026, 11, 10, 18, tzinfo=UTC)
            opened = anchor - timedelta(hours=hours)
            include = (state == "open" and service and service not in HELD_SERVICES and 5/60 <= hours < 1)
            obs = Observation(service, opened, anchor, state, self.model.clean(description) if include else "",
                              source="example")
            return answer(obs, True, self.model, now=anchor, allow_words=bool(include))
        raise Refused("invalid")

    def options(self):
        return {"direct": self.direct, "services": sorted(self.model.roster),
                "reference": "2026-11-22", "today": datetime.now(BOSTON).date().isoformat(),
                "excluded": [[first.isoformat(), last.isoformat()] for first, last in BLOCKED_WINDOWS],
                "invented": isinstance(self.model, Fictional)}


class Fictional:
    """UI tests and repository demo only. Deliberately cannot serve real inputs."""

    roster = frozenset(row[0] for row in EXAMPLES.values()) | {"Illegal Graffiti"}

    @staticmethod
    def clean(value):
        return "fixture" if value else ""

    @staticmethod
    def forecast(obs, moment, *, allow_words=False):
        if obs.source != "example":
            return {"reason": "quality"}
        return {"reason": "ready", "week": .46, "method": "incumbent", "used_text": False}
