"""Send sentences for labelling and read what comes back, including every way a reply can be unusable.

A reply is used only when the model stopped normally and the label fits the schema. Everything else is recorded
as what it was and never repaired by guessing:

refused          a safety classifier declined (stop_reason "refusal"). Not retried here.
schema_failed    the output never matched the schema (stop_reason "schema_enforcement_failed"). Discarded.
cut_off          the reply hit max_tokens. Discarded.
invalid          anything else: an unexpected stop reason, no text, text that is not JSON, or a label outside its lists.

A model's labels are not a test of a model. They are a thing to compare with a person's labels (the labeling guides).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

from benchmarks.request_signals.api_labeling import build, guard, schema


@dataclass
class Outcome:
    status: str                     # labelled, refused, schema_failed, cut_off or invalid
    label: Optional[Dict]
    model: Optional[str]
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    why: str = ""


def read_response(response) -> Outcome:
    """Turn one API response into an outcome. Reads ``stop_reason`` before any content, as the documentation requires."""
    usage = getattr(response, "usage", None)
    counts = {"input_tokens": int(getattr(usage, "input_tokens", 0) or 0), "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
              "cache_read_tokens": int(getattr(usage, "cache_read_input_tokens", 0) or 0)}
    model = getattr(response, "model", None)
    reason = getattr(response, "stop_reason", None)
    if reason == "refusal":
        return Outcome("refused", None, model, why="the request was declined", **counts)
    if reason == "schema_enforcement_failed":
        return Outcome("schema_failed", None, model, why="the output did not match the schema", **counts)
    if reason == "max_tokens":
        return Outcome("cut_off", None, model, why="the reply was cut off", **counts)
    if reason != "end_turn":
        return Outcome("invalid", None, model, why=f"unexpected stop reason {reason!r}", **counts)
    texts = [block.text for block in getattr(response, "content", []) if getattr(block, "type", None) == "text"]
    if not texts:
        return Outcome("invalid", None, model, why="no text in the reply", **counts)
    try:
        label = json.loads(texts[-1])                       # the last text block holds the JSON
    except json.JSONDecodeError:
        return Outcome("invalid", None, model, why="the reply is not JSON", **counts)
    found = schema.problems(label)
    if found:
        return Outcome("invalid", None, model, why="; ".join(found), **counts)
    return Outcome("labelled", label, model, **counts)


def real_client():
    """The Anthropic SDK's client. Refused until spending is approved, and written from the documentation without ever having been run."""
    guard.require_spending_approved("Creating a client for the commercial API")
    import anthropic                                         # the official SDK; not installed in this project's environment

    return anthropic.Anthropic()                             # credentials from the environment: `ant auth login`, or ANTHROPIC_API_KEY


def label_all(client, items: List[guard.SyntheticText], model: str = build.MODEL) -> List[Outcome]:
    """Label invented sentences one request at a time. With anything but the mock client this needs spending approval."""
    guard.require_synthetic(items)
    if not getattr(client, "is_mock", False):
        guard.require_spending_approved(f"Labelling {len(items)} sentences through the commercial API")
    return [read_response(client.beta.messages.create(**build.message_request(item, model))) for item in items]


def tally(outcomes: List[Outcome]) -> Dict:
    """Counts by status and the tokens used, for a report."""
    out = {"requests": len(outcomes), "input_tokens": sum(o.input_tokens for o in outcomes), "output_tokens": sum(o.output_tokens for o in outcomes),
           "cache_read_tokens": sum(o.cache_read_tokens for o in outcomes)}
    for status in ("labelled", "refused", "schema_failed", "cut_off", "invalid"):
        out[status] = sum(1 for o in outcomes if o.status == status)
    return out
