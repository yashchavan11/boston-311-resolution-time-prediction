"""Send invented reports for labelling and read what comes back, including every way a reply can be unusable.

One loop for every provider: ``label_all`` builds each request with the provider's own builder, sends it with the
provider's own call, and reads the reply with the provider's own reader (``providers.py``). The outcome has the
same form whichever provider answered.

A reply is used only when the model finished normally and the label fits the schema and does not contradict
itself. Everything else is recorded as what it was and never repaired by guessing:

refused          the provider declined. Anthropic: stop_reason "refusal". OpenAI: a "refusal" item in the reply,
                 or status "incomplete" with the reason "content_filter". Not retried here.
schema_failed    Anthropic only: the output never matched the schema (stop_reason "schema_enforcement_failed").
cut_off          the reply hit its ceiling. Anthropic: stop_reason "max_tokens". OpenAI: status "incomplete" with
                 the reason "max_output_tokens". Discarded.
invalid          anything else: an unexpected stop reason or status, no text, text that is not JSON, a label
                 outside its lists, or a label that contradicts itself (not labelled, yet fields filled in).

A model's labels are not a test of a model. They are a thing to compare with a person's labels (the labeling guides).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

from benchmarks.request_signals.api_labeling import guard, schema

STATUSES = ("labelled", "refused", "schema_failed", "cut_off", "invalid")


@dataclass
class Outcome:
    status: str                     # one of STATUSES
    label: Optional[Dict]
    model: Optional[str]
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    why: str = ""
    provider: str = "anthropic"
    thinking_tokens: int = 0        # reported by OpenAI as reasoning tokens. Anthropic does not report them apart from the output


def _label_from(text: str, service: str, model, counts: Dict, provider: str) -> Outcome:
    try:
        label = json.loads(text)
    except json.JSONDecodeError:
        return Outcome("invalid", None, model, why="the reply is not JSON", provider=provider, **counts)
    found = schema.problems(label, service)
    if found:
        return Outcome("invalid", None, model, why="; ".join(found), provider=provider, **counts)
    return Outcome("labelled", label, model, provider=provider, **counts)


def read_response(response, service: str = schema.DEFAULT_SERVICE) -> Outcome:
    """Turn one Anthropic response into an outcome. Reads ``stop_reason`` before any content, as the documentation requires."""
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
    return _label_from(texts[-1], service, model, counts, "anthropic")           # the last text block holds the JSON


def read_openai_response(response, service: str = schema.DEFAULT_SERVICE) -> Outcome:
    """Turn one OpenAI response into an outcome. Reads the status and any refusal before any text."""
    usage = getattr(response, "usage", None)
    counts = {"input_tokens": int(getattr(usage, "input_tokens", 0) or 0), "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
              "cache_read_tokens": int(getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0),
              "thinking_tokens": int(getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", 0) or 0)}
    model = getattr(response, "model", None)
    status = getattr(response, "status", None)
    made = lambda kind, why: Outcome(kind, None, model, why=why, provider="openai", **counts)
    if status == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if reason == "max_output_tokens":
            return made("cut_off", "the reply was cut off")
        if reason == "content_filter":
            return made("refused", "the reply was stopped by the content filter")
        return made("invalid", f"incomplete for the reason {reason!r}")
    if status != "completed":
        return made("invalid", f"unexpected status {status!r}")
    parts = [part for item in getattr(response, "output", []) or [] if getattr(item, "type", None) == "message" for part in getattr(item, "content", []) or []]
    if any(getattr(part, "type", None) == "refusal" for part in parts):
        return made("refused", "the request was declined")
    texts = [part.text for part in parts if getattr(part, "type", None) == "output_text"]
    if not texts:
        return made("invalid", "no text in the reply")
    return _label_from(texts[-1], service, model, counts, "openai")


def real_client(provider: str = "anthropic"):
    """A provider's own SDK client. Refused until spending is approved, and written from the documentation without ever having been run."""
    from benchmarks.request_signals.api_labeling import providers

    guard.require_spending_approved(f"Creating a client for {providers.get(provider).company}'s API")
    return providers.get(provider).sdk_client()


def label_all(client, items: List[guard.SyntheticText], model: Optional[str] = None, provider: str = "anthropic", service: str = schema.DEFAULT_SERVICE) -> List[Outcome]:
    """Label invented reports one request at a time. With anything but a mock client this needs spending approval."""
    from benchmarks.request_signals.api_labeling import providers

    guard.require_synthetic(items)
    chosen = providers.get(provider)
    if not getattr(client, "is_mock", False):
        guard.require_spending_approved(f"Labelling {len(items)} reports through {chosen.company}'s API")
    if getattr(client, "provider", provider) != provider:
        raise ValueError(f"this client answers for {client.provider}, and the requests would be built for {provider}")
    return [chosen.read(chosen.send(client, chosen.request(item, model or chosen.default_model, service)), service) for item in items]


def tally(outcomes: List[Outcome]) -> Dict:
    """Counts by status and the tokens used, for a report."""
    out = {"requests": len(outcomes), "input_tokens": sum(o.input_tokens for o in outcomes), "output_tokens": sum(o.output_tokens for o in outcomes),
           "cache_read_tokens": sum(o.cache_read_tokens for o in outcomes)}
    for status in STATUSES:
        out[status] = sum(1 for o in outcomes if o.status == status)
    return out
