"""A stand-in for the commercial API that makes no call and costs nothing.

It answers ``client.beta.messages.create`` the way the documentation says the API answers, for two purposes:

1. to check the request before any money is spent. The mock refuses the request shapes the documentation lists as
   errors on the chosen model: sampling parameters, a thinking budget or disabled thinking, forced tool choice, a
   prefilled assistant turn, an unknown model name, the deprecated output_format parameter, a fallback parameter
   without its beta flag or on a model that has none. It is stricter than the API in two places, on purpose: it
   refuses any sampling parameter (the API refuses non-default values), and it accepts only the few schema
   keywords this label uses (the API accepts more), so that a change to the schema gets looked at.
2. to exercise everything that reads a reply, including the replies that must not be used.

Its labels are not a model's. They come from the kind each invented sentence was written to describe.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Dict, Optional

from benchmarks.request_signals.api_labeling import schema

KNOWN_MODELS = {"claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-haiku-5-5"}
MODELS_WITH_A_FALLBACK = {"claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6"}
ALLOWED_SCHEMA_KEYWORDS = {"type", "properties", "required", "additionalProperties", "enum", "items", "description"}
KIND_TO_BLOCKED = {"bike lane": "bike lane", "hydrant": "fire hydrant", "crosswalk": "crosswalk", "ramp": "pedestrian ramp or accessible space",
                   "travel lane": "travel lane", "something else": "other"}


class MockBadRequest(ValueError):
    """What the API would answer with HTTP 400."""


def _check_schema(node) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "properties":
                for child in value.values():
                    _check_schema(child)
                continue
            if key not in ALLOWED_SCHEMA_KEYWORDS:
                raise MockBadRequest(f"schema keyword {key!r} is not plain JSON Schema")
            _check_schema(value)
    elif isinstance(node, list):
        for item in node:
            _check_schema(item)


def check_request(kwargs: Dict) -> None:
    """Raise ``MockBadRequest`` for a request the documentation says the API rejects on these models."""
    if kwargs.get("model") not in KNOWN_MODELS:
        raise MockBadRequest(f"unknown model {kwargs.get('model')!r}")
    for name in ("temperature", "top_p", "top_k"):
        if name in kwargs:
            raise MockBadRequest(f"{name} is not accepted on this model")
    thinking = kwargs.get("thinking")
    if thinking is not None and thinking.get("type") != "adaptive":
        raise MockBadRequest("thinking can only be adaptive on this model")
    if "budget_tokens" in (thinking or {}):
        raise MockBadRequest("a thinking budget is not accepted on this model")
    if (kwargs.get("tool_choice") or {}).get("type") in ("any", "tool"):
        raise MockBadRequest("forced tool choice is not supported on this model")
    messages = kwargs.get("messages") or []
    if not messages or messages[0].get("role") != "user":
        raise MockBadRequest("the first message must be from the user")
    if messages[-1].get("role") == "assistant":
        raise MockBadRequest("a prefilled assistant turn is not accepted on this model")
    if "max_tokens" not in kwargs:
        raise MockBadRequest("max_tokens is required")
    if "output_format" in kwargs:
        raise MockBadRequest("output_format is deprecated: use output_config.format")
    if "fallbacks" in kwargs and kwargs["model"] not in MODELS_WITH_A_FALLBACK:
        raise MockBadRequest("this model has no server-side fallback")
    if kwargs.get("fallbacks") == "default" and "server-side-fallback-2026-07-01" not in kwargs.get("betas", []):
        raise MockBadRequest("fallbacks needs its beta flag")
    fmt = (kwargs.get("output_config") or {}).get("format")
    if fmt is not None:
        if fmt.get("type") != "json_schema":
            raise MockBadRequest("output_config.format must be a json_schema")
        _check_schema(fmt.get("schema"))


def _tokens(text: str) -> int:
    return max(1, round(len(text) / 3.5))


class MockClient:
    """``MockClient(kinds={sentence: kind}, misbehave={sentence: "refusal"})``. Every call is recorded in ``calls``."""

    is_mock = True

    def __init__(self, kinds: Optional[Dict[str, str]] = None, misbehave: Optional[Dict[str, str]] = None):
        self.kinds = dict(kinds or {})
        self.misbehave = dict(misbehave or {})
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        check_request(kwargs)
        self.calls.append(kwargs)
        wrapped = kwargs["messages"][-1]["content"][0]["text"]
        sentence = wrapped.replace("<report>\n", "").replace("\n</report>", "")
        system = " ".join(block["text"] for block in kwargs.get("system", []))
        usage = SimpleNamespace(input_tokens=_tokens(system) + _tokens(wrapped), output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0, iterations=None)
        how = self.misbehave.get(sentence)

        def reply(stop_reason, text=None):
            content = [SimpleNamespace(type="thinking", thinking="")] + ([SimpleNamespace(type="text", text=text)] if text is not None else [])
            usage.output_tokens = 40 + (_tokens(text) if text else 0)
            return SimpleNamespace(content=content, stop_reason=stop_reason, model=kwargs["model"], usage=usage, stop_details=None)

        if how == "refusal":
            return reply("refusal")
        if how == "schema_enforcement_failed":
            return reply("schema_enforcement_failed", '{"what_is_blocked": ')
        if how == "max_tokens":
            return reply("max_tokens", '{"what_is_blocked": "bike la')
        if how == "not json":
            return reply("end_turn", "The vehicle is in the bike lane.")
        if how == "outside the lists":
            return reply("end_turn", json.dumps({**{name: values[-1] for name, values in schema.FIELDS.items()}, "what_is_blocked": "a lawn"}))
        label = {name: values[-1] for name, values in schema.FIELDS.items()}          # "cannot tell" or "none stated" everywhere
        label["what_is_blocked"] = KIND_TO_BLOCKED.get(self.kinds.get(sentence), "cannot tell")
        return reply("end_turn", json.dumps(label))
