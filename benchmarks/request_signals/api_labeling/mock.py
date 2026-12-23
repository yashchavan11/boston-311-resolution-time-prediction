"""A stand-in for Anthropic's API that makes no call and costs nothing. ``openai_mock.py`` is the same for OpenAI.

It answers ``client.beta.messages.create`` the way the documentation says the API answers, for two purposes:

1. to check the request before any money is spent. The mock refuses the request shapes the documentation lists as
   errors on the chosen model: sampling parameters, a thinking budget or disabled thinking, forced tool choice, a
   prefilled assistant turn, an unknown model name, the deprecated output_format parameter, a fallback parameter
   without its beta flag or on a model that has none. It is stricter than the API in three places, on purpose: it
   refuses any sampling parameter (the API refuses non-default values), it accepts only the few schema keywords
   these labels use (the API accepts more), so that a change to a schema gets looked at, and it refuses a request
   that carries another provider's parameters, so that a request built for one provider is never sent to the other.
2. to exercise everything that reads a reply, including the replies that must not be used.

Its labels are not a model's. They come from the kind each invented report was written to describe.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Dict, Optional

from benchmarks.request_signals.api_labeling import invented, schema

KNOWN_MODELS = {"claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-haiku-5-5"}
MODELS_WITH_A_FALLBACK = {"claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6"}
ALLOWED_SCHEMA_KEYWORDS = {"type", "properties", "required", "additionalProperties", "enum", "items", "description"}
OPENAI_ONLY = ("instructions", "input", "text", "reasoning", "max_output_tokens", "store")
KIND_TO_BLOCKED = dict(invented.PARKING_KINDS)
IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}


class MockBadRequest(ValueError):
    """What the API would answer with HTTP 400."""


def check_schema(node) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "properties":
                for child in value.values():
                    check_schema(child)
                continue
            if key not in ALLOWED_SCHEMA_KEYWORDS:
                raise MockBadRequest(f"schema keyword {key!r} is not plain JSON Schema")
            check_schema(value)
    elif isinstance(node, list):
        for item in node:
            check_schema(item)


_check_schema = check_schema


def service_of(label_schema: Dict) -> str:
    """Which service a label schema belongs to. A schema that is none of them is refused: the mock answers only for labels it knows."""
    for service in schema.SERVICES:
        if label_schema == schema.schema_for(service):
            return service
    raise MockBadRequest("the schema is not one of this project's label schemas")


def check_request(kwargs: Dict) -> None:
    """Raise ``MockBadRequest`` for a request the documentation says the API rejects on these models."""
    for name in OPENAI_ONLY:
        if name in kwargs:
            raise MockBadRequest(f"{name} is a parameter of another provider's API: this request was not built for Anthropic")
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
    for message in messages:
        for block in message.get("content") if isinstance(message.get("content"), list) else []:
            if block.get("type") == "image":
                source = block.get("source") or {}
                if source.get("type") != "base64" or source.get("media_type") not in IMAGE_TYPES or not source.get("data"):
                    raise MockBadRequest("an image block needs a base64 source with a media type of JPEG, PNG, GIF or WebP")
            elif block.get("type") != "text":
                raise MockBadRequest(f"content block of type {block.get('type')!r} is not one this request should carry")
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
        check_schema(fmt.get("schema"))


def tokens(text: str) -> int:
    return max(1, round(len(text) / 3.5))


_tokens = tokens


def sentence_of(wrapped: str) -> str:
    return wrapped.replace("<report>\n", "").replace("\n</report>", "")


def reply_text(service: str, kind: Optional[str], how: Optional[str], has_picture: bool, has_text: bool) -> Optional[str]:
    """The text a stand-in returns for one report: the label it was written to get, or one of the replies that must not be used."""
    rests_on = "both" if has_picture and has_text else "the picture" if has_picture else "the text"
    good = invented.expected_label(service, kind, rests_on)
    first = next(iter(schema.service_fields(service)))
    if how == "not json":
        return "The report is about something on the street."
    if how == "outside the lists":
        return json.dumps({**good, first: "a lawn"})
    if how == "contradicts itself":
        return json.dumps({**schema.unlabelled(service), first: schema.service_fields(service)[first][0]})
    if how == "cut":
        return json.dumps(good)[:25]
    return json.dumps(good)


class MockClient:
    """``MockClient(kinds={sentence: kind}, misbehave={sentence: "refusal"})``. Every call is recorded in ``calls``."""

    is_mock = True
    provider = "anthropic"

    def __init__(self, kinds: Optional[Dict[str, str]] = None, misbehave: Optional[Dict[str, str]] = None):
        self.kinds = dict(kinds or {})
        self.misbehave = dict(misbehave or {})
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        check_request(kwargs)
        self.calls.append(kwargs)
        service = service_of(kwargs["output_config"]["format"]["schema"])
        content = kwargs["messages"][-1]["content"]
        wrapped = content[-1]["text"]
        has_picture = any(block.get("type") == "image" for block in content)
        sentence = sentence_of(wrapped)
        system = " ".join(block["text"] for block in kwargs.get("system", []))
        usage = SimpleNamespace(input_tokens=tokens(system) + tokens(wrapped), output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0, iterations=None)
        how = self.misbehave.get(sentence)

        def reply(stop_reason, text=None):
            blocks = [SimpleNamespace(type="thinking", thinking="")] + ([SimpleNamespace(type="text", text=text)] if text is not None else [])
            usage.output_tokens = 40 + (tokens(text) if text else 0)
            return SimpleNamespace(content=blocks, stop_reason=stop_reason, model=kwargs["model"], usage=usage, stop_details=None)

        kind = self.kinds.get(sentence)
        if how == "refusal":
            return reply("refusal")
        if how == "schema_enforcement_failed":
            return reply("schema_enforcement_failed", reply_text(service, kind, "cut", has_picture, bool(sentence)))
        if how == "max_tokens":
            return reply("max_tokens", reply_text(service, kind, "cut", has_picture, bool(sentence)))
        return reply("end_turn", reply_text(service, kind, how, has_picture, bool(sentence)))
