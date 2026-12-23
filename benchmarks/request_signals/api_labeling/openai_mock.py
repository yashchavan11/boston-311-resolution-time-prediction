"""A stand-in for OpenAI's API that makes no call and costs nothing. ``mock.py`` is the same for Anthropic.

It answers ``client.responses.create`` with objects shaped like the ones the documentation shows, for the same
two purposes: to check a request before any money is spent, and to exercise everything that reads a reply.

What it refuses comes from the documentation read on 23 December 2026:

- a model it does not know, and a reasoning effort the model's page does not list (the two larger models have
  no "none")
- a format that is not a strict JSON schema with a name, and a schema strict mode does not take: a property that
  is not required, or an object that allows other properties

It is stricter than the API in five places, on purpose:

- temperature and top_p are refused outright. The documentation says they fail on at least one current model
  family and gives no general rule
- only the few schema keywords these labels use are accepted, so that a change to a schema gets looked at
- ``store`` must be false and ``max_output_tokens`` must be set: both are rules of this project, not of the API
- the Chat Completions parameter ``response_format`` and every Anthropic parameter are refused, so that a
  request built for another API is never sent to this one
- a picture must be a base64 data URL, never a link to somewhere else

Its labels are not a model's. They come from the kind each invented report was written to describe.
"""
from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Dict, Optional

from benchmarks.request_signals.api_labeling import mock, openai_build

KNOWN_MODELS = set(openai_build.EFFORTS)
ANTHROPIC_ONLY = ("system", "messages", "max_tokens", "output_config", "betas", "fallbacks", "thinking")
DETAILS = {"low", "high", "original", "auto"}
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
MockBadRequest = mock.MockBadRequest


def check_strict(node, where: str = "the schema") -> None:
    """Strict mode: every property of every object is required, and no object allows other properties."""
    if isinstance(node, dict):
        if node.get("type") == "object":
            properties = node.get("properties") or {}
            if node.get("additionalProperties") is not False:
                raise MockBadRequest(f"{where}: strict mode needs additionalProperties false on every object")
            if sorted(node.get("required") or []) != sorted(properties):
                raise MockBadRequest(f"{where}: strict mode needs every property listed as required")
            for name, child in properties.items():
                check_strict(child, f"{where}.{name}")


def check_request(kwargs: Dict) -> None:
    """Raise ``MockBadRequest`` for a request the documentation, or this project's own rules, would not let through."""
    for name in ANTHROPIC_ONLY:
        if name in kwargs:
            raise MockBadRequest(f"{name} is a parameter of another provider's API: this request was not built for OpenAI")
    if "response_format" in kwargs:
        raise MockBadRequest("response_format belongs to Chat Completions: the Responses API takes text.format")
    model = kwargs.get("model")
    if model not in KNOWN_MODELS:
        raise MockBadRequest(f"unknown model {model!r}")
    for name in ("temperature", "top_p"):
        if name in kwargs:
            raise MockBadRequest(f"{name} is not sent on these models")
    effort = (kwargs.get("reasoning") or {}).get("effort")
    if effort is not None and effort not in openai_build.EFFORTS[model]:
        raise MockBadRequest(f"reasoning effort {effort!r} is not listed for {model}")
    if "max_output_tokens" not in kwargs:
        raise MockBadRequest("max_output_tokens must be set: a reply without a ceiling is not sent from this project")
    if kwargs.get("store") is not False:
        raise MockBadRequest("store must be false: nothing is to be kept as application state")
    if not isinstance(kwargs.get("instructions"), str) or not kwargs["instructions"].strip():
        raise MockBadRequest("instructions are missing")
    messages = kwargs.get("input")
    if not isinstance(messages, list) or not messages or messages[0].get("role") != "user":
        raise MockBadRequest("input must be a list that starts with a user message")
    if messages[-1].get("role") == "assistant":
        raise MockBadRequest("the input must not end with an assistant message")
    for message in messages:
        for item in message.get("content") if isinstance(message.get("content"), list) else []:
            if item.get("type") == "input_image":
                if not str(item.get("image_url", "")).startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
                    raise MockBadRequest("a picture travels as a base64 data URL, never as a link")
                if item.get("detail", "auto") not in DETAILS:
                    raise MockBadRequest(f"detail {item.get('detail')!r} is not one of low, high, original, auto")
            elif item.get("type") != "input_text":
                raise MockBadRequest(f"content item of type {item.get('type')!r} is not one this request should carry")
    fmt = (kwargs.get("text") or {}).get("format")
    if not fmt or fmt.get("type") != "json_schema":
        raise MockBadRequest("text.format must be a json_schema")
    if fmt.get("strict") is not True:
        raise MockBadRequest("text.format.strict must be true")
    if not NAME.fullmatch(str(fmt.get("name", ""))):
        raise MockBadRequest("text.format needs a name of letters, digits, underscores or dashes")
    mock.check_schema(fmt.get("schema"))
    check_strict(fmt.get("schema"))


class MockClient:
    """``MockClient(kinds={sentence: kind}, misbehave={sentence: "refusal"})``. Every call is recorded in ``calls``."""

    is_mock = True
    provider = "openai"

    def __init__(self, kinds: Optional[Dict[str, str]] = None, misbehave: Optional[Dict[str, str]] = None):
        self.kinds = dict(kinds or {})
        self.misbehave = dict(misbehave or {})
        self.calls = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        check_request(kwargs)
        self.calls.append(kwargs)
        service = mock.service_of(kwargs["text"]["format"]["schema"])
        content = kwargs["input"][-1]["content"]
        wrapped = content[-1]["text"]
        has_picture = any(item.get("type") == "input_image" for item in content)
        sentence = mock.sentence_of(wrapped)
        how = self.misbehave.get(sentence)
        kind = self.kinds.get(sentence)
        reasoning = 40

        def reply(status, text=None, refusal=None, reason=None):
            parts = []
            if text is not None:
                parts.append(SimpleNamespace(type="output_text", text=text))
            if refusal is not None:
                parts.append(SimpleNamespace(type="refusal", refusal=refusal))
            output = [SimpleNamespace(type="reasoning", summary=[])] + ([SimpleNamespace(type="message", role="assistant", content=parts)] if parts else [])
            visible = mock.tokens(text) if text else 0
            usage = SimpleNamespace(input_tokens=mock.tokens(kwargs["instructions"]) + mock.tokens(wrapped),
                                    input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
                                    output_tokens=reasoning + visible, output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning))
            usage.total_tokens = usage.input_tokens + usage.output_tokens
            return SimpleNamespace(status=status, incomplete_details=SimpleNamespace(reason=reason) if reason else None, model=kwargs["model"], output=output, usage=usage)

        if how == "refusal":
            return reply("completed", refusal="I can't help with that.")
        if how == "content_filter":
            return reply("incomplete", reason="content_filter")
        if how == "max_output_tokens":
            return reply("incomplete", text=mock.reply_text(service, kind, "cut", has_picture, bool(sentence)), reason="max_output_tokens")
        return reply("completed", text=mock.reply_text(service, kind, how, has_picture, bool(sentence)))
