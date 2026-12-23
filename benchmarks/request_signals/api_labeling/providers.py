"""One interface for every provider of a commercial API, so that nothing else in this folder knows which one it talks to.

A provider is a small record: how to build a request and a batch, how to send one request with that provider's
client, how to read the reply, a stand-in client that makes no call, and how the real client would be made.
``label.label_all`` and ``estimate.py`` go through this record only.

Two providers are here, Anthropic and OpenAI. Yash has not said which one his credits are with, so neither is
preferred: the instructions, the label schemas, the locks in ``guard.py`` and the form of an outcome are the
same for both. Adding a third means one builder, one stand-in and one reader, and an entry below.

Nothing in this file makes a call. ``sdk_client`` is reached only through ``label.real_client``, which refuses
until spending is approved. Neither SDK is installed in this project's environment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

from benchmarks.request_signals.api_labeling import build, label, mock, openai_build, openai_mock


@dataclass(frozen=True)
class Provider:
    name: str
    company: str
    documentation_read_on: str
    default_model: str
    models: Tuple[str, ...]
    request: Callable[..., Dict]                 # (item, model, service) -> keyword arguments of one request
    batch: Callable[..., List[Dict]]             # (items, model, service) -> the requests of one batch
    send: Callable[[Any, Dict], Any]             # (client, request) -> the provider's reply
    read: Callable[..., "label.Outcome"]         # (reply, service) -> an outcome
    check: Callable[[Dict], None]                # raises for a request the documentation or this project's rules would not let through
    mock_client: Callable[..., Any]
    sdk_client: Callable[[], Any]
    batch_max_requests: int
    sign_in: str                                 # how credentials reach the SDK. Never a value, only where it comes from


def _anthropic_client():
    import anthropic                             # the official SDK; not installed in this project's environment

    return anthropic.Anthropic()                 # credentials from the environment: `ant auth login`, or ANTHROPIC_API_KEY


def _openai_client():
    import openai                                # the official SDK; not installed in this project's environment

    return openai.OpenAI()                       # credentials from the environment: OPENAI_API_KEY


PROVIDERS: Dict[str, Provider] = {
    "anthropic": Provider(
        name="anthropic", company="Anthropic", documentation_read_on="2026-12-23", default_model=build.MODEL,
        models=("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"),
        request=build.message_request, batch=build.batch_requests,
        send=lambda client, request: client.beta.messages.create(**request), read=label.read_response, check=mock.check_request,
        mock_client=mock.MockClient, sdk_client=_anthropic_client, batch_max_requests=100_000,
        sign_in="`ant auth login`, or the environment variable ANTHROPIC_API_KEY"),
    "openai": Provider(
        name="openai", company="OpenAI", documentation_read_on="2026-12-23", default_model=openai_build.MODEL,
        models=tuple(openai_build.EFFORTS),
        request=openai_build.response_request, batch=openai_build.batch_lines,
        send=lambda client, request: client.responses.create(**request), read=label.read_openai_response, check=openai_mock.check_request,
        mock_client=openai_mock.MockClient, sdk_client=_openai_client, batch_max_requests=openai_build.BATCH_MAX_REQUESTS,
        sign_in="the environment variable OPENAI_API_KEY"),
}


def get(name: str) -> Provider:
    if name not in PROVIDERS:
        raise KeyError(f"there is no provider {name!r}. Providers: {', '.join(PROVIDERS)}")
    return PROVIDERS[name]
