"""Build the request for one invented report, for OpenAI's Responses API. Pure functions: nothing here imports an SDK or touches the network.

The instructions and the label schema are the ones Anthropic's request carries (``build.instructions_for``,
``schema.schema_for``). Only the shape around them differs.

The shapes follow OpenAI's documentation as read on 23 December 2026 (developers.openai.com/api/docs: the
structured outputs, reasoning, batch, images and data guides, the models page, and the reference of the
"create a response" method). The reference page is very long and was not read to its end. What rests on a part
that was read as a summary and not word for word is marked "(summary)" below, and the first approved run should
treat each of those as something to check.

model            gpt-6.3-astra, which the models page names as the place to start. Cheaper ones are Yash's
                 choice: gpt-6.2-sol, gpt-6.1-terra and gpt-6-luna (``cost.py`` prices all four).
instructions     the ``instructions`` parameter carries the system text (summary).
input            a list with one user message. Its content is an ``input_text`` item and, for a picture, an
                 ``input_image`` item before it with a base64 data URL and ``detail``.
structured       ``text.format`` with ``type`` "json_schema", a ``name``, the ``schema`` and ``strict`` true.
output           Strict mode needs every property listed as required and ``additionalProperties`` false on
                 every object (summary), which the label schema satisfies.
reasoning        ``reasoning.effort`` "low". The default is "medium". The two larger models do not list "none".
no sampling      temperature and top_p are not sent. The documentation says they return an error on at least
parameters       one current model family and says nothing general, so they are simply never sent.
ceiling          ``max_output_tokens``, which counts the reasoning as well as the visible reply.
nothing kept     ``store`` false. Left out, a response is kept as application state for 30 days (summary).
                 This does not switch off the provider's abuse-monitoring log, which holds content for up to
                 30 days unless the account has Zero Data Retention, and that needs OpenAI's approval.
caching          automatic, for a prefix of at least 1,024 tokens. The instructions here are shorter, so no
                 cached input is expected. ``usage.input_tokens_details.cached_tokens`` says what happened.
no fallback      OpenAI has no parameter that reruns a declined request on another model. A refusal is a
                 reply to be recorded.
batch            one line per request for the Batch API: ``custom_id``, ``method`` "POST", ``url``
                 "/v1/responses" and the request as ``body``. One model per file, at most 50,000 requests and
                 200 MB, half price, results within 24 hours and in any order.
"""
from __future__ import annotations

import base64
from typing import Dict, List

from benchmarks.request_signals.api_labeling import build, guard, schema

MODEL = "gpt-6.3-astra"
# reasoning efforts each model's page lists
EFFORTS = {
    "gpt-6.3-astra": ("low", "medium", "high", "xhigh", "max"),
    "gpt-6.2-sol": ("low", "medium", "high", "xhigh", "max"),
    "gpt-6.1-terra": ("none", "low", "medium", "high", "xhigh", "max"),
    "gpt-6-luna": ("none", "low", "medium", "high", "xhigh", "max"),
}
MAX_OUTPUT_TOKENS = 4096       # a ceiling, not a cost: reasoning counts against it, and a cut-off label is useless
FORMAT_NAME = "report_label"
IMAGE_DETAIL = "high"          # the one level whose token cost the images guide spells out for a current model
BATCH_URL = "/v1/responses"
BATCH_MAX_REQUESTS = 50_000


def user_content(item: guard.SyntheticText) -> List[Dict]:
    content: List[Dict] = []
    picture = build.picture_of(item)
    if picture:
        content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(picture).decode("ascii"), "detail": IMAGE_DETAIL})
    content.append({"type": "input_text", "text": build.report_text(item)})
    return content


def response_request(item: guard.SyntheticText, model: str = MODEL, service: str = schema.DEFAULT_SERVICE) -> Dict:
    """Keyword arguments for ``client.responses.create`` for one report."""
    guard.require_synthetic([item])
    return {
        "model": model,
        "instructions": build.instructions_for(service),
        "input": [{"role": "user", "content": user_content(item)}],
        "text": {"format": {"type": "json_schema", "name": FORMAT_NAME, "schema": schema.schema_for(service), "strict": True}},
        "reasoning": {"effort": "low"},
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "store": False,
    }


def batch_lines(items: List[guard.SyntheticText], model: str = MODEL, service: str = schema.DEFAULT_SERVICE) -> List[Dict]:
    """The lines of one Batch API input file, as dictionaries. Each becomes one line of JSON. Results come back in any order, so each carries its own id."""
    guard.require_synthetic(items)
    if len(items) > BATCH_MAX_REQUESTS:
        raise ValueError(f"one batch file holds at most {BATCH_MAX_REQUESTS:,} requests: split {len(items):,} into several files")
    return [{"custom_id": f"sentence-{i:06d}", "method": "POST", "url": BATCH_URL, "body": response_request(item, model, service)} for i, item in enumerate(items)]
