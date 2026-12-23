"""What a commercial API would cost, for two providers, estimated without calling either.

Prices are first-party prices per million tokens, read on 23 December 2026 from Anthropic's pricing page
(platform.claude.com/docs/en/about-claude/pricing) and from OpenAI's (developers.openai.com/api/docs/pricing,
standard tier, requests under 272,000 input tokens). They change. Read both pages again before any real run.

The two providers are put on the same footing: the same instructions and schema, the same assumed characters per
token, the same assumed amount of thinking. Neither assumption can be checked without a call, and the two
tokenizers differ, so a difference of a few tens of percent between two models of similar price says nothing.
What the tables can say is the order of magnitude, and which choices move it.

Token counts here are ESTIMATES. The only correct count comes from the API's own counting endpoint, which
needs an account and a call, and no call has been approved. The documentation gives no fixed number of
characters per token: it says the number depends on the model and the language, and that the current models'
tokenizer produces about 30% more tokens for the same text than the earlier one. So text is converted at an
assumed 3.0 characters per token, with a low and a high case (4.0 and 2.2).

The output is the label, about 60 tokens, plus the model's thinking, which is billed as output and cannot be
switched off on the default model. The thinking is the largest unknown: 150 tokens is assumed at low effort,
with 0 and 600 as the low and high cases. The first approved run should be 50 invented sentences, and its
measured usage should replace every assumption in this file.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

PRICES_AS_OF = "2026-12-23"
# dollars per million tokens: input, output, cache read. Haiku's are its prices for prompts up to 100,000 tokens.
PRICES: Dict[str, Tuple[float, float, float]] = {
    "claude-opus-5-6": (4.00, 20.00, 0.20),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "gpt-6.3-astra": (8.00, 40.00, 0.40),
    "gpt-6.2-sol": (2.00, 10.00, 0.10),
    "gpt-6.1-terra": (1.00, 5.00, 0.05),
    "gpt-6-luna": (0.10, 0.50, 0.01),
}
PROVIDER_OF: Dict[str, str] = {model: ("anthropic" if model.startswith("claude-") else "openai") for model in PRICES}
BATCH_FACTOR = 0.5                 # a batch costs half at both providers, on input and output, and the cache prices are halved with it
CACHE_WRITE_FACTOR = 1.25          # writing a prefix to the cache costs 1.25 times the input price (Anthropic: 5-minute cache. OpenAI: its default, 30 minutes)
SMALLEST_CACHED_PREFIX = 512       # tokens, on Anthropic's three models above: a shorter prefix is not cached and no error says so
SMALLEST_CACHED_PREFIX_BY_PROVIDER = {"anthropic": SMALLEST_CACHED_PREFIX, "openai": 1024}     # OpenAI caches without being asked, from 1,024 tokens
BATCH_MAX_REQUESTS = {"anthropic": 100_000, "openai": 50_000}       # requests in one batch. OpenAI also wants one model per file
VOLUMES = (1_000, 10_000, 100_000)
CHARACTERS_PER_TOKEN = {"low": 4.0, "expected": 3.0, "high": 2.2}
THINKING_TOKENS = {"low": 0, "expected": 150, "high": 600}
LABEL_TOKENS = 60
# Anthropic's image tiers: (longest edge in pixels, most visual tokens). Its three models above are on the high-resolution tier.
IMAGE_TIERS = {"high resolution": (2576, 4784), "standard": (1568, 1568)}
# OpenAI's images guide: 32 by 32 pixel patches, at most 2,500 of them at detail "high", and a multiplier of 1.2 on the count.
# The guide lists this rule for gpt-6-astra and the 5.6 family. It lists none of the four models priced above, and says other
# models "can use different limits". So every OpenAI photo figure here ASSUMES the listed rule carries over.
OPENAI_PATCH, OPENAI_HIGH_DETAIL_PATCHES, OPENAI_IMAGE_MULTIPLIER, OPENAI_MAX_EDGE = 32, 2500, 1.2, 2048


def text_tokens(characters: int, case: str = "expected") -> int:
    return math.ceil(characters / CHARACTERS_PER_TOKEN[case])


def per_thousand(model: str, instruction_characters: int, sentence_characters: int, case: str = "expected", batch: bool = False, cached: bool = False,
                 picture_tokens: int = 0) -> Dict:
    """Dollars for labelling 1,000 reports, with the token counts behind the figure. ``picture_tokens`` adds one picture to each report.

    With caching, the first request writes the instructions to the cache and the other 999 read them. That is the
    best case: in a batch, requests run side by side and some will miss the cache, so a real batch lands between
    the cached and the uncached figure. A prefix shorter than the provider's minimum is not cached at all.
    """
    price_in, price_out, price_read = PRICES[model]
    provider = PROVIDER_OF[model]
    prefix = text_tokens(instruction_characters, case)
    sentence = text_tokens(sentence_characters, case) + 12 + int(picture_tokens)    # the tag around the sentence and the turn itself, and the picture if there is one
    output = LABEL_TOKENS + THINKING_TOKENS[case]
    caching = bool(cached and prefix >= SMALLEST_CACHED_PREFIX_BY_PROVIDER[provider])
    if caching:
        input_dollars = (prefix * price_in * CACHE_WRITE_FACTOR + 999 * prefix * price_read + 1000 * sentence * price_in) / 1e6
    else:
        input_dollars = 1000 * (prefix + sentence) * price_in / 1e6
    output_dollars = 1000 * output * price_out / 1e6
    factor = BATCH_FACTOR if batch else 1.0
    total = factor * (input_dollars + output_dollars)
    return {"provider": provider, "model": model, "sentence_characters": sentence_characters, "case": case, "batch": batch, "prefix_cached": caching,
            "instruction_tokens": prefix, "sentence_tokens": sentence, "output_tokens": output, "dollars_per_1000": round(total, 4),
            "sentences_for_100_dollars": int(100 / total * 1000) if total > 0 else None, "_exact_dollars_per_1000": total}


def _exact(model: str, instruction_characters: int, sentence_characters: int, case: str, batch: bool, picture_tokens: int) -> float:
    """Dollars per 1,000 reports before rounding, with the prefix cached where it is long enough. For sums and budgets, where rounding a small price first would show."""
    return per_thousand(model, instruction_characters, sentence_characters, case, batch, cached=True, picture_tokens=picture_tokens)["_exact_dollars_per_1000"]


def at_volume(model: str, instruction_characters: int, sentence_characters: int, reports: int, batch: bool = False, picture_tokens: int = 0) -> Dict:
    """Dollars for a number of reports in the low, expected and high case, and how many batch files that number needs."""
    provider = PROVIDER_OF[model]
    cases = {case: _exact(model, instruction_characters, sentence_characters, case, batch, picture_tokens) * reports / 1000 for case in ("low", "expected", "high")}
    return {"provider": provider, "model": model, "batch": batch, "reports": reports, "dollars_low": round(cases["low"], 2), "dollars_expected": round(cases["expected"], 2),
            "dollars_high": round(cases["high"], 2), "batch_files_needed": math.ceil(reports / BATCH_MAX_REQUESTS[provider]) if batch else None}


def bought_for(dollars: float, model: str, instruction_characters: int, sentence_characters: int, batch: bool = False, picture_tokens: int = 0) -> Dict:
    """How many reports a budget buys. The high case is the number to plan a pilot with: it is the one that cannot overspend if the assumptions hold."""
    out = {"provider": PROVIDER_OF[model], "model": model, "batch": batch, "budget_dollars": dollars}
    for case in ("expected", "high"):
        each = _exact(model, instruction_characters, sentence_characters, case, batch, picture_tokens) / 1000
        out[f"reports_in_the_{case}_case"] = int(dollars / each) if each > 0 else None
    return out


def resized_size(width: int, height: int, max_edge: int, max_tokens: int) -> Tuple[int, int]:
    """The size the API resizes an image to before counting it, as its documentation gives it."""
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)

    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def visual_tokens(width: int, height: int, tier: str = "high resolution") -> int:
    """Tokens one image costs at Anthropic: one per 28 by 28 pixel patch of the image as the API resizes it."""
    w, h = resized_size(width, height, *IMAGE_TIERS[tier])
    return math.ceil(w / 28) * math.ceil(h / 28)


def openai_resized_size(width: int, height: int, max_patches: int = OPENAI_HIGH_DETAIL_PATCHES, max_edge: int = OPENAI_MAX_EDGE) -> Tuple[int, int]:
    """The largest size of the same shape whose 32-pixel patches fit the budget and whose longer edge fits the limit."""
    def fits(w, h):
        return max(w, h) <= max_edge and math.ceil(w / OPENAI_PATCH) * math.ceil(h / OPENAI_PATCH) <= max_patches

    if fits(width, height):
        return width, height
    if height > width:
        h, w = openai_resized_size(height, width, max_patches, max_edge)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def openai_visual_tokens(width: int, height: int, max_patches: int = OPENAI_HIGH_DETAIL_PATCHES, max_edge: int = OPENAI_MAX_EDGE) -> int:
    """Tokens one image is billed at OpenAI at detail "high", by the rule its images guide lists: patches times 1.2, rounded up."""
    w, h = openai_resized_size(width, height, max_patches, max_edge)
    return math.ceil(math.ceil(w / OPENAI_PATCH) * math.ceil(h / OPENAI_PATCH) * OPENAI_IMAGE_MULTIPLIER - 1e-9)


def picture_tokens(model: str, width: int, height: int) -> int:
    """Tokens one picture of this size costs on a model, by its provider's rule."""
    return visual_tokens(width, height) if PROVIDER_OF[model] == "anthropic" else openai_visual_tokens(width, height)


def photos_per_thousand(model: str, width: int, height: int, tier: str = "high resolution", batch: bool = False) -> Dict:
    """Dollars of input for 1,000 photographs of one size. The label's output cost is the same as for a sentence."""
    provider = PROVIDER_OF[model]
    if provider == "anthropic":
        tokens, tier_name = visual_tokens(width, height, tier), tier
    else:
        tokens, tier_name = openai_visual_tokens(width, height), "detail high"
    dollars = (BATCH_FACTOR if batch else 1.0) * 1000 * tokens * PRICES[model][0] / 1e6
    return {"provider": provider, "model": model, "pixels": f"{width} x {height}", "tier": tier_name, "batch": batch, "visual_tokens_each": tokens,
            "input_dollars_per_1000": round(dollars, 4), "counting_rule_listed_for_this_model": provider == "anthropic"}
