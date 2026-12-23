"""What the commercial API would cost, estimated without calling it.

Prices are Anthropic's first-party prices per million tokens, read from its pricing page
(platform.claude.com/docs/en/about-claude/pricing) on 23 December 2026. They change. Read the page again
before any real run.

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
}
BATCH_FACTOR = 0.5                 # a message batch costs half, on input and output, and the cache prices are halved with it
CACHE_WRITE_FACTOR = 1.25          # writing a prefix to the 5-minute cache costs 1.25 times the input price
SMALLEST_CACHED_PREFIX = 512       # tokens, on the three models above: a shorter prefix is not cached and no error says so
CHARACTERS_PER_TOKEN = {"low": 4.0, "expected": 3.0, "high": 2.2}
THINKING_TOKENS = {"low": 0, "expected": 150, "high": 600}
LABEL_TOKENS = 60
# image tiers: (longest edge in pixels, most visual tokens). The three models above are on the high-resolution tier.
IMAGE_TIERS = {"high resolution": (2576, 4784), "standard": (1568, 1568)}


def text_tokens(characters: int, case: str = "expected") -> int:
    return math.ceil(characters / CHARACTERS_PER_TOKEN[case])


def per_thousand(model: str, instruction_characters: int, sentence_characters: int, case: str = "expected", batch: bool = False, cached: bool = False) -> Dict:
    """Dollars for labelling 1,000 sentences, with the token counts behind the figure.

    With caching, the first request writes the instructions to the cache and the other 999 read them. That is the
    best case: in a batch, requests run side by side and some will miss the cache, so a real batch lands between
    the cached and the uncached figure.
    """
    price_in, price_out, price_read = PRICES[model]
    prefix = text_tokens(instruction_characters, case)
    sentence = text_tokens(sentence_characters, case) + 12                         # the tag around the sentence and the turn itself
    output = LABEL_TOKENS + THINKING_TOKENS[case]
    caching = bool(cached and prefix >= SMALLEST_CACHED_PREFIX)
    if caching:
        input_dollars = (prefix * price_in * CACHE_WRITE_FACTOR + 999 * prefix * price_read + 1000 * sentence * price_in) / 1e6
    else:
        input_dollars = 1000 * (prefix + sentence) * price_in / 1e6
    output_dollars = 1000 * output * price_out / 1e6
    factor = BATCH_FACTOR if batch else 1.0
    total = factor * (input_dollars + output_dollars)
    return {"model": model, "sentence_characters": sentence_characters, "case": case, "batch": batch, "prefix_cached": caching, "instruction_tokens": prefix,
            "sentence_tokens": sentence, "output_tokens": output, "dollars_per_1000": round(total, 4),
            "sentences_for_100_dollars": int(100 / total * 1000) if total > 0 else None}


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
    """Tokens one image costs: one per 28 by 28 pixel patch of the image as the API resizes it."""
    w, h = resized_size(width, height, *IMAGE_TIERS[tier])
    return math.ceil(w / 28) * math.ceil(h / 28)


def photos_per_thousand(model: str, width: int, height: int, tier: str = "high resolution", batch: bool = False) -> Dict:
    """Dollars of input for 1,000 photographs of one size. The label's output cost is the same as for a sentence."""
    tokens = visual_tokens(width, height, tier)
    dollars = (BATCH_FACTOR if batch else 1.0) * 1000 * tokens * PRICES[model][0] / 1e6
    return {"model": model, "pixels": f"{width} x {height}", "tier": tier, "batch": batch, "visual_tokens_each": tokens, "input_dollars_per_1000": round(dollars, 4)}
