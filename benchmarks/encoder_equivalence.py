"""Compare two full CPU encoders on invented sentences. Never download weights or take report text."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import time

for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
    os.environ[key] = "1"
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                  CUDA_VISIBLE_DEVICES="-1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from b311.resident_lab import array_bert, encoder
from b311.resident_lab.ensemble import check


def invented():
    phrases = ("there is a deep hole in the road by the crossing", "this street lamp has gone dark",
               "broken glass by the benches at the park", "rubbish and packaging on the sidewalk",
               "a fallen branch is across the path", "cracked concrete and uneven curb",
               "the bin was full after collection", "waste spilling from a full barrel")
    endings = ("", " after the rain", " near a crossing", " for several hours", " beside a footpath",
               " after dark", " under a bridge", " near the curb")
    base = sorted({p + suffix for p in phrases for suffix in endings})
    edge = ["LIGHT is out", "café tree debris", "Árbol caído", "There’s a pothole", "water—main leak!",
            "道路树枝掉落", "كيس قمامة", "🚦 stop sign", "leaf." * 220, "tree " * 300, "   ", "x" * 200,
            "[CLS] Tree [SEP]", "[UNK]", "flooding!!", "bike lane blocked", "no light here", " deep   hole ",
            "road\nsurface", "Trash" + " on the road" * 53]
    rng = random.Random(1976)
    words = "bag bin curb traffic tree dark crossing path stop light closed leak sidewalk falling full missing debris"
    more = [" ".join(rng.choices(words.split(), k=rng.randint(2, 52))) for _ in range(84)]
    result = base + edge + more + ["tree " * n for n in (157, 158, 159)]
    check(len(set(result)) == len(result) == 171)
    return result


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto", "urllib.Request", "http.client.connect"):
        raise PermissionError("Offline comparison only")


def compare(folder):
    reference = encoder.Encoder(folder)
    candidate = array_bert.Encoder(folder)
    original_ms, candidate_ms, error, cosine, lengths = [], [], [], [], []
    for text in invented():
        rows = reference.tokenizer([text], padding="max_length", truncation=True, max_length=160,
                                   return_attention_mask=True)
        ids = candidate.ids(text)
        check(rows["input_ids"][0][:sum(rows["attention_mask"][0])] == ids)
        lengths.append(len(ids))
        start = time.perf_counter()
        new = candidate([text]).astype(float)
        candidate_ms.append(1000 * (time.perf_counter() - start))
        start = time.perf_counter()
        old = reference([text]).astype(float)
        original_ms.append(1000 * (time.perf_counter() - start))
        check(new.shape == old.shape == (1, 768))
        error.append(float(np.max(np.abs(new - old))))
        cosine.append(float((new * old).sum() / (np.linalg.norm(new) * np.linalg.norm(old))))
    check(lengths[-3:] == [159, 160, 160] and min(lengths) == 2 and max(lengths) == 160)
    check(max(error) <= .00025 and min(cosine) >= .99999)
    return dict(sequences=len(error), token_ids_match=True, worst_component_gap=max(error),
                minimum_cosine=min(cosine), reference_ms_median_p95=np.percentile(original_ms, [50, 95]).tolist(),
                candidate_ms_median_p95=np.percentile(candidate_ms, [50, 95]).tolist())


if __name__ == "__main__":
    if not (len(sys.argv) == 2 and sys.flags.isolated and sys.dont_write_bytecode):
        raise SystemExit("Use python -I -B benchmarks/encoder_equivalence.py <local verified encoder directory>")
    sys.addaudithook(offline)
    print(json.dumps(compare(Path(sys.argv[1]).resolve(strict=True)), allow_nan=False, sort_keys=True))
