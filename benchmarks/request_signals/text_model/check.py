"""Check the local text model on invented sentences: that it runs offline, what it costs, and what it can do.

    <text environment>/python benchmarks/request_signals/text_model/check.py [--quick]

It runs in the separate text environment. Everything it encodes is made up (``synthetic.py``).
The whole check runs with the network blocked, so a library that tried to fetch anything would
stop it.

What it reports, to reports/request_signals/text_model/measurements.json:

offline            the model loaded and encoded with every connection attempt forbidden
same twice         the same sentences give the same vectors
cost               seconds to load, milliseconds per sentence one at a time and in batches, on how
                   many CPU threads, and the peak memory of the process
same thing said    a model fitted on one wording of each kind of problem and checked on another
differently        wording that shares no content word with it. Word counts cannot do this by
                   construction. The encoder can, to the degree shown. This is a property of the
                   invented sentences and says nothing about real requests.
redaction first    invented sentences with a made-up phone number, e-mail address, plate and street
                   address go through the redaction before they are encoded, and none of those
                   survives
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmarks.request_signals.text_model import encoder, synthetic

REPORT = ROOT / "reports" / "request_signals" / "text_model"


def peak_memory_mb():
    """The largest amount of memory the process has held, in MB. None where the system does not say."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = Counters(); counters.cb = ctypes.sizeof(Counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True); psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return round(counters.PeakWorkingSetSize / 1e6, 1)
            return None
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1e6 if sys.platform == "darwin" else 1e3), 1)
    except Exception:
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="fewer sentences and repetitions, for a test run")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for the encoder (a small server has few)")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    encoder.stay_offline()
    out = {"model": "sentence-transformers/all-MiniLM-L6-v2", "everything_encoded_was_invented": True, "threads": args.threads}
    with encoder.no_network():
        started = time.perf_counter()
        model = encoder.load(threads=args.threads)
        out["seconds_to_load"] = round(time.perf_counter() - started, 2)
        import numpy as np
        import sentence_transformers
        import torch
        import transformers
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        out["versions"] = {"torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__, "transformers": transformers.__version__}
        n = 120 if args.quick else 600
        train = synthetic.sentences(n, "a", seed=1); test = synthetic.sentences(n, "b", seed=2)
        train_x = encoder.encode(model, [t for t, _ in train]); test_x = encoder.encode(model, [t for t, _ in test])
        again = encoder.encode(model, [t for t, _ in train[:32]])
        out["offline"] = True
        out["dimensions"] = int(train_x.shape[1])
        out["same_twice_largest_difference"] = float(np.abs(train_x[:32] - again).max())
        out["vector_length_min_max"] = [round(float(np.linalg.norm(train_x, axis=1).min()), 4), round(float(np.linalg.norm(train_x, axis=1).max()), 4)]

        # cost: one sentence at a time, and in batches of 32
        one_by_one = []
        for text, _ in test[: (30 if args.quick else 200)]:
            t = time.perf_counter(); encoder.encode(model, [text]); one_by_one.append(time.perf_counter() - t)
        batch_times = []
        texts = [t for t, _ in test]
        for start in range(0, len(texts) - 31, 32):
            t = time.perf_counter(); encoder.encode(model, texts[start:start + 32]); batch_times.append((time.perf_counter() - t) / 32)
        ordered = sorted(one_by_one)
        out["milliseconds_per_sentence_one_at_a_time"] = {"median": round(1000 * statistics.median(ordered), 2), "p95": round(1000 * ordered[int(0.95 * (len(ordered) - 1))], 2)}
        out["milliseconds_per_sentence_in_batches_of_32"] = round(1000 * statistics.median(batch_times), 3)
        out["peak_memory_mb"] = peak_memory_mb()

        # the same thing said differently: fit on wording a, check on wording b
        y_train = [k for _, k in train]; y_test = [k for _, k in test]
        vectors = LogisticRegression(max_iter=2000, C=4.0).fit(train_x, y_train)
        counts = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        words = LogisticRegression(max_iter=2000, C=4.0).fit(counts.fit_transform([t for t, _ in train]), y_train)
        chance = 1.0 / len(synthetic.KINDS)
        out["other_wording"] = {"sentences_fitted_on": len(train), "sentences_checked_on": len(test), "kinds": len(synthetic.KINDS), "accuracy_by_chance": round(chance, 3),
                                "accuracy_word_counts": round(float(np.mean(words.predict(counts.transform([t for t, _ in test])) == np.array(y_test))), 3),
                                "accuracy_encoder": round(float(np.mean(vectors.predict(test_x) == np.array(y_test))), 3)}
        same = synthetic.sentences(n, "a", seed=3)
        out["same_wording"] = {"accuracy_word_counts": round(float(np.mean(words.predict(counts.transform([t for t, _ in same])) == np.array([k for _, k in same]))), 3),
                               "accuracy_encoder": round(float(np.mean(vectors.predict(encoder.encode(model, [t for t, _ in same])) == np.array([k for _, k in same]))), 3)}

        # redaction comes first: nothing identifying reaches the encoder
        from benchmarks.request_signals.redact import redact

        cleaned = [redact(text)[0] for text in synthetic.with_identifiers()]
        leaked = [bit for bit in ("617-555-0142", "nobody@example.org", "1ABC23", "12 Invented", "48 Madeup", "example.org/photo", "7 Nowhere") if any(bit in c for c in cleaned)]
        encoder.encode(model, cleaned)
        out["redaction_first"] = {"sentences": len(cleaned), "identifiers_that_survived": leaked}
    print(json.dumps(out, indent=1))
    if not args.no_write and not args.quick:
        REPORT.mkdir(parents=True, exist_ok=True)
        (REPORT / "measurements.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    ok = out["offline"] and out["dimensions"] == encoder.DIMENSIONS and out["same_twice_largest_difference"] < 1e-5 and not out["redaction_first"]["identifiers_that_survived"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
