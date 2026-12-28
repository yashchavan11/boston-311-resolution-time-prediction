"""Stateless resident inference on validated features, isolated from study data.

This worker has no client for City records or research archives, and cannot
turn its observations into training or monitoring samples. Only the public
reader identity can call it. The older example endpoint stays independent.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta
import os
from pathlib import Path
import re
import sys
import time

from b311.resident_lab import trial
from b311.resident_lab.conditional import frequency
from b311.resident_lab.domain import HELD_SERVICES, Observation
from b311.resident_lab.language import EXCLUDE, PUBLIC_WORKS
from .protocol import SERVICES, SLOT, accept, at, checked_answer, checked_vocabulary, compact, read_body, validate


PURPOSE = "resident-features-v1"
LIMITED = {"state": "limited"}
# Short connective words keep the phrases meaningful. Only a bounded list of
# word indices can reach the encoder. There is no free-text field in either API.
CONNECTIVES = """
a an the of and or at by with for from to into in on as is was can has have been
its it it's are be between could did does do down due every for had having here
if just leaving like more most much need none on onto only other out please put
really recently since several so some still than that then there these they those
too under up very we were whatever when where while why will would yet
after ahead appears beneath beside bridge broken closing concrete covers curbside dangerous detached disruption fallen flashing footpath frequently
gone hit immediately leaning left leaking leaves loose lot months multiple near obstructed obstruction packaging pavement pickup potholes previous
rainy removed repeated reports roadwork running sand scattered sewer several sign sidewalk smaller spilling started stopped storm surface
takes traffic until usually wet worse yard yesterday
""".split()
WORDS = tuple(sorted(PUBLIC_WORKS.union(CONNECTIVES)))
accept(len(WORDS) < 1000 and all(re.fullmatch("[a-z]+(?:'[a-z]+)?", t) for t in WORDS))


def release_document(ciphertext, encoder, digest, features):
    """Independent purpose authorization over a specific immutable model payload."""
    accept(all(re.fullmatch("[a-f0-9]{64}", v) for v in (ciphertext, encoder, digest, features)))
    return compact(dict(purpose=PURPOSE, sealed=ciphertext, encoder=encoder, parameters=digest,
                        contract=features, expiry_seconds=90, version=1, side_effects=False,
                        images=False, text="consented-vocabulary-only", study_access=False))


def contract_hash():
    return checked_vocabulary(WORDS)


def approve_model(model):
    allowed = tuple(sorted(k for k in model.ref.roster if k not in HELD_SERVICES and not EXCLUDE.search(k)))
    accept(allowed == SERVICES and model.meta["method"] == {"intake": "adaptive", "remaining": "incumbent"})
    accept(model.meta["cutoff"] == "2026-11-22 08:30")
    return model


def load_resident():
    """Require independent deployment authorization in addition to the original envelope."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from b311.resident_lab import portable
    from b311.resident_lab.encoder import FILES
    from b311.resident_lab.predict import HistoricalModel, Structural
    from b311.resident_lab.language import clean

    accept(__debug__ and sys.flags.isolated and sys.dont_write_bytecode)
    accept(os.environ.get("GUIDE_PURPOSE") == PURPOSE and os.environ.get("GUIDE_ENCODER") == "array-fp32")
    accept(os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1")
    accept(not any(os.environ.get(key) for key in ("B311_LOOKUP", "B311_BUNDLE_DIR", "B311_OPEN_REQUESTS")))
    folder = Path("/opt/guide")
    pin = os.environ["GUIDE_DIGEST"]
    original = bytes.fromhex(os.environ["GUIDE_VERIFIER"])
    authorizer = bytes.fromhex(os.environ["RESIDENT_VERIFIER"])
    accept(len(authorizer) == len(original) == 32 and authorizer != original)
    expected = os.environ["RESIDENT_PARAMETERS"]
    document = release_document(pin, FILES["model.safetensors"], expected, contract_hash())
    approval = (folder / "resident.approval").read_bytes()
    accept(len(approval) == 64)
    Ed25519PublicKey.from_public_bytes(authorizer).verify(approval, document)
    # Original envelope and its signature remain unchanged. No credentials,
    # keys or case files are exported to a reader, client, log or exception.
    artifact = folder / "model.sealed"
    accept(artifact.is_file() and artifact.resolve() == artifact and artifact.stat().st_size <= portable.LIMIT)
    with Path("/run/guide/key").open("rb") as f:
        ref, policy = portable._unpack(portable.authenticated(artifact.read_bytes(), pin, original, f.read(33)))
    accept(portable.parameter_digest(ref, policy) == expected)
    encode = trial.engine()(folder / "bert")
    model = approve_model(HistoricalModel(Structural(ref), policy, encode, clean))
    trial.ready_model(model)
    trial.measurement("array_ready")
    return model


def forecast(model, features):
    """Identical fitted calculation and frequency limits, with a separate serving calendar."""
    service = SERVICES[features.service]
    accept(service in model.ref.roster and service not in HELD_SERVICES and not EXCLUDE.search(service))
    start = at(features.slot * SLOT)
    words = " ".join(WORDS[i] for i in features.terms)[:1500].strip()
    # The client's coarse time is exactly the five-minute bucket used for
    # intake. The conditional model uses elapsed seconds and filing weekday.
    mode = "intake" if features.age < 3600 else "remaining"
    accept(not features.consent or mode == "intake")
    accept(not words or features.consent)
    observation = Observation(service, start, start + timedelta(seconds=features.age), "open", words,
                              source="resident")
    result = model.forecast(observation, mode, allow_words=features.consent)
    if result["reason"] != "ready":
        return dict(LIMITED)
    accept(result["method"] == ("adaptive" if features.consent else "incumbent"))
    accept(bool(result["used_text"]) == bool(words))
    rounded = frequency(result["week"], features.age / 3600.)
    if rounded is None:
        return dict(LIMITED)
    method = ("remaining" if mode == "remaining" else "structured" if not features.consent else
              "language" if words else "missing")
    answer = dict(state="ready", method=method, tenth=rounded)
    checked_answer(compact(answer), features)
    return answer


class Resident(trial.Trial):
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/v1/forecast":
            return await super().__call__(scope, receive, send)
        if (scope.get("raw_path") != b"/v1/forecast" or scope.get("method") != "POST" or
                scope.get("root_path") or scope.get("query_string")):
            return await trial.reply(send, 404, trial.REJECTED)
        try:
            raw = await asyncio.wait_for(read_body(scope, receive), 2.)
            request = validate(raw, int(time.time()), len(WORDS))
        except (KeyError, TypeError, ValueError, TimeoutError):
            return await trial.reply(send, 400, trial.REJECTED)
        if self.draining or self.model is None:
            return await trial.reply(send, 503, trial.UNAVAILABLE)
        if self.running is not None:
            return await trial.reply(send, 429, trial.BUSY)
        self.running = asyncio.get_running_loop().run_in_executor(self.executor, forecast, self.model, request)
        self.running.add_done_callback(self._finish)
        try:
            value = await asyncio.wait_for(asyncio.shield(self.running), 8.)
        except Exception:
            self.model = None
            return await trial.reply(send, 503, trial.UNAVAILABLE)
        # Deliberately omit application events for real forecasts, including
        # support and outcome signals. Platform-level request totals suffice.
        return await trial.send_bytes(send, 200, compact(value), b"application/json; charset=utf-8")


def main():
    import uvicorn

    accept(os.environ["K_SERVICE"] == "b311-guide-trial" and os.environ["K_REVISION"])
    accept(os.environ.get("PORT") == "8080")
    sys.addaudithook(trial.block_external_readers)
    uvicorn.run(Resident(load_resident, reader=Path("/opt/guide/web")), host="0.0.0.0", port=8080,
                workers=1, lifespan="on", http="h11", ws="none", access_log=False, proxy_headers=False,
                server_header=False, log_level="critical", timeout_keep_alive=3, timeout_graceful_shutdown=8,
                h11_max_incomplete_event_size=8192)
