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
from .protocol import (MONTH, RESIDENT_SCHEMA, NEIGHBORHOODS, SERVICES, SLOT, accept, at, route_name,
                       checked_answer, checked_vocabulary, compact, read_body, validate)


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


# One reviewed permission byte per service. Flags are independent so that
# enabling a new input never automatically enables its shorter deadline.
DAY = 1
DAY_TEXT = 2
AREA = 4
AREA_DAY = 8
AREA_DAY_TEXT = 16


def checked_rules(rules):
    accept(type(rules) is bytes and len(rules) == len(SERVICES))
    accept(all(0 <= n < 32 and (not n & (AREA_DAY | AREA_DAY_TEXT) or n & AREA) for n in rules))
    return rules


def release_document(ciphertext, encoder, digest, features, *, rules=None, heads=None):
    """Independent purpose authorization over a specific immutable model payload."""
    accept(all(re.fullmatch("[a-f0-9]{64}", v) for v in (ciphertext, encoder, digest, features)))
    document = dict(purpose=PURPOSE, sealed=ciphertext, encoder=encoder, parameters=digest,
                    contract=features, expiry_seconds=90, version=1, side_effects=False,
                    images=False, text="consented-vocabulary-only", study_access=False)
    accept((rules is None) == (heads is None))
    if rules is not None:
        from b311.resident_lab import mini
        from . import protected_heads
        document.update(version=2, resident_schema=RESIDENT_SCHEMA, service_rules=checked_rules(rules).hex(),
                        area="optional-category-first-hour", deadlines=[7, 1], first_day="filing-only",
                        clocks=["open_at_filing", "remaining_week"], wording_until_seconds=MONTH,
                        encoder_revision=mini.REVISION, encoder_assets=mini.FILES,
                        protected_heads=protected_heads.digest(heads))
    return compact(document)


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
    from . import protected_heads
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
    path = folder / "resident.approval"
    accept(path.is_file() and path.resolve() == path and
           path.stat().st_size <= 64 + len(SERVICES) + protected_heads.MAX_SEALED)
    signature, rules, heads = protected_heads.parts(path.read_bytes())
    document = release_document(pin, FILES["model.safetensors"], expected, contract_hash(),
                                rules=rules, heads=heads)
    Ed25519PublicKey.from_public_bytes(authorizer).verify(signature, document)
    # Original envelope and its signature remain unchanged. No credentials,
    # keys or case files are exported to a reader, client, log or exception.
    artifact = folder / "model.sealed"
    accept(artifact.is_file() and artifact.resolve() == artifact and artifact.stat().st_size <= portable.LIMIT)
    with Path("/run/guide/key").open("rb") as f:
        secret = f.read(33)
    ref, policy = portable._unpack(portable.authenticated(artifact.read_bytes(), pin, original, secret))
    accept(portable.parameter_digest(ref, policy) == expected)
    encode = trial.engine()(folder / "bert")
    model = approve_model(HistoricalModel(Structural(ref), policy, encode, clean))
    trial.ready_model(model)
    if rules is not None:
        if any(rule & AREA for rule in rules):
            accept(set(NEIGHBORHOODS).issubset(model.ref.meta["categories"]["neighborhood"]))
        from b311.resident_lab.mini import MiniEncoder
        from b311.resident_lab.mini_forecast import MiniForecast
        roster = [model.ref.roster[k] for k in SERVICES]
        values = protected_heads.decrypt(heads, roster, secret)
        accept(all(not flags & (DAY | DAY_TEXT | AREA_DAY | AREA_DAY_TEXT) or values["first_day"][i]
                   for i, flags in zip(roster, rules)))
        model.optional = MiniForecast(model, values, MiniEncoder(folder / "mini"), SERVICES)
        model.resident_rules = rules
    del secret
    trial.measurement("array_ready")
    return model


def select_resident(model, observation, features):
    """Only the separately authorized model accepts new clocks and options."""
    from b311.resident_lab.deadlines import select

    rules = getattr(model, "resident_rules", None)
    if rules is None or not hasattr(model, "optional"):
        return dict(LIMITED)
    flags = checked_rules(rules)[features.service]
    accept(type(features.area) is int and 0 <= features.area <= len(NEIGHBORHOODS))
    accept(0 <= features.age <= MONTH and (features.age < 3600 or not features.area))
    if features.area and not flags & AREA:
        return dict(LIMITED)
    name = NEIGHBORHOODS[features.area - 1] if features.area else None
    estimate = model.optional.predict(observation, features.age, use_words=features.consent, area=name)
    if estimate is None:
        return dict(LIMITED)
    accept(type(estimate["first_day"]) is bool)
    accept(estimate["used_text"] is bool(features.terms))
    accept(type(estimate["used_area"]) is bool and (not estimate["used_area"] or name is not None))
    if features.area:
        required = AREA_DAY_TEXT if features.consent else AREA_DAY
    else:
        required = DAY_TEXT if features.consent else DAY
    can_shorten = (features.age < 3600 and estimate["first_day"] and bool(flags & required)
                   and (not features.consent or bool(features.terms))
                   and (not features.area or estimate["used_area"]))
    choice = select(estimate["probabilities"], (can_shorten, False, True), features.age)
    if choice is None:
        return dict(LIMITED)
    answer = dict(state="ready", method=route_name(features), tenth=choice.tenth, days=choice.days,
                  area=estimate["used_area"])
    checked_answer(compact(answer), features)
    return answer


def forecast(model, features):
    """Negotiate the forecast contract without changing an older customer's question."""
    service = SERVICES[features.service]
    accept(service in model.ref.roster and service not in HELD_SERVICES and not EXCLUDE.search(service))
    start = at(features.slot * SLOT)
    words = " ".join(WORDS[i] for i in features.terms)[:1500].strip()
    # The client's coarse time is exactly the five-minute bucket used for
    # intake. The conditional model uses elapsed seconds and filing weekday.
    mode = "intake" if features.age < 3600 else "remaining"
    accept(not features.consent or mode == "intake" or features.area is not None)
    accept(not words or features.consent)
    observation = Observation(service, start, start + timedelta(seconds=features.age), "open", words,
                              source="resident")
    if features.area is not None:
        return select_resident(model, observation, features)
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
