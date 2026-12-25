"""Batch inference for a credential-free, case-free resident site.

Only the exact approved category and five-minute headline tokens are
published. The model, area estimates, archive, private manifest, counts,
timestamps of individual requests and raw probabilities stay off the site.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import pandas as pd

from b311.asof import cutoff_to_utc
from b311.ops.publish import strict_json
from b311.serving import display, filing
from b311.serving.identity import data_origin
from b311.serving.predictor import Predictor, SUPPORTED, load_floor, release_check, TIME_STEP_MINUTES


UTC = timezone.utc
BOSTON = "America/New_York"
HOLD = "Illegal Graffiti"
RECIPE = "blend_slot_curve_joint_gbm"
MAX_AGE = pd.Timedelta(hours=36)
STEP = pd.Timedelta(minutes=5)
OUT = {"index.html": "beta.html", "beta.css": "beta.css", "beta.js": "beta.js"}
STATIC = Path(__file__).resolve().parents[1] / "serving" / "static"
FILES = frozenset((*OUT, "decisions.json"))
FORMAT = "%Y-%m-%dT%H:%M:%SZ"
FIELDS = frozenset(("schema", "source_utc", "start_utc", "end_utc", "services"))
STATE = "yashchavan11/boston-311-state"
FREQUENCIES = {display.share_words(n / 10)[0]: n for n in range(11)}
TOKENS = frozenset(
    [f"h{i}" for i in range(20)] + [f"d{i}" for i in range(1, 14)] + ["w2"]
)
RATES = frozenset(f"f{h}-{i}" for h in (1, 3, 7) for i in range(11))


class Refused(ValueError):
    """Always categorical. Exception messages may never include private values."""


def require(valid):
    if not valid:
        raise Refused("Unverified filing publication")


def utc(stamp):
    require(isinstance(stamp, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", stamp))
    return pd.Timestamp(datetime.strptime(stamp, FORMAT).replace(tzinfo=UTC))


def vocabulary():
    checks = filing.load_display_checks()
    times = set(checks["typical_duration"])
    return checks, times, sorted(times.union(checks["share_sentence"], {HOLD}))


def validate(data):
    """Reject anything except the complete time grid and the closed vocabulary."""
    require(type(data) is dict and set(data) == FIELDS and type(data["schema"]) is int and data["schema"] == 1)
    cutoff, start, end = [utc(data[k]) for k in ("source_utc", "start_utc", "end_utc")]
    require(cutoff <= start < end <= cutoff + MAX_AGE and start.floor("5min") == start and end.floor("5min") == end)
    _, durations, names = vocabulary()
    rows = data["services"]
    require(type(rows) is dict and sorted(rows) == names)
    expected = (end - start) // STEP
    for name in names:
        series = rows[name]
        require(type(series) is list and len(series) == expected)
        for value in series:
            require(type(value) is str and (value == "x" or (name != HOLD and
                    (value in RATES or (name in durations and value in TOKENS)))))
    return start, end


def headline(code):
    """The only wording a public token may stand for. Also checked against the shipped JavaScript."""
    require(type(code) is str and (code in TOKENS or code in RATES))
    if code in TOKENS:
        exemplar = int(code[1:]) * {"h": 1/24, "d": 1, "w": 7}[code[0]]
        return display.capital(display.shown_duration(exemplar).phrase)
    deadline, point = map(int, code[1:].split("-"))
    prefix = display.capital(display.share_words(point / 10)[0])
    return f"{prefix} requests like this are closed within {display.horizon_words(deadline)}."


def _encode(body):
    answer = body["answer"]
    if body["status"] != SUPPORTED or answer["kind"] == "no_estimate":
        require(body["estimate"] is None and answer.get("shown") is None and answer.get("stated") is None)
        return "x"
    require(answer["kind"] == "new_request" and body["estimate"] is not None)
    shown, stated = answer.get("shown"), answer.get("stated")
    require((shown is None) != (stated is None))
    if shown is not None:
        code = {"hour": "h", "day": "d", "week": "w"}[shown["unit"]] + str(shown["count"])
    else:
        code = f"f{stated['within_days']}-{FREQUENCIES[stated['text']]}"
    require(headline(code) == answer["headline"])
    return code


def eligible(item):
    """Stricter static surface. Never expose a service-specific observed fraction.

    Require the reviewed support rule and enough observed closures and
    non-closures at each primary horizon. Do not publish which check failed.
    """
    if not item or item["status"] != SUPPORTED or item.get("held_back_by_policy"):
        return False
    if not {1, 3, 7} <= set(item["horizons"]):
        return False
    for day in ("1", "3", "7"):
        denominator = item["recent_cases_old_enough"][day]
        closed = item["recent_cases_closed"][day]
        require(type(denominator) is int and type(closed) is int and 0 <= closed <= denominator)
        if denominator < 100 or min(closed, denominator - closed) < 11:
            return False
    return item["recent_cases_old_enough"]["30"] >= 30


def _clock(bundle, now):
    current = pd.Timestamp(now)
    require(current.tzinfo is not None and current.utcoffset() == pd.Timedelta(0))
    local = pd.Timestamp(bundle.data_cutoff)
    require(local.tzinfo is None and local == local.floor("min"))
    cutoff = local.tz_localize(BOSTON, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
    require(cutoff == cutoff_to_utc(local))
    start = current.floor("5min")
    end = (cutoff + MAX_AGE).floor("5min")
    # A rounded data cutoff, a catalog timestamp and a last observed event
    # answer different questions. Respect the earliest applicable expiry.
    from b311.ops import source_evidence
    if source_evidence.FIELD in bundle.manifest["provenance"]:
        proof = source_evidence.from_manifest(bundle.manifest, bundle.manifest_sha256, now_utc=now)
        end = min(end, (pd.Timestamp(proof.published_utc) + MAX_AGE).floor("5min"))
    # The exclusive data cutoff is the minute after the latest included
    # event. Use a conservative one-minute margin for event freshness.
    end = min(end, (cutoff - pd.Timedelta(minutes=1) + MAX_AGE).floor("5min"))
    require(cutoff <= start < end)
    return cutoff, start, end


def _moments(start, end):
    for timestamp in pd.date_range(start, end, freq="5min", inclusive="left"):
        moment = timestamp.tz_convert(BOSTON).tz_localize(None)
        # Avoid the two possible instants in a repeated local filing hour.
        if pd.isna(moment.tz_localize(BOSTON, ambiguous="NaT", nonexistent="NaT")):
            yield None
        else:
            yield moment


class _Batch(Predictor):
    """The regular renderer with tables computed over the blank area in one pass."""
    def prepare(self, names, moments):
        asked = pd.MultiIndex.from_product([[m for m in moments if m is not None], names],
                                           names=["opened_at", "service"]).to_frame(index=False)
        if asked.empty:
            self.by_time = {}
            return
        asked["neighborhood"] = None
        predicted = self.forecast(asked)
        require(len(predicted) == len(asked) and predicted.index.equals(asked.index))
        predicted.index = pd.MultiIndex.from_arrays([asked.opened_at, asked.service, [""] * len(asked)])
        require(predicted.index.is_unique)
        self.by_time = {stamp: frame.droplevel(0) for stamp, frame in predicted.groupby(level=0, sort=False)}

    def table_at(self, step):
        return self.by_time[step]


def render(bundle, now):
    """Build the privacy-filtered decision grid. Only the trusted CLI can write it."""
    policy = bundle.options["release_policy"]
    floor = load_floor()
    require(floor and floor["released_recipe"] == RECIPE == bundle.recipe == policy["released_recipe"]
            and floor["forecasts_released"] is policy["forecasts_released"] is True
            and HOLD in policy["limited_services"] and bool(policy["horizon_notes"].get("30"))
            and policy["longest_horizon_days"] == 30 and TIME_STEP_MINUTES == 5)
    require(bundle.open_requests is None and data_origin(bundle) == "city")
    cutoff, start, end = _clock(bundle, now)
    regular = Predictor(bundle)
    release_check(regular)
    checks, _, names = vocabulary()
    allow = [name for name in names if name != HOLD and name not in policy["limited_services"]
             and eligible(regular.services.get(name))]
    require(allow)
    moments = list(_moments(start, end))
    model = _Batch(bundle)
    model.prepare(allow, moments)
    codes = {name: ["x"] * len(moments) for name in names}

    def answer(predictor, name, moment):
        raw = predictor.predict(name, None, moment, for_display=True)
        return _encode(filing.resident_projection(predictor, raw, moment, checks))

    for i, moment in enumerate(moments):
        if moment is None:
            continue
        for name in allow:
            codes[name][i] = answer(model, name, moment)
            if i in (0, len(moments) // 2, len(moments) - 1):
                require(codes[name][i] == answer(regular, name, moment))
    output = {"schema": 1, "source_utc": cutoff.strftime(FORMAT), "start_utc": start.strftime(FORMAT),
              "end_utc": end.strftime(FORMAT), "services": codes}
    validate(output)
    require(any(v != "x" for values in codes.values() for v in values))
    return output


def _contents(folder):
    """One flat, exact directory. Do not even accept hard-linked content."""
    require(folder.is_dir() and not folder.is_symlink() and {p.name for p in folder.iterdir()} == FILES)
    raw = {}
    for name in FILES:
        f = folder / name
        require(f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1 and 0 < f.stat().st_size < 256_000)
        raw[name] = f.read_bytes()
        if name in OUT:
            original = STATIC / OUT[name]
            require(original.is_file() and not original.is_symlink() and original.read_bytes() == raw[name])
    return raw


def canonical(data):
    validate(data)
    return json.dumps(data, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def verify_site(folder: Path, now: datetime, *, full=False):
    raw = _contents(folder)
    data = strict_json(raw["decisions.json"])
    start, end = validate(data)
    require(start <= pd.Timestamp(now) < end)
    require(raw["decisions.json"] == canonical(data))
    require(any(v != "x" for values in data["services"].values() for v in values))
    decision_hash = hashlib.sha256(raw["decisions.json"]).hexdigest()
    if not full:
        return decision_hash
    rows = [name + ":" + hashlib.sha256(raw[name]).hexdigest() for name in sorted(FILES)]
    return decision_hash, hashlib.sha256(("\n".join(rows) + "\n").encode("ascii")).hexdigest()


def write_new(folder, data, *, now, full=False):
    require(not os.path.lexists(folder) and folder.parent.is_dir() and not folder.parent.is_symlink())
    payload = canonical(data)
    folder.mkdir(exist_ok=False)
    with (folder / "decisions.json").open("xb") as target:
        target.write(payload)
    for name, source in OUT.items():
        with (folder / name).open("xb") as target:
            target.write((STATIC / source).read_bytes())
    return verify_site(folder, now, full=full)


def context(env):
    """Use only the private, first-attempt workflow at its immutable revision."""
    require(env.get("GITHUB_ACTIONS") == "true" and env.get("GITHUB_REPOSITORY") == STATE
            and env.get("GITHUB_REPOSITORY_ID") == "1509376982" and env.get("GITHUB_REF") == "refs/heads/main"
            and env.get("GITHUB_RUN_ATTEMPT") == "1" and env.get("B311_STATE_RELEASE") == "staging-state"
            and env.get("B311_STATE_REPO") == STATE and env.get("B311_BUNDLE_RELEASE") == "staging-data"
            and env.get("GITHUB_EVENT_NAME") in ("workflow_dispatch", "schedule", "issues")
            and re.fullmatch(r"[a-f0-9]{40}", env.get("GITHUB_SHA", ""))
            and env.get("GITHUB_ACTOR") in ("yashchavan11", "healthchecks-io[bot]"))
    task = env.get("BETA_ACTION")
    require(task in ("prior", "recount", "check") and (task == "recount" or env["GITHUB_EVENT_NAME"] == "workflow_dispatch"))
    require(not any(env.get(k) for k in ("B311_STATE_TOKEN", "B311_PUBLIC_TOKEN", "B311_STORE_KEY", "GH_TOKEN",
                                        "GITHUB_TOKEN", "B311_MATCH_SALT", "B311_ADMIN_TOKEN", "B311_PING_KEY")))
    roots = [Path(env[k]) for k in ("RUNNER_TEMP", "GITHUB_WORKSPACE")]
    for p in roots:
        require(p.is_absolute() and p.is_dir() and p.resolve() == p)
    temp, workspace = roots
    require(not temp.is_relative_to(workspace) and not workspace.is_relative_to(temp))
    require(temp.joinpath("product").resolve() == Path(__file__).resolve().parents[2])
    for key, name in (("B311_OPS_STORE", "private-ops"), ("B311_SNAPSHOT_STORE", "private-inputs"),
                      ("B311_LOADED_STATE", "loaded-state")):
        require(Path(env[key]) == temp / name and (temp / name).resolve() == temp / name)
    return temp, workspace, task


def build(env):
    """Only build public text after independent private restore and signed-model checks."""
    from b311.ops import approved_recount, hosted
    from b311.serving import fetch
    temp, workspace, task = context(env)
    config = {k: env[k] for k in ("B311_OPS_STORE", "B311_SNAPSHOT_STORE", "B311_STATE_REPO",
                                  "B311_STATE_RELEASE", "B311_LOADED_STATE", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")}
    receipt = workspace / "release_approval.json"
    require(receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size <= 2048)
    reader = fetch.private_release_reader(STATE, "staging-data", env["B311_STATE_READ_TOKEN"], require_private=True)
    procedure = approved_recount.recount if task == "recount" else approved_recount.verified_predecessor
    state = hosted.state_store(dict(config, B311_STATE_TOKEN=env["B311_STATE_READ_TOKEN"]))
    prior, _ = hosted._check_predecessor(config, state)
    require(prior["phase"] == "loaded")
    approved_bytes = receipt.read_bytes()
    approved = strict_json(approved_bytes)

    def recheck():
        hosted._check_predecessor(config, state, expected=prior)
        require(hashlib.sha256(reader("ACTIVE.json", 65536)).hexdigest() == approved["announcement_sha256"])
        require(approved_bytes == receipt.read_bytes())
    with tempfile.TemporaryDirectory(prefix="private-forecast-", dir=temp) as scratch:
        bundle = procedure(receipt=approved_bytes, state_env=config, reader=reader,
                           signing_key=env["B311_BUNDLE_KEY"].encode("utf-8"), scratch=Path(scratch))
        if task == "check":
            # Verify the signed predecessor, current policy and authorization.
            # An older model may supply the unchanged fitted tree for a fresh
            # recount. Never publish its historical answers once out of date.
            require(bundle.recipe == RECIPE and data_origin(bundle) == "city")
            release_check(Predictor(bundle))
            recheck()
            return None
        codes = render(bundle, datetime.now(UTC))
        recheck()
        site = temp / "resident-output"
        return write_new(site, codes, now=datetime.now(UTC), full=True)


def main(args=None):
    """No parameters may select a release, clock, input or file destination."""
    import logging

    if list(sys.argv[1:] if args is None else args) not in (["build"], ["verify"]):
        return 2
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            if list(sys.argv[1:] if args is None else args) == ["verify"]:
                temp, _, action = context(os.environ)
                require(action != "check" and not os.environ.get("B311_BUNDLE_KEY")
                        and not os.environ.get("B311_STATE_READ_TOKEN"))
                digest = verify_site(temp / "resident-output", datetime.now(UTC), full=True)
            else:
                digest = build(os.environ)
        if digest is not None:
            with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as f:
                f.write(f"digest={digest[0]}\nsite={digest[1]}\n")
        print("Verified guarded filing decisions." if digest else "Predecessor check passed without publication.")
        return 0
    except (Exception, SystemExit) as failure:
        allowed = {"approval", "restore", "pause", "holds", "active", "inventory", "applied", "prior_job",
                   "monitor", "prior_alerts", "host_unreachable", "prior_critical", "predecessor",
                   "state_changed", "daily", "scratch"}
        category = getattr(failure, "stage", None)
        if type(category) is str and category in allowed:
            print("Could not verify the private release stage " + category + ".")
        print("Filing publication refused. No authorization to deploy or confirm freshness.")
        return 1
    finally:
        logging.disable(previous)


if __name__ == "__main__":
    raise SystemExit(main())
