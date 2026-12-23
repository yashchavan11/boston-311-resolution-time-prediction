"""Pilot: does what a resident wrote say anything about how long the case takes?

This runs on the 14-day feasibility sample (``field_audit.py``), joined to
the City's file by case number. It is a pilot: the sample can show whether
a signal exists and roughly how large, and it cannot establish a gain of a
few percent for one service. Nothing here is a full result.

The comparison is always "the locked simple forecast, plus this information"
against "the locked simple forecast, recalibrated". Both sides are a
logistic regression on the forecast's log-odds, fitted on training days
only, so that a gain is a gain from the information and not from a
correction of the forecast's level.

Steps of information, each added to the one before
---------------------------------------------------
forecast      the locked comparator's own chance, recalibrated (the control)
channel       filed in the app or by phone
presence      a description exists, a photo was stamped at filing, how long the description is
keywords      service-specific yes/no facts read off the description by fixed rules (below)
words         every word and word pair that at least five training requests use (TF-IDF)

Controls
--------
shuffled      the description-derived columns are permuted among requests of the same service,
              channel and day, on both sides of the split. A gain that survives shuffling is not
              about the content.
no templates  requests whose description is shared by 20 or more requests are left out. About a
              quarter of Illegal Parking descriptions are stock text.
no repeats    requests are left out when an earlier request of the same service came from about the
              same spot (30 metres) in the 24 hours before. Two reports of one car are not two
              independent cases, and one of them in training and one in testing would flatter the text.

Splits
------
forward       each of the later sampled days is forecast from the sampled days before it. Strict,
              and thin: Illegal Parking has seven days in all.
leave a day out   each sampled day is forecast from the thirteen others. More data, and less
              strict: a later day helps forecast an earlier one. The forecast's own chance is an
              input on both sides, which carries the service's level at the time.

The rules were written from what the City says it prioritises and from counts of words (a word was
looked at only if at least ten requests of the service use it). No description was read by a person
or by an AI system: see decision RS3. The rules are therefore unvalidated against human labels, and
this script says nothing about how accurate they are, only whether they separate outcomes.

Tables in reports/request_signals/text_pilot/
---------------------------------------------
gains.csv            every step, split, service and horizon, with a day-block interval
keywords.csv         how often each rule fires and the closing shares with and without it
templates.csv        how much of each service's text is stock text
description_against_team.csv   for graffiti and blocked sidewalks: what the description mentions, against the team the City assigned

Run:  python benchmarks/request_signals/text_pilot.py
"""
import json
import re
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy import sparse

from b311.features import daily_cutoffs
from benchmarks.request_signals import common, field_audit, pause, place
from benchmarks.request_signals.counting import EDGES, Replay, labels_at

FOLDER = common.REPORTS / "text_pilot"
HORIZONS = (("8 hours", 8 / 24), ("1 day", 1.0), ("7 days", 7.0))
TEMPLATE_MIN = 20

RULES = {
    "Illegal Parking": {
        "bike lane": r"\b(bike|bicycle|cycle)\s*(lane|track|path)",
        "hydrant": r"hydrant",
        "crosswalk": r"cross\s*walk",
        "ramp or accessible space": r"\bramp\b|handicap|wheel\s*chair|accessible|disab|\bhp\b",
        "driveway": r"drive\s*way",
        "sidewalk": r"side\s*walk",
        "bus stop or lane": r"\bbus\b",
        "resident permit": r"resident|permit|sticker",
        "double parked": r"double[\s-]*park",
        "no stopping or tow zone": r"\btow\b|no\s+(parking|stopping|standing)|tow\s*zone",
        "commercial or loading": r"commercial|loading|deliver",
        "lasting or repeated": r"\bdays\b|\bweeks\b|overnight|every\s+(day|night|morning|week)|always|constantly|abandon",
        "asks for a ticket or tow": r"ticket|tow\b|enforce",
    },
    "Litter & Debris": {
        "bulky item": r"mattress|couch|sofa|furniture|\btv\b|television|chair|dresser|appliance|fridge|refrigerator|box\s*spring|cabinet|table\b",
        "glass": r"glass|bottle|shard",
        "bags": r"\bbags?\b",
        "needles": r"needle|syringe",
        "leaves or branches": r"leaves|branch|yard\s*waste|brush\b",
        "dumped": r"dump",
        "a lot of it": r"all\s+over|everywhere|\bpiles?\b|lots?\s+of|tons\s+of|huge|large\s+amount|overflow",
        "blocking": r"block",
        "food or animal": r"food|rat\b|rats\b|rodent|dead\b|feces|poop",
    },
    "Sidewalk Repair": {
        "trip or fall": r"trip|fell\b|fall\b|falls\b|hazard|danger|injur|hurt",
        "raised or uneven": r"raised|lifted|uneven|heav|sunk|sink|\bgap\b|\blip\b|buckl",
        "hole or missing": r"\bhole|missing|sinkhole|pothole",
        "cracked or broken": r"crack|broken|crumbl|damaged",
        "tree roots": r"\broots?\b|\btree",
        "access": r"wheel\s*chair|stroller|\bada\b|accessib|walker|cane\b",
        "bricks": r"brick",
    },
    "Illegal Graffiti": {
        "sign, pole, light or box": r"\bsigns?\b|\bpoles?\b|\blight|\bbox\b|mailbox|meter|signal",
        "wall or building": r"\bwall|building|door|garage|storefront|house\b",
        "park or playground": r"\bpark\b|playground|bench|field\b",
        "bridge or underpass": r"bridge|underpass|overpass|tunnel",
        "offensive": r"offensive|hate|racis|swastika|slur|obscen",
    },
    "Illegally Blocked Sidewalk": {
        "vehicle": r"\bcars?\b|vehicle|truck|\bvan\b|parked|parking|scooter|moped|motorcycle",
        "construction": r"construction|scaffold|contractor|dumpster|permit|equipment|fence|jersey|cone",
        "trash or objects": r"trash|barrel|\bbins?\b|furniture|debris|boxes",
        "plants": r"\btree|bush|hedge|branch|overgrow|weed|shrub",
        "sign, pole or fixture": r"\bsigns?\b|\bpoles?\b|bike\s*rack|\brack\b|bench|planter|a[\s-]*frame",
        "restaurant or shop": r"restaurant|patio|tables?\b|chairs?\b|store|business|cafe",
    },
}
# Services whose requests go to different teams depending on what the problem is. For these the pilot also
# asks whether a rule on the description says which team a request ended up with.
ROUTED = {
    "Illegal Graffiti": {"Property Management": r"^Property Management", "a transportation or lighting team": r"BTD|Street Lighting",
                         "a parks team": r"Parks|BPRD", "Public Works Highway": r"PWD Highway"},
    "Illegally Blocked Sidewalk": {"Public Works Code Enforcement": r"Code Enforcement", "a transportation team": r"BTD"},
}
NEGATION = re.compile(r"\b(not|no|never|isn'?t|aren'?t|wasn'?t|without|doesn'?t|don'?t)\b")
STOCK = re.compile(r"reports?\s+submitted\s+via|tap\s+for\s+(?:the\s+)?full\s+report")
TRANSLATED = re.compile(r"auto[\s-]*translated|translated\s+from|original\s*\(")


def keyword_flags(text: pd.Series, rules: dict) -> pd.DataFrame:
    """Yes/no per rule. A match does not count when a negation stands in the four words before it, in the same clause."""
    lowered = text.fillna("").str.lower()
    out = {}
    for name, pattern in rules.items():
        compiled = re.compile(pattern)

        def fires(t: str) -> bool:
            for match in compiled.finditer(t):
                clause = re.split(r"[,.;:!?\n]", t[max(0, match.start() - 60):match.start()])[-1]      # "no hydrant here, resident permit": the comma ends the denial
                if not NEGATION.search(" ".join(clause.split()[-4:])):
                    return True
            return False
        out[name] = lowered.map(fires).to_numpy(dtype=bool)
    return pd.DataFrame(out, index=text.index)


def normalise(text: pd.Series) -> pd.Series:
    """A description reduced to its words, so that the same sentence with another number or plate counts as the same text."""
    return text.fillna("").str.lower().str.replace(r"\[[a-z]+\]", " ", regex=True).str.replace(r"[^a-z ]+", " ", regex=True).str.split().str.join(" ")


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_predict(train_x, train_y, test_x, strength: float = 1.0) -> np.ndarray:
    """A logistic regression with a mild pull toward zero on every coefficient. Falls back to the training share if only one outcome was seen."""
    if len(np.unique(train_y)) < 2:
        return np.full(test_x.shape[0], float(np.mean(train_y)))
    model = LogisticRegression(C=strength, max_iter=400, solver="lbfgs")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(train_x, train_y)
    return model.predict_proba(test_x)[:, 1]


def day_block_interval(diff: np.ndarray, day: np.ndarray, n: int = 2000, seed: int = 0) -> tuple:
    """A 95% interval for a mean difference when whole days are resampled."""
    frame = pd.DataFrame({"d": diff, "day": day}).groupby("day").agg(s=("d", "sum"), n=("d", "size"))
    if len(frame) < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(frame), size=(n, len(frame)))
    means = frame["s"].to_numpy()[picks].sum(axis=1) / frame["n"].to_numpy()[picks].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


# ---------------------------------------------------------------------------
# What may leave this script
# ---------------------------------------------------------------------------
#
# The first version wrote the gains table as it was computed. Five of its rows came from groups of 3 to 7
# requests, and two more pairs of rows let an 8-request group be recovered by subtraction. It also printed
# the unsuppressed keyword and team tables to the terminal. Every table now passes through one of the
# functions below before it is written or printed, and ``common.write`` and ``common.show`` refuse a table
# that still holds a small count.

GAIN_KEYS = ["requests_group", "horizon", "split", "content"]
APP_ONLY = ", app requests only"


def publishable_gains(gains: pd.DataFrame, minimum: int = common.SMALL_GROUP) -> pd.DataFrame:
    """The gains table with nothing computed from fewer than ``minimum`` requests, and nothing that lets such a group be recovered.

    A row scored on fewer than ``minimum`` requests keeps its labels and loses every number. Zero scored requests is
    written as zero. Then the pairs "a service" and "that service, app requests only": if the requests of the
    service that are NOT app requests number from 1 to ``minimum`` - 1, their closing share follows from the two
    rows by subtraction, so the app-only row is held back as well.
    """
    numbers = [c for c in gains.columns if c not in GAIN_KEYS + ["requests", "test_days"]]
    scored = pd.to_numeric(gains["requests"], errors="coerce").fillna(0).to_numpy()
    out = gains.copy()
    out["requests"] = out["requests"].astype("object")
    for column in numbers + ["test_days"]:
        out[column] = out[column].astype("object")
    small = (scored >= 1) & (scored < minimum)
    out.loc[small, "requests"] = f"under {minimum}"
    out.loc[scored < minimum, numbers] = np.nan
    out.loc[small, "test_days"] = np.nan                      # a handful of requests on a known number of days narrows down which days
    lookup = {tuple(row[k] for k in GAIN_KEYS): i for i, row in gains.iterrows()}
    for keys, child in lookup.items():
        group = keys[0]
        if not str(group).endswith(APP_ONLY):
            continue
        parent = lookup.get((str(group)[: -len(APP_ONLY)],) + keys[1:])
        if parent is None:
            continue
        rest = scored[gains.index.get_loc(parent)] - scored[gains.index.get_loc(child)]
        if 1 <= rest < minimum and scored[gains.index.get_loc(child)] >= minimum:
            out.loc[child, "requests"] = common.WITHHELD
            out.loc[child, numbers + ["test_days"]] = np.nan
    return out


def publishable_keywords(keywords: pd.DataFrame, minimum: int = common.SMALL_GROUP) -> pd.DataFrame:
    """The keyword table with rules that fire on fewer than ``minimum`` descriptions masked. Shares for each side are already blank when that side is small."""
    values = [c for c in keywords.columns if c.startswith(("closed", "closures", "beyond", "share"))]
    return common.suppress_small(keywords, "fires", values, minimum)


def publishable_routed(routed: pd.DataFrame, minimum: int = common.SMALL_GROUP) -> pd.DataFrame:
    """The description-against-team table with every row under ``minimum`` requests masked."""
    values = [c for c in routed.columns if c.startswith(("assigned", "closed"))]
    return common.suppress_small(routed, "requests", values, minimum)


def main() -> int:
    pause.require_not_paused("Fitting on what residents wrote")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
    started = time.time()
    sample = field_audit.load_sample(with_text=True)
    sample = sample[sample["id_format_ok"]].drop_duplicates("case_id")
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    cases = prep.cases
    position = pd.Series(np.arange(len(cases)), index=cases["case_id"].astype(str))
    # Every City-file case of the sampled days is in the pilot, with or without an Open311 record: a phone request simply has no text.
    day_of = cases["opened_at"].dt.strftime("%Y-%m-%d")
    rows = np.flatnonzero(day_of.isin(sorted(sample["sample_day"].unique())).to_numpy())
    info = sample.set_index("case_id").reindex(cases["case_id"].astype(str).iloc[rows].to_numpy())
    frame = pd.DataFrame({
        "row": rows, "service": cases["service_raw"].astype("object").fillna("unknown").iloc[rows].to_numpy(),
        "day": day_of.iloc[rows].to_numpy(), "app": (cases["channel_raw"].astype(str).iloc[rows] == "BOS311").to_numpy(),
        "team": cases["team_raw"].astype(str).iloc[rows].to_numpy(),
        "has_description": info["has_description"].fillna(False).to_numpy(dtype=bool),
        "photo_at_filing": (info["n_photos_at_filing"].fillna(0) > 0).to_numpy(),
        "n_words": info["n_words"].fillna(0).to_numpy(dtype=float),
        "text": info["description_redacted"].fillna("").to_numpy(),
    })
    frame["repeat"] = place.load_labels(cases["case_id"].iloc[rows])["repeat_within_a_day"].fillna(False).to_numpy(dtype=bool)
    frame["norm"] = normalise(frame["text"])
    shared = frame.loc[frame["has_description"], "norm"].value_counts()
    frame["stock_text"] = frame["norm"].map(shared).fillna(0).to_numpy() >= TEMPLATE_MIN
    frame["stock_report"] = frame["text"].str.lower().str.contains(STOCK.pattern, regex=True)
    frame["auto_translated"] = frame["text"].str.lower().str.contains(TRANSLATED.pattern, regex=True)

    # the locked comparators' forecasts for exactly these requests, replayed morning by morning
    replay = Replay(prep, rows, daily_cutoffs(pd.Timestamp("2026-07-01"), pd.Timestamp("2026-11-22")))
    primary_curve = replay.nested([], recent_half_life=28.0, recent_strength=200.0)
    short_curve = replay.nested([replay.day_kind_level(), replay.part_of_day_level(), replay.column_level("neighborhood", cases["neighborhood"])])
    for label, h in HORIZONS:
        frame[f"y {label}"] = labels_at(prep, rows, h)
        frame[f"p {label}"] = (short_curve if h < 1 else primary_curve)[:, EDGES.index(float(h))]

    # ------------------------------------------------------------------ stock text and translation
    stock = []
    for svc, part in frame[frame["has_description"]].groupby("service"):
        if len(part) < 100:
            continue
        stock.append({"service": svc, "descriptions": len(part), "share_stock_text": float(part["stock_text"].mean()),
                      "share_reporting_tool_sentence": float(part["stock_report"].mean()), "share_auto_translated": float(part["auto_translated"].mean()),
                      "share_unique": float((part["norm"].map(shared) == 1).mean()), "share_repeat_of_a_request_nearby_within_a_day": float(part["repeat"].mean())})
    stock = pd.DataFrame(stock).sort_values("descriptions", ascending=False)
    FOLDER.mkdir(parents=True, exist_ok=True)
    common.write(stock.round(4), FOLDER, "templates", counts=["descriptions"])
    common.show(stock.round(3), counts=["descriptions"])

    # ------------------------------------------------------------------ what each rule separates
    flags = {svc: keyword_flags(frame.loc[frame["service"] == svc, "text"], rules) for svc, rules in RULES.items()}
    key_rows = []
    for svc, table in flags.items():
        part = frame.loc[table.index]
        described = part["has_description"].to_numpy()
        for name in table.columns:
            fired = table[name].to_numpy() & described
            row = {"service": svc, "rule": name, "descriptions": int(described.sum()), "fires": int(fired.sum()), "share": float(fired[described].mean())}
            for label, _h in HORIZONS:
                y = part[f"y {label}"].to_numpy(); p = part[f"p {label}"].to_numpy()
                ok = described & ~np.isnan(y)
                a, b = ok & fired, ok & ~fired
                row[f"closed {label}, rule fires"] = float(y[a].mean()) if a.sum() >= field_audit.common.SMALL_GROUP else np.nan
                row[f"closed {label}, rule silent"] = float(y[b].mean()) if b.sum() >= field_audit.common.SMALL_GROUP else np.nan
                # the same gap after the locked forecast has had its say: observed minus forecast, with and without the rule
                row[f"beyond the forecast {label}"] = float((y[a] - p[a]).mean() - (y[b] - p[b]).mean()) if min(a.sum(), b.sum()) >= field_audit.common.SMALL_GROUP else np.nan
            key_rows.append(row)
    keywords = pd.DataFrame(key_rows)
    keywords = publishable_keywords(keywords.round(4))
    common.write(keywords, FOLDER, "keywords", counts=["fires"])
    common.show(keywords, counts=["fires"])

    # ------------------------------------------------------------------ steps of information
    days = sorted(frame["day"].unique())

    def design(part: pd.DataFrame, label: str, step: str, rule_table, vectorizer=None, fit: bool = False, shuffle_rng=None):
        base = [logit(part[f"p {label}"].to_numpy())]
        if step == "forecast":
            return np.column_stack(base), vectorizer
        base.append(part["app"].to_numpy(dtype=float))
        if step == "channel":
            return np.column_stack(base), vectorizer
        text_block = [part["has_description"].to_numpy(dtype=float), part["photo_at_filing"].to_numpy(dtype=float), np.log1p(part["n_words"].to_numpy())]
        text = part["text"]
        rules_now = rule_table.loc[part.index] if rule_table is not None else None
        if shuffle_rng is not None:                       # permute everything that comes from the description within service, channel and day
            order = np.arange(len(part))
            for _key, idx in part.reset_index(drop=True).groupby(["service", "app", "day"]).indices.items():
                order[idx] = shuffle_rng.permutation(idx)
            text_block = [col[order] for col in text_block]
            text = text.iloc[order]
            rules_now = rules_now.iloc[order] if rules_now is not None else None
        dense = base + text_block
        if step == "presence":
            return np.column_stack(dense), vectorizer
        if step == "keywords":
            return np.column_stack(dense + ([rules_now.to_numpy(dtype=float)] if rules_now is not None else [])), vectorizer
        if step == "words":
            if fit:
                vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-z][a-z']+\b", ngram_range=(1, 2), min_df=5, sublinear_tf=True, max_features=3000)
                words = vectorizer.fit_transform(text)
            else:
                words = vectorizer.transform(text)
            return sparse.hstack([sparse.csr_matrix(np.column_stack(dense)), words]).tocsr(), vectorizer
        raise ValueError(step)

    def evaluate(part: pd.DataFrame, label: str, split: str, rule_table, shuffle: bool = False) -> dict:
        y_all = part[f"y {label}"].to_numpy()
        usable = part[~np.isnan(y_all)]
        test_days = [d for d in sorted(usable["day"].unique())]
        preds = {step: np.full(len(usable), np.nan) for step in ("forecast", "channel", "presence", "keywords", "words")}
        rng = np.random.default_rng(11) if shuffle else None
        for day in test_days:
            test = (usable["day"] == day).to_numpy()
            train = (usable["day"] < day).to_numpy() if split == "forward" else ~test
            if train.sum() < 150 or len(np.unique(usable.loc[train, f"y {label}"])) < 2:
                continue
            for step in preds:
                if step == "keywords" and rule_table is None:
                    continue
                tx, vec = design(usable[train], label, step, rule_table, fit=True, shuffle_rng=rng)
                sx, _ = design(usable[test], label, step, rule_table, vectorizer=vec, shuffle_rng=rng)
                preds[step][test] = fit_predict(tx, usable.loc[train, f"y {label}"].to_numpy(), sx, strength=0.3 if step == "words" else 1.0)
        y = usable[f"y {label}"].to_numpy()
        scored = ~np.isnan(preds["forecast"])
        out = {"requests": int(scored.sum()), "test_days": int(usable.loc[scored, "day"].nunique()), "share_closed": float(y[scored].mean()) if scored.any() else np.nan,
               "raw_forecast": float(np.mean((usable[f"p {label}"].to_numpy()[scored] - y[scored]) ** 2)) if scored.any() else np.nan}
        if not scored.any():
            return out
        control = (preds["forecast"][scored] - y[scored]) ** 2
        out["forecast"] = float(control.mean())
        for step in ("channel", "presence", "keywords", "words"):
            if np.isnan(preds[step][scored]).all():
                continue
            loss = (preds[step][scored] - y[scored]) ** 2
            low, high = day_block_interval(loss - control, usable.loc[scored, "day"].to_numpy())
            out[step] = float(loss.mean())
            out[f"{step}_pct"] = 100 * float((loss.mean() - control.mean()) / control.mean())
            out[f"{step}_low_pct"] = 100 * low / control.mean(); out[f"{step}_high_pct"] = 100 * high / control.mean()
        return out

    gain_rows = []
    groups = [("all services", frame, None)]
    for svc in RULES:
        part = frame[frame["service"] == svc]
        groups.append((svc, part, flags[svc]))
        groups.append((f"{svc}, app requests only", part[part["app"]], flags[svc]))
    groups.append(("Illegal Parking, app requests, no stock text", frame[(frame["service"] == "Illegal Parking") & frame["app"] & ~frame["stock_text"] & ~frame["stock_report"]],
                   flags["Illegal Parking"]))
    groups.append(("Illegal Parking, app requests, no repeats", frame[(frame["service"] == "Illegal Parking") & frame["app"] & ~frame["repeat"]], flags["Illegal Parking"]))
    groups.append(("Illegal Parking, app requests, no stock text and no repeats",
                   frame[(frame["service"] == "Illegal Parking") & frame["app"] & ~frame["repeat"] & ~frame["stock_text"]], flags["Illegal Parking"]))
    for name, part, rule_table in groups:
        for label, _h in HORIZONS:
            for split in ("forward", "leave a day out"):
                for shuffle in (False, True):
                    if shuffle and split == "forward":
                        continue
                    result = evaluate(part, label, split, rule_table, shuffle)
                    result.update({"requests_group": name, "horizon": label, "split": split, "content": "shuffled" if shuffle else "as written"})
                    gain_rows.append(result)
            print(f"  scored {name} at {label}", flush=True)
    gains = pd.DataFrame(gain_rows)
    lead = ["requests_group", "horizon", "split", "content", "requests", "test_days", "share_closed", "raw_forecast", "forecast"]
    gains = gains[lead + [c for c in gains.columns if c not in lead]]
    gains = publishable_gains(gains.round(5))
    common.write(gains, FOLDER, "gains", counts=["requests"])
    shown = ["requests_group", "horizon", "split", "content", "requests", "forecast"] + [c for c in gains.columns if c.endswith("_pct") and "low" not in c and "high" not in c]
    common.show(gains[shown], counts=["requests"])

    # ------------------------------------------------------------------ what the description says, against the team the City assigned
    routed_rows = []
    for svc, teams in ROUTED.items():
        g = frame[(frame["service"] == svc) & frame["has_description"]]
        table = flags[svc].loc[g.index]
        columns = list(table.columns) + ["none of these"]
        for name in columns:
            fired = (~table.any(axis=1).to_numpy()) if name == "none of these" else table[name].to_numpy()
            row = {"service": svc, "description_mentions": name, "requests": int(fired.sum())}
            for label, pattern in teams.items():
                row[f"assigned to {label}"] = float(g.loc[fired, "team"].str.contains(pattern).mean()) if fired.sum() else np.nan
            seven = g.loc[fired, "y 7 days"].to_numpy()
            row["closed within 7 days"] = float(np.nanmean(seven)) if (~np.isnan(seven)).sum() >= field_audit.common.SMALL_GROUP else np.nan
            routed_rows.append(row)
        everyone = {"service": svc, "description_mentions": "(every described request)", "requests": int(len(g))}
        for label, pattern in teams.items():
            everyone[f"assigned to {label}"] = float(g["team"].str.contains(pattern).mean())
        everyone["closed within 7 days"] = float(np.nanmean(g["y 7 days"].to_numpy()))
        routed_rows.append(everyone)
    routed = pd.DataFrame(routed_rows)
    routed = publishable_routed(routed.round(4))
    common.write(routed, FOLDER, "description_against_team", counts=["requests"])
    common.show(routed, counts=["requests"])

    snapshot = prep.snapshot
    common.record_run("text_pilot", snapshot, {"sample_days": days, "template_min": TEMPLATE_MIN, "tfidf": {"ngrams": [1, 2], "min_df": 5, "max_features": 3000}},
                      {"requests": int(len(frame)), "described": int(frame["has_description"].sum())}, time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
