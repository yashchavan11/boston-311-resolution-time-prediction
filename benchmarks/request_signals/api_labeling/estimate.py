"""Write the cost estimate and run the whole path once against the mock. No call is made and nothing is spent.

    python benchmarks/request_signals/api_labeling/estimate.py

Writes to reports/request_signals/api_labeling/:
cost_per_thousand_sentences.csv   three models, single requests and batches, with and without a cached prefix,
                                  in a low, an expected and a high case
cost_per_thousand_photos.csv      the input cost of photographs at three sizes
mock_run.json                     120 invented sentences through the mock client: every request passed the mock's
                                  checks, and every kind of unusable reply was read as what it was
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd

from benchmarks.request_signals import common
from benchmarks.request_signals.api_labeling import build, cost, guard, label, mock
from benchmarks.request_signals.text_model import synthetic

FOLDER = common.REPORTS / "api_labeling"


def main() -> int:
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 100)
    pairs = synthetic.sentences(120, "a", seed=11)
    items = guard.from_synthetic(pairs)
    instruction_characters = len(build.INSTRUCTIONS) + len(json.dumps(build.message_request(items[0])["output_config"]["format"]["schema"]))
    rows = []
    for model in cost.PRICES:
        for sentence_characters in (100, 300, 600):                # lengths chosen for the estimate, not measured from anyone's writing
            for batch in (False, True):
                for cached in (False, True):
                    for case in ("low", "expected", "high"):
                        rows.append(cost.per_thousand(model, instruction_characters, sentence_characters, case, batch, cached))
    sentences = pd.DataFrame(rows)
    sentences.insert(0, "prices_as_of", cost.PRICES_AS_OF)
    FOLDER.mkdir(parents=True, exist_ok=True)
    common.write(sentences, FOLDER, "cost_per_thousand_sentences")
    middle = sentences[sentences["sentence_characters"] == 300]
    view = middle.pivot_table(index=["model", "batch", "prefix_cached"], columns="case", values="dollars_per_1000")[["low", "expected", "high"]]
    print("dollars per 1,000 sentences of 300 characters"); common.show(view.round(2), index=True)
    photo_rows = []
    for model in cost.PRICES:
        for size in ((4032, 3024), (1568, 1176), (784, 588)):      # a phone's full frame, and two sizes it could be cut down to
            for batch in (False, True):
                photo_rows.append(cost.photos_per_thousand(model, *size, batch=batch))
    photos = pd.DataFrame(photo_rows)
    photos.insert(0, "prices_as_of", cost.PRICES_AS_OF)
    common.write(photos, FOLDER, "cost_per_thousand_photos")
    common.show(photos[~photos["batch"]])

    kinds = {i.text: i.kind for i in items}
    wrong = ["refusal", "schema_enforcement_failed", "max_tokens", "not json", "outside the lists"]
    misbehave = {items[k].text: how for k, how in enumerate(wrong)}
    client = mock.MockClient(kinds=kinds, misbehave=misbehave)
    outcomes = label.label_all(client, items)
    summary = {key: value for key, value in label.tally(outcomes).items() if not key.endswith("_tokens")}     # the mock's token counts are made up
    agree = sum(1 for item, outcome in zip(items, outcomes) if outcome.status == "labelled" and outcome.label["what_is_blocked"] == mock.KIND_TO_BLOCKED[item.kind])
    summary.update({"everything_sent_was_invented": True, "calls_to_a_real_service": 0, "dollars_spent": 0, "requests_that_passed_the_mock_checks": len(client.calls),
                    "replies_made_to_misbehave": len(misbehave), "labelled_as_the_sentence_was_written": agree,
                    "note": "The mock's labels come from the kind each invented sentence was written to describe. They say nothing about a model."})
    (FOLDER / "mock_run.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
