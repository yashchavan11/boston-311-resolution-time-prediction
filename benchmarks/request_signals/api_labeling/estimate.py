"""Write the cost estimates for both providers and run the whole path once against the stand-ins. No call is made and nothing is spent.

    python benchmarks/request_signals/api_labeling/estimate.py

Writes to reports/request_signals/api_labeling/:
instruction_sizes.csv             the size of the instructions and the schema for each of the four services
cost_per_thousand_sentences.csv   seven models of two providers, single requests and batches, with and without a
                                  cached prefix, in a low, an expected and a high case
cost_per_thousand_photos.csv      the input cost of photographs at three sizes
cost_by_volume.csv                1,000, 10,000 and 100,000 reports: dollars in the three cases, and batch files needed
ten_dollar_pilot.csv              how many reports ten dollars buy, as a sentence alone and with a small picture
mock_run.json                     invented reports of four services through both stand-ins: every request passed the
                                  stand-in's checks, and every kind of unusable reply was read as what it was

The cost tables use the largest instructions and schema among the four services, so that no service costs more
than the table says.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd

from benchmarks.request_signals import common, report_fields
from benchmarks.request_signals.api_labeling import build, cost, invented, label, providers, schema

FOLDER = common.REPORTS / "api_labeling"
SENTENCE_CHARACTERS = (100, 300, 600)             # lengths chosen for the estimate, not measured from anyone's writing
PHOTO_SIZES = ((4032, 3024), (1568, 1176), (784, 588))      # a phone's full frame, and two sizes it could be cut down to
SMALL_PICTURE = (784, 588)
PILOT_DOLLARS = 10.0
UNUSABLE = {"anthropic": ["refusal", "schema_enforcement_failed", "max_tokens", "not json", "outside the lists", "contradicts itself"],
            "openai": ["refusal", "content_filter", "max_output_tokens", "not json", "outside the lists", "contradicts itself"]}


def instruction_characters(service: str) -> int:
    """Characters of everything that is the same in every request of a service: the instructions and the schema."""
    return len(build.instructions_for(service)) + len(json.dumps(schema.schema_for(service)))


def put(table: pd.DataFrame, name: str) -> pd.DataFrame:
    return common.write(table, FOLDER, name, spec=report_fields.REGISTRY[f"api_labeling/{name}.csv"])


def mock_run() -> dict:
    """Invented reports of every service through both stand-ins, with one of each unusable reply and three reports that must not be labelled."""
    out = {"everything_sent_was_invented": True, "calls_to_a_real_service": 0, "dollars_spent": 0,
           "note": "The stand-ins' labels come from the kind each invented report was written to describe. They say nothing about a model."}
    for name, provider in providers.PROVIDERS.items():
        per_service = {}
        for service in schema.SERVICES:
            items = invented.sentences(service, 30, seed=11)
            items[6] = invented.with_picture(items[6], seed=1)                                   # one report with a drawn picture as well
            decline = {items[7].text: "another service", items[8].text: "too little", items[9].text: "identifies"}
            kinds = {**{item.text: item.kind for item in items}, **decline}
            misbehave = {items[k].text: how for k, how in enumerate(UNUSABLE[name])}
            client = provider.mock_client(kinds=kinds, misbehave=misbehave)
            outcomes = label.label_all(client, items, provider=name, service=service)
            field, values = invented.decided_by(service)
            tally = {key: value for key, value in label.tally(outcomes).items() if not key.endswith("_tokens")}       # the stand-in's token counts are made up
            given = [o for o in outcomes if o.status == "labelled"]
            tally.update({
                "requests_that_passed_the_checks": len(client.calls), "replies_made_unusable": len(misbehave),
                "labelled_as_the_report_was_written": sum(1 for item, o in zip(items, outcomes) if o.status == "labelled" and item.text not in decline
                                                          and o.label[field] == values[item.kind]),
                "declined_to_label": sum(1 for o in given if o.label["label_given"] != schema.LABELLED),
                "with_a_drawn_picture": sum(1 for o in given if o.label["rests_on"] == "both"),
                "batch_requests_built": len(provider.batch(items, provider.default_model, service)),
            })
            per_service[service] = tally
        out[name] = {"model": provider.default_model, "documentation_read_on": provider.documentation_read_on, "services": per_service}
    return out


def main() -> int:
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    FOLDER.mkdir(parents=True, exist_ok=True)
    sizes = pd.DataFrame([{"service": service, "instruction_characters": len(build.instructions_for(service)), "schema_characters": len(json.dumps(schema.schema_for(service))),
                           **{f"tokens_{case}": cost.text_tokens(instruction_characters(service), case) for case in ("low", "expected", "high")},
                           "fields": len(schema.fields_for(service))} for service in schema.SERVICES])
    sizes = put(sizes, "instruction_sizes")
    print("what every request of a service carries"); common.show(sizes, view_of=common.report_name(FOLDER, "instruction_sizes"))
    largest = max(instruction_characters(service) for service in schema.SERVICES)

    rows = []
    for model in cost.PRICES:
        for characters in SENTENCE_CHARACTERS:
            for batch in (False, True):
                for cached in (False, True):
                    for case in ("low", "expected", "high"):
                        rows.append(cost.per_thousand(model, largest, characters, case, batch, cached))
    sentences = pd.DataFrame(rows).drop(columns="_exact_dollars_per_1000")
    sentences.insert(0, "prices_as_of", cost.PRICES_AS_OF)
    sentences = put(sentences, "cost_per_thousand_sentences")
    middle = sentences[(sentences["sentence_characters"] == 300) & sentences["prefix_cached"].eq(sentences.groupby(["model", "batch", "case"])["prefix_cached"].transform("max"))]
    view = middle.pivot_table(index=["provider", "model", "batch"], columns="case", values="dollars_per_1000")[["low", "expected", "high"]]
    print("\ndollars per 1,000 sentences of 300 characters, with the prefix cached where it is long enough")
    common.show(view.round(2), view_of=common.report_name(FOLDER, "cost_per_thousand_sentences"), index=True)

    photos = pd.DataFrame([cost.photos_per_thousand(model, *size, batch=batch) for model in cost.PRICES for size in PHOTO_SIZES for batch in (False, True)])
    photos.insert(0, "prices_as_of", cost.PRICES_AS_OF)
    photos = put(photos, "cost_per_thousand_photos")
    print("\ninput dollars per 1,000 photographs"); common.show(photos[~photos["batch"]], view_of=common.report_name(FOLDER, "cost_per_thousand_photos"))

    volume = pd.DataFrame([cost.at_volume(model, largest, 300, reports, batch) for model in cost.PRICES for batch in (False, True) for reports in cost.VOLUMES])
    volume.insert(0, "prices_as_of", cost.PRICES_AS_OF)
    volume = put(volume, "cost_by_volume")
    print("\ndollars for 1,000 to 100,000 sentences of 300 characters"); common.show(volume, view_of=common.report_name(FOLDER, "cost_by_volume"))

    pilot_rows = []
    for model in cost.PRICES:
        for batch in (False, True):
            alone = cost.bought_for(PILOT_DOLLARS, model, largest, 300, batch)
            pictured = cost.bought_for(PILOT_DOLLARS, model, largest, 300, batch, picture_tokens=cost.picture_tokens(model, *SMALL_PICTURE))
            pilot_rows.append({"provider": alone["provider"], "model": model, "batch": batch, "budget_dollars": PILOT_DOLLARS,
                               "sentences_in_the_expected_case": alone["reports_in_the_expected_case"], "sentences_in_the_high_case": alone["reports_in_the_high_case"],
                               "sentences_with_a_small_picture_in_the_expected_case": pictured["reports_in_the_expected_case"],
                               "sentences_with_a_small_picture_in_the_high_case": pictured["reports_in_the_high_case"]})
    pilot = pd.DataFrame(pilot_rows)
    pilot.insert(0, "prices_as_of", cost.PRICES_AS_OF)
    pilot = put(pilot, "ten_dollar_pilot")
    print("\nwhat ten dollars buy"); common.show(pilot, view_of=common.report_name(FOLDER, "ten_dollar_pilot"))

    summary = common.write_json(mock_run(), FOLDER, "mock_run")
    print(json.dumps(summary, indent=1))          # safe: counts of invented sentences sent to a stand-in
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
