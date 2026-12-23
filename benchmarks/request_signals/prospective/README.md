# The prospective evaluation, automated

`docs/product/request_signals_protocol.md` fixed, before any request of its window existed, what will be compared on the requests of 28 December 2026 to 21 February 2027. This folder is the code that carries that out, on or after 2 March 2027, with nobody present.

It reads a folder of daily copies of the City's file in the layout of `daily_collection/collect.py`. The private study repository restores exactly that layout from its encrypted records, and its workflow runs this code at a pinned commit.

## What is in here

| File | What it does |
|---|---|
| `recipes.py` | The eight recipes of the protocol, each as a closing curve per request. Counting curves are recounted for each request's own morning. Trees are loaded from text |
| `measures.py` | Who is scored, the paired comparison over calendar weeks, Holm's correction, calibration, the still-open cohorts |
| `evaluate.py` | The nine tests, the thresholds, the tolerances, every table and the report. Also the run-once log, which is the product's own (`b311.holdout`) on this evaluation's file |
| `data.py` | From the folder of copies to the tables: the final copy through the product's adapter, the calendar of publications, what the daily copies say about the file, the place labels |
| `fetch.py` | The two public inputs that are not in the folder: the City's legacy yearly files and the Open Space layer as published now |
| `frozen.py`, `frozen_recipes.json` | Every file the recipes are made of, with its Git fingerprint in the protocol commit. The first step refuses to run if one differs |
| `run.py` | The steps, each a process of its own |
| `rehearse.py` | The same steps on six weeks of development requests |
| `requirements.lock` | The packages, each at one version and held to its published checksum |

## The steps

```
tables     the final copy and the earliest copy, each with the legacy files, as the product's case table
prepare    inputs, who could have used which file, place labels, counting curves, what the daily copies say
frames     the rows a set of trees is fitted on (released, refit, operational)
fit        one set of trees from its rows, and nothing else in memory
forecast   every recipe's closing curve for every request of the window
begin      the run-once log: this run is on record as started
score      the protocol's tables and report, and the run on record as completed, or as failed
```

Two reasons for cutting it this way.

**Memory.** Fitting the trees is the one heavy thing: the product's tree model writes every case out once per interval it was watched through. Each fit is therefore a process that holds its rows and nothing else. The rehearsal reports the most memory each step held.

**The single run.** Everything before `begin` scores nothing. It can fail and be repeated as often as needed. `begin` and `score` take seconds. A crash while fitting trees can therefore never use up the one run the protocol allows.

## Decisions made while writing it, before the window opened

These are readings of the protocol where its text left a choice. Each is the stricter of the readings available.

1. **Holm's correction widens the protocol's own interval.** The protocol's rule for one test is a 95% interval entirely below zero. For nine tests, the test ranked first by how often the challenger was not better gets the interval that covers 1 - 0.05/9, the next 1 - 0.05/8, and so on, and a test passes only if every test before it passed. A first draft compared a one-sided share with 0.05/9, which is twice as lenient as the protocol's own rule for a single test. It was corrected before any use, and a test pins the boundary.
2. **A test that cannot be run stays among the nine.** If T7 is not valid, or a service has too few requests, the other tests are still held to the bar for nine.
3. **"The challenger" in the research target is a recipe this research proposed**: Place, Place in the blend, the operational blend. The released blend passing T5 or T6 is not a research target met.
4. **Tolerances are judged for the challenger in question**, on supportable and on answered requests, plus the still-open cohorts. They are judged on the numbers themselves before any cell is held back by the small-group rule, and only the yes or no is written.
5. **The released trees are rebuilt, not copied.** The release's own trees were fitted from the City's files of 22 December, which exist on one computer. A machine without those files fits the released recipe as of 23 November from the earliest copy the study kept, which is of the next day, and the legacy files. The report says from which copy.
6. **Refit and operational trees are fitted from the final file, viewed as of the start of the window.** That is what the protocol calls a frozen-recipe replay. Both go through `b311.training` and `b311.pooled` in the order `fit_recipe` uses, so the only difference between the two sides of T7 is the ten inputs.
7. **A day the City did not publish** is a day with checks that got through and no new file. Requests that would have used that day's file get the inputs and the counting curve of the last file there was, as the service would have given them. After 96 hours without a file they are counted as not answered. A day with no check at all is listed and treated as published.
8. **The table ends at 08:30 on the day the final copy was published, or at that copy's last event if it is earlier.**
9. **The Open Space layer must be the copy of 23 December 2026 byte for byte.** The City replaces that file about once a week. The layer as published on the day of the evaluation is fetched too, and the report counts the requests whose label would differ.

## What it refuses

- Any window that touches the reserved period of 23 November to 22 December 2026. A rehearsal cuts every table at the start of that period before doing anything with it.
- The protocol's window before 2 March 2027, or without a copy published on or after that day.
- A recipe file that differs from the protocol commit.
- A second run without a written reason.
- Writing any table that is not classified in `report_fields.py`, or any cell the small-group rule holds back.
- Changing a release. The report ends with what the thresholds say, and nothing reads it.

## Running it here

```
python benchmarks/request_signals/prospective/rehearse.py              # the full rehearsal, about 12 minutes on two threads
python benchmarks/request_signals/prospective/rehearse.py --rounds 20  # a quick check of the code, writes nothing under reports/
python -m benchmarks.request_signals.prospective.frozen                # are the recipe files those of the protocol commit?
```

The rehearsal's numbers are on development requests. They are not results of the protocol.
