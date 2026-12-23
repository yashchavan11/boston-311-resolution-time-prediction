# Labelling through a commercial API: prepared for two providers, never run

This folder holds everything needed to ask an outside model for a structured label of a short report, up to
the point of making the call. No call has been made to anyone and nothing has been spent.

Two locks, both in `guard.py`, and both apply to every provider:

1. **Spending.** `SPENDING_APPROVED` is `False`. With it false, the only clients the code will use are the
   stand-ins in `mock.py` and `openai_mock.py`, which make no call. Changing it is Yash's decision.
2. **Content.** The functions that build a request accept invented reports (`SyntheticText`,
   `SyntheticReport`) and nothing else. The project's brief rules out sending what residents wrote, or their
   photographs, to any outside AI service. That is a rule of the project, not a pause, so there is no function
   here that wraps a real description or a real photograph for sending.

So what can this be used for, once spending is approved? For invented sentences and drawn pictures: to learn
what a label costs, how often a reply is unusable, and whether a model's labels of invented sentences agree with
the kind each sentence was written to describe. It cannot say anything about real requests.

## Two providers, one interface

Yash has not said which provider his credits are with. So neither is assumed. `providers.py` holds one record
per provider: how to build a request and a batch, how to send one request, how to read the reply, a stand-in
client, and how the real client would be made. `label.label_all` and `estimate.py` go through that record only.

| The same for both | Different for each |
|---|---|
| the instructions (`build.instructions_for`) | the shape of the request (`build.py`, `openai_build.py`) |
| the label schemas (`schema.py`) | what the stand-in refuses (`mock.py`, `openai_mock.py`) |
| the two locks | how a refusal, a cut-off reply and the token counts are reported (`label.py`) |
| the form of an outcome: labelled, refused, schema_failed, cut_off, invalid | prices, batch limits, image tokens, caching (`cost.py`) |

A request built for one provider is refused by the other's stand-in, and a stand-in refuses to answer for the
other provider. A third provider needs one builder, one stand-in, one reader and one entry in `providers.py`.

## Labels for four services

`schema.py` holds the fields of four labeling guides: Illegal Parking, Litter & Debris, Sidewalk Repair and
Illegal Graffiti (`docs/product/request_signals_labeling_guides.md`). Every label can say what it does not know,
in three ways:

- **Unknown.** Every field of a service ends with "cannot tell", "none stated" or "no".
- **Abstention.** `label_given` says whether a label was made at all. A report that belongs to another service,
  one with too little in it, and one in which something identifies a person are not labelled, and every field
  of the service then holds its unknown value. A reply that says "not labelled" and fills a field in anyway is
  thrown away as contradicting itself.
- **Uncertainty.** `certainty` separates a label that is plain from what was given from a reading another
  person might not share.

`rests_on` says whether the label came from the text, a picture, or both. A request can carry a picture beside
the sentence or in its place. The only pictures here are a few coloured shapes that `invented.py` draws.

## Files

| file | what it does |
|---|---|
| `guard.py` | the two locks, and the two kinds of invented report |
| `schema.py` | the labels of four services as JSON schemas both providers accept, and the check of a returned label |
| `invented.py` | invented sentences for each service and the drawn picture |
| `build.py` | Anthropic: the instructions, and the request for one report and for a batch. Pure functions |
| `openai_build.py` | OpenAI: the request for one report and the lines of a batch file. Pure functions |
| `mock.py`, `openai_mock.py` | stand-in clients that make no call, refuse what the documentation or this project rules out, and can return each kind of unusable reply |
| `label.py` | sends reports and reads replies. A reply is used only if the model finished normally and the label fits the schema and does not contradict itself |
| `providers.py` | the two providers behind one interface |
| `cost.py` | cost per 1,000 reports and per 1,000 photographs, by volume, and what a budget buys, from the price lists read on 23 December 2026 |
| `photo_prep.py` | strips a photograph's metadata and cuts it down to a token budget. Tested on drawn pictures only |
| `estimate.py` | writes the cost tables and runs invented reports of all four services through both stand-ins |

## What the estimate says

Tables are in `reports/request_signals/api_labeling/`. Every number in them is an estimate. Both providers are
priced under the same assumptions: 3 characters per token (2.2 to 4), and 150 tokens of thinking before the
label (0 to 600). Neither can be checked without a call, and the two providers count tokens differently, so a
difference of a few tens of percent between two models of similar price says nothing.

Dollars for 1,000 sentences of 300 characters, single requests, expected case with the range in brackets:

| Anthropic | | OpenAI | |
|---|---|---|---|
| `claude-opus-5-6` | 4.88 (1.72 to 14.11) | `gpt-6.3-astra` | 9.76 (9.90 to 28.23) |
| `claude-sonnet-5-6` | 2.44 (0.86 to 7.06) | `gpt-6.2-sol` | 2.44 (2.48 to 7.06) |
| | | `gpt-6.1-terra` | 1.22 (1.24 to 3.53) |
| `claude-haiku-5-5` | 0.13 (0.05 to 0.36) | `gpt-6-luna` | 0.13 (0.12 to 0.36) |

- **A batch costs half at both.** 100,000 sentences fit one batch at Anthropic and need two files at OpenAI,
  which takes at most 50,000 requests and one model per file.
- **The thinking is most of the bill.** It is billed as output at both providers, and output costs five times
  the input. That is why the high case is three times the expected one.
- **The two middle models and the two smallest cost the same** to the cent: their prices per token are equal.
  The largest OpenAI model costs twice the largest Anthropic one per token.
- **At OpenAI the low case is not the cheapest.** OpenAI caches a prefix only from 1,024 tokens. With few tokens
  per character the instructions stay under that and are paid in full on every request. Anthropic's minimum is
  512 tokens, which the instructions pass in every case (`instruction_sizes.csv`: 723 to 1,547 tokens).
- **Which model to use is Yash's choice.** The first approved run should be small enough that measured usage
  replaces these assumptions before anything larger is planned.

**What ten dollars buy** (`ten_dollar_pilot.csv`). In the high case, which is the one to plan with: 708 sentences
on `claude-opus-5-6`, 354 on `gpt-6.3-astra`, 1,417 on either middle model, and about 27,700 on either of the
smallest. A first run of 50 invented sentences on each of the seven models costs about $1.05, and $3.04 in the
high case. The same for all four services is $4.20, or $12.14 in the high case as single requests and half
that in batches.

**Photographs** (`cost_per_thousand_photos.csv`). A phone's full frame costs about 4,700 tokens of input at
Anthropic and about 3,000 at OpenAI. Cut down to 784 by 588 pixels it costs 588 and 570. `photo_prep.py` does
that for Anthropic's rule. It does not find or blur faces and licence plates, and nothing here may be used on a
real photograph. The OpenAI figures rest on an assumption: its images guide gives the counting rule (32-pixel
patches, at most 2,500 at detail "high", times 1.2) for `gpt-6-astra` and the 5.6 family, and does not list any
of the four models priced here. The table says so in a column of its own.

## Facts from the documentation that bear on a decision

Read on 23 December 2026. The reference page of OpenAI's "create a response" method was not read to its end, and
some of what `openai_build.py` relies on was read as a summary. Those points are marked there.

| | Anthropic | OpenAI |
|---|---|---|
| Used for training | no | not by default |
| Kept by default | the default model needs 30-day retention on the account. Under zero data retention the documented choice is `claude-opus-5-5` | abuse-monitoring logs for up to 30 days. A response is also kept as application state for 30 days unless `store` is false, which every request here sets |
| Zero data retention | by arrangement | needs OpenAI's approval |
| An image that was sent | cannot be deleted by the sender. Uploads through the Files API can | scanned on arrival, and a flagged image is kept for review whatever the account's retention |
| People in images | the API will not name them | not read |
| A declined request | on a single request the server can rerun it on another model (`fallbacks`). Not in a batch | a refusal is a reply. Nothing reruns it |
| A reply that misses the schema | reported as its own stop reason | strict mode constrains completed replies. A cut-off reply is reported as incomplete |
| Batch | half price, at most 100,000 requests or 256 MB, usually done within an hour and at most 24, results kept 29 days | half price, at most 50,000 requests and 200 MB, one model per file, within 24 hours, results kept 30 days |

## If a run is ever approved

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

For OpenAI the SDK reads the environment variable `OPENAI_API_KEY`. A key is set by Yash in his own terminal or
secret store. It is never pasted into a chat, a file of this repository or a command line that is logged.

Neither SDK (`anthropic`, `openai`) is installed in this project's environment. Each would go into its own
environment, with exact pins, like the text model's. `providers.py` holds how each client would be made. It was
written from the documentation and has never been run: treat its first run as a test.
