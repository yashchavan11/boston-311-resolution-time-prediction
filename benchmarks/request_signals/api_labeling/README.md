# Labelling through a commercial API: prepared, never run

This folder holds everything needed to ask an outside model for a structured label of a short report, up to
the point of making the call. No call has been made and nothing has been spent.

Two locks, both in `guard.py`:

1. **Spending.** `SPENDING_APPROVED` is `False`. With it false, the only client the code will use is the mock
   in `mock.py`, which makes no call. Changing it is Yash's decision.
2. **Content.** The functions that build a request accept `SyntheticText` and nothing else. The project's brief
   rules out sending what residents wrote, or their photographs, to any outside AI service. That is a rule of
   the project, not a pause, so there is no function here that wraps a real description for sending.

So what can this be used for, once spending is approved? For invented sentences: to learn what a label costs,
how often a reply is unusable, and whether a model's labels of invented sentences agree with the kind each
sentence was written to describe. It cannot say anything about real requests.

The provider is an assumption. The request shapes in `build.py` and the checks in `mock.py` follow one
provider's documentation (Anthropic's Messages API). If the credits are with another provider, those two files
and the price list in `cost.py` change, and the rest stays.

## Files

| file | what it does |
|---|---|
| `schema.py` | the label: the five fields of the Illegal Parking labeling guide as a JSON schema |
| `build.py` | builds the request for one sentence, and the request list for a batch. Pure functions |
| `mock.py` | a stand-in client that makes no call, refuses request shapes the documentation lists as errors, and can return each kind of unusable reply |
| `label.py` | sends sentences and reads replies. A reply is used only if the model stopped normally and the label fits the schema |
| `cost.py` | cost per 1,000 sentences and per 1,000 photographs, from the price list read on 23 December 2026 |
| `photo_prep.py` | strips a photograph's metadata and cuts it down to a token budget. Tested on drawn pictures only |
| `estimate.py` | writes the cost tables and runs 120 invented sentences through the mock |

## What the estimate says

Tables are in `reports/request_signals/api_labeling/`. For a sentence of 300 characters on the documented
default model (`claude-opus-5-6`), 1,000 labels cost about $7.50 as single requests and about $2.40 to $3.70
in a batch, with a range from under $1 to about $18 depending on two things nobody can know without a call:
how many tokens the text really is, and how much the model thinks before answering. A smaller model
(`claude-haiku-5-5`) is about forty times cheaper. Which model to use is Yash's choice. Every number in those
tables is an estimate, and the first approved run should be 50 invented sentences so that measured usage
replaces the assumptions.

The instructions and the schema together are estimated at 525 to 954 tokens. The smallest prompt the API will
cache is 512 tokens, and a shorter one is skipped without an error. So the saving from caching in those tables
is not certain: the first run has to read `cache_read_input_tokens` in the usage to see whether it happened.

A photograph at a phone's full size costs about 4,700 tokens of input. Cut down to 784 by 588 pixels it costs
588. `photo_prep.py` does that, but it does not find or blur faces and licence plates, and nothing here may
be used on a real photograph.

## Facts from the documentation that bear on a decision

- The default model needs 30-day data retention on the account. Under zero data retention the documented
  choice is `claude-opus-5-5`.
- An image sent in a request cannot be deleted by the sender afterwards (uploads through the Files API can).
- The API will not name people in images.
- A batch costs half and usually finishes within an hour, at most 24. A batch request cannot carry the
  server-side fallback.

## If a run is ever approved

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

The SDK (`anthropic`) is not installed in this project's environment. It would go into its own environment,
with exact pins, like the text model's. `label.real_client` is written from the documentation and has never
been run: treat its first run as a test.
