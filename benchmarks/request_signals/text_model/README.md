# The local text model

A small text encoder that runs on this machine, offline, on the CPU. It is installed so that the text steps of the research can be built and tested. **It has been run on invented sentences only.**

## What may be done with it, and what may not

Yash approved, on 23 December 2026: installing CPU-only PyTorch, the Python packages it needs and `sentence-transformers/all-MiniLM-L6-v2`, in a separate environment, from the official package sources, at pinned versions, for offline inference. The approval covers installing, implementing and testing with synthetic or appropriately licensed data.

It does not cover fitting or running anything on what residents wrote. That work is on hold until the City has answered about permission (`../pause.py`). Nothing in this folder can load a resident's description: the only loader here is `synthetic.py`, and the sample's own loader refuses to return text while the pause is on.

## What is here

| File | What it is |
|---|---|
| `requirements.txt` | Every package of the environment at an exact version |
| `lock.json` | For each package: the version, the host it was downloaded from, the file name and its SHA-256 |
| `model_manifest.json` | The model's repository, the pinned revision, its licence, and the SHA-256 of every file |
| `fetch_model.py` | Fetches the model at the pinned revision and checks every file. The only step that uses the network |
| `encoder.py` | Loads the model from disk and encodes sentences, with the network blocked |
| `synthetic.py` | Invented sentences in two wordings, for tests |
| `check.py` | Runs the whole thing offline on invented sentences and measures what it costs |

## How the environment was built

```bash
python -m venv outputs/request_signals/envs/text                      # Python 3.11, outside Git
outputs/request_signals/envs/text/Scripts/python -m pip install -r benchmarks/request_signals/text_model/requirements.txt
outputs/request_signals/envs/text/Scripts/python benchmarks/request_signals/text_model/fetch_model.py
outputs/request_signals/envs/text/Scripts/python benchmarks/request_signals/text_model/check.py
```

- **Separate.** The project's own environment has no PyTorch and is not changed. The text environment is 1.2 GB and lives in a folder that Git ignores.
- **Official sources.** 44 packages came from PyPI (`files.pythonhosted.org`) and 4 from the PyTorch index for CPU-only builds (`download.pytorch.org`). `lock.json` records the checksum of each downloaded file. Three small packages served by the PyTorch index (setuptools, Jinja2, MarkupSafe) came without a checksum in pip's report, and the lock says so by leaving it empty.
- **Pinned.** torch 2.16.0+cpu, sentence-transformers 6.3.0, transformers 5.27.1. The model is pinned to one revision of its repository, and only the files needed for inference were fetched: 10 files, 92 MB.
- **Weights without code.** The weights are in the safetensors format, which holds numbers only. No pickled file was fetched.
- **Licence.** The model is under Apache 2.0.
- **Offline.** `encoder.py` tells the libraries to stay offline before they are imported and makes any attempt to open a connection an error. The check loads and encodes inside that block. One of the packages that transformers brings in (`kernels`) exists to download compute kernels. It never ran: nothing could have reached the network.

## What the check found

On 4 CPU threads of this machine (`reports/request_signals/text_model/measurements.json`):

| | |
|---|---|
| Loads and encodes with the network blocked | yes |
| The same sentences give the same vectors | yes, to within 0.0000001 |
| Time to load | 3.5 seconds |
| One sentence at a time | 3.3 ms at the median, 4.8 ms at the 95th percentile |
| In batches of 32 | 1.2 ms per sentence |
| Peak memory of the process | 566 MB |
| Invented identifiers (a phone number, an e-mail address, a plate, three street addresses, a web address) left after redaction | none |

**The same thing said differently, on invented sentences.** `synthetic.py` writes each kind of problem in two wordings that use different words for the thing that is blocked. A model fitted on one wording and checked on the other:

| | Same wording | Other wording |
|---|---|---|
| By chance (six kinds) | 17% | 17% |
| Word counts and a logistic regression | 100% | 27% |
| The encoder's vectors and a logistic regression | 100% | 60% |

This is what an encoder is for: it carries some meaning across wordings, and word counts carry none. It is a property of sentences made up for this test. It says nothing about real requests, where the question is not whether the kind of problem can be recognised but whether knowing it improves a forecast.

## What this does not show

- Anything about real descriptions. None was encoded.
- Whether an encoder would beat keyword rules or word counts on real requests.
- Anything about photographs. No photograph was downloaded and no vision model was installed.
