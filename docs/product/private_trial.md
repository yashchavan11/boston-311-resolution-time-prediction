# Linux trial for invented reports

This document describes the original example-only Linux trial. Its authenticated worker ran full BERT, fitted corrections and a conditional comparison. The [current deployment](cloud-guide.md) builds on that trial with a distinct signed purpose and a bounded feature route. Its private input and release rules remain separate from the frozen studies.

## Runtime contract

| Request | Expected behavior |
| --- | --- |
| GET /readyz or /healthz | HTTP 200 only after loading and testing the signed model and encoder. Otherwise the revision cannot start or responds with HTTP 503. |
| GET / | Illustrated demonstration. The browser sends the selected fictional scenario key to the same origin and has no ticket-number field. |
| POST /v1/example | One short JSON object with an allowlisted scenario name such as `{"example":"road"}`. Returns a rounded answer for the invented report or the reason a number is withheld. |
| Unknown path, query string, invalid shape, duplicate field, narrative, identifier, image or extra option | Refuse before inference. |
| Busy process | Refuse excess work and retain the existing slot until computation finishes. |
| Model failure or failed startup | Never replace the model with a fixed illustrative answer. |

[Trial](../../b311/resident_lab/trial.py) · [Input vocabulary](../../b311/resident_lab/examples.py) · [CPU encoder](../../b311/resident_lab/encoder.py) · [Transport verification](../../b311/resident_lab/portable.py) · [Source and image tests](../../tests/test_guide_trial.py)

The worker requires an authenticated Cloud Run invoker, including inherited project access checks. The separate reader identity has only the scoped invocation role. The model has no public invocation grant, raw report intake or external model service. The original localhost application keeps its own protections.

## What a visitor can try

Choose **Change** to move between ten situations. The artwork is original and generated from drawing primitives. The full model evaluates the named request on the server. When an estimate is available, the answer distinguishes the first week after filing from the next week after a status check. More dates and method details stay collapsed until the visitor asks for them. The before-filing choice leads to the existing filing site.

The [browser client](../../deploy/guide/web/guide.js) clears old answers immediately, ignores superseded responses and keeps the official tracker available when the model cannot answer. Each diagram is [individually verified](../../b311/resident_lab/gallery.py) before serving. The [client checks](../../tests/js/guide_trial.test.js) exercise incorrect data sources, a network error, interrupted requests, keyboard-ready scenario selection and the image mapping.

## Build boundary

The [image assembler](../../deploy/guide/image.py) starts with a separately verified Linux amd64 Python 3.12 base. Its four added layers contain approved CPU packages, the public BERT asset set, named application files, and the encrypted fitted parameters. Only the last layer is specific to the protected fit. The [Linux wheel lock](../../deploy/guide/linux.lock) specifies exact CPU builds and SHA-256 checks. Obtain torch from the official CPU wheel index. Verify the base digest and wheel payloads before assembly. The release image runs as a non-root user, with model downloads disabled.

The packaging operation happens offline. An independent pin covers every fitted array and ordered feature and service mapping. Verify provenance, numeric types, shape limits and the permitted purpose before sealing the release. Keep the signing material separate. Pin the public verifier and sealed-file digest in the deployment configuration, and mount a numeric version of a narrowly scoped decryption secret. Never upload the project checkout, any ticket or evaluation history, the Windows installation, any signing key or a CLI configuration. Do not use the repository root as a cloud build context. The older root Dockerfile continues to serve its separate filing rehearsal.

The distributed source excludes model assets, production secrets, cloud project identifiers and authenticated push scripts. The owner-operated assembly and deployment checks use a separate private work area. Review the data and artifact permissions before running a release in any new environment.

## Check, monitor and reverse

Run the generated tests from the pinned Python 3.11 development environment and Node.js 22 or later. They use synthetic arrays and test doubles. They cannot load the real deployment or verify its live settings. See [CPU parity](cpu-parity.md) for the separate Linux Python 3.12 environment, offline pretrained assets and reference comparison.

```sh
python -B -m pytest -q tests/test_guide_port.py tests/test_guide_trial.py tests/test_local_resident.py tests/test_array_bert.py tests/test_demo_gateway.py
node --test tests/js/guide_trial.test.js
python -I -B scripts/check_project.py
```

For a private trial, start with request billing, minimum zero, maximum one, concurrency one and a single worker. Verify the effective CPU, memory, timeout, startup probe, invoker policy, service identity and secret version. Use operational event classes and durations without inputs, predictions, identifiers, upstream responses or stack traces. Review managed service traces and log routing independently. A spend cap applies to the eligible Cloud Run product across its project and may overshoot. Monitor whole-project usage separately.

Check cold and warm readiness, response parity on invented inputs, the written no-lookup boundary, input refusals and transient failure behavior. Record the active image digest privately. If a revision fails, stop its traffic and restore only an earlier verified revision with its matching authorized artifacts. With no such revision, keep the trial unavailable and leave the independent filing tool untouched. A successful deployment establishes software behavior. It does not establish prospective performance or permission to serve real reports.
