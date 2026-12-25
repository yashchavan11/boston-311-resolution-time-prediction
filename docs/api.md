# Filing API

Start the signed local example with `python -I -B benchmarks/service/invented_release.py --port 8767`. It uses generated records and a fixed Boston clock. It requires no account or network connection after setup.

The [beta reader](../b311/serving/static/beta.html) is a separate interface for precomputed decisions. The [local example](../benchmarks/service/invented_beta.py) serves its original script and stylesheet, labels the page and answers as invented, and supplies an in-memory decision file. Run `node --test tests/js/beta.test.js` for the reader’s [expiry, policy and offline checks](../tests/js/beta.test.js). Both local API demos serve their own interface. The private publication job and live decision file are excluded.

## Try one request

From another terminal run the commands below with the server open. On Windows use `curl.exe` if your shell assigns a different command to `curl`.

```sh
curl --fail http://127.0.0.1:8767/readyz
curl --fail http://127.0.0.1:8767/api/v1/options
curl --fail --get http://127.0.0.1:8767/api/v1/predictions --data-urlencode "service=Pothole"
curl --fail --get http://127.0.0.1:8767/api/v1/predictions --data-urlencode "service=Illegal Graffiti"
```

The first filing response contains one headline and an official next action. The held service returns a valid response with no estimate. The client should follow the supplied decision, including the withholding reason. It must never construct an answer by rounding hidden fields or extrapolating a missing deadline.

| GET route | What to check |
| --- | --- |
| `/healthz` | The process can answer a request. |
| `/readyz` | A verified bundle is loaded. Check the publication identity, source age and degradation flags. A healthy process can still be serving old data. |
| `/api/v1/freshness` | The source meets a freshness limit. Stale and future-dated records can fail this check even if loading succeeded. |
| `/api/v1/options` | Available service labels and optional neighborhoods. Use the canonical names. Feature flags indicate whether any local example route is available. |
| `/api/v1/predictions` | Required `service`, optional `neighborhood`. A blank neighborhood follows the missing-input path. It does not imply an average over Boston. |
| `/api/v1/model` | Model identity, recipe, provenance subset and enforced policy. Never infer prospective validity from this route. |
| `/api/v1/openapi.json` | Machine-readable schema for the enabled operations. |

## Interpret a response

Read `data_origin` first. The ordinary demonstration returns `example` while `synthetic` is false. The latter denotes whether the separate invented-request interface is on. Neither a plausible model name nor a familiar service name establishes that the data are real.

- `answer.headline` is the single line to show. A duration includes an explanation of its median interpretation. A verbal frequency belongs to its named deadline.
- `status`, `estimate`, and `answer.kind` distinguish an estimate from a refusal. A successful HTTP request can correctly withhold a number.
- `source.updated_boston_time` and `answered_at_boston_time` distinguish data availability from the time of the calculation. Show the former with the response.
- `next` points to a general City page. Never send a case number or free-form issue details to this example.

Use a status of 422 to request a valid catalog option. On 429 respect the retry delay. On 503 stop showing the old answer and keep the official route available. A 404 from the example or manual routes is expected on the ordinary service. The private [invented interface](../benchmarks/service/invented_city.py) accepts named examples only and must stay on loopback.

## Contract tests

The [integrity tests](../tests/test_invented_release.py) exercise missing and damaged release files, the release floor and the limited role of fallback. The [container probe](../benchmarks/service/check_public_contract.py) accepts a loopback port only. It compares every answer with the fixture’s known Boston source and answer times, checks the five horizons in order and requires the complete pending 30-day label. It also verifies the held service and disabled lookup routes. [Generated failure cases](../tests/test_public_example.py) include a stale answer behind a healthy readiness check, a missing deadline and a changed bundle. Any failed check invalidates the latency result.
