# Full BERT on a server that sleeps

This is the earlier BERT study. The current reader uses the [MiniLM worker](../../b311/resident_lab/mini.py) for optional words. Older browser requests still use the original contract. On 196 invented phrases, the six-layer MiniLM CPU path matched all reference token IDs. The largest absolute difference between corresponding embedding coordinates was below 0.0000002 against the full-precision framework reference. Its minimum cosine similarity with the half-precision research encoder was above 0.99999. These are implementation checks. See the [matched forecast results](resident-model-review.md) for statistical evidence.

A resident may be the first visitor after hours of inactivity. The original model worker took about 30 seconds to start on the hosting platform. This engineering study asks whether a smaller software environment can preserve the original model's answers while starting sooner.

## What stays fixed

The [reference implementation](../../b311/resident_lab/encoder.py) uses PyTorch and Hugging Face Transformers. The [array implementation](../../b311/resident_lab/array_bert.py) executes the same encoder using NumPy, SciPy and the pinned WordPiece tokenizer. Both use all 12 layers, 12 attention heads, width 768, feed-forward width 3,072 and the same floating-point weights. Both average the final four hidden layers, mean-pool real tokens including the two boundary tokens, normalize to unit length and cast the feature vector to the same half-precision storage type. The classifier, its fitted feature transformations and the abstention policy stay fixed.

**Why can it skip right padding?** In the reference pass, a padding key has zero effective attention weight for every retained query. A padding query can therefore never affect a retained token in the next layer. Layer normalization and the feed-forward blocks work on one token at a time. The final mean already ignores padded positions. This argument relies on the unpaired, right-padded, inference-only contract. It would need revisiting for a different mask, position encoding, pooling rule or training mode.

Both paths use the ordinary Gaussian error linear unit, additive position and token-type embeddings, attention scaled by eight and population variance with epsilon 1e−12. Matrix shapes and evaluation order can affect floating-point rounding. Equivalence of the real-valued formulas does not guarantee identical bits or identical rounded screen answers.

## Repeat the encoder check

Use an isolated Linux x86-64 CPython 3.12 environment with the [CPU wheel versions](../../deploy/guide/linux.lock). Supply the five local, hash-matched files of the [BERT base uncased checkpoint](https://huggingface.co/google-bert/bert-base-uncased). The reference module lists the exact filenames and SHA-256 values. Keep these files outside the checkout. No fitted Boston parameters are needed for this part.

```sh
python -I -B benchmarks/encoder_equivalence.py /path/to/verified/bert
```

[Comparison code](../../benchmarks/encoder_equivalence.py) · [Architecture and packaging tests](../../tests/test_array_bert.py) · [BERT paper](https://aclanthology.org/N19-1423/)

The 171 generated sequences cover short descriptions, unusual punctuation, Unicode, deliberately long inputs and the 157, 158 and 159 word-piece boundaries before the two special tokens. All token IDs must match. The maximum allowed absolute component difference is 0.00025 after feature conversion, with cosine similarity at least 0.99999. The original 168 checks set these limits before measurement. The last three are extra boundary tests. These strings verify the encoder independently of the text filter. They do not test language fairness.

## Engineering results

| Comparison | Observation |
| --- | --- |
| 171 generated sentences | Exact token matches, largest component gap 0.00006104, minimum cosine 0.999999997 |
| Warm encoder median in the same Linux process | 120 ms reference, 74 ms candidate |
| Warm encoder 95th percentile | 128 ms reference, 183 ms candidate |
| Five fresh local Linux processes including readiness tests | Candidate median 2.695 s, slowest 2.869 s |
| Separate local container rehearsal | Candidate 3.51 s, prior full container about 15.53 s |
| 192 generated requests and 10 examples against the Windows installation | No visible differences. Maximum absolute probability difference 0.000230 on the panel |
| 3,840 additional service and time combinations against Linux | No displayed answer changed. Maximum probability difference 0.00000467. Of these comparisons, 76 fell within 0.001 of a rounding threshold |

The startup checks and the last three comparisons used the protected fitted model. A checkout alone cannot reproduce them. The service and time sweep reuses generated descriptions and their deterministic embeddings in memory to stress the decision boundaries. Repeated inputs cannot establish throughput or represent unique residents. The five processes share the host's file cache. The local container uses a user-space Linux rehearsal. Neither time represents a hosted cold start. The longer tail on synthetic sentences is an explicit cost of this implementation.

## Release checks

The [image builder](../../deploy/guide/image.py) restricts the array image to selected locked wheel contents, a reviewed native OpenMP library and license, public encoder assets, named modules, illustrations and a separately authenticated sealed parameter layer. Its default verified image selects the array engine explicitly. The reference image uses its original dependency set. Unrecognized engine selections fail. Application readiness exercises the actual pathway and emits a fixed engine event without request content.

Before a change to hosted traffic, check the effective revision, selected engine, IAM policy, disallowed paths, immutable model and artwork, numeric secret version, request limits and real initialization after scale-to-zero. Keep the previous revision addressable for rollback. A change in displayed answers, any relaxed permission or a model error is a release failure. The generated checks cannot establish improved predictive accuracy. The [public filing model](../model-card.md) and the independent winter study remain separate.
