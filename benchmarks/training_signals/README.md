# What can a model learn from inputs it will never see again?

**No Boston resident data enters this study.** A simulator creates abstract messages, geometric image arrays, filing contexts and competing exits. All inputs, predictions and fitted parameters stay in memory. The programs expose no route for supplying real content. There is no connection to the 311 collector, the winter study or the public site.

The question matters when an internal model can see a richer filing than a public forecast can. A resident who selects the same service and filing time as another resident gets the same public answer. Richer training information might improve the average for that group. It cannot tell a model which of those two residents has the harder case.

## Results at a glance

| Question | Result on independent simulated populations |
| --- | --- |
| Did channel content add information beyond the availability flags? | Yes in the stable scenario. Mean Brier loss fell from 0.192125 to 0.188561. |
| What happened when wording and image style shifted? | Content raised loss by 0.002101 relative to flags. |
| Did accounting for the complete absence of both channels help a public student? | It reduced loss by 0.000019 relative to the original fallback rule. |
| Did the improved student beat ordinary structured training? | No. Its mean loss was 0.194626, compared with 0.194559 for ordinary training. |
| Can the internal pipeline use generated English and sensor patterns? | In a separate LightGBM study with the inputs available at prediction, loss fell 0.86% versus availability and 0.24% versus text. |

The [results and limitations](RESULTS.md) separate each baseline, uncertainty interval, scenario and seed set. These figures measure this simulator. They cannot be used as evidence of Boston performance, image understanding, language understanding or a resident benefit.

## Reproduce the study

Use the project environment with CPython 3.11.9, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.6.1 and LightGBM 4.6.0. Run from this folder. Each command uses an isolated interpreter. The checks require no credentials, downloads, datasets or accounts.

```sh
python -I -B ContentResearch/test_lab.py
python -I -B TransferStudy/run_transfer.py test
python -I -B ChannelPrototype/run_channels.py test
python -I -B ChannelPrototype/audit_links.py test
```

Use an unmeasured copy for a new run. Each stage writes a local, ignored JSON report and refuses an existing destination. File hashes cover the protocols, settings and measured source. Preserve the committed LF endings.

### Pilot and linkage checks

```sh
python -I -B ContentResearch/run_lab.py pilot
python -I -B TransferStudy/run_transfer.py pilot
python -I -B ChannelPrototype/run_channels.py pilot
python -I -B ChannelPrototype/audit_links.py verify
```

### Review before confirmation

Pause here for independent review. Check the pilot and source fingerprints, the timing of every input, disjoint seed sets, the missing-input rules and the linkage report. If a change affects a design or estimator, preserve the original evidence and register a new version. The first runner cannot enforce human review. The linkage audit also runs separately from model fitting.

Once the review is complete, run each confirmation once on its reserved simulation seeds.

```sh
python -I -B ContentResearch/run_lab.py confirm
python -I -B TransferStudy/run_transfer.py confirm
python -I -B ChannelPrototype/run_channels.py confirm
```

The first study uses 24 confirmation populations, the second uses 48 and the engineering check uses another 24. In each population, the same simulated filings appear in each arm. Each study excludes its pilot. The [test adapter](../../tests/test_training_signals.py) runs the original suites in subprocesses to keep import paths and numerical settings isolated.

## Read the code in order

1. [First protocol](ContentResearch/PROTOCOL.md) and [generator](ContentResearch/generator.py) define the observation process and a separate evaluator with known probabilities. Symbols and tile intensities have no real source.
2. [Training](ContentResearch/hazards.py) fits three competing-outcome hazards and builds an empirical comparator from mature filings. A transfer ends the opportunity for recorded closure.
3. [Walk-forward comparison](ContentResearch/study.py) implements four later test blocks with an embargo, past teacher predictions, a missing-content fallback and a daily count component. A shuffle diagnoses sensitivity to pairing.
4. [Follow-up protocol](TransferStudy/PROTOCOL.md) and [implementation](TransferStudy/transfer.py) isolate the role of informative absence. The learned student receives only structured context at prediction. A separate formula checks what the fallback would do to an ideal training target.
5. [Channel prototype](ChannelPrototype/PROTOCOL.md) tests the direct internal case with invented English and noisy grayscale textures. The [extractors](ChannelPrototype/encoding.py) have no access to outcomes. The [linkage audit](ChannelPrototype/audit_links.py) independently checks original payload positions before measurement. It does not modify the frozen learners.

## Why use a teacher?

A teacher with training-only features can supply smoother probability targets. This idea follows [generalized distillation](https://arxiv.org/abs/1511.03643). The [statistical analysis by Menon and colleagues](https://proceedings.mlr.press/v139/menon21a.html) explains why the benefit depends on teacher bias and label noise. Our controlled test explicitly compares the richer teacher with one that knows only availability, an earlier structured model and ordinary labels. Better predictions from a teacher alone do not establish that teaching improves the student.

A real study would require a separately approved source, purpose, retention and deletion plan, genuine filing-time versions, safeguards for linked incidents and a new evaluation design. The existing prospective evaluation remains locked to its original methods.
