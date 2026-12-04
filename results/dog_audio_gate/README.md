# Dog-audio check before affect prediction

The demo now uses a separate frozen [Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)
audio-event classifier before the existing AVES/ExtraTrees models. The
[Audio Magic ONNX conversion](https://huggingface.co/audiomagic/yamnet-onnx/tree/f25b741c2f0bdc6d7e6db24b5fddda23347dbafd)
is pinned by revision and SHA-256; no new affect labels or neural weights were trained.
Google's AudioSet class labels are CC BY 4.0; staging includes their attribution
and the YAMNet Apache-2.0 license beside the model.

## Behavior

- `dog_detected`: proceed to arousal and valence research predictions.
- `non_dog`: skip affect prediction, optionally saying "sounds like a cat/cow"
  when supported by the strongest event class.
- `uncertain`: skip affect prediction and ask for a clearer single-dog clip.
- Detector errors: show an error; never bypass the check.

Both the GitHub Pages worker and local HTTP server apply the same policy.
Rejected results contain an empty predictions object; the interface removes
earlier affect scores so a cat upload cannot leave a previous dog's scores visible.
All public-demo processing remains in the browser.

## Development and descriptive checks

V2 selects a dog score of at least 0.15 and dominance ratio 1.0 using 239
development dog clips plus 40 ESC-50 fold-2 non-dog clips. It maximizes dog
acceptance among fixed candidates with **zero empirical non-dog acceptances**
on that development panel. The policy is saved before inference on the fresh
fold-4 non-dog panel. This is not a statistical zero-error guarantee.

| Panel | Accepted as dog | Skipped or uncertain |
|---|---:|---:|
| Development dogs | 171 / 239 | 68 / 239 |
| Development non-dogs | 0 / 40 | 40 / 40 |
| Official dog clips (exploratory) | 147 / 200 | 53 / 200 |
| Fresh non-dog panel | 0 / 40 | 40 / 40 |
| Cats within fresh panel | 0 / 4 | 4 / 4 |
| Cows within fresh panel | 0 / 4 | 4 / 4 |

Of the four fresh cat clips, three return non_dog and one uncertain; all four
cow clips return non_dog. The remaining categories are pig, sheep, hen,
rooster, chirping birds, crying baby, laughing, and engine (four clips each).

The earlier, more permissive v1 allowed up to 5% non-dog acceptance on
development. It accepted 6/40 fold-5 non-dogs and is preserved in `initial_v1/`.
That failure motivated the explicitly recorded v2 iteration and fresh negative
panel. Official dog clips had already been viewed, so their v2 counts are
exploratory rather than untouched confirmation.

## Limits

The gate rejects **26.5% of these genuine official dog clips**, including 29
classified non_dog and 24 uncertain. It therefore trades coverage for fewer
unsupported inputs; it does not prove an improvement in end-to-end affect
accuracy. Do not change or re-label the existing ungated affect benchmark scores.
Short, quiet, mixed, noisy and unusual vocalizations can be misclassified.
Only four cat/cow clips per fresh category were checked. YAMNet's AudioSet
pretraining may overlap ESC-50 sources; no claim of independent species-test
accuracy or universal non-dog rejection is made. Sigmoid event scores are
uncalibrated and not probabilities that the recording is a particular species.

## Reproduce

Install the project dependencies and `requirements-gate.txt`, retrieve the
dataset/audit manifest, then:

```bash
python code/fetch_dog_gate.py
python code/evaluate_dog_gate.py \
  --manifest results/local/cici-audit/manifest.json \
  --output results/local/reproduced-dog-gate
python -m unittest discover -s tests -v
node tests/test_dog_audio_gate.cjs
```

The evaluation writes its candidate selection, source hashes, per-clip decisions
and counts to the requested output; it does not replace the product policy
unless an explicit `--policy-output` is passed. ESC-50 source IDs are disjoint
between development and the fresh negative panel; raw files remain ignored.
The browser deployment fetches the fixed detector and its Apache-2.0 license
during staging, rather than committing weights. ESC-50 provenance/license:
https://github.com/karoldvl/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6

AI assistance: Codex helped implement, execute, test and document this feature
for Cici. Both team members should understand its coverage trade-off before presenting.
