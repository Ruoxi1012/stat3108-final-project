# Sixty-second final-model demo

## Browser walkthrough

Open the [GitHub Live demo section](https://github.com/Ruoxi1012/stat3108-final-project#live-demo)
and follow the current demo link. Select Siberian Husky or Shiba Inu, click
**Start recording**, and allow microphone access if prompted. Click **Stop &
analyze** to submit the clip automatically. Show the two predicted labels and
explain that the class scores are uncalibrated.

For a prerecorded clip, select **Upload a WAV instead** and use a WAV up to
15 seconds and 8 MB.

If the public link is offline, start the app locally with
`python code/web_demo.py` and open `http://127.0.0.1:8765`. The same model
runs through the command below.

## Preflight

Run this from the repository root before presenting:

```bash
python -m unittest discover -s tests -v
test -f results/local/final_model.joblib
test -f results/local/models/aves/aves-base-bio.torchaudio.pt
```

## Live command

Use one local 16 kHz WAV and the correct released breed:

```bash
python code/final_model.py predict \
  --bundle results/local/final_model.joblib \
  --model results/local/models/aves/aves-base-bio.torchaudio.pt \
  --config results/local/models/aves/aves-base-bio.torchaudio.model_config.json \
  --audio data/raw/EmotionalCanines/husky/test/husky_test_00000.wav \
  --breed husky
```

The command was verified on 2026-12-01. It returned arousal `Medium` and valence
`Negative` for the example, with `research_output_only` status and the warning
that the score distributions are uncalibrated.

## Narration

1. One WAV enters the two-head wrapper.
2. AVES-bio features drive arousal; richer acoustic features drive valence.
3. The displayed distributions are research scores, not reliability guarantees.
4. The separately validated strict policy abstained on all official clips.

## Fallback

If the live command is slow, show `results/final_model/model_card.json` and the
verified output above. Do not redistribute the source audio.
