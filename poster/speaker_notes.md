# Ten-minute presentation speaker notes

## Slide 1 — Bark Beyond Identity (0:00–0:25)

Introduce the question: can a model generalize affect-related labels to dogs it
has never heard? State immediately that the labels describe observed behavior
and video context, not a dog's private emotional state.

## Slide 2 — Research question (0:25–1:10)

Frame the three risks: unseen dogs, breed/source shift, and reliability under
noise. The project asks whether any signal transfers after these controls.

## Slide 3 — Data audit (1:10–1:55)

Explain the 1,400-clip EmotionalCanines release and the decoded-audio audit.
Five duplicate groups changed the eligible training set. We removed five
training rows while retaining the official test for benchmark comparability.

## Slide 4 — Frozen protocol (1:55–2:40)

Walk through represent, select, refit, and test once. Model choices use
development evidence. Macro F1 handles class imbalance, and paired bootstrap
intervals quantify uncertainty.

## Slide 5 — Honest baselines (2:40–3:30)

The small CNN did not beat MFCC models on unseen dogs. This negative result
motivated frozen pretrained representations and richer acoustic features.

## Slide 6 — Final point estimates (3:30–4:35)

AVES-bio gave the strongest arousal point estimate. ExtraTrees gave the
strongest valence point estimate. Neither paired improvement interval excluded
zero, and repeated official iterations make the final numbers exploratory.

## Slide 7 — Paired wind-noise test (4:35–5:45)

At 0 dB, both targets dropped with paired intervals below zero. Oracle
enhancement recovered valence partly but was not uniformly helpful. It knows
the added-noise profile and is not a deployable denoiser.

## Slide 8 — Cross-breed transfer (5:45–6:45)

Valence fell sharply across breeds. Treat this as domain transfer because breed,
recording source, and label priors remain entangled.

## Slide 9 — Reliability (6:45–7:45)

The strict validation rule found no threshold meeting at most 20% error with 20
retained clips. All official outputs remain uncertain. Calibration did not
improve official negative log-likelihood.

## Slide 10 — Conclusions (7:45–9:15)

Present the three findings. Open the
[GitHub Live demo section](https://github.com/Ruoxi1012/stat3108-final-project#live-demo),
select the breed, and click **Start recording**. Click **Stop & analyze** to
submit the clip automatically. Show the arousal and valence outputs and explain
that the scores are uncalibrated. Use **Upload a WAV instead** for a prerecorded
clip.
If the public site is offline, use the local browser app or the saved result
in the demo runbook.

## Slide 11 — References and questions (9:15–10:00)

Reiterate reproducibility, the public repository, and the AI acknowledgement.
Invite questions.

## Likely questions

- **Why use different final heads?** Each target selected a different strongest
  already-observed representation. The wrapper avoids a new official-label
  search while exposing one inference interface.
- **Why not Dog2vec?** Its official weights require a separate legacy
  fairseq-compatible environment. We prioritized a stable, reproducible AVES
  comparison and documented Dog2vec as future work.
- **Why did every clip abstain?** No validation threshold met both the 20% error
  ceiling and minimum retained count. Loosening the rule after seeing official
  labels would be leakage.
- **Can this read a dog's emotion?** No. It predicts behavior/context-derived
  labels from audio and is not validated for diagnosis or real-world advice.
