# Dog-audio gate protocol

This is a separate pretrained YAMNet audio-event check before the existing
canine-affect models, not retraining the affect labels or adding a fourth emotion.
Return dog_detected, non_dog, or uncertain. Only dog_detected may call the affect
models. A failure to load the detector must not silently bypass it.

Use the pinned Audio Magic ONNX conversion of Google's Apache-2.0 YAMNet;
verify its model, class-map and license hashes. Dog evidence is the maximum
frame/class score among AudioSet indices 69-75 (Dog and its vocalizations).
Compare with the strongest other class, excluding broad animal parents
(67, 68, 81, 103). These sigmoid scores are not species probabilities.

Select dog_threshold in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] and
dominance_ratio in [0.5, 1.0, 1.5, 2.0] on 239 existing development dog clips
and ESC-50 fold-2 examples of cat, cow, pig, sheep, hen, rooster, chirping_birds,
crying_baby, laughing, and engine. Each category contributes its first four
filenames alphabetically. Choose maximal dog acceptance subject to <=5%
non-dog acceptance; break ties by lower non-dog acceptance, then larger
threshold and ratio. If no candidate qualifies, stop and investigate rather
than use official labels to relax the rule. Fix other_threshold=0.30: a rejected
clip gets non_dog only if its strongest other class also exceeds twice the dog
score; all other rejections are uncertain. This distinction is heuristic.

Write the selected policy before official evaluation. Then measure dog
acceptance on 200 official EmotionalCanines clips and rejection on the same
categories' first four fold-5 recordings. These are descriptive checks, not
independent species-validation claims: YAMNet was pretrained on AudioSet,
source overlap with ESC-50 is not ruled out, and public development dog IDs
are absent. Record false rejections and every non-dog acceptance. Mixed audio,
quiet/short vocalizations, howls, and unseen sound types can be ambiguous.

Use only the first 15 seconds, the product upload limit. Preserve sample-rate
conversion and waveform scaling. Keep source audio and model files ignored.
Do not change the original affect benchmark scores based on this new filter;
joint-system coverage and accuracy require a separately reported evaluation.

## Conservative v2, declared after the initial v1 check

The initial 5% development-acceptance allowance admitted 6/40 fold-5 non-dog
examples, including a cat. Preserve that result in `initial_v1/`; it motivates
an explicit stricter product rule rather than silently changing the original
experiment. V2 requires **zero** accepted non-dog development examples in the
same grid. All other selection and decision rules stay fixed. Save v2 before
evaluating a fresh first-four-per-category ESC-50 **fold 4** panel. The official
dog clips have already been examined, so their v2 result is exploratory.
The fresh negative panel is small, not proof of zero real-world false accepts.
