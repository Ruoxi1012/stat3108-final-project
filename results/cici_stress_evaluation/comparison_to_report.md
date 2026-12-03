# Comparison with the earlier report draft

Cici's pipeline independently reran the fixed MFCC/SVM experiment on the pinned
release and the hash-verified Week 2 wind file. It uses no new model search.
This is reproducibility and evaluation work building on Ruoxi's model work, not
a claim that Cici originally discovered every pattern in the earlier draft.

| Quantity | Earlier report draft | New per-clip-backed rerun |
|---|---:|---:|
| Pooled original arousal macro F1 | 0.490 | 0.490 |
| Pooled original valence macro F1 | 0.419 | 0.419 |
| Husky-to-Shiba valence macro F1 | 0.297 | 0.297 |
| Shiba-to-Husky valence macro F1 | 0.315 | 0.315 |
| 0 dB arousal degradation | -0.094 | -0.094 |
| 0 dB valence degradation | -0.117 | -0.117 |
| 0 dB valence enhancement recovery | +0.081 | +0.081 |

The point estimates match at the report's displayed precision. The earlier
valence recovery interval was +0.013 to +0.150; this rerun's interval is +0.018
to +0.145. Do not claim the original interval has been exactly reproduced:
this pipeline explicitly uses 5,000 **class-stratified clip bootstrap** replicates
with seed 3108. The old generating script/interval implementation was absent
from the fetched history. The new paired interval still excludes zero.

For submission, choose and consistently cite the declared new pipeline and its
source tables if using these new intervals. Preserve the earlier result record
as history, rather than silently mixing intervals from different procedures.

The uncertainty remains clip-level, not dog-level. Repeated official evaluations,
one wind clip, two breeds, and a noise-profile-aware oracle enhancer limit the
claims. This rerun does not make the system an emotion translator or a robust
classifier for every dog.

## Cici's explainable contribution

- Made the data retrievable at a pinned revision without Git LFS and verified
  every audio object by its recorded hash.
- Implemented complete cross-breed and paired-noise evaluation with source-ID
  checks, fixed training exclusions, and no test-set parameter search.
- Saved 4,400 class-prediction records and reproducible summary/paired tables.
- Added exact-duplicate-weighted sensitivity and class-stratified paired intervals.
- Tested alignment, label/split invariants, checksum failures, and recomputation
  of the checked-in claims directly from exported predictions.

Suggested presentation explanation: “My contribution was the reproducible
stress-test and evidence pipeline. I kept the classifier fixed, changed only the
noise condition for each original clip, and used paired bootstrap samples so
the uncertainty reflects the difference on the same recordings. I also tested
training on one breed and evaluating on the other. This confirmed where the
existing model fails and made the results independently checkable.”
