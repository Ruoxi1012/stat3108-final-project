# Final two-page report

The submission PDF is [zhao_zeng_bark_beyond_identity_2page_report.pdf](zhao_zeng_bark_beyond_identity_2page_report.pdf).
It uses the IEEE conference template (10 pt, two columns) and is two pages
including references.

The report cites GitHub `main` at `18cece1` and identifies the noise-training
experiment from open PR #8 at `ea74cb0`.

## Accuracy correction

For the single-breed clean tests in Results and Analysis, the released
confusion matrices give **44% Husky / 51% Shiba** arousal accuracy and
**48% Husky / 42% Shiba** valence accuracy. The PDF lists 47% and 45% for Shiba.
The corrected values are the diagonal counts out of 100 in the `released`
rows where `train_breed` and `test_breed` match. The comparison with Table 5
still falls within six percentage points, and the correction concerns only
these two accuracy values. [Source tables](../results/cici_stress_evaluation/summary.csv)

## Build

To rebuild, install the `IEEEtran`, `booktabs`, `PGF/TikZ`, and `hyperref` LaTeX packages
and run from the repository root:

```bash
cd report
pdflatex -interaction=nonstopmode -halt-on-error zhao_zeng_bark_beyond_identity_2page_report.tex
pdflatex -interaction=nonstopmode -halt-on-error zhao_zeng_bark_beyond_identity_2page_report.tex
```
