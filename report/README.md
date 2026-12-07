# Final two-page report

The submission PDF is [zhao_zeng_bark_beyond_identity_2page_report.pdf](zhao_zeng_bark_beyond_identity_2page_report.pdf).
It uses the IEEE conference template (10 pt, two columns) and is two pages
including references. The earlier `bark_beyond_identity_2page_report` files
are retained as drafts.

The report cites GitHub `main` at `18cece1` and identifies the noise-training
experiment from open PR #8 at `ea74cb0`.

To rebuild, install the `IEEEtran`, `booktabs`, `PGF/TikZ`, and `hyperref` LaTeX packages
and run from the repository root:

```bash
cd report
pdflatex -interaction=nonstopmode -halt-on-error zhao_zeng_bark_beyond_identity_2page_report.tex
pdflatex -interaction=nonstopmode -halt-on-error zhao_zeng_bark_beyond_identity_2page_report.tex
```
