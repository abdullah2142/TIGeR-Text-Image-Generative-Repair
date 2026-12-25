# Baseline comparison (ABO detection)

Produced by `tiger_baselines.ipynb` on Kaggle (2026-12-04), from the saved
outputs of the 2026-10-21 ABO run. The 2026-12-25 run now in `../abo/` has
identical detection results, so this comparison still holds. TIGeR itself is not
re-run: its flags come from that run, and the baselines are scored on the same
report rows (seeds 7–11, 24,885 rows).

**Protocol.** Every method flags the same share of rows as TIGeR (27.2%), so no
method benefits from a better-chosen threshold. Missing images are flagged for
every method. F1 intervals are 95% product-level bootstrap; "TIGeR minus method"
is paired.

| file | what it is |
|---|---|
| `detection_all_rows.csv` | all report rows |
| `detection_no_near_duplicates.csv` | excluding 1,939 report products whose photo is near-identical (cosine ≥ 0.97) to a calibration photo — the main table |
| `near_duplicates.json`, `near_duplicate_sensitivity.csv` | how many near-duplicates there are, and F1 at cut-offs 0.95 / 0.97 / 0.99 |
| `llava_sample_comparison.csv`, `llava_scores.csv` | LLaVA-1.5-7B zero-shot judge on 2,000 stratified rows of seed 7 (1,979 scored; the rest have no image), with every method re-scored on the same rows |
| `manifest.json` | seeds, flag budget, near-duplicate cut-off, tuned LEMoN settings, LLaVA model |

**Headline (F1, no near-duplicates).** TIGeR 0.678 beats every method that uses
no labelled errors (CLIP similarity 0.605, Deep k-NN 0.594, Discrepancy 0.500,
LEMoN default 0.623, LOF 0.606, Isolation Forest 0.643) and ties LEMoN tuned on
labelled data (0.669, difference not significant). It loses to methods trained on
catalogue labels: Cleanlab-style attribute classifiers 0.746, gradient boosting on
TIGeR's signals 0.718, MLP on CLIP features 0.716. On the LLaVA sample, TIGeR
0.711 vs LLaVA 0.614 at the same flag budget (0.585 at LLaVA's own Yes/No answer).

**Caveats.** The trained methods learn from the same injected error mix they are
tested on, which TIGeR never sees. LEMoN is implemented from its published
equations (Zhang et al., ICML 2025), not the authors' code. LLaVA covers one seed.
Near-duplicates are common in ABO (39% of report products at cosine ≥ 0.97) but
removing them does not change the ranking.
