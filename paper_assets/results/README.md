# Committed run artifacts (C5)

Every repair- and detection-side number in `paper_assets/` traces to a Kaggle
run whose outputs are otherwise gitignored (`data/outputs/`). These are those
outputs — the summaries, not the caches. Embedding caches, per-seed `.npz`
arrays and the per-seed sieve/evidence dumps are deliberately excluded: they
are large, they regenerate from the notebook, and they are not what a reader
checking a number needs.

> `tiger_project_doc.md`, `reviewer_defense.md`, `paper_draft_materials.md` and
> `honest_limitations.md` still quote repair numbers from the September and
> October runs. Use the files here instead.

Both runs used the same configuration; `run_manifest.json` in each directory is
the authoritative record of it (γ, both seeds, the T2V category allowlist, the
precision floor, and both model IDs). It exists so `C1` — γ having four
different values across the repo — cannot recur silently.

## `synthetic/` — detection numbers

Produced by `tiger_corrected_run.ipynb` (Kaggle, 2026-09-12), the seeded
synthetic catalogue. Seeds 7–11 for the noise sweep, 1007–1014 for calibration.

| file | what it is |
|---|---|
| `detection_metrics_sweep.json` | per-seed confusion matrices, precision/recall/F1 — the detection table |
| `sweep_summary.csv` | the same sweep, aggregated |
| `ablations.json` | detection ablations (Probes Only / No Probes / …), see `E9` |
| `sieve_ablations_summary.csv` | sieve-stage ablations |
| `repair_ablations.json`, `repair_ablations_summary.csv` | the repair side on the synthetic catalogue |
| `v2t_estimator_diagnostics.csv` | `B0` estimator attribution: pixel vs. probe, per repaired row |
| `thresholds/` | the locked thresholds, arbiter model and calibrations that run produced |

## `abo/` — repair numbers

Produced by `tiger_abo_corrected_run.ipynb` on the two ABO verticals.

**Current files: the 2026-12-25 run**, the one the paper reports. It has the
rollback of commit `d9366f4` and scores image repairs against the colour
declared before repair (`da9b4be`). It also runs the repair cycle on all 4,977
report records. The 2026-10-21 run used a sample of 4,428, which left out 549
clean products, so their photos were not available as replacements either.
Detection, thresholds and the Arbiter are identical in the two runs.

| Full system | 2026-10-21 | 2026-12-25 |
|---|---|---|
| Flagged records | 1,317 | **1,381** |
| Repaired | 191 | **195** |
| Sent to a person | 1,076 | **1,136** |
| Flagged clean records changed | 9 of 313 | **13 of 377** |
| Colour accuracy, true colour known | 0.539 (41/76) | **0.525 (42/80)** |
| Image accuracy | 0.433 (42/97) | **0.531 (51/96)** |
| Image accuracy, no SigLIP check | 0.352 (70/199) | **0.424 (84/198)** |

**Two ways to count colour.** `repair_ablations_summary.csv` gives 0.575
(42/73). It covers only records with an injected colour fault, and counts a
patch as wrong when the listing had no colour before injection (19 patches). The
paper's 42/80 covers every colour patch and leaves those 19 out:
99 written − 19 unknown = 80.

`routing_experiments.csv` holds the gate sweep on both splits, the perfect
router and three random routers; `routing_experiments_rows.csv` lists every
repair behind it. Both were **re-scored** from the run's saved rows after
`a44fc16`: the scorer used in the run counted the 19 unknown colours as wrong, so
the colour columns in the original Kaggle output are too low. No other column
changed.

The history below is of earlier runs. The 2026-09-14 run was the first with the routing fixes
(`D14` dismiss guard, `D15` title check, `B9` decline-vs-disagree) on top of the
rebuilt colour estimator. It supersedes the 2026-09-13 run.

What moved, Full System:

| | 2026-09-13 | 2026-09-14 |
|---|---|---|
| Rows reaching the repair cycle | 1,587 | **1,251** |
| — of those, genuinely clean | 575 | **315** |
| Clean rows escalated to a human | 564 | **286** |
| Clean rows dismissed | 1 | **28** |
| Clean rows edited (damaged) | 10 | 10 |
| Repaired | 276 | **296** |
| Colour accuracy | 0.406 (64 cases) | 0.388 (**80** cases) |
| Correct colour repairs | 26 | **31** |
| T2V accuracy | 0.381 (215) | 0.371 (224) |

Read the accuracy drop together with the case count: more rows are repaired and
more repairs are correct, at a slightly lower rate, because rows that used to
escalate now get a repair. The human-review load on clean rows fell by 49%.

**ABO now has a detection table of its own** (`detection_metrics_sweep.json`,
`sweep_summary.csv`), pooled over seeds 7–11. It had never been measured — this
notebook is the repair notebook, so the earlier flag-precision figure was
inferred from repair-stage row counts. Measured: **P=0.707, R=0.611, F1=0.655**.

That profile is the opposite of the synthetic catalogue's (P≈0.34, R≈0.99) and
the contrast is worth a paragraph in the paper: on rendered silhouettes the
Sieve over-flags and catches nearly everything; on real photographs it is
precise and misses a third of the faults (`mutate_text` recall 0.477).

`encoder_comparison.json` is `B7`'s answer — per-field probe accuracy for CLIP
vs SigLIP on the clean catalogue.

`v2t_estimator_diagnostics.csv` gained a `pixel_region` column recording how
each estimate was obtained (`foreground` / `center_box` / `flooded`), which is
what makes `B4`'s calibration question answerable on the next run rather than
guessable.

Two earlier improvements carried forward from the 2026-09-12 run: the summary
reports all five outcome statuses rather than two (`E8`), and the estimator
report captures `B6`'s disagreement escalations rather than silently dropping
them (766 rows here, against 289 before that fix).

The router's calibration (the `D1` check on holdout seed 1014: accuracy, ECE,
the signed gap at γ, per-class ECE) is written by `train-arbiter` into
`thresholds/tiger_arbiter_model.json` as `training_meta.calibration_holdout`;
the paper's calibration numbers come from there (1,318 rows, accuracy 60.2%,
ECE 0.026). The hand-derived `arbiter_calibration.json` from the 2026-09-13 run
(1,653 rows) was removed on 2026-12-24 so the two could not be confused.

## The earliest ABO runs predated the colour estimator's repair

They were made before `B2`/`B3`/`B5`/`B8` fixed the V2T pixel estimator, which
was reading the studio ground rather than the product (`gray`, `multicolour` and
`white` were 73% of its output, at 37.1% / 1.7% / 13.8% correct). Their files have
been replaced, and their repair numbers should not be quoted. See
`honest_limitations.md` §6.

## Figures

`paper_figures/` holds two artifacts this run produced rather than carried:

- `qualitative_grid_final.png` — clean / corrupted / repaired triptychs, built
  by `tiger.cli qualitative-grid` from the run's own per-row frame and outcome
  log. Every earlier version of this file was a hand-made PNG that round-tripped
  through the results zip unchanged; see `code_fixes/FIXES.md` D10.
- `generation_pattern_panel_panel.png` and `..._run2.png` (2026-12-25) — the
  generator asked directly, one render per pattern with everything else fixed.
  The first run shows no pattern. The second draws stripes on the seat only and
  turns the dots into holes in the backrest, so patterns are unreliable, not
  always absent. Needed because the generative
  fallback never fires on a catalogue this size (`paper_concepts.md` §5), so the
  pattern question cannot be answered as a byproduct of a repair run.

## What is still not here

`data/sample/` — the source catalogue and its images. The notebooks now export
the *generated* images (`data/sample/images/generated/`) into the results zip,
but not the imported catalogue, which is reconstructible from ABO via
`tiger.cli import-abo`. Tracked as `E6`.

## `baselines/` — comparison with existing detection methods

Produced by `tiger_baselines.ipynb` (Kaggle, 2026-12-04) from the `abo/` run's
saved outputs. See `baselines/README.md` for the protocol, results and caveats.

## `repair_comparison/` — comparison with existing text-repair methods

Produced by `tiger_repair_comparison.ipynb` (Kaggle, 2026-12-25,
https://www.kaggle.com/code/namareshakibangkon/tiger-repair-comparison) from the
`abo/` run's saved outputs. It compares TIGeR's colour and material repairs on
the 1,381 records flagged in report seed 7 with the zero-shot probe, a trained
classifier (argmax and confident learning) and LLaVA-1.5-7B. See
`repair_comparison/README.md` for the protocol, results and caveats.
