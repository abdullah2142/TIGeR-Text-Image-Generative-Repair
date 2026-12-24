# Repair comparison (ABO, text repairs)

Produced by `tiger_repair_comparison.ipynb` on Kaggle (2026-12-16,
https://www.kaggle.com/code/namareshakibangkon/tiger-repair-comparison), from the
saved outputs of the 2026-10-21 post-D20 ABO run (`../abo/`). TIGeR is not
re-run: its repairs are read from that run's before/after catalogue, with the
rollback of commit `d9366f4` applied (a record not ending "repaired" keeps its
original values).

**Protocol.** Every method gets the 1,317 records the Sieve flagged in report
seed 7, so only the repair step differs. A *change* is a value a method alters.
It is *correct* if it writes the true value, *harmful* if it writes any other
value, and *unscorable* if it fills in a value where none was declared and no
true value is known (the injector added a value to an empty field). Precision =
correct / (correct + harmful). Intervals are 95% bootstrap over scorable changes.

| method | what it does |
|---|---|
| TIGeR | committed repairs; decides which side is wrong, escalates when unsure |
| Zero-shot probe | TIGeR's own probe, written straight in: no routing, no checks |
| Trained classifier (argmax) | logistic regression on CLIP image features + category, trained on 4,976 clean calibration products; text overwritten with the prediction |
| Trained classifier (confident learning) | same, but a value is replaced only when its probability is below that class's mean out-of-sample self-confidence (Northcutt et al., 2021) |
| LLaVA-1.5-7B | photo + product type; one allowed value read from the next-token distribution (97% of probability mass on the allowed values on average) |

| file | what it is |
|---|---|
| `colour_all_changes.csv` | every colour change each method makes |
| `colour_matched_to_tiger.csv` | each method's 94 most confident colour changes (TIGeR's count) |
| `colour_all_changes_no_near_dup.csv`, `colour_matched_no_near_dup.csv` | the same on the 847 records whose photo is not near-identical (cosine ≥ 0.97) to a calibration photo; matched at TIGeR's 51 |
| `direction_and_clean_damage.csv` | share of image-swapped records whose (correct) text was rewritten, share whose image TIGeR replaced, share of clean records whose text changed |
| `material_all_changes.csv`, `material_top_quarter.csv` | material, every change and each method's most confident quarter |
| `ground_truth_flagged_records.csv` | per record: fault group, declared and true colour/material, TIGeR outcome, near-duplicate flag |
| `llava_reads.csv` | LLaVA's answer, probability and mass on the allowed values, per record and field |
| `manifest.json` | seed, record counts, methods, LLaVA model |

**Headline (colour).**

| method | changes | correct / harmful | precision (all) | precision, top 94 | precision, top 51, no near-dups | image-swapped: text rewritten | clean: text changed |
|---|---|---|---|---|---|---|---|
| TIGeR | 94 | 41 / 35 | 0.539 | 0.539 [0.434, 0.645] | 0.675 [0.525, 0.825] | 2.5% (12/472) | 2.6% (8/313) |
| Zero-shot probe | 1,046 | 153 / 720 | 0.175 | 0.350 [0.250, 0.450] | 0.341 [0.205, 0.477] | 99.8% | 97.1% |
| Classifier, argmax | 976 | 165 / 638 | 0.205 | 0.352 [0.239, 0.465] | 0.410 [0.256, 0.564] | 98.5% | 78.0% |
| Classifier, confident learning | 865 | 161 / 635 | 0.202 | 0.353 [0.259, 0.447] | 0.409 [0.273, 0.545] | 83.7% | 62.0% |
| LLaVA-1.5-7B | 1,053 | 144 / 736 | 0.164 | 0.390 [0.293, 0.488] | 0.409 [0.273, 0.568] | 98.7% | 93.0% |

TIGeR also replaced the image on 86 of the 472 image-swapped records (18.2%).

- At 94 changes, TIGeR minus each method (unpaired bootstrap of the difference):
  probe +0.189 [0.036, 0.343], argmax +0.187 [0.025, 0.339], confident learning
  +0.187 [0.036, 0.337], LLaVA +0.149 [−0.006, 0.301] (not significant).
  Without near-duplicates, at 51 changes, every difference excludes zero
  (+0.265 to +0.334). TIGeR is the only method with more correct than harmful
  changes (net +6 vs −18 to −25 at 94).
- Near-duplicate records are hard for every method, not easy for the
  classifiers: TIGeR is right on 14 of its 36 scorable changes there, and the
  classifiers' matched precision rises when they are removed (0.352 → 0.410).
- Material: no method is usable. Best precision 0.039 over all changes, 0.077
  over the most confident quarter, which supports escalating every material
  repair (D20).

**Why 0.539 and not the paper's 0.569 (41/72).** The 72 in the paper's repair table (`tab:repair`) and
`../abo/repair_ablations_summary.csv` are colour patches on records with an
injected colour fault, and they count as wrong the 18 patches on records where
the injector added a colour to an empty field. Here every one of TIGeR's 94
colour changes counts, including 22 on records without an injected colour fault (12 image-swapped, 8 clean, 2 with other faults), and
those 18 are unscorable: 41 / (94 − 18) = 41/76.

**Caveats.** One seed. The classifiers were trained on clean calibration
products, so they are an upper bound on training on an uncleaned catalogue.
LLaVA saw only the photo and product type. The Kaggle run reproduces a local
CPU run exactly for TIGeR and the probe; the classifiers differ by 1–2 records
(solver differences across machines).
