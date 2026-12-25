# Repair comparison (ABO, text repairs)

Produced by `tiger_repair_comparison.ipynb` on Kaggle (2026-12-25,
https://www.kaggle.com/code/namareshakibangkon/tiger-repair-comparison), from the
saved outputs of the 2026-12-25 ABO run (`../abo/`). TIGeR is not re-run: its
repairs are read from that run's before/after catalogue.

**Protocol.** Every method gets the 1,381 records the Sieve flagged in report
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
| `colour_matched_to_tiger.csv` | each method's 99 most confident colour changes (TIGeR's count) |
| `colour_all_changes_no_near_dup.csv`, `colour_matched_no_near_dup.csv` | the same on the 896 records whose photo is not near-identical (cosine ≥ 0.97) to a calibration photo; matched at TIGeR's 54 |
| `direction_and_clean_damage.csv` | share of image-swapped records whose (correct) text was rewritten, share whose image TIGeR replaced, share of clean records whose text changed |
| `material_all_changes.csv`, `material_top_quarter.csv` | material, every change and each method's most confident quarter |
| `ground_truth_flagged_records.csv` | per record: fault group, declared and true colour/material, TIGeR outcome, near-duplicate flag |
| `llava_reads.csv` | LLaVA's answer, probability and mass on the allowed values, per record and field |
| `manifest.json` | seed, record counts, methods, LLaVA model |

**Headline (colour).**

| method | changes | correct / harmful | precision (all) | precision, top 99 | precision, top 54, no near-dups | image-swapped: text rewritten | clean: text changed |
|---|---|---|---|---|---|---|---|
| TIGeR | 99 | 42 / 38 | 0.525 | 0.525 [0.412, 0.637] | 0.651 [0.512, 0.791] | 2.8% (13/472) | 2.9% (11/377) |
| Zero-shot probe | 1,092 | 153 / 761 | 0.167 | 0.341 [0.247, 0.447] | 0.348 [0.217, 0.478] | 99.8% | 96.8% |
| Classifier, argmax | 1,016 | 165 / 673 | 0.197 | 0.351 [0.243, 0.459] | 0.425 [0.275, 0.575] | 98.5% | 78.8% |
| Classifier, confident learning | 900 | 161 / 670 | 0.194 | 0.337 [0.236, 0.438] | 0.404 [0.277, 0.532] | 83.7% | 62.6% |
| LLaVA-1.5-7B | 1,100 | 144 / 778 | 0.156 | 0.372 [0.279, 0.477] | 0.383 [0.255, 0.532] | 98.7% | 93.4% |

TIGeR also replaced the image on 84 of the 472 image-swapped records (17.8%).

- At 99 changes, TIGeR minus each method (unpaired bootstrap of the difference):
  probe +0.184 [0.037, 0.330], argmax +0.174 [0.018, 0.329], confident learning
  +0.188 [0.039, 0.335], LLaVA +0.153 [0.006, 0.299] (only just above zero).
  Without near-duplicates, at 54 changes, every difference excludes zero
  (+0.226 to +0.303). TIGeR is the only method with more correct than harmful
  changes (net +4 vs −22 to −29 at 99).
- Near-duplicate records are hard for every method, not easy for the
  classifiers: TIGeR is right on 14 of its 37 scorable changes there, and the
  classifiers' matched precision rises when they are removed (0.351 → 0.425).
- Material: no method is usable. Best precision 0.038 over all changes, 0.080
  over the most confident quarter, which supports escalating every material
  repair (D20).

**Why 0.525 and not the 0.575 (42/73) in `../abo/repair_ablations_summary.csv`.**
Those 73 are the colour patches on records with an injected colour fault, and
they count as wrong the 19 patches on records where the injector added a colour
to an empty field. Here every one of TIGeR's 99 colour changes counts, including
26 on records without an injected colour fault (13 image-swapped, 11 clean, 2
with other faults), and those 19 are unscorable: 42 / (99 − 19) = 42/80. The
paper uses 42/80.

**Caveats.** One seed. The classifiers were trained on clean calibration
products, so they are an upper bound on training on an uncleaned catalogue.
LLaVA saw only the photo and product type.
