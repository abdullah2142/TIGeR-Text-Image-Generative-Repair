# TIGeR — Technical Documentation (Living Document)

> **Last updated:** 2026-08-25
> **Status:** Project Complete — Pipeline validated on Fashion Product Images (in-domain) and Amazon Berkeley Objects (cross-domain). Manuscript drafting phase.

---

## 1. What is TIGeR?

**TIGeR** (Text-Image Generative Repair) is an end-to-end pipeline that automatically detects and repairs mismatches between text descriptions and images in multimodal product catalogues.

**The problem it solves:** Large product databases accumulate errors over time — a "red shirt" listing ends up with a blue shirt image, a product image gets swapped with a competitor's, or an image goes missing entirely. These errors hurt downstream AI models trained on the data and degrade customer experience.

**What TIGeR does:**
1. Scans every product record and flags suspicious text-image pairs using AI
2. Diagnoses *what type* of mismatch each flagged record has
3. Decides the safest repair strategy automatically
4. Executes the repair and verifies it actually improved the record
5. Escalates uncertain cases to a human reviewer

---

## 2. Repository Layout

```
TIGeR-Text-Image-Generative-Repair/
│
├── tiger/                     ← Active codebase (everything current lives here)
│   ├── cli.py                 ← Unified command-line entry point
│   ├── sieve.py               ← Stage 1: Detection
│   ├── analyzer.py            ← Stage 2: Evidence gathering
│   ├── arbiter.py             ← Stage 3: Routing decision
│   ├── solver.py              ← Stage 4: Repair planning
│   ├── verify.py              ← Stage 5: Acceptance gating
│   ├── repair.py              ← Closed loop orchestrator
│   ├── vlm_judge.py           ← SigLIP independent verifier + optional Gemini VLM judge
│   ├── schema.py              ← Attribute domains Ω_j and constraint set C
│   ├── encoders.py            ← CLIP / SigLIP encoder wrapper with caching
│   ├── colors.py              ← HSV dominant colour estimator
│   ├── fusion.py              ← Per-signal precision-floor calibration
│   ├── text_views.py          ← Caption construction, token budgeting
│   ├── data/
│   │   ├── synthgen.py        ← Synthetic catalogue generator
│   │   ├── noise.py           ← Error injector (self-verifying)
│   │   ├── fashion_import.py  ← Kaggle Fashion Product Images adapter
│   │   └── import_abo.py      ← Amazon Berkeley Objects adapter (cross-domain)
│   └── eval/
│       ├── detection.py       ← Precision / Recall / F1 with bootstrap CIs
│       ├── ablation.py        ← Baselines and ablation table
│       └── encoder_compare.py ← CLIP vs SigLIP probe accuracy comparison
│
├── configs/
│   ├── tiger.yaml             ← All pipeline parameters (single source of truth)
│   └── schema.yaml            ← Attribute domains and constraints
│
├── data/
│   ├── sample/                ← Synthetic catalogue (gitignored -- not currently committed;
│   │                             regenerate with `tiger.cli synthgen`, or see below)
│   ├── thresholds/            ← Locked calibration artefacts (JSON, committed as of
│   │                             2026-09-12 -- see `paper_assets/results/` for a full
│   │                             archived copy per Phase 2 run)
│   └── outputs/               ← Run outputs (gitignored)
│
├── .env                       ← API keys (gitignored, NEVER committed)
├── pyproject.toml             ← Package definition, extras
├── ROADMAP_PROGRESS.md        ← Checkpoint-by-checkpoint progress log
└── README.md                  ← Public-facing overview
```

---

## 3. Pipeline Architecture

The pipeline is a **closed detect → diagnose → route → repair → verify loop**:

```
Sieve → Analyzer → Arbiter → Solver → Verify
                      ▲                   │
                      └──── re-route ◄────┘  (rejected repairs escalate)
```

Each stage has a strict contract: it only does its own job, and passes a clean data structure to the next stage. This makes each stage independently testable and replaceable.

---

## 4. Stage-by-Stage Breakdown

### Stage 0: Schema & Constraint Set C (`tiger/schema.py`)

Before any pipeline runs, the **Schema** defines the rules of the universe:
- **Attribute domains (Ω_j):** Legal values for each field. E.g., `color ∈ {red, blue, green, ...}`.
- **Constraint set C:** Cross-field rules. E.g., "if category=shoes, material must be leather or canvas".
- **Normalization:** Aliases (e.g., "grey" → "gray") are resolved consistently.

Every patch the pipeline proposes is validated against Ω_j and C before it is applied. An out-of-domain or constraint-violating patch is refused and the row escalates to human review.

**Config file:** `configs/schema.yaml`  
**Key methods:** `schema.in_domain(field, value)`, `schema.validate_attrs(category, attrs)`, `schema.normalize(field, value)`

---

### Stage 1: Sieve / Detection (`tiger/sieve.py`)

**What it does:** Scans all product records and flags those whose text and image don't match well enough.

**How it works:**

1. **CLIP Encoding:** Every product's image and its "canonical text" (title + category + attributes assembled by `text_views.py`) are encoded into embedding vectors by `openai/clip-vit-base-patch32`.

2. **Global similarity score:** `sim_full = cosine(image_emb, caption_emb)` — a number from -1 to 1, where 1 means perfect agreement. For reference, correctly matching product pairs typically score 0.25–0.35.

3. **Locked threshold τ (fixes F3):** Thresholds are calibrated on the **clean calibration split only** and then locked. They are stored in `data/thresholds/tiger_locked_thresholds.json`. If `sim_full < τ`, the row is flagged. Using contaminated data to set thresholds would let errors hide — the old bug that inflated precision to 1.000.

4. **Per-category thresholds (fixes F4):** Each product category gets its own τ. Categories with too few products fall back to a global τ. This prevents low-similarity categories (e.g., patterned bags) from drowning high-similarity ones.

5. **Per-field contrastive probes (Phases 3.1/3.2):** For each attribute field (colour, material, pattern), the sieve tests: *"Does the image match the declared colour better than any other colour in the domain?"* This is what catches subtle text mutations (e.g., "blue" → "red") that the global CLIP score would miss entirely. Without probes (`global_only`), `mutate_text` recall is **0.367**; with them (`full`) it is **0.779** — measured 2026-09-16, `results/synthetic/ablations.json`.

6. **Text-only checks (Phase 3.5):** Out-of-domain attribute values and title-attribute contradictions are caught without needing CLIP at all.

7. **Precision-floor fusion (Phase 3.4):** Each signal is calibrated to meet a 0.85 precision floor. Signals that can't meet the floor are quarantined. The fused detector achieves **precision 0.761, recall 0.867, F1 0.811** on the synthetic catalogue, against 0.738 / 0.869 / 0.798 unfused — fusion buys 2.3 points of precision for 0.2 of recall (`results/synthetic/ablations.json`, `full_fusion` vs `full`). It is opt-in (`--fusion`) and off in the reported runs.

**Outputs:** A DataFrame with one row per product, with columns: `flagged`, `flag_reason`, `sim_full`, `sim_z`, `probe_color_margin`, `probe_color_z`, etc.

---

### Stage 2: Analyzer / Evidence (`tiger/analyzer.py`)

**What it does:** For each flagged row, gathers a rich set of evidence about *why* the row is flagged. It does NOT decide what to do — that's the Arbiter's job.

**Evidence gathered:**

| Evidence Signal | How computed | What it tells us |
|---|---|---|
| **Eq. 18 LOO (Leave-One-Out)** | Remove field j from caption, re-score with CLIP. If sim goes UP, field j was hurting — it's the suspect. | Which text field is most likely wrong |
| **Eq. 19 kNN** | Find k=8 nearest images (excluding own product). Check if their attributes agree with this row's declared attributes. | Whether the image is an outlier among visually similar products |
| **Swap z-score (F5)** | For this image, find the text in the whole catalogue that matches it best. If another row's text beats the row's own text by ≥2 std-devs, the image is probably swapped. | Image likely swapped from another product |
| **HSV pixel colour (F6/1.7)** | Physically read the image pixels, compute dominant colour in HSV space. Compare to declared colour attribute. | Ground-truth pixel colour vs what the text claims |
| **Probe signals** | Copied from Sieve output | Which fields fired a contrastive probe |
| **Missing modality (F11)** | Flags if image file is missing or text is empty | Routes constrained: missing image → can't do V2T |

**Output:** A list of `Evidence` dataclass instances, saved as JSONL to `data/outputs/evidence_{tag}.jsonl`.

---

### Stage 3: Arbiter / Router (`tiger/arbiter.py`)

**What it does:** Converts Evidence into a routing decision: what *type* of repair is needed and which direction?

**The two repair directions:**
- **V2T (Visual-to-Text):** The image is correct, the text is wrong. Fix the text.
- **T2V (Text-to-Visual):** The text is correct, the image is wrong. Replace the image.

**How it decides:**

A **calibrated multinomial logistic model** is trained on 14 evidence features (swap_z, loo_top_z, pixel_agrees_declared, probe signals, etc.) to estimate probabilities P(E1), P(E2), P(E3), P(CLEAN):
- **E1:** Text error (V2T route)
- **E2:** Image error (T2V route)
- **E3:** Mixed (both wrong — image-first, then re-diagnose)
- **CLEAN:** False positive — this record is actually fine

**Eq. 22 γ-gate:** If `max(P(E1..E4)) < γ=0.60`, the arbiter is too uncertain to act confidently. The row is escalated to **E4 (human review)** rather than risk a confident wrong-direction repair.

**CLEAN dismissal — implemented, measured, and disabled.** The rule was: dismiss if P(CLEAN) ≥ 0.80 and no strong contrary signal is live. Measured end to end it was right **39%** of the time and got *worse* as the threshold rose (0.375 at 0.85, 0.250 at 0.90), because P(CLEAN) does not rank actual cleanliness on held-out data — rows called CLEAN are clean 68–83% of the time whether the router states 0.55 or 0.92. A dismissed dirty row leaves the pipeline unseen by anyone, so every flagged clean row now escalates instead (`arbiter.dismiss_enabled: false`, `FIXES.md` D19). The path is intact and one config line from returning.

**Missing modality bypass:** Rows with missing images or text skip the model entirely and follow strict F11 rules (missing image → T2V acquire; missing text → V2T).

**Model storage:** Transparent JSON coefficients in `data/thresholds/tiger_arbiter_model.json` (no pickle, fully auditable).

**Measured performance (ABO, seed 7, 2026-12-25):** of the 195 repairs the full
system writes, **86.7%** (169/195) change the side that was actually wrong. By
true fault: `mixed` 10/10, `mutate_text` 75/75, `swap_image` 84/97, and 0/13 on
rows that were actually clean (acting at all is the error there; see §8.3).

With the gate off, the learned router puts 83.8% of its repairs on the right
side, against 58.4% for random routing (§8.4). It is better at choosing the side
than at naming the exact fault: its holdout routing accuracy is **0.602**, or
0.692 on the 52.3% of rows above γ.

---

### Stage 4: Solver / Repair Planner (`tiger/solver.py`)

**What it does:** Takes the Arbiter's routing decision and builds a concrete, executable repair plan.

**V2T planning:**
1. Takes the top suspect field from Eq. 18 LOO
2. Finds what the image actually shows (pixel colour estimate if confident, else CLIP probe prediction)
3. Validates the proposed value is in Ω_j and doesn't violate C
4. Returns a minimal `{field: new_value}` patch (single-field, cost-minimal)

**T2V planning (F14-safe):**
- Searches a `CandidatePool` of all images currently in use in the catalogue
- The row's **own product is excluded** from the pool — this means if the true original is sitting somewhere, it won't be trivially handed back as a "repair"
- Returns the catalogue image that best matches the row's caption

**Structure-safe patching (`apply_attr_patch`):**
- Validates against Ω_j before mutating anything
- For colour changes: safely rewrites the colour word in the title without touching brand names
- Rebuilds `canonical_text` from the updated structured attributes

---

### Stage 5: Verify / Acceptance Gates (`tiger/verify.py`)

**What it does:** Every proposed repair must pass three mathematical gates before being committed. Failed repairs are rolled back and escalated.

**The three gates:**

| Gate | Equation | What it checks |
|---|---|---|
| **Schema validity** | Eq. 27: A' ⊨ C | The patched record satisfies all Ω_j domains and constraint rules |
| **Threshold floor** | Eq. 28: c' ≥ τ̂ | The new CLIP similarity score meets the locked detection threshold |
| **Improvement margin** | Eq. 29: Δc ≥ ε | The improvement is larger than what a mere paraphrase would produce |

**ε (epsilon) — the noise floor:** ε is not an arbitrary constant. It is measured empirically: on clean calibration rows, we rephrase captions and measure how much CLIP similarity fluctuates. A repair must beat this natural variation. Currently ε = **0.0318** globally on ABO (per-category 0.0223–0.0426); 0.0289 on the synthetic catalogue.

**Independent Verifier hook (`independent_ok`):** A slot in `verify_repair()` for a second verification signal beyond CLIP. Currently supports:
- **SigLIP encoder** (available now, `--independent` flag): a second image-text encoder family cross-checking the repair
- **Gemini VLM judge** (available now, `--vlm-judge` flag): product-identity-aware VLM check

**Known structural limitation (F7):** CLIP-based gates confirm similarity improved — they cannot catch a wrong-direction repair that *also* improves CLIP similarity. Example: same-category image swap where the Arbiter re-labels the text to match the wrong (but on-category) image. All three gates pass because similarity genuinely rose. The Gemini VLM judge is the structural cure.

---

### The Closed Loop (`tiger/repair.py`)

`run_repair_cycle()` orchestrates the full pipeline for a batch of products:

1. Detect → Analyze → Route → Plan → Apply (on a working copy) → Verify
2. If accepted: commit to working set, re-flag on next pass
3. If rejected: roll back, escalate to human
4. Cap at 2 passes (configurable)

**End-to-end results (seed 7, 120 products):**
- 15 repaired
- 22 escalated to human (ambiguous γ-gate or unplannable)
- 1 dismissed (true false positive)
## 5. The Independent Verifier (`tiger/verify.py` & `tiger/vlm_judge.py`)

**Purpose:** Catch wrong-direction repairs that primary encoder-only verification misses (F7).

**How it works:**
- We implemented both an API-based VLM (Gemini 1.5 Flash) and a local encoder (SigLIP).
- Ultimately, **SigLIP** was selected as the final verifier due to its high accuracy, lack of rate limits, and massive speed advantage when sweeping 1,500 products on Kaggle.
- Gemini remains available via the `--vlm-judge` flag (requires `GEMINI_API_KEY` in `.env`). It uses an in-memory prompt cache to bypass the free tier's 500 RPD rate limits.

**Wired into CLI:**
```bash
.venv/bin/python -m tiger.cli repair --seed 7 --independent --generative-fallback
```

---

## 6. Configuration (`configs/tiger.yaml`)

| Section | Key parameters |
|---|---|
| `data` | paths for sample, processed, cache, outputs, schema |
| `models` | `clip_model_name`, `device`, `batch_size`, `independent_verifier` |
| `synthgen` | seed, products_per_category (60 × 4 = 240), image_size |
| `noise` | injection rates per error type (swap_image, color_flip, missing_image, etc.) |
| `sieve` | `threshold_method: quantile`, `quantile_q: 0.02`, probe fields and z-margins |
| `analyzer` | `knn_k: 8`, `swap_z_margin: 2.0` |
| `arbiter` | `gamma: 0.40` (runs use `--gamma 0.60`), `dismiss_enabled: false`, `dismiss_contrary_signals`, `train_seeds` |
| `verify` | `epsilon_quantile: 0.95`, `max_passes: 2` |

---

## 7. How to Run the Full Pipeline

### Option A: Local Execution (Slow)

```bash
# 1. Set up environment (first time only)
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,vlm]"

# 2. Build the synthetic catalogue (first time only)
python -m tiger.cli synthgen

# 3. Calibrate (fit locked thresholds on clean data — first time only)
python -m tiger.cli calibrate
python -m tiger.cli train-arbiter
python -m tiger.cli calibrate-fusion

# 4. Run the pipeline on a report seed
python -m tiger.cli noise --seed 7        # inject errors
python -m tiger.cli detect --seed 7       # flag mismatches
python -m tiger.cli analyze --seed 7      # gather evidence
python -m tiger.cli route --seed 7        # route to repair direction
python -m tiger.cli repair --seed 7       # full closed-loop repair

# 5. With Gemini VLM judge active
python -m tiger.cli repair --seed 7 --vlm-judge

# 6. Evaluate and ablate
python -m tiger.cli sweep                 # 5-seed detection metrics
python -m tiger.cli ablate                # baselines + ablations table


```

### Option B: Kaggle Execution (Recommended)

Due to heavy CLIP inference, running locally on a CPU is extremely slow. We have ported the execution to Kaggle's free GPUs.

1. Push your code to a public GitHub repository.
2. Upload `tiger_corrected_run.ipynb` or `tiger_abo_corrected_run.ipynb` (found in the repository root; there is no `kaggle_workflow.ipynb`) to Kaggle as a new Notebook.
3. `GEMINI_API_KEY` in **Add-ons -> Secrets** is only needed for `--vlm-judge`; the reported `--independent` (SigLIP) configuration needs no key.
4. Under **Notebook options -> Accelerator**, select **GPU T4 x2** or **P100**.
5. Run the cells sequentially. The notebook clones the repo, runs the pipeline, and zips the results for download from the Output panel.

---

## 8. Results Summary

*Every figure below traces to a committed artifact under `paper_assets/results/`.
Detection (§8.1–8.2) is pooled over 5 noise seeds with product-level bootstrap
CIs. Repair (§8.3–8.4) is seed 7 of the 2026-12-25 run, on all 4,977 report
records. Repair numbers quoted elsewhere from an earlier date are stale.*

### 8.1 Detection

| Corpus | Precision | Recall | F1 |
|---|---|---|---|
| Synthetic catalogue | 0.738 [0.696–0.784] | 0.869 [0.845–0.893] | **0.798** [0.771–0.826] |
| ABO (real photography) | 0.719 [0.702–0.736] | 0.661 [0.649–0.672] | **0.689** [0.678–0.699] |

Source: `results/{synthetic,abo}/detection_metrics_sweep.json`.

**The two corpora have opposite failure modes, and that contrast is the
finding.** On rendered silhouettes the Sieve is recall-dominant — it catches
87% of faults and pays in precision. On real photographs it is precision-
dominant and misses a third. The same thresholds, the same signals: what
changes is that real product photography carries texture, branding and
multi-object composition that a flat-fill silhouette does not.

### 8.2 Per-Error-Type Recall

| Error subtype | Synthetic | ABO | Notes |
|---|---|---|---|
| `missing_image` | 1.000 | 1.000 | Trivial flag |
| `title_contradiction` | 1.000 | 0.614 | Real titles carry brand names and multi-colour lists (D15) |
| `color_flip` | 0.971 | 0.690 | Per-field colour probe |
| `mixed_swap_color` (E3) | 0.964 | 0.904 | Two faults, two chances to be caught |
| `swap_image` | 0.940 | 0.805 | CLIP similarity drops clearly |
| `swap_image_same_category` | 0.929 | 0.430 | **The honest gap** — a different chair is still a chair |
| `near_color_flip` | 0.873 | 0.536 | Adjacent colour, harder |
| `attribute_drop` | 0.455 | 0.065 | Weak: absence is not a contradiction (see §8.5) |
| `material_flip` | **0.200** | 0.422 | Inverted — see below |

**`material_flip` is the one subtype ABO beats synthetic on, and the reason is
instructive.** Material is invisible on a flat-fill silhouette: the renderer
draws no wood grain, no weave, no specular metal, so no encoder can read it and
recall is floored at 0.200. On real photographs the signal exists and recall
more than doubles. An earlier version of this document cited the 0.200 as a
model limitation; it is a limitation of the *stimulus*.

**`swap_image_same_category` at 0.430 on ABO is the weakest real result** and
should be stated plainly: when a chair's photo is replaced by a different
chair's photo, the pipeline catches it fewer than half the time.

### 8.3 Repair (ABO, seed 7, Full System)

| Metric | Value |
|---|---|
| Rows flagged | 1,381 (377 of them clean) |
| Rows repaired | 195 |
| Repairs made on the side that was wrong | **86.7%** (169/195) |
| Colour accuracy, true colour known | **0.525** (42/80) |
| Image accuracy | **0.531** (51/96) |
| Rows escalated to human review | 1,136 |
| Rows with no image (sent for a new one) | 50 |
| Flagged clean rows changed by mistake | 13 of 377 (3.4%) |

Source: `results/abo/repair_ablations_summary.csv`, `repair_ablations.json`,
`routing_experiments.csv`.

Roughly half of the values the system commits are correct. That is the number to
defend, and §8.4 shows what the gate and the verifier contribute to it.

**Two ways to count colour.** The full system writes 99 colours. 19 cannot be
scored because the listing had no colour before the error was injected, which
leaves 42/80. `repair_ablations_summary.csv` says 0.575 (42/73) because it covers
only rows with an injected colour fault and counts those 19 as wrong. Quote 42/80,
as the paper does.

> **Dismissal is off in this configuration**, so no row is dismissed and every
> flagged clean row that is not repaired escalates (`FIXES.md` D19).

### 8.4 Ablations and router tests (ABO)

| Configuration | Repaired | Right side | Clean rows changed | Colour accuracy | Image accuracy |
|---|---|---|---|---|---|
| Full System (γ=0.60) | 195 | 86.7% | 13 | **0.525** (42/80) | **0.531** (51/96) |
| No Independent Verifier | 297 | – | – | – | 0.424 (84/198) |
| Learned router, no gate | 408 | 83.8% | 36 | 0.456 (62/136) | 0.478 (120/251) |
| Random router, no gate (3 seeds) | 285 | 58.4% | 52 | 0.349 (51/146) | 0.430 (300/697) |
| Perfect router, no gate | 389 | 100% | 0 | 0.712 (74/104) | 0.521 (135/259) |

A dash means the run did not record that value. For the random router, repaired
and clean are averages over the seeds and the rest is pooled.

- **The verifier improves images.** The 102 extra image repairs written without
  it are correct 32.4% of the time (33/102), against 53.1% with it (Fisher's
  exact test, p = 0.004). It rejected no colour patch.
- **The gate protects clean rows.** It cuts changed clean rows from 36 to 13
  (p = 0.001) and halves the repairs. It does not reliably make the written
  values better: image accuracy rises with the gate on the report split and
  falls on the calibration split.
- **The router chooses the side.** 83.8% against 58.4% for random (p < 0.001).
  Its colours and images are also more often correct, but those differences are
  not significant. A perfect router would fix many colours and barely help
  images, where the choice of replacement is the limit.

**Do not use the "No Arbiter (Random)" row of `repair_ablations_summary.csv` as
the random baseline.** That router ran behind the 0.60 gate, which stops about
95% of random draws, so it wrote only 12 repairs. It measures the gate, not the
router. The table above compares the routers with the gate off for both.

### 8.5 What the numbers do not support

- **Dismissal.** Implemented, measured, and **disabled**: it was right 39% of
  the time and got *worse* as its threshold rose (D19). Not a contribution.
- **The generative fallback.** Never fires on a catalogue of this size —
  retrieval always has a candidate. Present for the sparse-category case, but it
  carried no reported result (§5 of `paper_concepts.md`).
- **`attribute_drop` detection**, at 0.455 synthetic / 0.065 ABO. A missing
  attribute is not a contradiction between modalities, so the cross-modal
  signals have nothing to fire on; only the schema check sees it.

---

## 9. The Error Taxonomy

| Code | Name | Meaning | Repair Direction |
|---|---|---|---|
| E1 | Text error | Text attributes don't match the (correct) image | V2T: fix the text |
| E2 | Image error | Image doesn't match the (correct) text | T2V: swap the image |
| E3 | Mixed | Both text and image are wrong | Image-first T2V, then re-diagnose |
| E4 | Ambiguous | Confidence < γ; risk of wrong-direction repair | Human review |
| CLEAN | False positive | Sieve flagged it, but it's actually fine | Dismiss |

---

## 10. Key Bugs Fixed from the Legacy MVP

| Fix ID | Bug | Resolution |
|---|---|---|
| F1 | CLIP 77-token truncation — long captions silently cut | Token-budget captions in `text_views.py` |
| F3 | Thresholds calibrated on contaminated data → inflated precision | Clean-calibration-only locked thresholds |
| F4 | Row-level duplication inflated sample size; product identity lost | Product IDs throughout; duplication off by default |
| F5 | Swap margin raw 0.01 — too tight, many false positives | Z-scored per-category swap margin |
| F6 | Naive 64×64 RGB colour averaging → 11 prototypes | HSV-based dominant colour estimator in `colors.py` |
| F7 | CLIP is both repair objective and acceptance signal → circular | Independent verifier hook; Gemini VLM judge |
| F10 | Text patching did string replace on raw title text — unsafe | Structure-safe `apply_attr_patch` with Ω_j validation |
| F11 | Missing image routed to V2T — impossible (no visual evidence) | `allowed_directions()` routing constraints |
| F12 | Noise injector could label a row as swapped while swap silently failed | Self-verifying injector with no-op hard failure |
| F14 | Repair eval re-used the original image as a candidate — trivial pass | CandidatePool excludes the row's own product |

---

## 11. Project Completion Status

### ✅ Immediate Tasks Completed
- Wrong-direction repair caught by SigLIP/Gemini verifier.
- `ROADMAP_PROGRESS.md` updated with final metrics.

### ✅ Real-World Validation Completed (Kaggle)
- Pipeline evaluated end-to-end on the real-world **Kaggle Fashion Product Images** dataset.
- Caching implemented to bypass API rate limits on free-tier GPUs.

### ✅ Generative Fallback Completed
- **Stable Diffusion XL Turbo (SDXL-Turbo)** implemented via `tiger/generator.py`.
- Never fires in any evaluated run — retrieval-based image search always finds a same-category candidate first, confirmed by ablation (removing the generative fallback changes zero repair outcomes). Tested only standalone: it renders colour, material and category correctly, but not the requested pattern reliably. (Earlier versions of this doc stated it "rescued 15 products" — that figure was incorrect and is retracted; see `honest_limitations.md` §2.)

### ✅ Evaluation Completed
- Repair ablation study completed.
- Full CSV metrics exported via `cmd_sweep` and `cmd_ablate_repair`.


### ✅ Cross-Domain Validation Completed (ABO)
- Pipeline evaluated end-to-end on **Amazon Berkeley Objects (ABO)** dataset (electronics, furniture, kitchen, home_decor).
- Schema extended with `required_for_categories` to make `color` optional for non-fashion categories.
- Arbiter gamma recalibration protocol implemented (25th-percentile domain-specific threshold).
- Full findings documented in `paper_draft_materials.md` §7.

### 📝 Final Stage: Paper Writing
The engineering and experimentation phase is 100% complete. The final remaining task is drafting the academic manuscript.

**Key numbers for the paper (ABO, 2026-12-25 run):**
- **Data:** 4,976 calibration products and 4,977 report products; 1,381 report rows flagged
- **Repair:** 195 repaired, 1,136 escalated, 50 with no image
- **Accuracy:** colours 0.525 (42/80), images 0.531 (51/96)
- **Routing:** 83.8% of repairs on the right side, against 58.4% for random routing (no gate)
- **Gate:** changed clean rows fall from 36 to 13; 47.7% of holdout rows fall below γ = 0.60
- **Cost:** no API cost (SigLIP runs locally)

*The Fashion and early ABO figures that used to be listed here (269/435 escalated,
+49.4% over random routing, 35 repaired / 444 escalated, "γ = 0.60 never fires")
came from runs with known bugs and are withdrawn. So is the 80× speedup, which
compared against an uncited estimate of human speed.*

Target venue: KDD Applied Data Science track or multimodal workshop at CVPR/ECCV

---

## 12. File Reference

Regenerated 2026-09-12 via `wc -l` (was last updated 2026-08-25 and had drifted;
also previously omitted `generator.py`, `viz.py`, and `eval/repair_ablation.py`
entirely — added below).

| File | Lines | Role |
|---|---|---|
| `tiger/cli.py` | 776 | All CLI commands; entry point |
| `tiger/sieve.py` | 321 | CLIP signals + threshold application |
| `tiger/analyzer.py` | 317 | Evidence (Eq. 18/19, swap_z, pixel) |
| `tiger/arbiter.py` | 249 | P(E1..E4) router, γ-gate |
| `tiger/solver.py` | 267 | Repair planning, CandidatePool |
| `tiger/repair.py` | 248 | Closed loop orchestrator |
| `tiger/verify.py` | 189 | Eq. 27–29 gates, IndependentVerifier |
| `tiger/vlm_judge.py` | 308 | Gemini VLM judge |
| `tiger/schema.py` | 157 | Ω_j domains, constraint set C |
| `tiger/encoders.py` | 186 | CLIP/SigLIP wrapper, content-hash cache |
| `tiger/colors.py` | 129 | HSV dominant colour estimator |
| `tiger/fusion.py` | 135 | Per-signal precision-floor calibration |
| `tiger/text_views.py` | 267 | Caption building, token budgeting |
| `tiger/data/synthgen.py` | 287 | Synthetic catalogue generator |
| `tiger/data/noise.py` | 320 | Self-verifying error injector |
| `tiger/generator.py` | 75 | SDXL-Turbo generative fallback |
| `tiger/viz.py` | 146 | Plotting utilities |
| `tiger/eval/repair_ablation.py` | 529 | Repair-side ablation harness (A1-A8, B0, B6) |
| `configs/tiger.yaml` | 98 | All pipeline hyperparameters |
| `configs/schema.yaml` | 103 | Attribute domains and constraints |
| `paper_assets/ROADMAP_PROGRESS.md` | 213 | Checkpoint log, milestone results |
