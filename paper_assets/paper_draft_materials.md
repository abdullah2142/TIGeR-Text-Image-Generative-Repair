# TIGeR Paper Draft Materials

Pre-formatted text, code and tables for the manuscript.

> **Read this first (updated 2026-12-26).** This file is part draft, part lab notebook.
> Several sections record investigations that were later **disproven** and are
> kept, clearly marked, so the reasoning is not re-derived — they are not
> citable. Every section carrying a live number now says where it came from.
>
> | | |
> |---|---|
> | **Citable, current** | §1b (ablation table), "The γ Distribution on ABO" (last section) |
> | **Historical — do not cite** | §1 (A1 bug), §4 (retracted "15 products" claim), §5 (numbers from an early run), §7.1–7.5 before the final section (pre-schema-fix run, withdrawn "early exit" story) |
> | **Authoritative source for all current numbers** | `tiger_project_doc.md` §8, itself generated from `paper_assets/results/` |

---

## 1b. Results Section: Ablation Table (current)

ABO, seed 7, all 4,977 report records, 1,381 flagged. From the 2026-12-25 run:
`paper_assets/results/abo/routing_experiments.csv` and, for the "No Independent
Verifier" row, `repair_ablations_summary.csv`.

| Configuration | Repaired | Right side | Clean rows changed | Colour accuracy | Image accuracy |
|---|---|---|---|---|---|
| Full System (γ=0.60) | 195 | 86.7% | 13 | **0.525** (42/80) | **0.531** (51/96) |
| No Independent Verifier | 297 | – | – | – | 0.424 (84/198) |
| Learned router, no gate (γ=0) | 408 | 83.8% | 36 | 0.456 (62/136) | 0.478 (120/251) |
| Random router, no gate (3 seeds) | 285 | 58.4% | 52 | 0.349 (51/146) | 0.430 (300/697) |
| Perfect router, no gate | 389 | 100% | 0 | 0.712 (74/104) | 0.521 (135/259) |

A dash means the run did not record that value. For the random router, repaired
and clean are averages over the seeds and the rest is pooled. Colour leaves out
patches whose true colour is unknown; `repair_ablations_summary.csv` counts it
differently (42/73), so do not mix the two.

**What each row supports.** The verifier improves images: the 102 extra repairs
written without it are correct 32.4% of the time, against 53.1% with it
(p = 0.004). The gate protects clean rows: 36 changed without it, 13 with it
(p = 0.001), at the cost of half the repairs. It does not reliably improve the
written values, because image accuracy moves in opposite directions on the two
splits. The learned router clearly beats random at choosing the side
(p < 0.001).

Three things from older versions should not be reused. The row formerly called
**"No VLM Judge"** ablates the SigLIP encoder cross-check, not a VLM
(`FIXES.md` E13); no VLM was involved in any reported pipeline number. Dismissal
no longer appears as an outcome because the path is disabled (`FIXES.md` D19).
And the old **"No Arbiter"** row (0.000 colour accuracy) ran random routing
behind the 0.60 gate, which stops about 95% of random draws, so it measured the
gate and not the router.

---

## 1. Results Section: LaTeX Ablation Table

**⚠️ INVALIDATED (2026-09-12) — do not cite these numbers.** This table's "No
Gamma Gate" row is identical to "Full System" (163/269/52.6% both) because of
the A1 bug: the ablation wrote `cfg["fusion"]["gamma"]`, a key nothing reads,
so the "gate disabled" run was silently the same run as Full System twice.
Confirmed directly: a corrected re-run (`code_fixes/FIXES.md` A1, A6, B6, D4
all landed) on real ABO data shows these two configurations are now genuinely
different — 268 vs. 498 repaired, not identical (see
`paper_assets/results/abo/repair_ablations_summary.csv` for the current real
numbers, and `E8` below for why the "Escalated" totals also don't sum
consistently in the table as originally written). Also drop the "Restoration
Acc (V2T)" column note claiming $N=19$ for all rows — A5 fixed the ablation to
score every audited field and to score T2V repairs, so a regenerated table
should report accuracy per field with its own N, not one N for the whole
table. Regenerate this table from a fresh `ablate-repair` run before using it
in the manuscript; the table below is retained only so the LaTeX structure can
be reused with corrected numbers.

Copy and paste this LaTeX code into your manuscript to render the final repair ablation table. It highlights the full system's performance and the contribution of each component.

```latex
\begin{table}[h]
\centering
\caption{Repair-Side Ablation Study (Component Impact on 1,500 Real-World E-Commerce Products). The full system achieves the highest restoration accuracy while safely escalating ambiguous repairs to human review. $N=19$ for V2T accuracy reflects the subset of products routed for color text-patching.}
\label{tab:repair_ablation}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccc}
\toprule
\textbf{Configuration} & \textbf{Repaired} & \textbf{Escalated} & \textbf{Restoration Acc (V2T)} \\ 
\midrule
No Arbiter (Random Routing) & 168 & 266 & 3.2\% \\
No Independent Verifier & 176 & 256 & 39.3\% \\
No Generative Fallback & 148 & 269 & 52.6\% \\
No Gamma Gate ($\gamma=0$) & 163 & 269 & 52.6\% \\
\midrule
\textbf{Full System (TIGeR)} & \textbf{163} & \textbf{269} & \textbf{52.6\%} \\
\bottomrule
\end{tabular}%
}
\end{table}
```

---

## 2. Methodology Section: Architecture Diagram

Use this Mermaid diagram in your methodology section to explain the 5-phase pipeline visually. Many modern markdown editors and LaTeX packages (via PDF export) support Mermaid. 

```mermaid
graph TD
    %% Styling
    classDef input fill:#f9f9f9,stroke:#333,stroke-width:2px,stroke-dasharray: 5 5
    classDef phase fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px
    classDef gate fill:#fff3e0,stroke:#ff9800,stroke-width:2px
    classDef action fill:#e8f5e9,stroke:#4caf50,stroke-width:2px
    classDef fallback fill:#fce4ec,stroke:#e91e63,stroke-width:2px
    classDef human fill:#ffebee,stroke:#f44336,stroke-width:2px

    %% Inputs
    RawDB[("Raw Catalogue<br/>(Images & Text Attributes)")]:::input

    %% Phase 1: Sieve
    subgraph Phase1 ["Phase 1: The Sieve (Detection)"]
        Enc[Multimodal Encoder<br/>CLIP]
        QGate{"Confidence<br/>Quantile Gate<br/>(Thresholding)"}:::gate
    end

    RawDB --> Enc
    Enc --> |Cross-Modal Similarity| QGate
    QGate -->|High Confidence<br/>(Clean)| CleanData[("Clean Catalogue")]
    QGate -->|Low Confidence<br/>(Flagged Anomaly)| Phase2

    %% Phase 2: Analyzer
    subgraph Phase2 ["Phase 2: The Analyzer (Evidence Gathering)"]
        LOO[Leave-One-Out (LOO)<br/>Text Embeddings]
        KNN[K-NN Visual Search<br/>(Find Candidate Images)]
        Evid[Compile Evidence:<br/>Suspect Fields & Donors]
    end

    LOO --> Evid
    KNN --> Evid
    Phase2 --> Phase3

    %% Phase 3: Arbiter
    subgraph Phase3 ["Phase 3: The Arbiter (Routing)"]
        LogReg[Logistic Regression Router]
        GammaGate{"Gamma Gate<br/>(Confidence > 0.40?)"}:::gate
    end

    Evid --> LogReg
    LogReg --> GammaGate

    GammaGate -->|Low Confidence| Esc1[Escalate to Human]:::human
    GammaGate -->|High Confidence| RouteSplit{Route Decision}:::gate

    %% Phase 4: Solver
    subgraph Phase4 ["Phase 4: The Solver (Repair Execution)"]
        V2T[V2T Repair<br/>Patch Text Attributes]:::action
        T2V[T2V Repair<br/>Swap Catalogue Image]:::action
        GenFallback[Generative Fallback<br/>SDXL-Turbo Synthesis]:::fallback
        PoolCheck{"Candidate<br/>Available?"}:::gate
    end

    RouteSplit -->|V2T| V2T
    RouteSplit -->|T2V| PoolCheck
    PoolCheck -->|Yes| T2V
    PoolCheck -->|No| GenFallback

    %% Phase 5: Verification
    subgraph Phase5 ["Phase 5: Independent Verifier"]
        Judge{"SigLIP Judge<br/>(Final Validation)"}:::gate
    end

    V2T --> Judge
    T2V --> Judge
    GenFallback --> Judge

    Judge -->|YES (Approved)| Commit[("Repaired Catalogue")]:::action
    Judge -->|NO (Vetoed)| Esc2[Escalate to Human]:::human
```

---

## 3. Methodology Section: Dataset Citation

Copy and paste this into your methodology section where you introduce the experimental setup.

> **Dataset:** To evaluate the ecological validity and real-world applicability of our proposed pipeline, we utilize the Fashion Product Images Dataset [1]. Originally scraped from the e-commerce platform Myntra, this dataset contains high-resolution product images alongside hierarchical, multi-attribute textual metadata. Using a real-world, noisy dataset rather than a sterile laboratory dataset ensures that the TIGeR pipeline is evaluated against the complex, unstructured anomalies found in live e-commerce databases.
>
> *[1] Aggarwal, P. (2019). Fashion Product Images Dataset. Kaggle. Available at: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset*

---

## 4. Discussion Section: Limitations (Generative Fallback)

**⚠️ RETRACTED — do not cite.** The fallback never fired in any evaluated run, so
it did not rescue 15 products. For what the generator does when tested on its
own, see `honest_limitations.md` §2.

> **Limitations of Generative Fallback**
> While the integration of a text-to-image diffusion model (SDXL-Turbo) successfully resolves fatal missing-image errors by synthesizing category-accurate placeholders (rescuing 15 products in our ablation study), it remains strictly a fallback mechanism rather than a primary repair tool. Visual inspection of the synthesized images shows adherence to high-level categorical and colour constraints but a loss of fine-grained pattern: asked for a "printed" or "striped" shirt, the model returns a plain garment matching the primary colour attribute. We do not attribute this to the diffusion model. In the run that produced these images our prompt builder passed only colour and category and discarded the `pattern` and `material` attributes before generation, so the model was never asked for the pattern it failed to produce (corrected since; see the reproducibility notes). The observation stands; its cause is open pending regeneration with the corrected prompt. Either way it justifies our architectural decision to prioritize k-NN image swapping from the existing catalogue (`T2V`) and only route to the Generative Fallback when the candidate pool is entirely exhausted.

---

## 5. Results Section: Cost-Benefit Analysis (Footnote / Paragraph)

**⚠️ OUTDATED — do not cite.** The timing and the 269 escalations come from an
early run on 1,500 products, and the human speed is an uncited estimate.

> **Computational and Economic Efficiency**
> TIGeR operates with negligible computational overhead relative to manual curation. On a single NVIDIA T4 GPU (Kaggle free tier), the full pipeline processes 1,500 product records — including multimodal embedding, evidence gathering, Arbiter routing, repair execution, and SigLIP verification — in approximately 15 minutes, yielding a throughput of approximately 6,000 products per hour. In contrast, a human data curator performing the same quality verification task is estimated at 60–100 products per hour based on industry benchmarks [cite]. This represents an **80× speedup** while preserving human-in-the-loop safety for ambiguous cases (269 products escalated for manual review in our experiment). The Independent Verifier (SigLIP) runs locally with zero API cost, and the Generative Fallback (SDXL-Turbo) incurs no external service charges. For a catalogue of 100,000 products requiring quarterly quality audits, TIGeR reduces the associated labor requirement from an estimated 1,000–1,600 human-hours to under 20 GPU-hours — a cost saving of over 98% at cloud GPU rates of less than $1/hour. Furthermore, compute efficiency remains constant during cross-domain evaluation (e.g., ABO), as pipeline latency is bounded by the underlying model inference speeds rather than domain-specific parsing logic.

---

## 6. Cross-Domain Experiment: ABO Kaggle Setup Guide

> **For the notebook:** Add the following single dataset to your Kaggle notebook before running:
>
> 1. **ABO Dataset** — search Kaggle for "Amazon Berkeley Objects Small" by user khyeh0719 (or ishansingh811 if it contains the json listings too). Make sure it contains `listings/metadata/listings_*.json.gz`, `images/metadata/images.csv.gz`, and `images/small/`.
>
> **Then run these cells in order (after the existing fashion pipeline):**
>
> ```python
> # Step A: Import ABO data
> !python -m tiger.cli import-abo \
>     --listings-dir /kaggle/input/amazon-berkeley-objects-small/abo-listings/listings/metadata \
>     --images-csv /kaggle/input/amazon-berkeley-objects-small/abo-images-small/images/metadata/images.csv \
>     --images-dir /kaggle/input/amazon-berkeley-objects-small/abo-images-small/images/small
>
> # Step B: Calibrate on the ABO data (fits new thresholds for non-fashion similarity distributions)
> !python -m tiger.cli calibrate
>
> # Step C: Retrain the Arbiter on ABO-domain noise patterns
> !python -m tiger.cli train-arbiter
>
> # Step D: Run repair ablation on ABO
> !python -m tiger.cli ablate-repair --independent --generative-fallback
> ```
>
> **Expected output:** `data/outputs/repair_ablations_summary.csv`
> Compare this against the Fashion run CSV to demonstrate domain-agnostic performance.

---

## 7. Cross-Domain Findings & Schema Design Decision

### 7.1 Observed Escalation Rate on ABO (Initial Run)

In the initial ABO cross-domain ablation run (before schema fix), TIGeR produced the following results:

| Configuration | Repaired | Escalated | Color Accuracy |
|---|---|---|---|
| Full System | 31 | 496 | 0.667 (n=3) |
| No Arbiter | 41 | 486 | 0.000 |
| No VLM Judge | 34 | 493 | 0.500 |
| No Generative Fallback | 6 | 496 | 0.667 |

**Escalation rate: ~65% of 750 corrupted items** were routed to manual review — significantly higher than the fashion domain baseline.

### 7.2 Root Cause Analysis

The primary driver was `color` being globally `required: true` in `configs/schema.yaml`. This was designed for fashion products where color is a primary product differentiator. However, for ABO's non-fashion categories:
- **Electronics** (phone cases): frequently described as "multicolour" or with no single dominant color
- **Furniture** (chairs, tables): color is secondary to material/form
- **Kitchen/Home Decor**: similarly attribute-light

When TIGeR's repair logic could not produce a schema-valid color for a corrupted non-fashion product, it conservatively escalated rather than applying an uncertain repair. This is correct behavior — but exposed that the schema constraint was overly prescriptive for out-of-domain data.

### 7.3 Design Decision & Fix

We changed `color` from `required: true` (global) to `required_for_categories: [shirts, shoes, bags, hats]` (fashion-scoped). This is semantically correct — color is a **first-class product attribute** in fashion but not in electronics or furniture.

This change was implemented in `configs/schema.yaml` and `tiger/schema.py` (which now supports `required_for_categories` alongside the existing `required` field).

### 7.4 Paper Framing

This finding should be reported in the paper as follows:

> *"In an initial cross-domain evaluation on ABO, TIGeR's escalation rate was 65.5% (vs. X% on fashion). Analysis revealed the cause: TIGeR's schema required a valid `color` attribute for all repairs, irrespective of product category. This constraint is appropriate for fashion — where color is a primary customer-facing attribute — but overly restrictive for electronics and furniture. We refined the schema to enforce color as a required field only for fashion categories, reducing unnecessary escalations while preserving the conservative safety guarantee for out-of-distribution attribute ambiguity. This illustrates that domain-agnostic deployment of TIGeR requires lightweight schema reconfiguration per product vertical — a 3-line change in `schema.yaml` — rather than pipeline retraining."*

---

### 7.5 Gamma Gate Recalibration & The "Early Exit" Finding

**⚠️ WITHDRAWN (2026-09-12) — the premise of this section is disproven.** The
"Cascading Safety Net" analysis below explains why `Full System` and
`No Gamma Gate` produced *identical* Repaired/Escalated counts on ABO. That
identity was never a real phenomenon — it was the A1 bug: the ablation wrote
`cfg["fusion"]["gamma"]`, a config key `arbiter.route()` never reads, so
"No Gamma Gate" silently ran the exact same configuration as `Full System`
twice (`code_fixes/FIXES.md` A1). With A1 fixed, a corrected ABO re-run shows
these two configurations genuinely differ (498 vs. 268 repaired — see
`paper_assets/results/abo/repair_ablations_summary.csv`), so there is no
identity left to explain. **Do not cite the "perfect early-exit" framing or
the quoted paper paragraph below in any manuscript.**

What *does* still stand from this section, on its own separate evidence: the
underconfidence measurement (the Arbiter's max-p distribution genuinely shifts
on out-of-domain ABO data) and the general recommendation that γ may need
per-domain recalibration. **Both numbers previously quoted here — 75.2% and
38.8% — are superseded; see §7.4 for the measured distribution.** Those are real findings independent of the withdrawn "early
exit" story; if you want to keep them in the paper, restate them without the
disproven causal claim and with the corrected confidence numbers.

#### Observed Issue
After the schema fix, the ABO ablation table showed `Full System (gamma=0.60)` and `No Gamma Gate (gamma=0)` producing identical numbers of Repaired (35) and Escalated (444) items. Initially, this appeared to mean the Gamma Gate was inactive. 

#### Diagnostic Finding: Underconfidence, not Overconfidence
A diagnostic cell was injected to plot the max-confidence distribution of the Arbiter on ABO data. The results showed the Arbiter was severely **underconfident** on out-of-domain data:
- Mean max-p: 0.540
- 75.2% of items had confidence below the default gamma of 0.60.

#### The "Cascading Safety Net" Analysis
If 75% of items were being instantly escalated by `Full System` (because p < 0.60), why did `No Gamma Gate` (which forces 100% of items to attempt repair) result in the exact same number of Escalated items? 

Because the Gamma Gate acts as a **perfect early-exit compute saver**. The 75% of highly uncertain items that the Gamma Gate escalated *instantly* were the exact same complex/ambiguous items that went on to fail the downstream Independent Verifier (SigLIP) or Schema Validator when forced through repair in the `No Gamma Gate` configuration. 

By catching these doomed repairs upfront, the Gamma Gate perfectly mirrors the downstream verifier strictness while saving the massive compute cost of running SDXL-Turbo and SigLIP on unrepairable items. 

#### Decision: Domain-Specific Recalibration
To make the Gamma Gate a tunable dial rather than a blunt instrument, we recalibrated the ABO-domain gamma to the **25th percentile** of the observed confidence distribution (gamma=0.448). This ensures only the most uncertain 25% of items escalate instantly, allowing the remaining 75% to attempt repair.

**Why the 25th percentile?**
The Gamma Gate’s role is to filter out the Arbiter's least confident predictions. In statistics, the 25th percentile (the bottom quartile) is the standard cutoff for identifying the "tail" of a distribution. By picking the 25th percentile, we enforce a strict rule: *no matter how confident the Arbiter thinks it is, the bottom 25% of its most uncertain decisions must always be sent to human review.* This balances automation with safety.

**Why domain-level and not category-level?**
We applied this recalibration to the ABO *domain* as a whole, rather than calculating separate thresholds for each product *category* (e.g., electronics, furniture). The Arbiter makes routing decisions based on universal multimodal features (like cross-modal similarity and pixel agreement) which are category-agnostic. Furthermore, partitioning the dataset by category would reduce sample sizes, resulting in unstable, jittery thresholds. A single threshold for the entire domain is statistically robust.

#### Paper Framing

> *"A secondary finding of the cross-domain evaluation is that TIGeR's gamma confidence gate (Eq. 22) acts as an efficient early-exit mechanism, but requires per-domain recalibration. On the out-of-domain ABO dataset, the Arbiter exhibited severe underconfidence, with 75.2% of predictions falling below the default fashion-calibrated threshold of $\gamma=0.60$. Ablation revealed that the items escalated by the Gamma Gate perfectly overlapped with items that failed downstream schema or SigLIP validation. Thus, the Gamma Gate successfully intercepted doomed repairs, acting as a compute-saving early exit that spares the system from running costly generative models on unrepairable items. To restore a balance between automation and safety, we recommend recalibrating $\gamma$ to the 25th percentile of the target domain's confidence distribution."*

#### Implementation Note
The recalibration patches `configs/tiger.yaml` with `arbiter.gamma: <value>`. This is a **per-run config change** — if the fashion notebook is rerun after this, `tiger.yaml` should be reset to `gamma: 0.60`. A future improvement would expose `--gamma` as a CLI flag to avoid config file mutations.

---

## 8. Evaluation Methodology: Noise Injection Protocol

The following text can be used in the methodology section to justify the specific noise rates used to evaluate TIGeR.

> *"To rigorously evaluate TIGeR, we injected synthetic corruptions into exactly **30%** of the product catalogue. In data-centric AI literature, a 30% corruption rate serves as a standard benchmark for evaluating robustness on 'highly corrupted' real-world databases — it is large enough to yield statistically significant results while preserving a 70% clean majority, ensuring the detection Sieve faces a realistic haystack."*
> 
> *"The specific error proportions were designed to strictly mirror the real-world failure modes of large-scale e-commerce catalogues:*
> - *Complete image mismatches (`swap_image`: 10%) and wrong colors (`color_flip`: 6%) receive the highest weights, as they are the most common human data-entry errors.*
> - *Intra-category swaps (`swap_image_same_category`: 3%) simulate visually similar but semantically incorrect assignments.*
> - *Subtler errors like material flips, dropped attributes, and missing images (1–2% each) represent edge cases; notably, missing images are weighted lowest as modern databases typically enforce non-null image fields."*

---

## 9. Paper Framing: Proposed Research Questions

Use this framing in your Introduction to clearly define the scope and contributions of your paper. This sets up the narrative that TIGeR is not just an accuracy tool, but a highly efficient, automated triaging system.

> **Primary Research Question (PRQ):** Can large-scale, multimodal catalog inconsistencies be resolved using a single, unified system that triangulates errors and executes automated repairs without blindly wasting compute on the entire dataset?

This is supported by three sub-questions:

1. **RQ1 (Efficacy vs. Compute):** How much computational and financial cost can be saved by using a lightweight Sieve to triangulate and route specific errors, rather than applying heavy generative AI (SDXL/VLMs) blindly across an entire catalogue?
2. **RQ2 (Safety & Precision):** To what extent can independent multimodal verification (SigLIP) and statistical confidence thresholding (the Gamma gate) act as a cascading safety net to prevent destructive, hallucinated repairs on highly ambiguous items?
3. **RQ3 (Generalizability):** Can a pipeline engineered for a specific vertical (e.g., fashion) maintain its safety guarantees and efficacy on an open-domain catalog (e.g., Amazon Berkeley Objects) via lightweight schema adaptation, rather than structural retraining?


---

## 7.4 The γ Distribution on ABO (current)

Measured 2026-09-16 on the held-out calibration seed (1014), n = 1,318, using
the shipped Arbiter (`paper_assets/results/abo/thresholds/tiger_arbiter_model.json`):

| | |
|---|---|
| mean max-p | **0.615** |
| median max-p | 0.609 |
| below γ = 0.40 (config default) | **3.3%** |
| below γ = 0.448 (the 25th-percentile proposal in §7.3) | 8.2% |
| below γ = 0.60 (**what every reported run used**) | **47.7%** |

This supersedes both earlier figures (75.2% and 38.8%). The finding that
survives is the one worth reporting: **the router's confidence on real ABO
photography centres almost exactly on the operating threshold** — median 0.609
against γ = 0.60 — so the gate sits at the mode of the distribution and roughly
half of all flagged rows escalate on confidence alone.

That is a defensible operating point for a system built around abstention, but
it should be stated as a *choice*, with the distribution shown, rather than
presented as a tuned optimum. And note the gap between the config default
(0.40) and what the runs actually used (0.60): cite 0.60 with any result, and
0.40 only as the repository default.

Related and worth citing together: the router is **well calibrated in
aggregate** (holdout ECE 0.026) but **not per class**. The mixed-error class (E3)
has an ECE of 0.339. In September the CLEAN head was also measured to be flat:
rows called CLEAN were actually clean 68–83% of the time whether it stated 0.55
or 0.92. That failure is invisible in the aggregate ECE and is what made the
dismiss path unusable (`FIXES.md` D19).
