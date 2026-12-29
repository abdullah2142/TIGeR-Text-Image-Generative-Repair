# TIGeR: Reviewer Defense & Rebuttal Guide

This document anticipates the most common and aggressive critiques from peer reviewers (e.g., at KDD, CVPR, ECCV) and provides scientifically sound, defensible rebuttals based on your experimental data.

---

### Attack 1: "Why not just use a massive, end-to-end Multimodal LLM (like GPT-4V or Gemini 1.5 Pro) to fix the whole catalog? Why build a complex 5-stage pipeline?"

**The Rebuttal (Reliability first, cost second):**
The durable argument here is reliability, not cost — cost arguments age badly as API prices fall and rate limits loosen, but the reliability gap does not (E4).
1. **VLM judges are not a trustworthy sole arbiter of correctness.** MLLM-as-a-Judge (Chen et al., ICML 2024) documents that VLM judges diverge from human judgment on absolute scoring and exhibit position bias, egocentric bias, length bias, and hallucination — *including in GPT-4V*. Using one VLM as the entire detect-diagnose-repair-verify pipeline means every one of those failure modes is unguarded; TIGeR's five-stage structure means no single model's blind spot is the last word on a repair.
2. **Cost is real, but secondary.** An API-based VLM charges for every product on every audit. TIGeR runs on a single consumer-grade GPU (T4) with **$0 API cost**. That is worth stating, but it is not the reason to prefer this architecture over a strong future VLM. *(Do not quote the old "6,000 products/hour, 80x speedup": the timing is from an early run and the human speed was an uncited estimate.)*
3. **Targeted compute:** TIGeR uses cheap, fast models (CLIP) for the Sieve to instantly ignore the 70% of clean data, saving heavier compute (SDXL-Turbo, SigLIP) *only* for products that actually need it — an intelligent triage system, not a brute-force model.

---

### Attack 2: "Generative AI (SDXL) is prone to hallucinations. How can you safely use it to repair a factual database? Doesn't this corrupt the catalog further?"

**The Rebuttal (The Cascading Safety Net):**
We agree that generative models hallucinate, which is exactly why TIGeR **does not blindly trust them.** 
The generative fallback is strictly protected by a "cascading safety net":
1. **The Gamma Gate:** The Arbiter evaluates the confidence of the required repair. If confidence falls below the configured threshold γ, it is instantly escalated to a human. *(The specific share of rows this affects depends on γ and the domain's confidence distribution — see `code_fixes/FIXES.md` A3 — and is not a fixed "bottom 25%".)*
2. **The Independent Verifier:** Even if SDXL generates an image, it is not immediately committed to the database. An independent verifier (SigLIP) audits the generated image against the original text constraints. If SDXL hallucinated (e.g., generated a blue shirt when the text demanded red), SigLIP vetoes the repair and escalates it. 
Our ablation study quantifies this. On ABO the full system escalates **1,136** of 1,381 flagged rows rather than forcing repairs on them, against 923 with the γ-gate disabled. The gate cuts the clean rows changed by mistake from **36 to 13** of 377 (p = 0.001). Claim that, and not more: the gate does not reliably make the written values better. Image accuracy rises with the gate on the report split (0.478 → 0.531) but falls on the calibration split (0.395 → 0.353).

The verifier is what improves image quality. The 102 extra image repairs written without it are correct **32.4%** of the time, against **53.1%** with it (Fisher's exact test, p = 0.004).

The generator itself was never called in any reported run, because retrieval always found a same-category image. Say so if asked: these numbers describe retrieved images, not generated ones.

*Two corrections a reviewer may catch first.* The ablation row historically labelled "VLM Judge" ablates the **SigLIP encoder cross-check**, not a VLM — no VLM was involved in any reported number (`FIXES.md` E13). And the independent verifier's image-side check was, until recently, structurally incapable of rejecting anything: it asked whether the proposed image beat the old one on caption similarity, which is the criterion the candidate was *selected* to maximise, and it approved **304 of 304** swaps. It now requires the second encoder to also prefer the chosen image over the runner-up, and rejects **127 of 247** in the 2026-12-25 run (`FIXES.md` D17). The safety net is real, but it was only made real by measuring it.

---

### Attack 3: "A 52.5% accuracy for text repairs (V2T) seems low. Is this system actually effective?"

**The Rebuttal (Compare on the Same Rows):**
Concede the number first: about half of the committed values are wrong, and perfect accuracy is not the claim. The claims are that TIGeR is more accurate than the alternatives when each makes the same number of changes, and that it leaves correct records alone. All figures are from the 2026-12-25 ABO run, seed 7 (`paper_assets/results/abo/`, `paper_assets/results/repair_comparison/`).
1. **Against other repair methods.** Every method gets the same 1,381 flagged rows and is judged on its 99 most confident colour changes, the number TIGeR makes. TIGeR is right **0.525** of the time, against 0.372 for LLaVA-1.5-7B, 0.351 for a trained classifier and 0.341 for the zero-shot probe. The lead over LLaVA is only just significant, so do not overstate it. TIGeR changes the text of 2.9% of the flagged clean records; the others change 62.6–96.8%.
2. **Against random routing.** With the gate off for both, the learned router puts **83.8%** of its repairs on the side that was wrong, against **58.4%** for random routing over three seeds (p < 0.001). Its colours are right 0.456 of the time (62/136) against 0.349 (51/146), but that difference is not significant. *Do not say random routing scores 0%.* Earlier versions of this document did (0/3). That router ran behind the 0.60 gate, which stops about 95% of random draws, so the test measured the gate and not the router.
3. **Where the errors come from.** Of the 99 colours written, 42 are right, 38 are wrong and 19 cannot be scored because the listing had no colour before the error was injected. On rows whose colour really was corrupted, accuracy is **77.8%** (42/54). The other 26 patches changed a colour that was already right: 13 on image-swapped rows, 11 on clean rows and 2 on rows with other faults. A perfect router would raise colour accuracy to 0.712 (74/104), so choosing the right rows matters more here than reading the colour.
4. **Escalation and repair error are not the same population.** The 52.5% covers only colours TIGeR **committed**. The **1,136** escalated rows are not in that denominator. The 38 wrong colours are real errors written into the corrected dataset, not cases that were safely escalated.
5. **Disagreement between the two colour estimators is caught.** In 49 rows the pixel estimator and the probe both gave a colour and disagreed; all 49 were escalated and none was written. Accuracy is 54.4% (31/57) where they agreed and 47.8% (11/23) where the pixel estimator declined and the probe decided alone. These groups are too small to show that agreement helps, so present this as a safety rule, not as a proven accuracy gain.

---

### Attack 4: "You only tested on synthetic noise injected into the catalog. How do we know this works on actual, organic real-world noise?"

**The Rebuttal (Representative Noise Modeling):**
While the noise was synthetically injected, the *distribution* of that noise was explicitly modeled on organic e-commerce failure modes.
We injected 30% corruption, heavily weighted toward the most common human data-entry errors: complete image swaps (10%) and color attribute flips (6%). Subtler edge cases like missing images were weighted lower (1%), reflecting the fact that modern SQL databases usually enforce non-null constraints on image fields. By testing on a dataset with realistic, high-entropy corruption, we ensure the Sieve faces a statistically representative "haystack."

---

### Attack 5: "Your system requires a predefined schema (schema.yaml). Doesn't this limit its usefulness for open-world data?"

**The Rebuttal (Concede the Schema, Be Exact About the Setup Cost):**
Yes, it needs a schema, and the paper lists this as an assumption. TIGeR is built for catalogues that already have fixed fields and allowed values, such as SQL tables or structured product listings. It cannot discover new attributes (`honest_limitations.md` §1).

What moving to a new domain takes, as measured on Amazon Berkeley Objects (ABO):
1. **What stayed the same.** The five stages, their code, the frozen CLIP and SigLIP encoders, and γ = 0.60, which was not re-tuned.
2. **What changed in the schema.** The first schema covered four fashion categories. Fifteen furniture, home décor and accessory categories and ten materials (such as wood, metal and stone) were added, and colour was made required only for the fashion categories. This was done before either reported run, so the synthetic catalogue and ABO use the same schema. For ABO, sellers' free-text colours and materials were also mapped to the allowed values.
3. **What was fitted again.** The thresholds, the probe statistics, the noise floor ε and the Arbiter were all refitted on ABO's own calibration split (4,976 products). The Arbiter needs records with known faults, which come from injected errors, so no hand-labelled faults are needed. A reasonably clean calibration sample is.
4. **What the results show.** After this setup, detection F1 is 0.689 on ABO, against 0.798 on the synthetic catalogue. The method can be fitted to a new domain. This does **not** show that one fitted model works on both.

*Do not say that a new domain needs "only a 3-line configuration change" or "no retraining".* Earlier versions of this document did. The three lines were only the colour rule; the Arbiter was retrained and the thresholds were refitted. Do not cite electronics either: the reported ABO run covers furniture, home décor and accessories.

---

### Attack 6: "Why didn't you use [New SOTA Model] instead of CLIP and SigLIP? The vision-language landscape moves too fast for these to be relevant."

**The Rebuttal (Model-Agnostic Architecture — and yes, we know CLIP is the weak link):**
The primary contribution of TIGeR is not establishing the absolute performance ceiling of specific foundational models, but rather introducing a **novel system architecture** (Detect $\rightarrow$ Diagnose $\rightarrow$ Route $\rightarrow$ Repair $\rightarrow$ Verify).
This question has a sharper form worth answering directly: ARO (Yuksekgonul et al., ICLR 2023) measures CLIP at just **62%** on attribute-binding tasks — barely above the 50% chance floor — against BLIP at 88% and XVLM at 87%. TIGeR's per-field contrastive probes are exactly an attribute-binding task, so this is not a hypothetical concern; it plausibly sets the ceiling on the probe path today (see `code_fixes/FIXES.md` B7, and B0's estimator-attribution instrumentation, which decomposes exactly how much of the pipeline's error is attributable to this encoder choice versus the pixel-colour path). We do not treat this as disqualifying: `encoders.py` abstracts the embedding logic so CLIP is a swappable component, not an architectural commitment, and `compare_encoders` already supports substituting BLIP/XVLM or applying a post-hoc linear correction (Koishigarina et al., ICLR 2026) with no retraining. Separately, for the Independent Verifier stage specifically, we evaluated both Gemini (API-based) and SigLIP (local), selecting SigLIP for speed, no rate limits, and comparable empirical safety performance (see `project_chronicle.md`). Upgrading the probe encoder in the future plugs into the same framework and would only raise TIGeR's baseline performance, not require re-architecting it.

---

### Attack 7: "Your generative fallback (SDXL-Turbo) generates images purely from text. Why not use ControlNet or IP-Adapter to preserve the structure of the original image?"

**The Rebuttal (Fallback Semantics):**
The generative fallback is strictly invoked by the Arbiter when an image is either **missing entirely** or **fatally corrupted** (e.g., the text describes a shoe, but the image is a polo shirt). 
If the image is completely missing or belongs to a contradictory category, there is no valid structural information to preserve via a ControlNet. When valid structural information *does* exist (e.g., the category is correct but the color is wrong), TIGeR actively avoids generation. Instead, it prioritizes text-patching (V2T) or k-NN retrieval from the existing catalog (T2V) to guarantee fidelity. Generation is explicitly relegated to a last resort precisely to avoid hallucinating structures unnecessarily.

---

### Attack 8: "You used a simplistic Logistic Regression model for the Arbiter. Why not a more sophisticated Neural Network?"

**The Rebuttal (Interpretability and Probability Calibration):**
The Arbiter's job is not feature extraction (the CLIP models handle that). Its job is low-dimensional routing based on a compact, hand-engineered evidence vector — 14 features in total (`tiger/arbiter.py::FEATURES`: Eq. 18/19 signals, swap margins, pixel-agreement, per-field probe z-scores, and two text-only flags), not raw high-dimensional embeddings.
For an input space this low-dimensional and this structured, a deep neural network is highly prone to overfitting and, more importantly, suffers from **uncalibrated overconfidence** on out-of-distribution data. Logistic Regression was specifically chosen because it provides well-calibrated, monotonic probability distributions (`predict_proba`), which are mathematically required for our $\gamma$-gate (Eq. 22) to function reliably. Furthermore, the linear weights provide exact interpretability as to *why* a specific repair path was chosen, a critical requirement for enterprise data systems.

**Calibration is measured, not assumed.** The obvious objection to the paragraph above is that the router is trained with `class_weight="balanced"`, and reweighting the training objective is a standard way to *lose* calibration. On the held-out calibration seed of the ABO run (n = 1,318 rows; trained on seven seeds, evaluated on an eighth), expected calibration error is **0.026**, and at the $\gamma = 0.60$ decision boundary itself the router is under-confident by **0.040** — it slightly over-escalates rather than over-commits, which is the safe direction for a gate whose purpose is abstention. Every run now writes this number into the model file (`calibration_holdout` in `tiger_arbiter_model.json`) alongside the reliability curve, so the claim is re-checked rather than restated; the ABO figures are committed in `paper_assets/results/abo/thresholds/tiger_arbiter_model.json` (`training_meta.calibration_holdout`).

Removing the class weighting was tested on the September model (2026-09-13, n = 1,653; not repeated since). It raises aggregate holdout accuracy (0.636 → 0.724) and leaves ECE essentially unchanged (0.026 → 0.025), so it is not a calibration trade at all — but it collapses E3 recall from **0.691 to 0.064**, predicting the mixed-error class 11 times where it occurs 94 times. The balancing is buying minority-class recall, not calibration, and the aggregate accuracy it costs is the price of not discarding the class the two-pass repair path exists to serve.

**And aggregate calibration is not sufficient — state this before a reviewer does.** The overall ECE is 0.026, but the mixed-error class (E3) has an ECE of **0.339**: the router states 0.60 on average for these rows and is right 26.4% of the time. The **CLEAN head was also flat** when it was measured in September: rows the router called CLEAN were actually clean 68–83% of the time whether it stated 0.55 or 0.92. A decision keyed to one class needs that class measured, and the aggregate hides it. That per-class failure is precisely why the dismiss path was measured at 39% precision and subsequently **disabled** (`FIXES.md` D19), and the calibration report now emits per-class figures so it cannot recur silently.

---

### Attack 9: "E-commerce datasets suffer from massive class imbalance (e.g., 80% shirts, 1% hats). How does TIGeR prevent minority classes from being swallowed or misrouted?"

**The Rebuttal (Constrained Search and Dynamic Thresholding):**
TIGeR mitigates class imbalance structurally at two different stages:
1. **Dynamic Sieve Thresholds:** The anomaly detection thresholds are not hardcoded; they are statistically derived from the baseline similarity distribution of the ingested data during the calibration phase. This ensures that minority classes with naturally lower cross-modal alignment do not trigger false positives.
2. **Schema-Constrained Retrieval:** During T2V (Text-to-Vision) repairs, the Candidate Pool is strictly constrained to $k$-Nearest Neighbors of the *same product category*. A corrupted hat can only ever retrieve candidate images from the "hat" subset of the database, completely immunizing the repair stage against majority-class dominance.
