# TIGeR — Text-Image Generative Repair

A multimodal catalogue data-cleaning pipeline that detects and repairs
image↔text mismatches in product records (wrong image, wrong colour, missing
modality, mixed errors). Built as a five-module detect → diagnose → route →
repair → accept loop:

```
Sieve → Analyzer → Arbiter → Solver → Verify
                     ▲                    │
                     └──── re-route ◄──────┘   (rejected repairs escalate)
```

This repository is the `tiger/` reference implementation. It grew out of a
critical review of an earlier script-based MVP (since deleted; `tiger/` is the
only active codebase); the fixes and the paper-alignment work are tracked
checkpoint-by-checkpoint in
[`ROADMAP_PROGRESS.md`](paper_assets/ROADMAP_PROGRESS.md).

## Architecture

```mermaid
flowchart TD
    %% Styling
    classDef input fill:#f9f9f9,stroke:#333,stroke-width:2px,stroke-dasharray: 5 5,color:#000
    classDef phase fill:#e1f5fe,stroke:#03a9f4,stroke-width:2px,color:#000
    classDef gate fill:#fff3e0,stroke:#ff9800,stroke-width:2px,color:#000
    classDef action fill:#e8f5e9,stroke:#4caf50,stroke-width:2px,color:#000
    classDef fallback fill:#fce4ec,stroke:#e91e63,stroke-width:2px,color:#000
    classDef human fill:#ffebee,stroke:#f44336,stroke-width:2px,color:#000

    %% Main Input
    RawDB[("Raw Catalogue (Images & Text)")]:::input

    %% Phase 1
    subgraph Phase1 ["Phase 1: The Sieve (Detection)"]
        Enc["Multimodal Encoder (CLIP / SigLIP)"]
        QGate{"Confidence Quantile Gate"}:::gate
    end

    %% Phase 2
    subgraph Phase2 ["Phase 2: The Analyzer (Evidence Gathering)"]
        LOO["Leave-One-Out (LOO) Text Embeddings"]
        KNN["K-NN Visual Search (Find Candidate Images)"]
        Evid["Compile Evidence: Suspect Fields & Donors"]
    end

    %% Phase 3
    subgraph Phase3 ["Phase 3: The Arbiter (Routing)"]
        LogReg["Logistic Regression Router"]
        GammaGate{"Gamma Gate (Confidence > gamma?)"}:::gate
        RouteSplit{"Route Decision"}:::gate
    end

    %% Phase 4
    subgraph Phase4 ["Phase 4: The Solver (Repair Execution)"]
        V2T["V2T Repair (Patch Text)"]:::action
        PoolCheck{"Candidate Available?"}:::gate
        T2V["T2V Repair (Swap Catalogue Image)"]:::action
        GenFallback["Generative Fallback (SDXL-Turbo)"]:::fallback
    end

    %% Phase 5
    subgraph Phase5 ["Phase 5: Independent Verifier"]
        Judge{"VLM / SigLIP Judge (Final Validation)"}:::gate
    end

    %% External Outcomes
    CleanData[("Clean Catalogue")]:::input
    Esc1["Escalate to Human"]:::human
    Esc2["Escalate to Human"]:::human
    Commit[("Repaired Catalogue")]:::action

    %% Graph Connections
    RawDB --> Enc
    Enc -- "Cross-Modal Similarity" --> QGate
    
    QGate -- "High Confidence (Clean)" --> CleanData
    QGate -- "Low Confidence (Flagged Anomaly)" --> LOO
    QGate -- "Low Confidence (Flagged Anomaly)" --> KNN

    LOO --> Evid
    KNN --> Evid
    
    Evid --> LogReg
    LogReg --> GammaGate

    GammaGate -- "Low Confidence" --> Esc1
    GammaGate -- "High Confidence" --> RouteSplit

    RouteSplit -- "V2T Route" --> V2T
    RouteSplit -- "T2V Route" --> PoolCheck
    
    PoolCheck -- "Yes" --> T2V
    PoolCheck -- "No" --> GenFallback

    V2T --> Judge
    T2V --> Judge
    GenFallback --> Judge

    Judge -- "YES (Approved)" --> Commit
    Judge -- "NO (Vetoed)" --> Esc2
```

`gamma` is 0.40 in `configs/tiger.yaml`; the reported runs use 0.60 (recorded in
each `run_manifest.json`).

> The legacy `scripts/*.py` MVP has been deleted. Everything current
> lives under `tiger/` and is driven by `python -m tiger.cli`.

## Modules

| Module | File | Responsibility |
| --- | --- | --- |
| Sieve | `tiger/sieve.py` | detection signals + contamination-robust locked thresholds; per-field contrastive probes |
| Analyzer | `tiger/analyzer.py` | evidence only — Eq. 18 leave-one-out attribution, Eq. 19 kNN, z-scored swap margin, pixel colour |
| Arbiter | `tiger/arbiter.py` | calibrated p(E1..E4), γ confidence gate, direction + tier routing, T→V policy gate |
| Solver | `tiger/solver.py` | structure-safe patch construction, cost-minimal V2T patch, F14-safe T2V candidate pool |
| Verify | `tiger/verify.py` | per-repair acceptance gates Eq. 27–29 with a measured ε; rollback hook |
| — | `tiger/repair.py` | the closed loop: apply → verify → accept/reject → re-diagnose (2-pass cap); a write is kept only if the row ends as "repaired" |
| — | `tiger/schema.py` | attribute domains Ω_j and constraint set C |
| — | `tiger/fusion.py` | per-signal precision-floor calibration + quarantine |
| — | `tiger/encoders.py` | CLIP wrapper with content-hash embedding cache |
| — | `tiger/data/` | seeded synthetic catalogue + self-verifying error injection |
| — | `tiger/eval/` | detection metrics, product-level bootstrap CIs, baselines/ablations |

## Install

```bash
python -m venv .venv && . .venv/bin/activate      # or: uv venv .venv
pip install -e ".[dev,vlm]"    # dev = torch/transformers; vlm = google-generativeai
# unit tests only, no heavy deps:
pip install -e ".[test]"
```

**Kaggle Workflow:** `tiger_corrected_run.ipynb` (synthetic catalogue) and
`tiger_abo_corrected_run.ipynb` (ABO cross-domain) run this pipeline end to
end on Kaggle's free GPUs (T4x2/P100), bypassing local hardware limits.
(`tiger.ipynb`/`tiger_abo.ipynb` are earlier, superseded versions of the same
notebooks — there is no `kaggle_workflow.ipynb`.)

CPU torch is sufficient. The first CLIP-using command downloads
`openai/clip-vit-base-patch32` (~600 MB).

## End-to-end pipeline

```bash
python -m tiger.cli synthgen           # build the seeded sample catalogue (data/sample/)
python -m tiger.cli calibrate          # lock thresholds + LOO + epsilon on the CLEAN calibration split
python -m tiger.cli train-arbiter      # fit p(E1..E4) on separately-seeded calibration-split noise
python -m tiger.cli calibrate-fusion   # tune per-signal margins to a precision floor

python -m tiger.cli noise --seed 7     # inject errors into the report split
python -m tiger.cli detect --seed 7    # sieve with locked thresholds
python -m tiger.cli analyze --seed 7   # Eq. 18/19 evidence for flagged rows
python -m tiger.cli route  --seed 7    # Arbiter routing plan
python -m tiger.cli repair --seed 7 --independent # full closed-loop repair + SigLIP independent cross-check
# --vlm-judge (Gemini) is also available and was evaluated, but SigLIP is the
# reported verifier -- faster, no rate limits, comparable safety performance.

python -m tiger.cli sweep              # 5-seed detection metrics with product-level CIs
python -m tiger.cli ablate             # baselines + ablations table
python -m tiger.cli ablate-repair --independent       # repair ablation, on every row
python -m tiger.cli routing-experiments --independent # perfect / random router, gamma sweep
```

Locked calibration artefacts live in `data/thresholds/`; run outputs in
`data/outputs/`. All calibration is done on the CALIBRATION product split and
locked; the REPORT split is never used to fit anything.

## Results

All numbers below come from the committed run outputs in
[`paper_assets/results/`](paper_assets/results/). Intervals are 95%
product-level bootstrap intervals.

### Detection (5 report seeds)

| corpus | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Synthetic catalogue | 0.738 | 0.869 | 0.798 [0.771, 0.826] |
| ABO (real photography) | 0.719 | 0.661 | 0.689 [0.678, 0.699] |

The weakest cases on ABO are attribute deletion (recall 0.065), material change
(0.422) and same-category image swaps (0.430).

### Benchmark comparison (ABO detection)

Every method flags the same share of rows as TIGeR (27.2%). Missing images are
flagged for every method. The last column drops 1,939 report products whose
photo is near-identical (cosine >= 0.97) to a calibration photo.

| method | Precision | Recall | F1, all rows | F1, no near-duplicates |
| --- | --- | --- | --- | --- |
| *Training-free* | | | | |
| CLIP similarity | 0.625 | 0.574 | 0.599 | 0.605 |
| Deep k-NN | 0.629 | 0.578 | 0.603 | 0.594 |
| Discrepancy | 0.528 | 0.485 | 0.506 | 0.500 |
| LEMoN, default settings | 0.647 | 0.595 | 0.620 | 0.623 |
| *Outlier detection on the Sieve's signals* | | | | |
| LOF | 0.638 | 0.586 | 0.611 | 0.606 |
| Isolation Forest | 0.674 | 0.620 | 0.646 | 0.643 |
| *Tuned on labelled errors* | | | | |
| LEMoN, tuned | 0.699 | 0.643 | 0.670 | 0.669 |
| **TIGeR Sieve** | **0.719** | **0.661** | **0.689** | **0.678** |
| *Trained on injected errors* | | | | |
| Logistic regression, CLIP features | 0.742 | 0.682 | 0.711 | 0.697 |
| Gradient boosting, CLIP features | 0.752 | 0.691 | 0.720 | 0.697 |
| Gradient boosting, Sieve signals | 0.750 | 0.689 | 0.718 | 0.718 |
| MLP, CLIP features | 0.765 | 0.703 | 0.732 | 0.716 |
| *Trained on catalogue labels* | | | | |
| Attribute classifiers (Cleanlab-style) | 0.795 | 0.730 | 0.761 | 0.746 |

On a 2,000-row sample of one seed, LLaVA-1.5-7B reaches F1 0.614 at the same
flag rate, against 0.711 for TIGeR on the same rows.

**Reading it.** TIGeR beats every method that uses no labelled errors. Methods
trained on labelled data from the catalogue find more errors. Against tuned
LEMoN the lead is not significant once near-duplicates are removed. LEMoN is
implemented from its published equations, not the authors' code. This compares
detection only; repair is compared below. Protocol and files:
[`baselines/README.md`](paper_assets/results/baselines/README.md)
(`tiger_baselines.ipynb`).

### Repair (ABO, seed 7)

From the 2026-12-25 run, on all 4,977 report records. The Sieve flags 1,381 of
them (377 are clean): 195 are repaired, 1,136 go to a person, and 50 have no
image. Accuracy counts committed repairs only.

| Configuration | Repaired | On the right side | Clean records changed | Colour accuracy | Image accuracy |
| --- | --- | --- | --- | --- | --- |
| **Full system** (gate at 0.60) | 195 | 86.7% | 13 | 0.525 (42/80) | 0.531 (51/96) |
| No SigLIP check | 297 | – | – | – | 0.424 (84/198) |
| Learned router, no gate | 408 | 83.8% | 36 | 0.456 (62/136) | 0.478 (120/251) |
| Random router, no gate (3 seeds) | 285 | 58.4% | 52 | 0.349 (51/146) | 0.430 (300/697) |
| Perfect router, no gate | 389 | 100% | 0 | 0.712 (74/104) | 0.521 (135/259) |

"On the right side" means the repair changed the side (text or image) that was
actually wrong. The full system writes 99 colours; 19 are not scored because the
listing had no colour before the error was injected. A dash means the run did
not record that value. For the random router, repaired and clean are averages
over the seeds and the rest is pooled.

- **SigLIP check.** The 102 extra image repairs written without it are correct
  32.4% of the time, against 53.1% with it (Fisher's exact test, p = 0.004).
- **Routing.** The learned router clearly beats random at choosing the side
  (p < 0.001). Perfect routing would fix many colours but barely helps images,
  where the choice of replacement is the limit.
- **Gate.** It cuts changed clean records from 36 to 13 (p = 0.001). It does not
  reliably make the written values better: image accuracy rises with the gate on
  the report split but falls on the calibration split (0.353 at 0.60).

Files: [`abo/`](paper_assets/results/abo/), including the gate sweep in
`routing_experiments.csv`.

### Comparison with other repair methods (ABO colours, seed 7)

Every method gets the same 1,381 flagged records. TIGeR makes 99 colour changes,
so each other method is judged on its 99 most confident ones.

| Method | Precision, 99 changes | Precision, 54 changes, no near-duplicates | Clean records whose text was changed |
| --- | --- | --- | --- |
| Zero-shot probe | 0.341 | 0.348 | 96.8% |
| Classifier, argmax | 0.351 | 0.425 | 78.8% |
| Classifier, confident learning | 0.337 | 0.404 | 62.6% |
| LLaVA-1.5-7B | 0.372 | 0.383 | 93.4% |
| **TIGeR** | **0.525** | **0.651** | **2.9%** |

The lead over LLaVA at 99 changes is only just significant. Details:
[`repair_comparison/README.md`](paper_assets/results/repair_comparison/README.md).

## Honest caveats

- **CLIP-based verification is not correctness (F7).** Verify's Eq. 27-29 gates
  confirm that similarity improved; they cannot catch a wrong-direction repair
  that also improves it. `--independent` (SigLIP) or `--vlm-judge` (Gemini)
  adds a second check, which catches many but not all of these.
- **Material changes are hard to detect.** Recall is 0.200 on synthetic
  silhouettes, where material is not visible, and 0.422 on ABO.
- **Same-category image swaps are the weakest case on real photos** (recall 0.430).
- **Repair accuracy is modest** (see the table above).
