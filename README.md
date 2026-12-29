# Cross-Modal Smart Reading Tracker

> **Real-Time Cognitive Load Localization & Adaptive LLM Scaffolding via Browser Mouse-Tracking (MoTR)**

A closed-loop, hardware-free Progressive Web App (PWA) and research pipeline that repurposes blurred-text **Mouse Tracking for Reading (MoTR)** from an offline psycholinguistic tool into a live, cognitive-adaptive reading assistant. Instead of relying on expensive eye-tracking hardware or privacy-intrusive webcams, the system tracks word-level cursor dynamics, estimates real-time cognitive load using a cross-modally validated **Logistic Regression + LightGBM** blend, diagnoses the dominant reading breakdown (*Lexical*, *Syntactic*, or *Global*), and delivers readability-guarded **Gemini 2.5 Flash** scaffolding in real time.

---

## Key Contributions & Highlights

* **Multi-Behavior Cross-Modal Validation (Provo Corpus):** Verified across **2,635 exact word-aligned tokens** that browser mouse-tracking strongly mirrors laboratory eye-tracking for early and cumulative lexical measures (Spearman $\rho = 0.731\text{–}0.802$, all $p < 10^{-300}$, **63.9%** Top-20% struggle-word overlap), while quantifying mouse inertia on backward regressions ($\rho = 0.231$, $0.36\times$ eye rate).
* **Modality-Invariant Feature Engineering & Sign-Flip Discovery:** Replaced static text-leaking features (`mean_word_len`) with **26 pure behavioral features** (log-transformed Z-scores, length-normalized reading speed in ms/char, go-past/rereading ratios, IQR, skewness, and extreme spikes). Audited all 26 features against comprehension correctness across **OneStop** and **MoTR**, identifying **11 cross-modally consistent features** and documenting the **`skip_rate` cross-modal sign flip** ($\rho = +0.0289$ in eye-tracking vs. $\rho = -0.0298$ in blurred-text mouse-tracking).
* **Comprehensive 6-Model Benchmark with Youden's $J$ Thresholding:** Resolved class-imbalance collapse across 6 model families (**Logistic Regression, Random Forest, LightGBM, XGBoost, MLP**, and **Soft-Voting Ensemble**) using leak-free 5-fold `GroupKFold` (`article_id`) and unsupervised per-modality `QuantileTransformer` alignment. Demonstrated strong **Pure-Behavior Cognitive Load Detection** (**ROC-AUC = 0.6871**, **64.53%** accuracy) alongside honest reporting of single-item MCQ error prediction limits.
* **Readability-Guarded Adaptive LLM Scaffolding ($N = 45$ Paragraphs):** Evaluated on diverse paired OneStop passages, reducing **Flesch–Kincaid Grade Level from 11.89 $\rightarrow$ 6.19** ($-5.70$ grades, Wilcoxon $p = 5.68 \times 10^{-14}$, Cohen's $d = -2.19$), outperforming both **Generic LLM prompting (11.39)** and **Human Elementary simplifications (8.91)** while hitting the $\le$ Grade 7.0 guardrail **68.89%** of the time (vs. **0.00%** for Generic LLM).
* **Live Cloud-Deployed Closed-Loop System:** FastAPI backend + responsive PWA frontend featuring a blurred spotlight UI, mobile finger-guided touch support, jitter-resistant first-pass tracking, psycholinguistic **return-sweep filtering**, cached inline hover definitions (`/define-word`), and live `textstat` readability guardrails.

---

## System Architecture

```text
[ Offline Research & Validation Pipeline ]
  OneStop Eye-Tracking (24,046 trials)  ──┐
  MoTR Mouse-Tracking  (12,177 trials)  ──┼──▶ 26 Pure Behavioral Features + Sign-Consistency Audit
  Provo Parallel Words (2,635 tokens)   ──┘           │
                                                      ▼
                                     Task-A Cognitive Load Blend (LR + LightGBM)
                                          models/struggle_lgbm.pkl
                                                      │
[ Live Closed-Loop Web Application (FastAPI + PWA) ]  ▼
  1. Browser Client (MoTR Spotlight + Return-Sweep Filter + Mobile Touch)
           │  (2s polling via POST /analyze-telemetry)
           ▼
  2. FastAPI Telemetry Engine (MoTR-Calibrated Reference Z-Scoring)
           │  (Live Cognitive Load Score + Top-3 Non-Stopword Struggle Spans)
           ▼
  3. Cognitive Taxonomy Router (Lexical / Syntactic / Global)
           │
           ├── Micro Help: Inline Hover Popover (1.1s dwell -> POST /define-word)
           └── Macro Help: Gemini 2.5 Flash + Live textstat Guardrail (POST /generate-intervention)
```

---

## Empirical Results Summary

### Table 1: Multi-Behavior Cross-Modal Alignment (Provo Eye-Tracking vs. MoTR Mouse-Tracking, $N = 2,635$ Words)

| Reading Behavior | Eye Mean $\pm$ SD | Mouse Mean $\pm$ SD | Mouse / Eye | Spearman $\rho$ | Holm-Adj. $p$ | Top-20% Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaze Duration / First-Pass RT** | $166.15 \pm 80.33\text{ ms}$ | $221.24 \pm 135.36\text{ ms}$ | $1.33\times$ | **0.8021** | $< 10^{-300}$ | **63.9%** |
| **Total Reading Duration** | $198.44 \pm 107.32\text{ ms}$ | $283.99 \pm 182.90\text{ ms}$ | $1.43\times$ | **0.7907** | $< 10^{-300}$ | **63.8%** |
| **First Fixation Duration** | $139.95 \pm 52.05\text{ ms}$ | $242.65 \pm 139.46\text{ ms}$ | $1.73\times$ | **0.7839** | $< 10^{-300}$ | **61.9%** |
| **Word Skip Rate** | $0.442 \pm 0.228$ | $0.454 \pm 0.251$ | $1.03\times$ | **0.7643** | $< 10^{-300}$ | **58.1%** |
| **Go-Past Time** | $231.35 \pm 131.48\text{ ms}$ | $285.81 \pm 265.19\text{ ms}$ | $1.24\times$ | **0.7306** | $< 10^{-300}$ | **54.9%** |
| Rereading Duration ($\text{TRT} - \text{GD}$) | $32.29 \pm 36.11\text{ ms}$ | $62.76 \pm 70.39\text{ ms}$ | $1.94\times$ | 0.4739 | $3.78 \times 10^{-147}$ | 45.0% |
| Rereading Ratio | $0.060 \pm 0.055$ | $0.101 \pm 0.085$ | $1.68\times$ | 0.3500 | $1.62 \times 10^{-76}$ | 34.3% |
| Regression-Out Rate | $0.107 \pm 0.099$ | $0.038 \pm 0.062$ | $0.36\times$ | 0.2311 | $2.75 \times 10^{-33}$ | 35.0% |

---

### Table 2: Multi-Algorithm Model Benchmark (5-Fold `GroupKFold` by `article_id`, Youden's $J$ Thresholding)

**Datasets & Class Balance:**
* **OneStop Eye-Tracking** (first-pass): $24,046$ paragraph trials (84.3% MCQ correct, **15.7% struggle**).
* **MoTR Mouse-Tracking**: $12,177$ trials — $11,286$ `attachment` (93.3% correct) & $891$ `provo` (88.6% correct) (**7.1% struggle**).

| Task / Setting | Best Model | Accuracy | Precision | Recall | F1 (Pos) | Macro-F1 | Bal. Acc | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Pure-Behavior Difficulty** (`Adv` vs `Ele`) | **Ensemble (XGB+LR+LGBM)** | **64.53%** | 64.82% | **68.89%** | **0.6679** | **0.6436** | **64.37%** | **0.6871** |
| **B1. OneStop In-Domain (MCQ Struggle)** | **Logistic Regression** | **66.37%** | **20.35%** | 36.31% | 0.2608 | **0.5216** | **54.28%** | **0.5557** |
| **B2. Zero-Shot Transfer $\rightarrow$ MoTR** | **Random Forest** | 51.30% | **7.80%** | **54.23%** | **0.1363** | 0.3986 | **52.65%** | **0.5251** |
| **B3. Heuristic Baseline on MoTR** | Rule-Based Heuristic | 78.55%\* | 6.08% | 14.02% | 0.0848 | 0.4817 | 48.75% | 0.4846 |

*\*Note: Raw accuracy on MoTR is inflated by the 92.9% majority class; the heuristic misses 86% of actual struggles (`Recall = 14.02%`).*

---

### Table 3: Expanded AI Scaffolding Benchmark ($N = 45$ Paired OneStop Paragraphs)

| Condition / Baseline | FKGL (Mean $\pm$ SD) | FRE (Mean) | Guardrail Hit ($\le 7.0$) | Semantic Sim. (MiniLM) | Mean Words |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Original (Advanced)** | $11.89 \pm 2.69$ | 50.01 | 4.44% | 1.00 | 116.40 |
| **Generic LLM Baseline** | $11.39 \pm 2.30$ | 51.08 | 0.00% | 0.83 | 82.84 |
| **Human (Elementary)** | $8.91 \pm 2.02$ | 61.88 | 20.00% | 0.94 | — |
| **Ours (Adaptive + Guardrail)** | **$6.19 \pm 1.89$** | **67.80** | **68.89%** | **0.67** | **35.71** |

* **Paired Statistical Significance (Wilcoxon Signed-Rank):**
  * Ours vs. Original Advanced: $\Delta = -5.70$ grades, $p = 5.68 \times 10^{-14}$, Cohen's $d = -2.19$
  * Ours vs. Generic LLM: $\Delta = -5.20$ grades, $p = 1.14 \times 10^{-13}$, Cohen's $d = -2.13$
  * Ours vs. Human Elementary: $\Delta = -2.72$ grades, $p = 3.64 \times 10^{-11}$, Cohen's $d = -1.29$

---

## Repository Structure

```text
CrossModal-Reading-AI/
├── backend/
│   └── app.py                        # FastAPI server (MoTR reference Z-scoring, LR+LGBM blend, Gemini routes)
├── frontend/
│   ├── index.html                    # MoTR spotlight UI, return-sweep filter, touch support, hover popover
│   └── manifest.json                 # PWA manifest
├── models/
│   └── struggle_lgbm.pkl             # Deployed Task-A Cognitive Load blend (25 pure-behavior features)
├── src/
│   ├── 01_setup_data.py              # Downloads/inspects OneStop & MoTR datasets
│   ├── 02_feature_align.py           # Vectorized Polars feature extractor (raw + log-Z + ms/char)
│   ├── 02b_feature_comprehension_corr.py # Feature-to-comprehension audit & sign-consistency filter
│   ├── 03_train_transfer.py          # 6-model benchmark, Youden thresholding, ROC plots, live model export
│   ├── 04_eval_scaffolding.py        # Checkpointed 45-paragraph Gemini scaffolding & faithfulness benchmark
│   └── 05_word_level_crossmodal.py   # Multi-behavior Provo eye-vs-mouse validation (Table 1)
├── results/
│   ├── table1_provo_motr_correlations.csv
│   ├── table2_feature_comprehension_corr.csv
│   ├── table3_model_benchmark.csv
│   ├── scaffolding_benchmark_expanded.csv
│   ├── crossmodal_word_alignment.png
│   ├── fig_feature_corr_comparison.png
│   ├── feature_importance.png
│   ├── roc_transfer.png
│   └── fig2_scaffolding_readability.png
└── README.md
```

---

## Live Noise-Filtering & Engineering Details

To handle real browser cursor telemetry cleanly without eye-tracking hardware:
* **Prefix-Only Evaluation:** Slices telemetry arrays to `[:last_read_idx]` so unread words further down the paragraph are never miscounted as skipped.
* **Return-Sweep Filter:** Suppresses false backward regressions caused by wrapping from the end of one line to the start of the next (requires dwell $\ge 120\text{ ms}$ outside a $600\text{ ms}$ grace window after a vertical line drop $\Delta y > 12\text{ px}$).
* **Jitter-Resistant First-Pass Tracking:** Keeps a word's first-pass gaze duration open until the reader fixates on a *different* word, preventing micro-movements from inflating reread counts.
* **MoTR-Calibrated Reference Z-Scoring:** Live single-paragraph inference normalizes durations against empirical Provo MoTR population priors (Table 1) rather than self-canceling within-paragraph means, preserving fast vs. slow reading sensitivity.
* **Stopword & Dwell Filtering:** Excludes high-frequency function words from the Top-3 struggle localizer and triggers cached inline definitions after a $1,100\text{ ms}$ dwell.

---

## Local Setup & Reproduction

### 1. Install Dependencies
```powershell
pip install fastapi uvicorn pydantic numpy pandas polars scipy scikit-learn lightgbm xgboost imbalanced-learn textstat sentence-transformers matplotlib google-genai pymovements
```

### 2. Run the Research & Training Pipeline
```powershell
python src/02_feature_align.py
python src/05_word_level_crossmodal.py
python src/02b_feature_comprehension_corr.py
python src/03_train_transfer.py
```

*(Optional)* Re-run or resume the checkpointed Gemini scaffolding benchmark:
```powershell
$env:GEMINI_API_KEY="your_gemini_api_key"
python src/04_eval_scaffolding.py
```

### 3. Launch the Live Web App Locally
```powershell
$env:GEMINI_API_KEY="your_gemini_api_key"
python -m uvicorn backend.app:app --reload
```
Open **`http://127.0.0.1:8000`** in your browser (`Ctrl + Shift + R` for a hard refresh).

---

## Key Limitations & Future Work

* **Single-Item MCQ Ceiling:** Global comprehension error prediction remains bounded ($\text{AUC} \approx 0.56$ in-domain; $0.53$ zero-shot) due to guessing, prior knowledge, and severe class imbalance—highlighting the distinction between *localizing cognitive effort* ($\text{AUC} = 0.687$) and *predicting individual quiz answers*.
* **Conciseness vs. Semantic Overlap Tradeoff:** Ultra-short adaptive outputs (`35.7` words mean) maximize readability (FKGL `6.19`) but intentionally omit secondary details compared to full rewrites (`0.67` vs. `0.83` MiniLM similarity).
* **Next Steps:** Conduct a controlled multi-session human user study with pre/post comprehension tests and formally validate mobile finger-guided touch trajectories against eye-tracking baselines.

---

## Datasets & Core References

* **OneStop Eye Movements:** Y. Berzak et al., *"OneStop: A 360-Participant English Eye Tracking Dataset with Different Reading Regimes,"* 2025.
* **MoTR:** E. G. Wilcox, C. Ding, M. Sachan, and L. A. Jäger, *"Mouse Tracking for Reading (MoTR): A New Naturalistic Incremental Processing Measurement Tool,"* *Journal of Memory and Language*, 2024.
* **Provo Corpus:** S. G. Luke and K. Christianson, *"The Provo Corpus: A Large Eye-Tracking Corpus with Predictability Norms,"* *Behavior Research Methods*, 2018.
* **Readability vs. Information Preservation:** L. Wredendal, *"Text Simplification with Large Language Models: Evaluating Readability and Information Preservation for WCAG Compliance,"* 2026.