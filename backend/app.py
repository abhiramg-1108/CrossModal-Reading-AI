import os
import re
import pickle
from typing import List, Optional
import numpy as np
import textstat
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai

app = FastAPI(title="Cross-Modal Smart Reading Tracker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STOPWORDS = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
    "his", "from", "they", "say", "her", "she", "will", "one", "all", "would",
    "there", "their", "what", "out", "about", "who", "get", "which", "when",
    "make", "can", "like", "time", "just", "him", "know", "take", "into",
    "year", "your", "good", "some", "could", "them", "see", "other", "than",
    "then", "now", "look", "only", "come", "its", "over", "think", "also",
    "back", "after", "use", "two", "how", "our", "work", "first", "well",
    "way", "even", "new", "want", "because", "any", "these", "give", "day",
    "most", "are", "was", "were", "been", "being", "such", "each", "more",
    "through", "during", "while", "without", "between", "under", "across"
}

# Empirical Provo MoTR word-level reference priors (Table 1) for single-paragraph Z-scoring
MOTR_PRIORS = {
    "gaze_lin": (221.24, 135.35),
    "gopast_lin": (285.81, 265.19),
    "total_lin": (283.99, 182.90),
    "gaze_log": (5.245, 0.564),
    "gopast_log": (5.348, 0.788),
    "total_log": (5.479, 0.589),
    "gaze_char_log": (3.670, 0.600),
    "total_char_log": (3.900, 0.620),
}

# 1. Load Gemini Client
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# 2. Load Trained Cognitive Load Blend (saved by 03_train_transfer.py / 03b_tune_best_model.py)
MODEL_PATH = os.path.join("models", "struggle_lgbm.pkl")
MODEL_BUNDLE = None

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        MODEL_BUNDLE = pickle.load(f)
    if "motr_priors" in MODEL_BUNDLE:
        MOTR_PRIORS.update(MODEL_BUNDLE["motr_priors"])
    m_type = MODEL_BUNDLE.get("model_type", "legacy_lgbm")
    w_lr_loaded = MODEL_BUNDLE.get("blend_weight_lr", 0.5)
    print(f"Loaded {m_type} ({len(MODEL_BUNDLE.get('features', []))} features, w_LR={w_lr_loaded}) from {MODEL_PATH}")
else:
    print(f"WARNING: {MODEL_PATH} not found — using live fallback.")


# ------------------------------------------------------------------
# Pydantic Schemas
# ------------------------------------------------------------------
class WordTelemetry(BaseModel):
    word: str
    word_idx: int
    gaze_dur: float      # First-pass duration (ms)
    go_past: float       # Go-past time (ms)
    total_dur: float     # Total dwell time (ms)
    fp_fix: int          # 1 if fixated, 0 if skipped
    fp_reg: int          # 1 if regression out, 0 otherwise


class TelemetryRequest(BaseModel):
    words: List[WordTelemetry]


class InterventionRequest(BaseModel):
    paragraph_text: str
    struggle_type: str
    struggle_words: List[str]
    arm: Optional[str] = None


class WordDefineRequest(BaseModel):
    word: str
    paragraph_text: str


# ------------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------------
def ref_z(arr: np.ndarray, mask: np.ndarray, mu: float, sd: float, use_log: bool = False) -> np.ndarray:
    """Reference Z-score against empirical MoTR population priors (preserves fast vs slow reading)."""
    z = np.zeros_like(arr, dtype=float)
    vals = np.log1p(np.clip(arr[mask], 0.0, None)) if use_log else arr[mask]
    z[mask] = (vals - mu) / max(sd, 1e-6)
    return z


def safe_skew(vals: np.ndarray) -> float:
    """Dependency-free sample skewness."""
    if len(vals) < 3:
        return 0.0
    sd = float(vals.std())
    if sd <= 1e-6:
        return 0.0
    return float(np.mean(((vals - vals.mean()) / sd) ** 3))


# ------------------------------------------------------------------
# Route 0: Serve the Live Frontend Directly
# ------------------------------------------------------------------
@app.get("/")
async def serve_frontend():
    frontend_path = os.path.join("frontend", "index.html")
    if os.path.exists(frontend_path):
        return FileResponse(frontend_path)
    return {"status": "Backend running. Create frontend/index.html to launch the live UI."}


@app.get("/manifest.json")
async def serve_manifest():
    return FileResponse(os.path.join("frontend", "manifest.json"))


# ------------------------------------------------------------------
# Route 1: Live Word-Level Telemetry -> Cognitive Load + Taxonomy + Spans
# ------------------------------------------------------------------
@app.post("/analyze-telemetry")
async def analyze_telemetry(req: TelemetryRequest):
    if not req.words:
        return {
            "struggle_prob": 0.0,
            "struggle_type": "none",
            "recommended_arm": "none",
            "top_struggle_words": [],
            "metrics": {},
        }

    word_lens = np.array([max(1, len(re.sub(r"[^A-Za-z]", "", w.word))) for w in req.words], dtype=float)
    gaze = np.clip(np.array([w.gaze_dur for w in req.words], dtype=float), 0.0, None)
    gopast = np.clip(np.array([w.go_past for w in req.words], dtype=float), 0.0, None)
    total = np.clip(np.array([w.total_dur for w in req.words], dtype=float), 0.0, None)
    fp_fix = np.array([w.fp_fix for w in req.words], dtype=float)
    fp_reg = np.array([w.fp_reg for w in req.words], dtype=float)

    fix_mask = gaze > 0
    if fix_mask.sum() < 3:
        return {
            "struggle_prob": 0.0,
            "struggle_type": "calibrating",
            "recommended_arm": "none",
            "top_struggle_words": [],
            "metrics": {"fixated_words": int(fix_mask.sum())},
        }

    # Evaluate only up to the furthest word read so far
    last_read_idx = int(np.where(fix_mask)[0].max()) + 1
    word_lens = word_lens[:last_read_idx]
    gaze = gaze[:last_read_idx]
    gopast = gopast[:last_read_idx]
    total = total[:last_read_idx]
    fp_fix = fp_fix[:last_read_idx]
    fp_reg = fp_reg[:last_read_idx]
    fix_mask = gaze > 0

    gaze_per_char = gaze / word_lens
    total_per_char = total / word_lens

    # MoTR-calibrated Z-scores (raw + log1p)
    gaze_z = ref_z(gaze, fix_mask, *MOTR_PRIORS["gaze_lin"], use_log=False)
    gopast_z = ref_z(gopast, fix_mask, *MOTR_PRIORS["gopast_lin"], use_log=False)
    total_z = ref_z(total, fix_mask, *MOTR_PRIORS["total_lin"], use_log=False)

    gaze_logz = ref_z(gaze, fix_mask, *MOTR_PRIORS["gaze_log"], use_log=True)
    gopast_logz = ref_z(gopast, fix_mask, *MOTR_PRIORS["gopast_log"], use_log=True)
    total_logz = ref_z(total, fix_mask, *MOTR_PRIORS["total_log"], use_log=True)
    gaze_char_logz = ref_z(gaze_per_char, fix_mask, *MOTR_PRIORS["gaze_char_log"], use_log=True)
    total_char_logz = ref_z(total_per_char, fix_mask, *MOTR_PRIORS["total_char_log"], use_log=True)

    # Scale-invariant psycholinguistic ratios
    reread_dur = np.clip(total - gaze, 0.0, None)
    gopast_excess = np.clip(gopast - gaze, 0.0, None)
    reread_ratio = np.where(total > 0, reread_dur / total, 0.0)
    gopast_ratio = np.where(gaze > 0, gopast_excess / gaze, 0.0)

    t_logz_fix = total_logz[fix_mask]
    feat_dict = {
        "mean_word_len": float(word_lens.mean()),
        "skip_rate": float(1.0 - fp_fix.mean()),
        "reg_rate": float(fp_reg.mean()),
        "reread_word_rate": float((reread_dur > 0).mean()),
        "mean_reread_ratio": float(reread_ratio.mean()),
        "second_pass_share": float(reread_dur.sum() / (total.sum() + 1e-6)),
        "mean_gopast_ratio": float(gopast_ratio.mean()),
        "p90_gopast_ratio": float(np.percentile(gopast_ratio, 90)),
        "gopast_excess_share": float(gopast_excess.sum() / (gaze.sum() + 1e-6)),
        "mean_gaze_z": float(gaze_z[fix_mask].mean()),
        "std_gaze_z": float(gaze_z[fix_mask].std()),
        "p90_gaze_z": float(np.percentile(gaze_z[fix_mask], 90)),
        "mean_gopast_z": float(gopast_z[fix_mask].mean()),
        "p90_gopast_z": float(np.percentile(gopast_z[fix_mask], 90)),
        "mean_total_z": float(total_z[fix_mask].mean()),
        "p90_total_z": float(np.percentile(total_z[fix_mask], 90)),
        "lexical_spike_rate": float((gaze_z[fix_mask] > 1.5).mean()),
        "mean_gaze_logz": float(gaze_logz[fix_mask].mean()),
        "mean_gopast_logz": float(gopast_logz[fix_mask].mean()),
        "mean_total_logz": float(t_logz_fix.mean()),
        "std_total_logz": float(t_logz_fix.std()),
        "iqr_total_logz": float(np.percentile(t_logz_fix, 75) - np.percentile(t_logz_fix, 25)),
        "skew_total_logz": safe_skew(t_logz_fix),
        "mean_gaze_per_char_logz": float(gaze_char_logz[fix_mask].mean()),
        "mean_total_per_char_logz": float(total_char_logz[fix_mask].mean()),
        "extreme_spike_rate": float((t_logz_fix > 2.0).mean()),
    }

    # Predict Cognitive Load using upgraded LR + LightGBM blend (with legacy fallback)
    if MODEL_BUNDLE is not None:
        f_names = MODEL_BUNDLE["features"]
        X_raw = np.array([[feat_dict.get(f, 0.0) for f in f_names]], dtype=float)
        if MODEL_BUNDLE.get("model_type") == "cognitive_load_blend":
            X_scaled = np.clip(MODEL_BUNDLE["scaler"].transform(X_raw), -3.5, 3.5)
            p_lr = float(MODEL_BUNDLE["lr_model"].predict_proba(X_scaled)[0, 1])
            p_lgb = float(MODEL_BUNDLE["lgb_model"].predict_proba(X_scaled)[0, 1])
            w_lr = float(MODEL_BUNDLE.get("blend_weight_lr", 0.5))
            struggle_prob = w_lr * p_lr + (1.0 - w_lr) * p_lgb
        else:
            struggle_prob = float(MODEL_BUNDLE["model"].predict_proba(X_raw)[0, 1])
    else:
        struggle_prob = float(np.clip(
            0.4 * feat_dict["reread_word_rate"] + 0.4 * feat_dict["reg_rate"] + 0.2 * feat_dict["lexical_spike_rate"],
            0.0, 1.0
        ))

    # Classify dominant cognitive breakdown
    lex_intensity = feat_dict["lexical_spike_rate"] / 0.15
    syn_intensity = feat_dict["mean_gopast_ratio"] / 0.50
    glo_intensity = feat_dict["mean_reread_ratio"] / 0.30

    if lex_intensity >= syn_intensity and lex_intensity >= glo_intensity:
        s_type, arm = "lexical", "A_definition"
    elif syn_intensity >= glo_intensity:
        s_type, arm = "syntactic", "C_rephrase"
    else:
        s_type, arm = "global", "B_summary"

    # Localize Top-3 struggle words (non-stopword content words >= 4 chars)
    scored_words = []
    for i, w in enumerate(req.words[:last_read_idx]):
        clean = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w.word)
        if len(clean) >= 4 and clean.lower() not in STOPWORDS and total[i] > 0:
            scored_words.append((total[i], clean, w.word_idx))

    scored_words.sort(key=lambda x: x[0], reverse=True)
    seen, top_words = set(), []
    for dur, cw, idx in scored_words:
        if cw.lower() not in seen:
            seen.add(cw.lower())
            top_words.append({"word": cw, "word_idx": idx, "total_ms": round(dur, 1)})
        if len(top_words) == 3:
            break

    return {
        "struggle_prob": round(struggle_prob, 3),
        "struggle_type": s_type,
        "recommended_arm": arm,
        "top_struggle_words": top_words,
        "metrics": {
            "fixated_words": int(fix_mask.sum()),
            "reread_rate": round(feat_dict["reread_word_rate"] * 100, 1),
            "regression_rate": round(feat_dict["reg_rate"] * 100, 1),
            "lexical_spikes": round(feat_dict["lexical_spike_rate"] * 100, 1),
        },
    }


# ------------------------------------------------------------------
# Route 2: Span-Aware Gemini Scaffolding + Live Readability Guardrail
# ------------------------------------------------------------------
@app.post("/generate-intervention")
async def generate_intervention(req: InterventionRequest):
    arm_map = {
        "lexical": ("A_definition", "Give short, plain-English meanings for the hard words listed below, then explain the main point in 1 short sentence."),
        "syntactic": ("C_rephrase", "Rewrite the paragraph into 3 to 4 very short, simple sentences so the grammar is effortless to follow."),
        "global": ("B_summary", "Give 3 short bullet points summarizing the big picture of this paragraph in plain English."),
    }
    arm_code, task_instruction = arm_map.get(req.struggle_type, arm_map["global"])
    words_str = ", ".join(req.struggle_words) if req.struggle_words else "key technical terms"

    prompt = f"""You are a cognitive-load-adaptive reading assistant.
Paragraph: {req.paragraph_text}

Detected Human Reading Telemetry:
- Cognitive Breakdown: {req.struggle_type.upper()}
- High-Load Words: {words_str}

Task: {task_instruction}

Strict Readability Rules:
- Write at a 6th to 7th grade reading level.
- Keep every sentence short (8 to 14 words max).
- Use simple, everyday words. Preserve all core facts.
- Output ONLY the support text (no intro or labels)."""

    try:
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        support_text = resp.text.strip()

        fk_before = round(textstat.flesch_kincaid_grade(req.paragraph_text), 2)
        fk_after = round(textstat.flesch_kincaid_grade(support_text), 2)
        ease_before = round(textstat.flesch_reading_ease(req.paragraph_text), 1)
        ease_after = round(textstat.flesch_reading_ease(support_text), 1)

        return {
            "arm": arm_code,
            "struggle_type": req.struggle_type,
            "struggle_words": req.struggle_words,
            "support_text": support_text,
            "readability_guardrail": {
                "fk_before": fk_before,
                "fk_after": fk_after,
                "fk_drop": round(fk_before - fk_after, 2),
                "ease_before": ease_before,
                "ease_after": ease_after,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ------------------------------------------------------------------
# Route 3: Fast Inline Contextual Word Definition (Hover Popover)
# ------------------------------------------------------------------
@app.post("/define-word")
async def define_word(req: WordDefineRequest):
    prompt = f"""Define the word "{req.word}" in the context of this paragraph:
"{req.paragraph_text}"

Rules:
- Maximum 14 words, plain everyday English (6th-grade level).
- Output ONLY the short definition (no intro, no repeating the word)."""
    try:
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return {"word": req.word, "definition": resp.text.strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))