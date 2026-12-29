import os
import re
import json
import time
import random
import polars as pl
import pandas as pd
import numpy as np
import textstat
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

os.makedirs("results", exist_ok=True)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Config
N_PAIRS = 45          # Expanded from 15 -> 60 diverse paragraphs
RUN_LLM_JUDGE = False  # Blind A/B LLM-as-a-Judge audit on Clarity, Faithfulness, Target Helpfulness
OUT_CSV = "results/scaffolding_benchmark_expanded.csv"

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
}

try:
    from sentence_transformers import SentenceTransformer
    ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    print("Loaded SentenceTransformer (all-MiniLM-L6-v2) for semantic similarity.")
except Exception:
    ST_MODEL = None
    print("SentenceTransformer not installed — using TF-IDF cosine similarity fallback.")


def tokenize_words(text):
    return re.findall(r"[a-z]+", str(text).lower())


def rouge_l_f1(ref_text, hyp_text):
    """Pure-Python ROUGE-L F1 (longest common subsequence)."""
    a = tokenize_words(ref_text)
    b = tokenize_words(hyp_text)
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    prec = lcs / n
    rec = lcs / m
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def content_retention(ref_text, hyp_text):
    ref_c = {w for w in tokenize_words(ref_text) if len(w) >= 5 and w not in STOPWORDS}
    hyp_c = {w for w in tokenize_words(hyp_text) if len(w) >= 5 and w not in STOPWORDS}
    if not ref_c:
        return 0.0
    return len(ref_c & hyp_c) / len(ref_c)


def semantic_sim(text_a, text_b):
    if ST_MODEL is not None:
        embs = ST_MODEL.encode([str(text_a), str(text_b)], normalize_embeddings=True)
        return float(np.dot(embs[0], embs[1]))
    vec = TfidfVectorizer(stop_words="english").fit_transform([str(text_a), str(text_b)])
    return float(cosine_similarity(vec[0], vec[1])[0, 0])


def extract_onestop_pairs(n_pairs=60):
    """Samples paired Advanced vs. Elementary paragraphs evenly across diverse OneStop articles."""
    path = "data/onestop/precomputed_reading_measures/ia_Paragraph.csv"
    usecols = [
        "article_batch", "article_id", "paragraph_id", "difficulty_level", "paragraph",
        "IA_LABEL", "IA_FIRST_RUN_DWELL_TIME", "IA_REGRESSION_PATH_DURATION",
        "IA_DWELL_TIME", "gpt2_surprisal"
    ]
    df = pl.read_csv(
        path, columns=usecols, null_values=[".", "NA", "nan", ""], infer_schema_length=10000
    )
    df = df.with_columns([
        pl.col("IA_FIRST_RUN_DWELL_TIME").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("IA_REGRESSION_PATH_DURATION").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("IA_DWELL_TIME").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("gpt2_surprisal").cast(pl.Float64, strict=False).fill_null(0.0),
    ])

    key_cols = ["article_batch", "article_id", "paragraph_id"]
    texts = df.select(key_cols + ["difficulty_level", "paragraph"]).unique().to_pandas()
    texts["level"] = texts["difficulty_level"].astype(str).str.lower().apply(lambda x: "adv" if x.startswith("adv") else "ele")
    piv = texts.pivot_table(index=key_cols, columns="level", values="paragraph", aggfunc="first").dropna().reset_index()

    # Sample up to 2 paragraphs per unique (article_batch, article_id) for broad topic diversity
    piv = piv.sort_values(key_cols).groupby(["article_batch", "article_id"], group_keys=False).head(2).reset_index(drop=True)
    piv = piv.head(n_pairs)

    adv_df = df.filter(pl.col("difficulty_level").cast(pl.Utf8).str.to_lowercase().str.starts_with("adv"))
    word_stats = (
        adv_df.group_by(key_cols + ["IA_LABEL"])
        .agg([
            pl.col("IA_FIRST_RUN_DWELL_TIME").mean().alias("mean_gaze"),
            pl.col("IA_REGRESSION_PATH_DURATION").mean().alias("mean_gopast"),
            pl.col("IA_DWELL_TIME").mean().alias("mean_total"),
            pl.col("gpt2_surprisal").mean().alias("mean_surprisal"),
        ])
        .to_pandas()
    )

    records = []
    for _, row in piv.iterrows():
        b, aid, pid = row["article_batch"], row["article_id"], row["paragraph_id"]
        sub = word_stats[
            (word_stats["article_batch"] == b) & (word_stats["article_id"] == aid) & (word_stats["paragraph_id"] == pid)
        ].copy()
        sub["clean_word"] = sub["IA_LABEL"].astype(str).apply(lambda w: re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w))
        sub = sub[(sub["clean_word"].str.len() >= 5) & (~sub["clean_word"].str.lower().isin(STOPWORDS))]
        if sub.empty:
            continue

        sub["load"] = (
            sub["mean_gaze"] / (sub["mean_gaze"].mean() + 1e-6)
            + sub["mean_surprisal"] / (sub["mean_surprisal"].mean() + 1e-6)
        )
        top_words = sub.sort_values("load", ascending=False)["clean_word"].drop_duplicates().head(3).tolist()
        reread_ratio = ((sub["mean_total"] - sub["mean_gaze"]).clip(lower=0) / (sub["mean_total"] + 1e-6)).mean()
        gopast_ratio = ((sub["mean_gopast"] - sub["mean_gaze"]).clip(lower=0) / (sub["mean_gaze"] + 1e-6)).mean()
        lex_peak = sub["mean_surprisal"].quantile(0.90)

        records.append({
            "article_batch": b, "article_id": aid, "paragraph_id": pid,
            "adv_text": row["adv"], "ele_text": row["ele"],
            "struggle_words": ", ".join(top_words),
            "lex_peak": lex_peak, "gopast_ratio": gopast_ratio, "reread_ratio": reread_ratio,
        })

    out_df = pd.DataFrame(records)
    z_lex = (out_df["lex_peak"] - out_df["lex_peak"].mean()) / (out_df["lex_peak"].std() + 1e-6)
    z_syn = (out_df["gopast_ratio"] - out_df["gopast_ratio"].mean()) / (out_df["gopast_ratio"].std() + 1e-6)
    z_glo = (out_df["reread_ratio"] - out_df["reread_ratio"].mean()) / (out_df["reread_ratio"].std() + 1e-6)

    s_types, arms = [], []
    for zl, zs, zg in zip(z_lex, z_syn, z_glo):
        if zl >= zs and zl >= zg:
            s_types.append("lexical"); arms.append("A_definition")
        elif zs >= zg:
            s_types.append("syntactic"); arms.append("C_rephrase")
        else:
            s_types.append("global"); arms.append("B_summary")

    out_df["struggle_type"] = s_types
    out_df["arm"] = arms
    return out_df


def call_gemini(prompt: str) -> str:
    for attempt in range(5):
        try:
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            time.sleep(4.2)
            return resp.text.strip()
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait_s = 35 * (attempt + 1)
                print(f"      [Rate limit] Waiting {wait_s}s...")
                time.sleep(wait_s)
            else:
                raise
    raise RuntimeError("Exceeded max retries for Gemini API.")


def blind_judge(adv_text, struggle_words, generic_out, adaptive_out):
    """Randomized blind A/B quality audit returning 1-5 scores for Clarity, Faithfulness, Helpfulness."""
    flip = random.random() < 0.5
    text_A, text_B = (adaptive_out, generic_out) if flip else (generic_out, adaptive_out)
    prompt = f"""Evaluate two reading-assistance outputs (A and B) for a student struggling with this paragraph.
Original Paragraph: {adv_text}
Student's Struggle Words: {struggle_words}

Output A: {text_A}

Output B: {text_B}

Score BOTH A and B from 1 (poor) to 5 (excellent) on:
- clarity: ease of understanding for a struggling reader
- faithfulness: preserves core facts without hallucination
- helpfulness: directly relieves cognitive load on the struggle words/passage

Return STRICT JSON only:
{{"A": {{"clarity": 0, "faithfulness": 0, "helpfulness": 0}}, "B": {{"clarity": 0, "faithfulness": 0, "helpfulness": 0}}}}"""
    raw = call_gemini(prompt)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return {}
    try:
        parsed = json.loads(m.group(0))
        adp = parsed["A"] if flip else parsed["B"]
        gen = parsed["B"] if flip else parsed["A"]
        return {
            "judge_gen_clarity": gen.get("clarity", np.nan),
            "judge_gen_faith": gen.get("faithfulness", np.nan),
            "judge_gen_help": gen.get("helpfulness", np.nan),
            "judge_adp_clarity": adp.get("clarity", np.nan),
            "judge_adp_faith": adp.get("faithfulness", np.nan),
            "judge_adp_help": adp.get("helpfulness", np.nan),
        }
    except Exception:
        return {}


def run_benchmark():
    print(f"1. Extracting {N_PAIRS} diverse paired OneStop paragraphs...")
    pairs_df = extract_onestop_pairs(n_pairs=N_PAIRS)
    print(f"   Extracted {len(pairs_df)} paragraphs across {pairs_df[['article_batch','article_id']].drop_duplicates().shape[0]} distinct articles.")
    print("   Struggle type counts:", pairs_df["struggle_type"].value_counts().to_dict())

    # Resume checkpoint if file already exists
    done_keys = set()
    results = []
    if os.path.exists(OUT_CSV):
        prev = pd.read_csv(OUT_CSV)
        results = prev.to_dict("records")
        for r in results:
            done_keys.add((r["article_batch"], r["article_id"], r["paragraph_id"]))
        print(f"   Resuming from checkpoint: {len(results)} paragraphs already completed.")

    arm_instructions = {
        "A_definition": "Give short, plain-English meanings for the hard words listed below, then explain the main point in 1 short sentence.",
        "C_rephrase": "Rewrite the paragraph into 3 to 4 very short, simple sentences so the grammar is effortless to follow.",
        "B_summary": "Give 3 short bullet points summarizing the big picture of this paragraph in plain English.",
    }

    for idx, r in pairs_df.iterrows():
        key = (r["article_batch"], r["article_id"], r["paragraph_id"])
        if key in done_keys:
            continue

        print(f"   [{len(results)+1}/{len(pairs_df)}] B{r['article_batch']}-A{r['article_id']}-P{r['paragraph_id']} | {r['struggle_type']:9s} | {r['struggle_words']}")

        generic_prompt = f"Help a student understand this paragraph more easily. Output ONLY the helpful text:\n\n{r['adv_text']}"
        adaptive_prompt = f"""You are a cognitive-load-adaptive reading assistant.
Paragraph: {r['adv_text']}

Detected Human Reading Telemetry:
- Cognitive Breakdown: {r['struggle_type'].upper()}
- High-Load Words: {r['struggle_words']}

Task: {arm_instructions[r['arm']]}

Strict Readability Rules:
- Write at a 6th to 7th grade reading level.
- Keep every sentence short (8 to 14 words max).
- Use simple, everyday words. Preserve all core facts.
- Output ONLY the support text (no intro or labels)."""

        generic_out = call_gemini(generic_prompt)
        adaptive_out = call_gemini(adaptive_prompt)

        rec = {
            "article_batch": r["article_batch"],
            "article_id": r["article_id"],
            "paragraph_id": r["paragraph_id"],
            "struggle_type": r["struggle_type"],
            "struggle_words": r["struggle_words"],
            "fk_adv": textstat.flesch_kincaid_grade(r["adv_text"]),
            "fk_ele_human": textstat.flesch_kincaid_grade(r["ele_text"]),
            "fk_generic_llm": textstat.flesch_kincaid_grade(generic_out),
            "fk_adaptive_llm": textstat.flesch_kincaid_grade(adaptive_out),
            "ease_adv": textstat.flesch_reading_ease(r["adv_text"]),
            "ease_ele_human": textstat.flesch_reading_ease(r["ele_text"]),
            "ease_generic_llm": textstat.flesch_reading_ease(generic_out),
            "ease_adaptive_llm": textstat.flesch_reading_ease(adaptive_out),
            "wc_adv": len(str(r["adv_text"]).split()),
            "wc_generic": len(generic_out.split()),
            "wc_adaptive": len(adaptive_out.split()),
            "sem_sim_ele": semantic_sim(r["adv_text"], r["ele_text"]),
            "sem_sim_generic": semantic_sim(r["adv_text"], generic_out),
            "sem_sim_adaptive": semantic_sim(r["adv_text"], adaptive_out),
            "rougeL_generic": rouge_l_f1(r["adv_text"], generic_out),
            "rougeL_adaptive": rouge_l_f1(r["adv_text"], adaptive_out),
            "content_ret_generic": content_retention(r["adv_text"], generic_out),
            "content_ret_adaptive": content_retention(r["adv_text"], adaptive_out),
            "generic_text": generic_out,
            "adaptive_text": adaptive_out,
        }

        if RUN_LLM_JUDGE:
            rec.update(blind_judge(r["adv_text"], r["struggle_words"], generic_out, adaptive_out))

        results.append(rec)
        pd.DataFrame(results).to_csv(OUT_CSV, index=False)  # Checkpoint after every paragraph

    res_df = pd.DataFrame(results)

    # Summary Table + Paired Statistical Tests
    summary = pd.DataFrame({
        "FKGL_Mean": [res_df["fk_adv"].mean(), res_df["fk_generic_llm"].mean(), res_df["fk_ele_human"].mean(), res_df["fk_adaptive_llm"].mean()],
        "FKGL_SD": [res_df["fk_adv"].std(), res_df["fk_generic_llm"].std(), res_df["fk_ele_human"].std(), res_df["fk_adaptive_llm"].std()],
        "FRE_Mean": [res_df["ease_adv"].mean(), res_df["ease_generic_llm"].mean(), res_df["ease_ele_human"].mean(), res_df["ease_adaptive_llm"].mean()],
        "Guardrail_Hit_le7_Pct": [
            (res_df["fk_adv"] <= 7.0).mean() * 100,
            (res_df["fk_generic_llm"] <= 7.0).mean() * 100,
            (res_df["fk_ele_human"] <= 7.0).mean() * 100,
            (res_df["fk_adaptive_llm"] <= 7.0).mean() * 100,
        ],
        "SemSim_Mean": [1.00, res_df["sem_sim_generic"].mean(), res_df["sem_sim_ele"].mean(), res_df["sem_sim_adaptive"].mean()],
        "Mean_Words": [res_df["wc_adv"].mean(), res_df["wc_generic"].mean(), np.nan, res_df["wc_adaptive"].mean()],
    }, index=["Original (Advanced)", "Generic LLM Baseline", "Human (Elementary)", "Ours (Adaptive + Guardrail)"])
    summary.round(2).to_csv("results/table4_scaffolding_summary.csv")

    print("\n" + "=" * 95)
    print(f"TABLE 4: EXPANDED SCAFFOLDING BENCHMARK (N = {len(res_df)} Paragraphs)")
    print("=" * 95)
    print(summary.round(2).to_string())

    print("\nPAIRED STATISTICAL SIGNIFICANCE (Ours vs. Baselines):")
    for col_b, name in [("fk_adv", "Original Advanced"), ("fk_generic_llm", "Generic LLM"), ("fk_ele_human", "Human Elementary")]:
        diff = res_df["fk_adaptive_llm"] - res_df[col_b]
        w, p = stats.wilcoxon(res_df["fk_adaptive_llm"], res_df[col_b])
        d = diff.mean() / (diff.std(ddof=1) + 1e-8)
        print(f"  FKGL Ours vs {name:18s}: Δ={diff.mean():+.2f} | Wilcoxon p={p:.2e} | Cohen's d={d:.2f}")

    if RUN_LLM_JUDGE and "judge_adp_clarity" in res_df.columns:
        print("\nBLIND LLM-AS-A-JUDGE AUDIT (1–5 Scale):")
        for dim in ["clarity", "faith", "help"]:
            g_m = res_df[f"judge_gen_{dim}"].mean()
            a_m = res_df[f"judge_adp_{dim}"].mean()
            print(f"  {dim.capitalize():12s}: Generic LLM = {g_m:.2f} | Ours (Adaptive) = {a_m:.2f}")

    # Regenerate clean Figure 2 (no legend overlap!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), gridspec_kw={"width_ratios": [1.55, 1]})
    labels_fk = ["Original\n(Advanced)", "Generic LLM\n('Simplify')", "Human\n(Elementary)", "Ours\n(Adaptive)"]
    vals_fk = [res_df["fk_adv"].mean(), res_df["fk_generic_llm"].mean(), res_df["fk_ele_human"].mean(), res_df["fk_adaptive_llm"].mean()]
    errs_fk = [res_df["fk_adv"].std()/np.sqrt(len(res_df)), res_df["fk_generic_llm"].std()/np.sqrt(len(res_df)),
               res_df["fk_ele_human"].std()/np.sqrt(len(res_df)), res_df["fk_adaptive_llm"].std()/np.sqrt(len(res_df))]
    colors_fk = ["#8c8c8c", "#d9822b", "#4a7c9b", "#2e7d32"]

    bars1 = ax1.bar(labels_fk, vals_fk, yerr=errs_fk, capsize=4, color=colors_fk, width=0.55, edgecolor="#333", lw=0.7)
    ax1.axhspan(6.0, 7.0, color="#2e7d32", alpha=0.10, label="Target Guardrail (Grade 6–7)")
    ax1.set_ylim(0, max(vals_fk) + 3.2)
    ax1.set_title(f"A. Flesch-Kincaid Grade Level (N={len(res_df)}, Lower=Easier)", fontweight="bold")
    ax1.set_ylabel("U.S. Grade Level")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    for bar, val, err in zip(bars1, vals_fk, errs_fk):
        ax1.text(bar.get_x() + bar.get_width()/2, val + err + 0.3, f"{val:.2f}", ha="center", fontweight="bold")

    labels_e = ["Original\n(Advanced)", "Generic\nLLM", "Ours\n(Adaptive)"]
    vals_e = [res_df["ease_adv"].mean(), res_df["ease_generic_llm"].mean(), res_df["ease_adaptive_llm"].mean()]
    bars2 = ax2.bar(labels_e, vals_e, color=["#8c8c8c", "#d9822b", "#2e7d32"], width=0.48, edgecolor="#333", lw=0.7)
    ax2.set_ylim(0, max(vals_e) + 18)
    ax2.set_title(f"B. Flesch Reading Ease (N={len(res_df)}, Higher=Easier)", fontweight="bold")
    ax2.set_ylabel("Reading Ease Score (0–100)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars2, vals_e):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 1.8, f"{val:.2f}", ha="center", fontweight="bold")

    fig.suptitle("Expanded Cognitive-Adaptive LLM Scaffolding Benchmark (OneStop)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("results/fig2_scaffolding_readability.png", dpi=300, bbox_inches="tight")
    print("Saved updated results/fig2_scaffolding_readability.png")


if __name__ == "__main__":
    run_benchmark()