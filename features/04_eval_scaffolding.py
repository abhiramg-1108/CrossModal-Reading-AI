import os
import re
import time
import polars as pl
import pandas as pd
import textstat
from google import genai

os.makedirs("results", exist_ok=True)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def extract_onestop_pairs(n_pairs=15):
    """
    Extracts paired Advanced vs. Elementary paragraphs from OneStop using the
    full unique key (article_batch, article_id, paragraph_id), localizes the
    top human struggle words, and assigns balanced z-scored struggle types.
    """
    path = "data/onestop/precomputed_reading_measures/ia_Paragraph.csv"
    usecols = [
        "article_batch", "article_id", "paragraph_id", "difficulty_level", "paragraph",
        "IA_LABEL", "IA_FIRST_RUN_DWELL_TIME", "IA_REGRESSION_PATH_DURATION",
        "IA_DWELL_TIME", "gpt2_surprisal"
    ]
    df = pl.read_csv(
        path,
        columns=usecols,
        null_values=[".", "NA", "nan", ""],
        infer_schema_length=10000,
    )
    df = df.with_columns([
        pl.col("IA_FIRST_RUN_DWELL_TIME").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("IA_REGRESSION_PATH_DURATION").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("IA_DWELL_TIME").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("gpt2_surprisal").cast(pl.Float64, strict=False).fill_null(0.0),
    ])

    key_cols = ["article_batch", "article_id", "paragraph_id"]

    # 1. Unique paired Advanced & Elementary paragraph texts
    texts = (
        df.select(key_cols + ["difficulty_level", "paragraph"])
        .unique()
        .to_pandas()
    )
    texts["level"] = texts["difficulty_level"].astype(str).str.lower().apply(
        lambda x: "adv" if x.startswith("adv") else "ele"
    )
    piv = texts.pivot_table(
        index=key_cols, columns="level", values="paragraph", aggfunc="first"
    ).dropna().reset_index()

    # 2. Word-level human reading load on Advanced paragraphs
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
    for _, row in piv.head(n_pairs).iterrows():
        b, aid, pid = row["article_batch"], row["article_id"], row["paragraph_id"]
        sub = word_stats[
            (word_stats["article_batch"] == b)
            & (word_stats["article_id"] == aid)
            & (word_stats["paragraph_id"] == pid)
        ].copy()

        # Clean punctuation from words and keep content words (>= 5 letters)
        sub["clean_word"] = sub["IA_LABEL"].astype(str).apply(lambda w: re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w))
        sub = sub[sub["clean_word"].str.len() >= 5]
        if sub.empty:
            continue

        # Top-3 human struggle words (verified to exist in this exact paragraph)
        sub["load"] = (
            sub["mean_gaze"] / (sub["mean_gaze"].mean() + 1e-6)
            + sub["mean_surprisal"] / (sub["mean_surprisal"].mean() + 1e-6)
        )
        top_words = sub.sort_values("load", ascending=False)["clean_word"].drop_duplicates().head(3).tolist()

        reread_ratio = ((sub["mean_total"] - sub["mean_gaze"]).clip(lower=0) / (sub["mean_total"] + 1e-6)).mean()
        gopast_ratio = ((sub["mean_gopast"] - sub["mean_gaze"]).clip(lower=0) / (sub["mean_gaze"] + 1e-6)).mean()
        lex_peak = sub["mean_surprisal"].quantile(0.90)

        records.append({
            "article_batch": b,
            "article_id": aid,
            "paragraph_id": pid,
            "adv_text": row["adv"],
            "ele_text": row["ele"],
            "struggle_words": ", ".join(top_words),
            "lex_peak": lex_peak,
            "gopast_ratio": gopast_ratio,
            "reread_ratio": reread_ratio,
        })

    out_df = pd.DataFrame(records)

    # 3. Assign balanced struggle_type using z-scores across the extracted paragraphs
    z_lex = (out_df["lex_peak"] - out_df["lex_peak"].mean()) / (out_df["lex_peak"].std() + 1e-6)
    z_syn = (out_df["gopast_ratio"] - out_df["gopast_ratio"].mean()) / (out_df["gopast_ratio"].std() + 1e-6)
    z_glo = (out_df["reread_ratio"] - out_df["reread_ratio"].mean()) / (out_df["reread_ratio"].std() + 1e-6)

    s_types, arms = [], []
    for zl, zs, zg in zip(z_lex, z_syn, z_glo):
        if zl >= zs and zl >= zg:
            s_types.append("lexical")
            arms.append("A_definition")
        elif zs >= zg:
            s_types.append("syntactic")
            arms.append("C_rephrase")
        else:
            s_types.append("global")
            arms.append("B_summary")

    out_df["struggle_type"] = s_types
    out_df["arm"] = arms
    return out_df


def call_gemini(prompt: str) -> str:
    """Rate-limit-safe Gemini call (stays under 15 RPM free-tier limit with auto-retry)."""
    for attempt in range(4):
        try:
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            time.sleep(4.5)
            return resp.text.strip()
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait_s = 40 * (attempt + 1)
                print(f"      [Rate limit hit] Waiting {wait_s}s before retry...")
                time.sleep(wait_s)
            else:
                raise
    raise RuntimeError("Exceeded max retries for Gemini API.")


def run_benchmark():
    print("1. Extracting paired OneStop paragraphs & human struggle spans...")
    pairs_df = extract_onestop_pairs(n_pairs=15)
    print(f"   Extracted {len(pairs_df)} paired paragraphs.")
    print("   Struggle type counts:", pairs_df["struggle_type"].value_counts().to_dict())

    arm_instructions = {
        "A_definition": "Give short, plain-English meanings for the hard words listed below, then explain the main point in 1 short sentence.",
        "C_rephrase": "Rewrite the paragraph into 3 to 4 very short, simple sentences so the grammar is effortless to follow.",
        "B_summary": "Give 3 short bullet points summarizing the big picture of this paragraph in plain English.",
    }

    results = []
    for idx, r in pairs_df.iterrows():
        print(
            f"   [{idx+1}/{len(pairs_df)}] B{r['article_batch']}-A{r['article_id']}-P{r['paragraph_id']} "
            f"| Type: {r['struggle_type']:9s} | Words: {r['struggle_words']}"
        )

        # Baseline: Generic non-adaptive LLM simplification
        generic_prompt = (
            f"Help a student understand this paragraph more easily. Output ONLY the helpful text:\n\n{r['adv_text']}"
        )

        # Ours: Cognitive-State & Span-Conditioned Scaffolding with Readability Guardrail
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

        results.append({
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
            "generic_text": generic_out,
            "adaptive_text": adaptive_out,
        })

    res_df = pd.DataFrame(results)
    res_df.to_csv("results/scaffolding_benchmark.csv", index=False)

    print("\n" + "=" * 65)
    print("OFFLINE SCAFFOLDING BENCHMARK (OneStop Paired Paragraphs)")
    print("=" * 65)
    summary = pd.DataFrame(
        {
            "Flesch-Kincaid Grade (Lower=Easier)": [
                res_df["fk_adv"].mean(),
                res_df["fk_ele_human"].mean(),
                res_df["fk_generic_llm"].mean(),
                res_df["fk_adaptive_llm"].mean(),
            ],
            "Flesch Reading Ease (Higher=Easier)": [
                res_df["ease_adv"].mean(),
                res_df["ease_ele_human"].mean(),
                res_df["ease_generic_llm"].mean(),
                res_df["ease_adaptive_llm"].mean(),
            ],
        },
        index=[
            "Original (Advanced)",
            "Human Simplified (Elementary)",
            "Generic LLM Baseline",
            "Ours (Cognitive-Adaptive LLM)",
        ],
    )
    print(summary.round(2))
    print("\n✅ Saved full outputs to results/scaffolding_benchmark.csv")


if __name__ == "__main__":
    run_benchmark()