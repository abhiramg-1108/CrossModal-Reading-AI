import os
import glob
import re
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)


def clean_w(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def run_provo_crossmodal():
    print("1. Loading MoTR Provo mouse-tracking data...")
    mouse_files = glob.glob("data/motr/experiments/provo/**/reader_*_reading_measures.csv", recursive=True)
    if not mouse_files:
        print("❌ No Provo mouse-tracking files found.")
        return

    mouse = pd.concat([pd.read_csv(f) for f in mouse_files], ignore_index=True)

    mouse_word = (
        mouse.groupby(["para_nr", "word_nr"], as_index=False)
        .agg(
            mouse_word=("word", "first"),
            mouse_gaze=("gaze_duration", "mean"),
            mouse_gopast=("go_past_time", "mean"),
            mouse_total=("total_duration", "mean"),
            mouse_reg=("FPReg", "mean"),
        )
    )
    # Shift 0-indexed MoTR word_nr to 1-indexed to match Provo eye-tracking
    mouse_word["word_nr_1idx"] = mouse_word["word_nr"] + 1
    mouse_word["w_clean"] = mouse_word["mouse_word"].apply(clean_w)

    print("2. Loading parallel Provo eye-tracking data...")
    et_matches = glob.glob("data/motr/**/provo_eyetracking.csv", recursive=True)
    if not et_matches:
        print("❌ provo_eyetracking.csv not found.")
        return

    et = pd.read_csv(et_matches[0])
    et_word = (
        et.groupby(["Text_ID", "Word_Number"], as_index=False)
        .agg(
            et_word=("Word", "first"),
            et_gaze=("IA_FIRST_RUN_DWELL_TIME", "mean"),
            et_gopast=("IA_REGRESSION_PATH_DURATION", "mean"),
            et_total=("IA_DWELL_TIME", "mean"),
        )
        .rename(columns={"Text_ID": "para_nr", "Word_Number": "word_nr_1idx"})
    )
    et_word["w_clean"] = et_word["et_word"].apply(clean_w)

    # Merge on (para_nr, word_nr_1idx) and verify word identity
    merged = mouse_word.merge(et_word, on=["para_nr", "word_nr_1idx"], how="inner").dropna()
    exact_match_rate = (merged["w_clean_x"] == merged["w_clean_y"]).mean() * 100
    print(f"   Matched {len(merged):,} words | Exact word-identity match: {exact_match_rate:.1f}%")
    print("   Sample aligned pairs:", list(zip(merged["mouse_word"].head(5), merged["et_word"].head(5))))

    # Keep only verified exact word matches (drops any rare tokenization offsets)
    merged = merged[merged["w_clean_x"] == merged["w_clean_y"]].copy()
    print(f"   Verified aligned words: {len(merged):,}")

    # 3. Compute Cross-Modal Correlations (Spearman)
    r_gaze, p_gaze = stats.spearmanr(merged["mouse_gaze"], merged["et_gaze"])
    r_gopast, p_gopast = stats.spearmanr(merged["mouse_gopast"], merged["et_gopast"])
    r_tot, p_tot = stats.spearmanr(merged["mouse_total"], merged["et_total"])

    # 4. Top-20% Struggle-Word Localization Agreement (Recall@20%)
    merged["et_hard"] = merged["et_total"] >= merged["et_total"].quantile(0.80)
    merged["mouse_hard"] = merged["mouse_total"] >= merged["mouse_total"].quantile(0.80)
    overlap = (merged["et_hard"] & merged["mouse_hard"]).sum() / merged["et_hard"].sum()

    print("\n" + "=" * 65)
    print("CROSS-MODAL WORD-LEVEL VALIDATION (Provo: Eye-Tracking vs. Mouse)")
    print("=" * 65)
    print(f"  Gaze Duration  Spearman r : {r_gaze:.4f} (p = {p_gaze:.2e})")
    print(f"  Go-Past Time   Spearman r : {r_gopast:.4f} (p = {p_gopast:.2e})")
    print(f"  Total Duration Spearman r : {r_tot:.4f} (p = {p_tot:.2e})")
    print(f"  Top-20% Struggle-Word Localization Recall (Mouse vs Eye): {overlap * 100:.1f}%")

    # 5. Save Publication-Ready Scatter Plot
    plt.figure(figsize=(6.5, 5.5))
    plt.scatter(merged["et_total"], merged["mouse_total"], alpha=0.35, s=18, color="#b5532f")
    m, b = np.polyfit(merged["et_total"], merged["mouse_total"], 1)
    xs = np.linspace(merged["et_total"].min(), merged["et_total"].max(), 100)
    plt.plot(xs, m * xs + b, color="#2b2a28", lw=2, label=f"Linear fit (Spearman r = {r_tot:.3f})")
    plt.xlabel("Eye-Tracking Total Reading Time (ms)")
    plt.ylabel("Mouse-Tracking Total Reading Time (ms)")
    plt.title("Cross-Modal Word-Level Struggle Alignment (Provo Corpus)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/crossmodal_word_alignment.png", dpi=300)
    print("\n✅ Saved results/crossmodal_word_alignment.png")


if __name__ == "__main__":
    run_provo_crossmodal()