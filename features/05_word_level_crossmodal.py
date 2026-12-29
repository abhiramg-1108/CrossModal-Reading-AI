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


def holm_bonferroni(pvals):
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def run_provo_crossmodal():
    print("1. Loading MoTR Provo mouse-tracking data...")
    mouse_files = glob.glob("data/motr/experiments/provo/**/reader_*_reading_measures.csv", recursive=True)
    if not mouse_files:
        print("No Provo mouse-tracking files found.")
        return

    mouse = pd.concat([pd.read_csv(f) for f in mouse_files], ignore_index=True)

    # Derived word-level mouse behaviors
    for col in ["first_duration", "gaze_duration", "go_past_time", "total_duration", "FPFix", "FPReg"]:
        if col in mouse.columns:
            mouse[col] = pd.to_numeric(mouse[col], errors="coerce").fillna(0.0)

    mouse["reread_dur"] = (mouse["total_duration"] - mouse["gaze_duration"]).clip(lower=0.0)
    mouse["reread_ratio"] = np.where(mouse["total_duration"] > 0, mouse["reread_dur"] / mouse["total_duration"], 0.0)
    mouse["skip"] = 1.0 - mouse["FPFix"] if "FPFix" in mouse.columns else (mouse["total_duration"] <= 0).astype(float)

    mouse_agg = {
        "mouse_word": ("word", "first"),
        "mouse_gaze": ("gaze_duration", "mean"),
        "mouse_gopast": ("go_past_time", "mean"),
        "mouse_total": ("total_duration", "mean"),
        "mouse_reread": ("reread_dur", "mean"),
        "mouse_reread_ratio": ("reread_ratio", "mean"),
        "mouse_skip": ("skip", "mean"),
    }
    if "first_duration" in mouse.columns:
        mouse_agg["mouse_ffd"] = ("first_duration", "mean")
    if "FPReg" in mouse.columns:
        mouse_agg["mouse_reg"] = ("FPReg", "mean")

    mouse_word = mouse.groupby(["para_nr", "word_nr"], as_index=False).agg(**mouse_agg)
    mouse_word["word_nr_1idx"] = mouse_word["word_nr"] + 1
    mouse_word["w_clean"] = mouse_word["mouse_word"].apply(clean_w)

    print("2. Loading parallel Provo eye-tracking data...")
    et_matches = glob.glob("data/motr/**/provo_eyetracking.csv", recursive=True)
    if not et_matches:
        print("provo_eyetracking.csv not found.")
        return

    et = pd.read_csv(et_matches[0])
    print("   Available Provo ET columns:", list(et.columns))

    col_ffd = pick_col(et, ["IA_FIRST_FIXATION_DURATION", "first_fixation_duration"])
    col_gaze = pick_col(et, ["IA_FIRST_RUN_DWELL_TIME", "gaze_duration"])
    col_gopast = pick_col(et, ["IA_REGRESSION_PATH_DURATION", "go_past_time"])
    col_total = pick_col(et, ["IA_DWELL_TIME", "total_duration"])
    col_skip = pick_col(et, ["IA_SKIP", "skip"])
    col_reg = pick_col(et, ["IA_REGRESSION_OUT", "IA_REGRESSION_OUT_FULL", "FPReg"])

    for col in [col_ffd, col_gaze, col_gopast, col_total, col_skip, col_reg]:
        if col is not None:
            et[col] = pd.to_numeric(et[col], errors="coerce").fillna(0.0)

    et["et_reread_raw"] = (et[col_total] - et[col_gaze]).clip(lower=0.0)
    et["et_reread_ratio_raw"] = np.where(et[col_total] > 0, et["et_reread_raw"] / et[col_total], 0.0)
    if col_skip is None:
        et["et_skip_raw"] = (et[col_total] <= 0).astype(float)
        col_skip = "et_skip_raw"

    et_agg = {
        "et_word": ("Word", "first"),
        "et_gaze": (col_gaze, "mean"),
        "et_gopast": (col_gopast, "mean"),
        "et_total": (col_total, "mean"),
        "et_reread": ("et_reread_raw", "mean"),
        "et_reread_ratio": ("et_reread_ratio_raw", "mean"),
        "et_skip": (col_skip, "mean"),
    }
    if col_ffd is not None:
        et_agg["et_ffd"] = (col_ffd, "mean")
    if col_reg is not None:
        et_agg["et_reg"] = (col_reg, "mean")

    et_word = (
        et.groupby(["Text_ID", "Word_Number"], as_index=False)
        .agg(**et_agg)
        .rename(columns={"Text_ID": "para_nr", "Word_Number": "word_nr_1idx"})
    )
    et_word["w_clean"] = et_word["et_word"].apply(clean_w)

    merged = mouse_word.merge(et_word, on=["para_nr", "word_nr_1idx"], how="inner")
    merged = merged[merged["w_clean_x"] == merged["w_clean_y"]].copy()
    print(f"   Verified aligned words: {len(merged):,}")

    # 3. Correlate ALL available reading behaviors
    behavior_pairs = [
        ("First Fixation Duration (ms)", "et_ffd", "mouse_ffd"),
        ("Gaze Duration / First-Pass RT (ms)", "et_gaze", "mouse_gaze"),
        ("Go-Past Time (ms)", "et_gopast", "mouse_gopast"),
        ("Total Reading Duration (ms)", "et_total", "mouse_total"),
        ("Rereading Duration (TRT - GD, ms)", "et_reread", "mouse_reread"),
        ("Rereading Ratio", "et_reread_ratio", "mouse_reread_ratio"),
        ("Word Skip Rate", "et_skip", "mouse_skip"),
        ("Regression-Out Rate", "et_reg", "mouse_reg"),
    ]

    rows = []
    for label, et_c, mo_c in behavior_pairs:
        if et_c not in merged.columns or mo_c not in merged.columns:
            continue
        sub = merged[[et_c, mo_c]].dropna()
        if len(sub) < 10 or sub[et_c].std() == 0 or sub[mo_c].std() == 0:
            continue

        rho, p_sp = stats.spearmanr(sub[et_c], sub[mo_c])
        r_p, p_pe = stats.pearsonr(sub[et_c], sub[mo_c])

        # Top-20% high-load word overlap (Recall@20%)
        et_top = sub[et_c] >= sub[et_c].quantile(0.80)
        mo_top = sub[mo_c] >= sub[mo_c].quantile(0.80)
        recall20 = (et_top & mo_top).sum() / max(1, et_top.sum()) * 100.0

        rows.append({
            "Reading Behavior": label,
            "N_Words": len(sub),
            "Eye_Mean": round(sub[et_c].mean(), 3),
            "Eye_SD": round(sub[et_c].std(), 3),
            "Mouse_Mean": round(sub[mo_c].mean(), 3),
            "Mouse_SD": round(sub[mo_c].std(), 3),
            "Spearman_rho": round(rho, 4),
            "Spearman_p": p_sp,
            "Pearson_r": round(r_p, 4),
            "Top20_Overlap_Pct": round(recall20, 1),
        })

    res_df = pd.DataFrame(rows)
    res_df["Holm_Adj_p"] = holm_bonferroni(res_df["Spearman_p"].values)
    res_df["Significant"] = res_df["Holm_Adj_p"] < 0.05

    out_csv = "results/table1_provo_motr_correlations.csv"
    res_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 95)
    print("TABLE 1: MULTI-BEHAVIOR CROSS-MODAL CORRELATION (Provo Eye-Tracking vs. MoTR Mouse-Tracking)")
    print("=" * 95)
    disp = res_df[["Reading Behavior", "N_Words", "Spearman_rho", "Spearman_p", "Holm_Adj_p", "Pearson_r", "Top20_Overlap_Pct"]].copy()
    disp["Spearman_p"] = disp["Spearman_p"].apply(lambda p: f"{p:.2e}")
    disp["Holm_Adj_p"] = disp["Holm_Adj_p"].apply(lambda p: f"{p:.2e}")
    print(disp.to_string(index=False))
    print(f"\nSaved Table 1 to {out_csv}")

    # 4. Plot Multi-Behavior Spearman Bar Chart + Total Duration Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    plot_df = res_df.sort_values("Spearman_rho", ascending=True)
    colors = ["#2e7d32" if v >= 0.6 else ("#b5532f" if v >= 0.3 else "#8c8c8c") for v in plot_df["Spearman_rho"]]
    bars = ax1.barh(plot_df["Reading Behavior"], plot_df["Spearman_rho"], color=colors, edgecolor="#333", lw=0.6)
    ax1.set_xlim(0, 0.95)
    ax1.set_xlabel("Spearman Rank Correlation (ρ)")
    ax1.set_title("A. Eye-vs-Mouse Alignment Across Reading Behaviors", fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, val in zip(bars, plot_df["Spearman_rho"]):
        ax1.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9, fontweight="bold")

    ax2.scatter(merged["et_total"], merged["mouse_total"], alpha=0.35, s=16, color="#b5532f")
    m, b = np.polyfit(merged["et_total"], merged["mouse_total"], 1)
    xs = np.linspace(merged["et_total"].min(), merged["et_total"].max(), 100)
    r_tot = res_df.loc[res_df["Reading Behavior"].str.contains("Total Reading"), "Spearman_rho"].values[0]
    ax2.plot(xs, m * xs + b, color="#22211e", lw=2, label=f"Linear fit (ρ = {r_tot:.3f})")
    ax2.set_xlabel("Eye-Tracking Total Reading Time (ms)")
    ax2.set_ylabel("Mouse-Tracking Total Reading Time (ms)")
    ax2.set_title("B. Word-Level Total Duration Alignment (Provo)", fontweight="bold")
    ax2.legend()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("results/crossmodal_word_alignment.png", dpi=300, bbox_inches="tight")
    print("Saved updated results/crossmodal_word_alignment.png")


if __name__ == "__main__":
    run_provo_crossmodal()