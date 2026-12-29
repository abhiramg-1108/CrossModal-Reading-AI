import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

BEHAVIOR_FEATURES = [
    "skip_rate", "reg_rate", "reread_word_rate",
    "mean_reread_ratio", "second_pass_share",
    "mean_gopast_ratio", "p90_gopast_ratio", "gopast_excess_share",
    "mean_gaze_z", "std_gaze_z", "p90_gaze_z",
    "mean_gopast_z", "p90_gopast_z", "mean_total_z", "p90_total_z",
    "lexical_spike_rate",
    "mean_first_logz", "mean_gaze_logz", "mean_gopast_logz",
    "mean_total_logz", "std_total_logz", "iqr_total_logz", "skew_total_logz",
    "mean_gaze_per_char_logz", "mean_total_per_char_logz", "extreme_spike_rate",
]


def holm_bonferroni(pvals):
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


def safe_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
        return 0.0, 1.0
    r, p = stats.spearmanr(x[mask], y[mask])
    return float(r), float(p)


def main():
    onestop = pd.read_csv("data/processed/onestop_aligned.csv")
    motr = pd.read_csv("data/processed/motr_aligned.csv")

    # First-pass OneStop (matches MoTR's first-pass regime)
    if "repeated_reading_trial" in onestop.columns:
        os_fp = onestop[onestop["repeated_reading_trial"] == 0].copy()
    else:
        os_fp = onestop.copy()

    os_fp["is_adv"] = os_fp["difficulty_level"].astype(str).str.lower().str.startswith("adv").astype(int)
    motr_provo = motr[motr["experiment"] == "provo"].copy()
    motr_att = motr[motr["experiment"] == "attachment"].copy()

    avail_feats = [f for f in BEHAVIOR_FEATURES if f in os_fp.columns and f in motr.columns]

    rows = []
    for f in avail_feats:
        r_os, p_os = safe_spearman(os_fp[f], os_fp["is_correct"])
        r_mt, p_mt = safe_spearman(motr[f], motr["is_correct"])
        r_pr, p_pr = safe_spearman(motr_provo[f], motr_provo["is_correct"])
        r_at, p_at = safe_spearman(motr_att[f], motr_att["is_correct"])
        r_diff, p_diff = safe_spearman(os_fp[f], os_fp["is_adv"])

        same_sign = (r_os * r_mt) > 0
        rows.append({
            "Feature": f,
            "OneStop_Corr_rho": round(r_os, 4),
            "OneStop_Corr_p": p_os,
            "MoTR_All_rho": round(r_mt, 4),
            "MoTR_All_p": p_mt,
            "MoTR_Provo_rho": round(r_pr, 4),
            "MoTR_Provo_p": p_pr,
            "MoTR_Attach_rho": round(r_at, 4),
            "OneStop_Diff_rho": round(r_diff, 4),
            "OneStop_Diff_p": p_diff,
            "Same_Sign_OS_MoTR": same_sign,
            "Combined_Signal": round((abs(r_os) + abs(r_mt)) / 2.0 if same_sign else 0.0, 4),
        })

    df = pd.DataFrame(rows)
    df["OneStop_Holm_p"] = holm_bonferroni(df["OneStop_Corr_p"].values)
    df["MoTR_Holm_p"] = holm_bonferroni(df["MoTR_All_p"].values)
    df["OneStop_Sig"] = df["OneStop_Holm_p"] < 0.05
    df["MoTR_Sig"] = df["MoTR_Holm_p"] < 0.05
    df = df.sort_values(by=["Same_Sign_OS_MoTR", "Combined_Signal"], ascending=[False, False]).reset_index(drop=True)

    out_csv = "results/table2_feature_comprehension_corr.csv"
    df.to_csv(out_csv, index=False)

    # Select cross-modally consistent features (same sign in OneStop & MoTR; fallback to top-10 if sparse)
    consistent = df[df["Same_Sign_OS_MoTR"] & ((df["OneStop_Corr_p"] < 0.05) | (df["MoTR_All_p"] < 0.05))]["Feature"].tolist()
    if len(consistent) < 6:
        consistent = df[df["Same_Sign_OS_MoTR"]].head(10)["Feature"].tolist()
    if len(consistent) < 4:
        consistent = df.head(10)["Feature"].tolist()

    with open("results/selected_features.json", "w") as fp:
        json.dump({
            "all_behavioral_features": avail_feats,
            "cross_modal_consistent_features": consistent,
        }, fp, indent=2)

    print("=" * 105)
    print("TABLE 2: BEHAVIORAL FEATURE CORRELATIONS WITH COMPREHENSION CORRECTNESS (OneStop vs. MoTR)")
    print("Note: Negative rho means higher feature value -> LOWER correctness (more struggle).")
    print("=" * 105)
    disp = df[[
        "Feature", "OneStop_Corr_rho", "OneStop_Corr_p", "MoTR_All_rho", "MoTR_All_p",
        "MoTR_Provo_rho", "OneStop_Diff_rho", "Same_Sign_OS_MoTR"
    ]].copy()
    disp["OneStop_Corr_p"] = disp["OneStop_Corr_p"].apply(lambda p: f"{p:.2e}")
    disp["MoTR_All_p"] = disp["MoTR_All_p"].apply(lambda p: f"{p:.2e}")
    print(disp.to_string(index=False))
    print(f"\nCross-modally consistent features selected ({len(consistent)}): {consistent}")
    print(f"Saved Table 2 to {out_csv} and results/selected_features.json")

    # Visual comparison chart
    top_plot = df.head(14).iloc[::-1]
    y = np.arange(len(top_plot))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.barh(y + h / 2, top_plot["OneStop_Corr_rho"], height=h, color="#1565c0", label="OneStop Eye-Tracking (vs. Correctness)")
    ax.barh(y - h / 2, top_plot["MoTR_All_rho"], height=h, color="#b5532f", label="MoTR Mouse-Tracking (vs. Correctness)")
    ax.axvline(0, color="#333333", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(top_plot["Feature"], fontsize=9.5)
    ax.set_xlabel("Spearman Correlation with Comprehension Correctness (ρ)")
    ax.set_title("Behavioral Feature Validity Across Modalities (OneStop vs. MoTR)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("results/fig_feature_corr_comparison.png", dpi=300, bbox_inches="tight")
    print("Saved results/fig_feature_corr_comparison.png")


if __name__ == "__main__":
    main()