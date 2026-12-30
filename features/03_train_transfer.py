import os
import re
import glob
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, roc_curve
)
import lightgbm as lgb

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

ALL_BEHAVIOR_FEATURES = [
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


def find_youden_threshold(y_true, probs):
    """Youden's J (maximizes Balanced Accuracy = (TPR + TNR)/2) on OOF predictions."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    t = float(thresholds[best_idx])
    return float(np.clip(t, 0.05, 0.95))


def compute_metrics(y_true, probs, threshold=0.50):
    preds = (probs >= threshold).astype(int)
    return {
        "Threshold": round(threshold, 3),
        "Accuracy": round(accuracy_score(y_true, preds), 4),
        "Precision": round(precision_score(y_true, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_true, preds, zero_division=0), 4),
        "F1_Pos": round(f1_score(y_true, preds, zero_division=0), 4),
        "Macro_F1": round(f1_score(y_true, preds, average="macro", zero_division=0), 4),
        "Bal_Accuracy": round(balanced_accuracy_score(y_true, preds), 4),
        "ROC_AUC": round(roc_auc_score(y_true, probs), 4),
    }


def make_models(pos_weight: float):
    models = {
        "LogisticRegression": LogisticRegression(C=0.2, class_weight="balanced", max_iter=1500, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=250, max_depth=8, min_samples_leaf=20,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=2.0, class_weight="balanced",
            random_state=42, verbose=-1
        ),
        "MLP_NeuralNet": MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=0.05, max_iter=300,
            early_stopping=True, random_state=42
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=250, learning_rate=0.03, max_depth=4,
            min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=2.0, scale_pos_weight=pos_weight,
            eval_metric="logloss", random_state=42, n_jobs=-1
        )
    else:
        models["HistGradBoost"] = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.03, max_depth=4, min_samples_leaf=40,
            l2_regularization=2.0, class_weight="balanced", random_state=42
        )
    return models


def main():
    onestop = pd.read_csv("data/processed/onestop_aligned.csv")
    motr = pd.read_csv("data/processed/motr_aligned.csv")

    os_df = (
        onestop[onestop["repeated_reading_trial"] == 0].copy().reset_index(drop=True)
        if "repeated_reading_trial" in onestop.columns
        else onestop.copy().reset_index(drop=True)
    )
    os_df["struggle"] = 1 - os_df["is_correct"]
    os_df["is_adv"] = os_df["difficulty_level"].astype(str).str.lower().str.startswith("adv").astype(int)
    motr["struggle"] = 1 - motr["is_correct"]

    avail_all = [f for f in ALL_BEHAVIOR_FEATURES if f in os_df.columns and f in motr.columns]
    os_df[avail_all] = os_df[avail_all].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    motr[avail_all] = motr[avail_all].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    sel_feats = avail_all
    if os.path.exists("results/selected_features.json"):
        with open("results/selected_features.json") as fp:
            cand = [f for f in json.load(fp).get("cross_modal_consistent_features", []) if f in avail_all]
            if len(cand) >= 4:
                sel_feats = cand

    y_os = os_df["struggle"].values
    y_diff = os_df["is_adv"].values
    y_mt = motr["struggle"].values
    groups_os = os_df["article_id"].values
    gkf = GroupKFold(n_splits=5)

    pos_w_str = float((y_os == 0).sum() / max(1, (y_os == 1).sum()))
    pos_w_dif = float((y_diff == 0).sum() / max(1, (y_diff == 1).sum()))

    X_os_all = os_df[avail_all].values
    X_os_sel = os_df[sel_feats].values
    X_mt_sel = motr[sel_feats].values

    rows = []
    oof_str, mt_str, oof_dif = {}, {}, {}

    # ------------------------------------------------------------------
    # TASK A: PURE-BEHAVIOR COGNITIVE LOAD / DIFFICULTY (OneStop Adv vs Ele)
    # ------------------------------------------------------------------
    print("Running Task A: Pure-Behavior Difficulty Detection (6 algorithms)...")
    for m_name in make_models(pos_w_dif):
        oof = np.zeros(len(y_diff))
        for tr, va in gkf.split(X_os_all, y_diff, groups_os):
            sc = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
            clf = make_models(pos_w_dif)[m_name]
            clf.fit(sc.fit_transform(X_os_all[tr]), y_diff[tr])
            oof[va] = clf.predict_proba(sc.transform(X_os_all[va]))[:, 1]
        t_opt = find_youden_threshold(y_diff, oof)
        oof_dif[m_name] = oof
        rows.append({"Setting": "A_OneStop_Difficulty_PureBehavior", "Model": m_name, **compute_metrics(y_diff, oof, t_opt)})

    top3_dif = sorted(oof_dif.keys(), key=lambda k: roc_auc_score(y_diff, oof_dif[k]), reverse=True)[:3]
    oof_dif_ens = np.mean([oof_dif[k] for k in top3_dif], axis=0)
    rows.append({
        "Setting": "A_OneStop_Difficulty_PureBehavior",
        "Model": f"Ensemble({','.join(top3_dif)})",
        **compute_metrics(y_diff, oof_dif_ens, find_youden_threshold(y_diff, oof_dif_ens)),
    })

    # ------------------------------------------------------------------
    # TASK B: COMPREHENSION STRUGGLE (Settings 1, 2, 3)
    # ------------------------------------------------------------------
    print("Running Task B: Comprehension Struggle (Settings 1, 2, 3 with Youden's J threshold)...")
    for m_name in make_models(pos_w_str):
        # Setting 1: OneStop In-Domain
        oof = np.zeros(len(y_os))
        for tr, va in gkf.split(X_os_all, y_os, groups_os):
            sc = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
            X_tr = sc.fit_transform(X_os_all[tr])
            X_va = sc.transform(X_os_all[va])
            y_tr = y_os[tr]
            if m_name == "MLP_NeuralNet" and HAS_SMOTE:
                X_tr, y_tr = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
            clf = make_models(pos_w_str)[m_name]
            clf.fit(X_tr, y_tr)
            oof[va] = clf.predict_proba(X_va)[:, 1]

        t_opt = find_youden_threshold(y_os, oof)
        oof_str[m_name] = oof
        rows.append({"Setting": "B1_OneStop_InDomain_Struggle", "Model": m_name, **compute_metrics(y_os, oof, t_opt)})

        # Setting 2: Zero-Shot Transfer (OneStop -> MoTR, selected cross-modal features)
        qt_o = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
        qt_m = QuantileTransformer(output_distribution="normal", n_quantiles=min(500, len(X_mt_sel)), random_state=42)
        X_tr_s = qt_o.fit_transform(X_os_sel)
        X_te_s = qt_m.fit_transform(X_mt_sel)
        y_tr_s = y_os
        if m_name == "MLP_NeuralNet" and HAS_SMOTE:
            X_tr_s, y_tr_s = SMOTE(random_state=42).fit_resample(X_tr_s, y_tr_s)

        clf_tr = make_models(pos_w_str)[m_name].fit(X_tr_s, y_tr_s)
        mt_p = clf_tr.predict_proba(X_te_s)[:, 1]
        mt_str[m_name] = mt_p
        # Prior-aligned threshold transfer (matches OOF positive-prediction percentile cleanly across domains)
        oof_pos_rate = float((oof >= t_opt).mean())
        t_mt = float(np.quantile(mt_p, 1.0 - oof_pos_rate))
        rows.append({"Setting": "B2_ZeroShot_OneStop_to_MoTR", "Model": m_name, **compute_metrics(y_mt, mt_p, t_mt)})

    # SMOTE ablation on LightGBM (Setting 1)
    if HAS_SMOTE:
        oof_sm = np.zeros(len(y_os))
        for tr, va in gkf.split(X_os_all, y_os, groups_os):
            sc = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
            X_tr_s, y_tr_s = SMOTE(random_state=42).fit_resample(sc.fit_transform(X_os_all[tr]), y_os[tr])
            clf_s = lgb.LGBMClassifier(
                n_estimators=250, learning_rate=0.03, max_depth=4, num_leaves=15,
                random_state=42, verbose=-1
            ).fit(X_tr_s, y_tr_s)
            oof_sm[va] = clf_s.predict_proba(sc.transform(X_os_all[va]))[:, 1]
        rows.append({
            "Setting": "B1_OneStop_InDomain_Struggle",
            "Model": "LightGBM+SMOTE",
            **compute_metrics(y_os, oof_sm, find_youden_threshold(y_os, oof_sm)),
        })

    # Soft-Voting Ensemble (Top-3 Struggle Models)
    top3_str = sorted(oof_str.keys(), key=lambda k: roc_auc_score(y_os, oof_str[k]), reverse=True)[:3]
    oof_ens = np.mean([oof_str[k] for k in top3_str], axis=0)
    mt_ens = np.mean([mt_str[k] for k in top3_str], axis=0)
    t_ens = find_youden_threshold(y_os, oof_ens)
    t_mt_ens = float(np.quantile(mt_ens, 1.0 - float((oof_ens >= t_ens).mean())))
    rows.append({"Setting": "B1_OneStop_InDomain_Struggle", "Model": f"Ensemble({','.join(top3_str)})", **compute_metrics(y_os, oof_ens, t_ens)})
    rows.append({"Setting": "B2_ZeroShot_OneStop_to_MoTR", "Model": f"Ensemble({','.join(top3_str)})", **compute_metrics(y_mt, mt_ens, t_mt_ens)})

    # Setting 3: Heuristic Baseline on MoTR
    heur_raw = 0.40 * motr["reread_word_rate"].values + 0.40 * motr["reg_rate"].values + 0.20 * motr["lexical_spike_rate"].values
    heur_p = (heur_raw - heur_raw.min()) / (heur_raw.max() - heur_raw.min() + 1e-8)
    t_heur = float(np.quantile(heur_p, 1.0 - y_os.mean()))
    rows.append({"Setting": "B3_Heuristic_Baseline_MoTR", "Model": "Rule_Heuristic", **compute_metrics(y_mt, heur_p, t_heur)})

    # Exact deployed live model benchmark (25 pure-behavior features, clipped [-3.5, 3.5], 50/50 LR + LightGBM)
    LIVE_FEATURES = [f for f in avail_all if f != "mean_first_logz"]
    X_os_live = os_df[LIVE_FEATURES].values
    oof_deployed = np.zeros(len(y_diff))
    for tr, va in gkf.split(X_os_live, y_diff, groups_os):
        sc_d = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
        X_tr_d = np.clip(sc_d.fit_transform(X_os_live[tr]), -3.5, 3.5)
        X_va_d = np.clip(sc_d.transform(X_os_live[va]), -3.5, 3.5)
        lr_d = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1500, random_state=42).fit(X_tr_d, y_diff[tr])
        lgb_d = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=2.0, class_weight="balanced",
            random_state=42, verbose=-1
        ).fit(X_tr_d, y_diff[tr])
        oof_deployed[va] = 0.5 * lr_d.predict_proba(X_va_d)[:, 1] + 0.5 * lgb_d.predict_proba(X_va_d)[:, 1]

    rows.append({
        "Setting": "A_OneStop_Difficulty_PureBehavior",
        "Model": "Deployed_Blend_LR+LGBM_25f",
        **compute_metrics(y_diff, oof_deployed, find_youden_threshold(y_diff, oof_deployed)),
    })

    res_df = pd.DataFrame(rows)
    res_df.to_csv("results/table3_model_benchmark.csv", index=False)
    print("\n" + "=" * 120)
    print("TABLE 3: CLEAN MULTI-ALGORITHM BENCHMARK (Youden's J Balanced Thresholds)")
    print("=" * 120)
    print(res_df.to_string(index=False))

    # Updated ROC Curve (Clean 4-Curve Publication Plot)
    best_dif_name = max(oof_dif.keys(), key=lambda k: roc_auc_score(y_diff, oof_dif[k]))
    best_os_name = max(oof_str.keys(), key=lambda k: roc_auc_score(y_os, oof_str[k]))
    best_mt_name = max(mt_str.keys(), key=lambda k: roc_auc_score(y_mt, mt_str[k]))

    plt.figure(figsize=(7.2, 5.4))
    for label, yt, yp, style, col in [
        (f"Task A: OneStop Difficulty ({best_dif_name}, AUC={roc_auc_score(y_diff, oof_dif[best_dif_name]):.3f})", y_diff, oof_dif[best_dif_name], "-", "#1565c0"),
        (f"Task B1: OneStop Struggle In-Domain ({best_os_name}, AUC={roc_auc_score(y_os, oof_str[best_os_name]):.3f})", y_os, oof_str[best_os_name], "-", "#d97706"),
        (f"Task B2: Zero-Shot Transfer -> MoTR ({best_mt_name}, AUC={roc_auc_score(y_mt, mt_str[best_mt_name]):.3f})", y_mt, mt_str[best_mt_name], "-", "#b5532f"),
        (f"Task B3: Heuristic Baseline on MoTR (AUC={roc_auc_score(y_mt, heur_p):.3f})", y_mt, heur_p, "--", "#6e6a61"),
    ]:
        fpr, tpr, _ = roc_curve(yt, yp)
        plt.plot(fpr, tpr, linestyle=style, color=col, lw=2.1, label=label)
    plt.plot([0, 1], [0, 1], "k:", lw=1.2, alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Cross-Modal Cognitive Load & Struggle Detection ROC Curves", fontweight="bold")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("results/roc_transfer.png", dpi=300, bbox_inches="tight")

    # Fixed Feature Importance Plot (No Clipped Title)
    fi_model = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=4, num_leaves=15,
        class_weight="balanced", random_state=42, verbose=-1
    ).fit(X_os_all, y_diff)
    imp = pd.Series(fi_model.feature_importances_, index=avail_all).sort_values(ascending=True).tail(15)
    plt.figure(figsize=(7.8, 5.4))
    imp.plot(kind="barh", color="#b5532f", edgecolor="#333", lw=0.5)
    plt.xlabel("Split Importance (Pure Behavioral Features)")
    plt.title("Top-15 Behavioral Feature Importances (OneStop)", fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/feature_importance.png", dpi=300, bbox_inches="tight")

    # ------------------------------------------------------------------
    # Compute Empirical Provo MoTR Word-Level Reference Priors (Fixated Words)
    # ------------------------------------------------------------------
    provo_files = glob.glob("data/motr/experiments/provo/**/reader_*_reading_measures.csv", recursive=True)
    if not provo_files:
        provo_files = glob.glob("data/motr/experiments/**/reader_*_reading_measures.csv", recursive=True)
    motr_words = pd.concat(
        [pd.read_csv(f, usecols=["word", "gaze_duration", "go_past_time", "total_duration"]) for f in provo_files],
        ignore_index=True,
    )
    for c in ["gaze_duration", "go_past_time", "total_duration"]:
        motr_words[c] = pd.to_numeric(motr_words[c], errors="coerce").fillna(0.0).clip(lower=0.0)
    motr_words["w_len"] = motr_words["word"].astype(str).apply(lambda w: max(1, len(re.sub(r"[^A-Za-z]", "", w))))

    def fit_prior(series, use_log=False):
        vals = series[series > 0].to_numpy(dtype=float)
        if use_log:
            vals = np.log1p(vals)
        return (round(float(vals.mean()), 4), round(float(vals.std(ddof=0)), 4))

    motr_priors = {
        "gaze_lin": fit_prior(motr_words["gaze_duration"], False),
        "gopast_lin": fit_prior(motr_words["go_past_time"], False),
        "total_lin": fit_prior(motr_words["total_duration"], False),
        "gaze_log": fit_prior(motr_words["gaze_duration"], True),
        "gopast_log": fit_prior(motr_words["go_past_time"], True),
        "total_log": fit_prior(motr_words["total_duration"], True),
        "gaze_char_log": fit_prior(motr_words["gaze_duration"] / motr_words["w_len"], True),
        "total_char_log": fit_prior(motr_words["total_duration"] / motr_words["w_len"], True),
    }
    print("\nEmpirical MoTR Reference Priors:", json.dumps(motr_priors))

    # ------------------------------------------------------------------
    # Save Live Pure-Behavior Cognitive Load Ensemble (LR + LightGBM)
    # ------------------------------------------------------------------
    qt_live = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
    X_live = np.clip(qt_live.fit_transform(os_df[LIVE_FEATURES].values), -3.5, 3.5)

    lr_live = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1500, random_state=42)
    lr_live.fit(X_live, y_diff)

    lgb_live = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=4, num_leaves=15,
        min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=2.0, class_weight="balanced",
        random_state=42, verbose=-1
    )
    lgb_live.fit(X_live, y_diff)

    with open("models/struggle_lgbm.pkl", "wb") as f:
        pickle.dump({
            "model_type": "cognitive_load_blend",
            "scaler": qt_live,
            "lr_model": lr_live,
            "lgb_model": lgb_live,
            "features": LIVE_FEATURES,
            "motr_priors": motr_priors,
        }, f)

    print(f"\nSaved live Task-A Cognitive Load blend ({len(LIVE_FEATURES)} pure-behavior features + empirical MoTR priors) to models/struggle_lgbm.pkl")
    print("Saved clean results/table3_model_benchmark.csv, roc_transfer.png, and feature_importance.png")


if __name__ == "__main__":
    main()