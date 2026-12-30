import os
import re
import glob
import json
import pickle
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, roc_curve
)
import lightgbm as lgb

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

LIVE_FEATURES = [
    "skip_rate", "reg_rate", "reread_word_rate",
    "mean_reread_ratio", "second_pass_share",
    "mean_gopast_ratio", "p90_gopast_ratio", "gopast_excess_share",
    "mean_gaze_z", "std_gaze_z", "p90_gaze_z",
    "mean_gopast_z", "p90_gopast_z", "mean_total_z", "p90_total_z",
    "lexical_spike_rate",
    "mean_gaze_logz", "mean_gopast_logz",
    "mean_total_logz", "std_total_logz", "iqr_total_logz", "skew_total_logz",
    "mean_gaze_per_char_logz", "mean_total_per_char_logz", "extreme_spike_rate",
]


def find_youden_threshold(y_true, probs):
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    best_idx = int(np.argmax(tpr - fpr))
    return float(np.clip(thresholds[best_idx], 0.05, 0.95))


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


def make_lr(cfg):
    lr = LogisticRegression(
        C=cfg["C"],
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1500,
        random_state=42,
    )
    if cfg["interactions"]:
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
            ("lr", lr),
        ])
    return lr


def make_lgb(cfg):
    return lgb.LGBMClassifier(
        n_estimators=cfg["n_estimators"],
        learning_rate=cfg["learning_rate"],
        max_depth=cfg["max_depth"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        subsample=cfg["subsample"],
        subsample_freq=1 if cfg["subsample"] < 1.0 else 0,
        colsample_bytree=cfg["colsample_bytree"],
        reg_alpha=cfg["reg_alpha"],
        reg_lambda=cfg["reg_lambda"],
        min_split_gain=cfg["min_split_gain"],
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def eval_cv_oof(X, y, groups, builder_fn, cfg, gkf):
    oof = np.zeros(len(y))
    for tr, va in gkf.split(X, y, groups):
        sc = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
        X_tr = np.clip(sc.fit_transform(X[tr]), -3.5, 3.5)
        X_va = np.clip(sc.transform(X[va]), -3.5, 3.5)
        clf = builder_fn(cfg)
        clf.fit(X_tr, y[tr])
        oof[va] = clf.predict_proba(X_va)[:, 1]
    return oof


def compute_empirical_motr_priors():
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

    return {
        "gaze_lin": fit_prior(motr_words["gaze_duration"], False),
        "gopast_lin": fit_prior(motr_words["go_past_time"], False),
        "total_lin": fit_prior(motr_words["total_duration"], False),
        "gaze_log": fit_prior(motr_words["gaze_duration"], True),
        "gopast_log": fit_prior(motr_words["go_past_time"], True),
        "total_log": fit_prior(motr_words["total_duration"], True),
        "gaze_char_log": fit_prior(motr_words["gaze_duration"] / motr_words["w_len"], True),
        "total_char_log": fit_prior(motr_words["total_duration"] / motr_words["w_len"], True),
    }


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

    feats = [f for f in LIVE_FEATURES if f in os_df.columns and f in motr.columns]
    os_df[feats] = os_df[feats].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    motr[feats] = motr[feats].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    sel_feats = feats
    if os.path.exists("results/selected_features.json"):
        with open("results/selected_features.json") as fp:
            cand = [f for f in json.load(fp).get("cross_modal_consistent_features", []) if f in feats]
            if len(cand) >= 4:
                sel_feats = cand

    X_os = os_df[feats].values
    y_diff = os_df["is_adv"].values
    y_os = os_df["struggle"].values
    y_mt = motr["struggle"].values
    groups = os_df["article_id"].values
    gkf = GroupKFold(n_splits=5)

    # Baseline (untuned) configs matching previous 03_train_transfer.py
    base_lr_cfg = {"C": 0.2, "interactions": False}
    base_lgb_cfg = {
        "n_estimators": 250, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 15,
        "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 1.0, "reg_lambda": 2.0, "min_split_gain": 0.0,
    }

    print("=" * 90)
    print(f"TUNING 25-FEATURE LR + LIGHTGBM BLEND (N={len(y_diff):,}, 5-Fold GroupKFold by article_id)")
    print("=" * 90)

    # 1. Baseline Task A
    oof_lr_base = eval_cv_oof(X_os, y_diff, groups, make_lr, base_lr_cfg, gkf)
    oof_lgb_base = eval_cv_oof(X_os, y_diff, groups, make_lgb, base_lgb_cfg, gkf)
    oof_blend_base = 0.5 * oof_lr_base + 0.5 * oof_lgb_base
    auc_base_a = roc_auc_score(y_diff, oof_blend_base)
    print(f"Baseline Task A -> LR: {roc_auc_score(y_diff, oof_lr_base):.4f} | LGBM: {roc_auc_score(y_diff, oof_lgb_base):.4f} | 50/50 Blend: {auc_base_a:.4f}")

    # 2. Tune Logistic Regression (C + Pairwise Interactions)
    print("\n[Step 1/3] Tuning Logistic Regression (regularization C + pairwise interactions)...")
    lr_grid = [
        {"C": c, "interactions": inter}
        for inter in [False, True]
        for c in [0.003, 0.01, 0.03, 0.1, 0.2, 0.5, 1.0]
    ]
    best_lr_cfg, best_lr_auc, best_lr_oof = base_lr_cfg, -1.0, None
    for cfg in lr_grid:
        oof = eval_cv_oof(X_os, y_diff, groups, make_lr, cfg, gkf)
        auc = roc_auc_score(y_diff, oof)
        if auc > best_lr_auc:
            best_lr_auc, best_lr_cfg, best_lr_oof = auc, cfg, oof
    print(f"  Best LR -> AUC: {best_lr_auc:.4f} | cfg={best_lr_cfg}")

    # 3. Tune LightGBM (structured search with active bagging + regularization)
    print("\n[Step 2/3] Tuning LightGBM (depth, leaves, min_child_samples, bagging, regularization)...")
    lgb_candidates = [
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 3, "num_leaves": 7,  "min_child_samples": 40,  "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 2.0,  "min_split_gain": 0.0},
        {"n_estimators": 450, "learning_rate": 0.02, "max_depth": 3, "num_leaves": 7,  "min_child_samples": 60,  "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 5.0,  "min_split_gain": 0.01},
        {"n_estimators": 350, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 12, "min_child_samples": 50,  "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0,  "min_split_gain": 0.0},
        {"n_estimators": 500, "learning_rate": 0.02, "max_depth": 4, "num_leaves": 15, "min_child_samples": 80,  "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 10.0, "min_split_gain": 0.01},
        {"n_estimators": 400, "learning_rate": 0.02, "max_depth": 5, "num_leaves": 20, "min_child_samples": 80,  "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0,  "min_split_gain": 0.0},
        {"n_estimators": 500, "learning_rate": 0.02, "max_depth": 5, "num_leaves": 24, "min_child_samples": 120, "subsample": 0.75,"colsample_bytree": 0.6, "reg_alpha": 3.0, "reg_lambda": 10.0, "min_split_gain": 0.02},
        {"n_estimators": 350, "learning_rate": 0.03, "max_depth": 6, "num_leaves": 31, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 8.0,  "min_split_gain": 0.01},
        {"n_estimators": 600, "learning_rate": 0.015,"max_depth": 5, "num_leaves": 23, "min_child_samples": 60,  "subsample": 0.85,"colsample_bytree": 0.75,"reg_alpha": 0.5, "reg_lambda": 3.0,  "min_split_gain": 0.0},
        {"n_estimators": 400, "learning_rate": 0.025,"max_depth": 4, "num_leaves": 15, "min_child_samples": 30,  "subsample": 0.85,"colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0,  "min_split_gain": 0.0},
        {"n_estimators": 550, "learning_rate": 0.015,"max_depth": 6, "num_leaves": 28, "min_child_samples": 150, "subsample": 0.8, "colsample_bytree": 0.65,"reg_alpha": 5.0, "reg_lambda": 15.0, "min_split_gain": 0.02},
        {"n_estimators": 300, "learning_rate": 0.04, "max_depth": 4, "num_leaves": 10, "min_child_samples": 100, "subsample": 0.7, "colsample_bytree": 0.6, "reg_alpha": 1.0, "reg_lambda": 5.0,  "min_split_gain": 0.01},
        {"n_estimators": 700, "learning_rate": 0.015,"max_depth": 4, "num_leaves": 14, "min_child_samples": 90,  "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 6.0,  "min_split_gain": 0.0},
    ]
    best_lgb_cfg, best_lgb_auc, best_lgb_oof = base_lgb_cfg, -1.0, None
    for i, cfg in enumerate(lgb_candidates, 1):
        oof = eval_cv_oof(X_os, y_diff, groups, make_lgb, cfg, gkf)
        auc = roc_auc_score(y_diff, oof)
        print(f"  [{i:2d}/{len(lgb_candidates)}] depth={cfg['max_depth']} leaves={cfg['num_leaves']:2d} min_child={cfg['min_child_samples']:3d} lr={cfg['learning_rate']:.3f} n={cfg['n_estimators']} -> AUC: {auc:.4f}")
        if auc > best_lgb_auc:
            best_lgb_auc, best_lgb_cfg, best_lgb_oof = auc, cfg, oof
    print(f"  Best LGBM -> AUC: {best_lgb_auc:.4f} | cfg={best_lgb_cfg}")

    # 4. Tune Blend Weight w_LR using Out-Of-Fold Nested Selection (prevents blend-weight overfitting)
    print("\n[Step 3/3] Tuning LR/LightGBM blend weight (nested out-of-fold validation)...")
    nested_blend_oof = np.zeros(len(y_diff))
    fold_weights = []
    for tr, va in gkf.split(X_os, y_diff, groups):
        best_w, best_w_auc = 0.5, -1.0
        for w in np.linspace(0.0, 1.0, 21):
            p = w * best_lr_oof[tr] + (1.0 - w) * best_lgb_oof[tr]
            a = roc_auc_score(y_diff[tr], p)
            if a > best_w_auc:
                best_w_auc, best_w = a, float(w)
        fold_weights.append(best_w)
        nested_blend_oof[va] = best_w * best_lr_oof[va] + (1.0 - best_w) * best_lgb_oof[va]

    final_w_lr = round(float(np.mean(fold_weights)), 2)
    auc_tuned_a = roc_auc_score(y_diff, nested_blend_oof)
    print(f"  Fold optimal w_LR: {[round(w, 2) for w in fold_weights]} -> Final w_LR = {final_w_lr:.2f}")
    print(f"  Tuned Blend Task A AUC: {auc_tuned_a:.4f} (Delta vs Baseline: {auc_tuned_a - auc_base_a:+.4f})")

    # 5. Also evaluate Before vs After on Task B (Comprehension Struggle: OneStop In-Domain + Zero-Shot MoTR)
    oof_b_base_lr = eval_cv_oof(X_os, y_os, groups, make_lr, base_lr_cfg, gkf)
    oof_b_base_lgb = eval_cv_oof(X_os, y_os, groups, make_lgb, base_lgb_cfg, gkf)
    oof_b_base = 0.5 * oof_b_base_lr + 0.5 * oof_b_base_lgb

    # Tune simple LR C & LGBM on Task B for fair comparison
    best_b_lr_cfg, best_b_lr_oof, best_b_lr_auc = base_lr_cfg, None, -1.0
    for c in [0.003, 0.01, 0.03, 0.1, 0.2, 0.5]:
        cfg = {"C": c, "interactions": False}
        oof = eval_cv_oof(X_os, y_os, groups, make_lr, cfg, gkf)
        if roc_auc_score(y_os, oof) > best_b_lr_auc:
            best_b_lr_auc, best_b_lr_cfg, best_b_lr_oof = roc_auc_score(y_os, oof), cfg, oof

    oof_b_tuned_lgb = eval_cv_oof(X_os, y_os, groups, make_lgb, best_lgb_cfg, gkf)
    oof_b_tuned = 0.7 * best_b_lr_oof + 0.3 * oof_b_tuned_lgb

    # Zero-shot MoTR transfer (Before vs After on selected cross-modal features)
    qt_o = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
    qt_m = QuantileTransformer(output_distribution="normal", n_quantiles=min(500, len(motr)), random_state=42)
    X_os_s = np.clip(qt_o.fit_transform(os_df[sel_feats].values), -3.5, 3.5)
    X_mt_s = np.clip(qt_m.fit_transform(motr[sel_feats].values), -3.5, 3.5)

    p_mt_base = 0.5 * make_lr(base_lr_cfg).fit(X_os_s, y_os).predict_proba(X_mt_s)[:, 1] + \
                0.5 * make_lgb(base_lgb_cfg).fit(X_os_s, y_os).predict_proba(X_mt_s)[:, 1]
    p_mt_tuned = 0.7 * make_lr(best_b_lr_cfg).fit(X_os_s, y_os).predict_proba(X_mt_s)[:, 1] + \
                 0.3 * make_lgb(best_lgb_cfg).fit(X_os_s, y_os).predict_proba(X_mt_s)[:, 1]

    t_b_base = find_youden_threshold(y_os, oof_b_base)
    t_b_tuned = find_youden_threshold(y_os, oof_b_tuned)
    t_mt_base = float(np.quantile(p_mt_base, 1.0 - float((oof_b_base >= t_b_base).mean())))
    t_mt_tuned = float(np.quantile(p_mt_tuned, 1.0 - float((oof_b_tuned >= t_b_tuned).mean())))

    ablation_rows = [
        {"Task": "Task A: Passage Difficulty (25f)", "Stage": "Before_Tuning", "Model": "LR_Base", **compute_metrics(y_diff, oof_lr_base, find_youden_threshold(y_diff, oof_lr_base))},
        {"Task": "Task A: Passage Difficulty (25f)", "Stage": "After_Tuning",  "Model": "LR_Tuned", **compute_metrics(y_diff, best_lr_oof, find_youden_threshold(y_diff, best_lr_oof))},
        {"Task": "Task A: Passage Difficulty (25f)", "Stage": "Before_Tuning", "Model": "LGBM_Base", **compute_metrics(y_diff, oof_lgb_base, find_youden_threshold(y_diff, oof_lgb_base))},
        {"Task": "Task A: Passage Difficulty (25f)", "Stage": "After_Tuning",  "Model": "LGBM_Tuned", **compute_metrics(y_diff, best_lgb_oof, find_youden_threshold(y_diff, best_lgb_oof))},
        {"Task": "Task A: Passage Difficulty (25f)", "Stage": "Before_Tuning", "Model": "Blend_LR+LGBM_Base(0.50)", **compute_metrics(y_diff, oof_blend_base, find_youden_threshold(y_diff, oof_blend_base))},
        {"Task": "Task A: Passage Difficulty (25f)", "Stage": "After_Tuning",  "Model": f"Blend_LR+LGBM_Tuned({final_w_lr:.2f})", **compute_metrics(y_diff, nested_blend_oof, find_youden_threshold(y_diff, nested_blend_oof))},
        {"Task": "Task B1: OneStop Struggle (25f)",  "Stage": "Before_Tuning", "Model": "Blend_LR+LGBM_Base", **compute_metrics(y_os, oof_b_base, t_b_base)},
        {"Task": "Task B1: OneStop Struggle (25f)",  "Stage": "After_Tuning",  "Model": "Blend_LR+LGBM_Tuned", **compute_metrics(y_os, oof_b_tuned, t_b_tuned)},
        {"Task": "Task B2: Zero-Shot MoTR",          "Stage": "Before_Tuning", "Model": "Blend_LR+LGBM_Base", **compute_metrics(y_mt, p_mt_base, t_mt_base)},
        {"Task": "Task B2: Zero-Shot MoTR",          "Stage": "After_Tuning",  "Model": "Blend_LR+LGBM_Tuned", **compute_metrics(y_mt, p_mt_tuned, t_mt_tuned)},
    ]

    ab_df = pd.DataFrame(ablation_rows)
    ab_df.to_csv("results/table3b_tuning_ablation.csv", index=False)

    print("\n" + "=" * 120)
    print("TABLE 3B: HYPERPARAMETER TUNING ABLATION (BEFORE VS. AFTER)")
    print("=" * 120)
    print(ab_df.to_string(index=False))

    # 6. Refit Winning Tuned Blend on Full First-Pass OneStop & Save to Live App Model Bundle
    if auc_tuned_a >= auc_base_a:
        qt_live = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=42)
        X_live = np.clip(qt_live.fit_transform(X_os), -3.5, 3.5)
        lr_live = make_lr(best_lr_cfg).fit(X_live, y_diff)
        lgb_live = make_lgb(best_lgb_cfg).fit(X_live, y_diff)
        motr_priors = compute_empirical_motr_priors()

        with open("models/struggle_lgbm.pkl", "wb") as f:
            pickle.dump({
                "model_type": "cognitive_load_blend",
                "scaler": qt_live,
                "lr_model": lr_live,
                "lgb_model": lgb_live,
                "blend_weight_lr": final_w_lr,
                "features": feats,
                "motr_priors": motr_priors,
                "best_lr_cfg": best_lr_cfg,
                "best_lgb_cfg": best_lgb_cfg,
            }, f)

        with open("results/tuned_model_config.json", "w") as fp:
            json.dump({
                "task_a_baseline_auc": round(float(auc_base_a), 4),
                "task_a_tuned_auc": round(float(auc_tuned_a), 4),
                "blend_weight_lr": final_w_lr,
                "best_lr_cfg": best_lr_cfg,
                "best_lgb_cfg": best_lgb_cfg,
                "motr_priors": motr_priors,
            }, fp, indent=2)

        print(f"\nUpdated models/struggle_lgbm.pkl with tuned LR + LightGBM blend (w_LR={final_w_lr:.2f}, CV AUC={auc_tuned_a:.4f})!")
    else:
        print("\nBaseline remained stronger — kept existing models/struggle_lgbm.pkl unchanged.")


if __name__ == "__main__":
    main()