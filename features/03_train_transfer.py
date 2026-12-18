import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

# Pure behavioral features ONLY (dropped mean_word_len to eliminate text leakage)
BEHAVIOR_FEATURES = [
    "skip_rate", "reg_rate", "reread_word_rate",
    "mean_reread_ratio", "mean_gopast_ratio", "p90_gopast_ratio",
    "mean_gaze_z", "std_gaze_z", "p90_gaze_z",
    "mean_gopast_z", "p90_gopast_z", "mean_total_z", "p90_total_z",
    "lexical_spike_rate"
]

onestop = pd.read_csv("data/processed/onestop_aligned.csv")
motr = pd.read_csv("data/processed/motr_aligned.csv")

onestop["struggle"] = 1 - onestop["is_correct"]
motr["struggle"] = 1 - motr["is_correct"]
onestop[BEHAVIOR_FEATURES] = onestop[BEHAVIOR_FEATURES].fillna(0.0)
motr[BEHAVIOR_FEATURES] = motr[BEHAVIOR_FEATURES].fillna(0.0)

# ------------------------------------------------------------------
# 1. LEAK-FREE EXP 1: Unseen-Article Difficulty Detection (Pure Behavior)
# ------------------------------------------------------------------
print("=" * 65)
print("1. LEAK-FREE DIFFICULTY DETECTION (GroupKFold by article_id, Pure Behavior)")
print("=" * 65)
onestop["is_adv"] = onestop["difficulty_level"].astype(str).str.lower().str.startswith("adv").astype(int)
gkf_art = GroupKFold(n_splits=5)
oof_diff = np.zeros(len(onestop))
X_os = onestop[BEHAVIOR_FEATURES].values
y_diff = onestop["is_adv"].values

for tr, va in gkf_art.split(X_os, y_diff, onestop["article_id"].values):
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.04, num_leaves=31, class_weight="balanced", random_state=42, verbose=-1)
    clf.fit(X_os[tr], y_diff[tr])
    oof_diff[va] = clf.predict_proba(X_os[va])[:, 1]
print(f"  Pure-Behavior LightGBM (Unseen Articles) ROC-AUC: {roc_auc_score(y_diff, oof_diff):.4f}")

# ------------------------------------------------------------------
# 2. UNSUPERVISED DOMAIN ADAPTATION (Quantile Alignment: Eye -> Mouse)
# ------------------------------------------------------------------
print("\n" + "=" * 65)
print("2. UNSUPERVISED DOMAIN ADAPTATION (Quantile-Aligned Eye -> Mouse)")
print("=" * 65)
qt_os = QuantileTransformer(output_distribution="normal", random_state=42)
qt_mt = QuantileTransformer(output_distribution="normal", random_state=42)

# Align each modality's unlabeled feature distribution to N(0, 1)
X_os_aligned = qt_os.fit_transform(onestop[BEHAVIOR_FEATURES].values)
X_mt_aligned = qt_mt.fit_transform(motr[BEHAVIOR_FEATURES].values)

y_os = onestop["struggle"].values
y_mt = motr["struggle"].values

lr_uda = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_os_aligned, y_os)
lgb_uda = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, max_depth=4, num_leaves=15, class_weight="balanced", random_state=42, verbose=-1).fit(X_os_aligned, y_os)

print(f"  UDA Zero-Shot Logistic Regression (MoTR-ALL) : {roc_auc_score(y_mt, lr_uda.predict_proba(X_mt_aligned)[:, 1]):.4f}")
print(f"  UDA Zero-Shot LightGBM            (MoTR-ALL) : {roc_auc_score(y_mt, lgb_uda.predict_proba(X_mt_aligned)[:, 1]):.4f}")

for exp_name in ["provo", "attachment"]:
    mask = (motr["experiment"] == exp_name).values
    auc_lr = roc_auc_score(y_mt[mask], lr_uda.predict_proba(X_mt_aligned[mask])[:, 1])
    auc_lgb = roc_auc_score(y_mt[mask], lgb_uda.predict_proba(X_mt_aligned[mask])[:, 1])
    print(f"  UDA Zero-Shot [{exp_name:10s}] -> LR: {auc_lr:.4f} | LGBM: {auc_lgb:.4f}")

# ------------------------------------------------------------------
# 3. FEW-SHOT TRANSFER (Pretrained on OneStop + Calibrated on % of MoTR)
# ------------------------------------------------------------------
print("\n" + "=" * 65)
print("3. FEW-SHOT CALIBRATION CURVE (OneStop Init + Few-Shot MoTR)")
print("=" * 65)
rng = np.random.default_rng(42)
participants = motr["participant_id"].unique()
rng.shuffle(participants)
# Hold out 30% of MoTR participants as a strict unseen test set
split_idx = int(0.7 * len(participants))
pool_parts, test_parts = participants[:split_idx], participants[split_idx:]

test_mask = motr["participant_id"].isin(test_parts).values
X_test, y_test = X_mt_aligned[test_mask], y_mt[test_mask]

for frac in [0.05, 0.10, 0.25, 0.50, 1.0]:
    n_cal = max(2, int(len(pool_parts) * frac))
    cal_parts = pool_parts[:n_cal]
    cal_mask = motr["participant_id"].isin(cal_parts).values
    X_cal, y_cal = X_mt_aligned[cal_mask], y_mt[cal_mask]

    # Scratch model (MoTR only)
    m_scratch = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.04, max_depth=4, class_weight="balanced", random_state=42, verbose=-1)
    m_scratch.fit(X_cal, y_cal)
    auc_scratch = roc_auc_score(y_test, m_scratch.predict_proba(X_test)[:, 1])

    # Transfer model (OneStop + MoTR joint weighted training)
    X_joint = np.vstack([X_os_aligned, X_cal])
    y_joint = np.concatenate([y_os, y_cal])
    w_joint = np.concatenate([np.ones(len(y_os)) * 0.5, np.ones(len(y_cal)) * 2.0])
    m_transfer = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.04, max_depth=4, class_weight="balanced", random_state=42, verbose=-1)
    m_transfer.fit(X_joint, y_joint, sample_weight=w_joint)
    auc_transfer = roc_auc_score(y_test, m_transfer.predict_proba(X_test)[:, 1])

    print(f"  MoTR Calib {int(frac*100):3d}% ({n_cal:3d} users) | Scratch AUC: {auc_scratch:.4f} | Transfer AUC: {auc_transfer:.4f}")