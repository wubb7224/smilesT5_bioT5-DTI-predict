import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import joblib

from sklearn.model_selection import KFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
    matthews_corrcoef
)


# =========================
# Fixed ensemble config
# =========================

XGB_WEIGHT = 0.62
LGB_WEIGHT = 0.38
ENSEMBLE_THRESHOLD = 0.39


# =========================
# Load data
# =========================

data = pd.read_csv("ncl_train_smilesT5_bioT5+_iter1.csv")

# Shuffle data
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Separate features and labels
# 关键：使用 float32，降低 XGBoost 内存占用
X = data.iloc[:, :-1].astype(np.float32).values
y = data.iloc[:, -1].astype(int).values

print("X shape:", X.shape)
print("X dtype:", X.dtype)


# =========================
# 10-fold cross-validation
# =========================

kf = KFold(n_splits=10, shuffle=True, random_state=42)

best_auc = 0
best_model_lgb = None
best_model_xgb = None

accuracies = []
auc_list = []
aupr_list = []
mcc_list = []

tp_list = []
fp_list = []
fn_list = []
tn_list = []

i = 0


for train_index, test_index in kf.split(X):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # =========================
    # LightGBM model
    # =========================

    model_lgb = lgb.LGBMClassifier(
        objective="binary",

        num_leaves=95,
        learning_rate=0.03,
        min_child_samples=10,
        feature_fraction=0.8,
        bagging_fraction=1.0,
        lambda_l1=0.0,
        lambda_l2=0.0,
        max_depth=-1,
        n_estimators=5000,
        min_split_gain=0.0,
        max_bin=255,
        bagging_freq=1,

        random_state=42,
        n_jobs=4,
        verbosity=-1
    )

    model_lgb.fit(X_train, y_train)
    y_prob_lgb = model_lgb.predict_proba(X_test)[:, 1]


    # =========================
    # XGBoost model
    # =========================

    model_xgb = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=7000,
        learning_rate=0.02,
        max_depth=12,
        min_child_weight=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        colsample_bylevel=1.0,
        colsample_bynode=1.0,
        gamma=1e-5,
        reg_alpha=0.05,
        reg_lambda=1.0,
        max_delta_step=0,
        scale_pos_weight=1.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )

    model_xgb.fit(X_train, y_train)
    y_prob_xgb = model_xgb.predict_proba(X_test)[:, 1]


    # =========================
    # Weighted ensemble
    # =========================

    y_prob_ensemble = (
        XGB_WEIGHT * y_prob_xgb +
        LGB_WEIGHT * y_prob_lgb
    )

    y_pred = (y_prob_ensemble >= ENSEMBLE_THRESHOLD).astype(int)


    # =========================
    # Metrics
    # =========================

    tp = ((y_pred == 1) & (y_test == 1)).sum()
    fp = ((y_pred == 1) & (y_test == 0)).sum()
    fn = ((y_pred == 0) & (y_test == 1)).sum()
    tn = ((y_pred == 0) & (y_test == 0)).sum()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_prob_ensemble)

    precision, recall, _ = precision_recall_curve(y_test, y_prob_ensemble)
    aupr_score = auc(recall, precision)

    mcc = matthews_corrcoef(y_test, y_pred)

    accuracies.append(accuracy)
    auc_list.append(auc_score)
    aupr_list.append(aupr_score)
    mcc_list.append(mcc)

    tp_list.append(tp)
    fp_list.append(fp)
    fn_list.append(fn)
    tn_list.append(tn)

    i += 1

    print(
        f"Fold {i}: "
        f"SN = {sensitivity:.4f}, "
        f"SP = {specificity:.4f}, "
        f"ACC = {accuracy:.4f}, "
        f"MCC = {mcc:.4f}, "
        f"AUC = {auc_score:.4f}, "
        f"AUPR = {aupr_score:.4f}"
    )

    # Save best fold models according to ensemble AUC
    if auc_score > best_auc:
        best_auc = auc_score
        best_model_lgb = model_lgb
        best_model_xgb = model_xgb


# =========================
# Save best models and ensemble config
# =========================

joblib.dump(best_model_lgb, "best_model_lgb.pkl")
joblib.dump(best_model_xgb, "best_model_xgb.pkl")

ensemble_config = {
    "xgb_weight": XGB_WEIGHT,
    "lgb_weight": LGB_WEIGHT,
    "threshold": ENSEMBLE_THRESHOLD,
    "best_auc": best_auc
}

joblib.dump(ensemble_config, "ensemble_config.pkl")


# =========================
# Average metrics
# =========================

mean_tp = np.mean(tp_list)
mean_fp = np.mean(fp_list)
mean_fn = np.mean(fn_list)
mean_tn = np.mean(tn_list)

sensitivity = mean_tp / (mean_tp + mean_fn) if (mean_tp + mean_fn) > 0 else 0
specificity = mean_tn / (mean_tn + mean_fp) if (mean_tn + mean_fp) > 0 else 0

mean_acc = np.mean(accuracies)
mean_auc = np.mean(auc_list)
mean_aupr = np.mean(aupr_list)
mean_mcc = np.mean(mcc_list)


print("\n===== 10-Fold Cross-Validation Results for Weighted LightGBM + XGBoost Ensemble =====")
print("XGBoost Weight:", XGB_WEIGHT)
print("LightGBM Weight:", LGB_WEIGHT)
print("Threshold:", ENSEMBLE_THRESHOLD)
print("Sensitivity (SN):", sensitivity)
print("Specificity (SP):", specificity)
print("Accuracy (ACC):", mean_acc)
print("Matthews Correlation Coefficient (MCC):", mean_mcc)
print("Average AUC:", mean_auc)
print("Average AUPR:", mean_aupr)

print("\nBest fold AUC:", best_auc)
print("Best models saved:")
print("best_model_lgb.pkl")
print("best_model_xgb.pkl")
print("ensemble_config.pkl")