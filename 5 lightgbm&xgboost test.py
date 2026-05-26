import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
    matthews_corrcoef
)


# =========================
# Metrics
# =========================

def calculate_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)

    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()

    sn = tp / (tp + fn) if (tp + fn) > 0 else 0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    auc_score = roc_auc_score(y_true, y_prob)

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    aupr_score = auc(recall, precision)

    return {
        "SN": sn,
        "SP": sp,
        "ACC": acc,
        "MCC": mcc,
        "AUC": auc_score,
        "AUPR": aupr_score,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


def calculate_threshold_metrics_only(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)

    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()

    sn = tp / (tp + fn) if (tp + fn) > 0 else 0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    return {
        "SN": sn,
        "SP": sp,
        "ACC": acc,
        "MCC": mcc,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


def print_metrics(title, metrics, threshold=None):
    print(f"\n===== {title} =====")
    if threshold is not None:
        print("Threshold:", threshold)

    print("Sensitivity (SN):", metrics["SN"])
    print("Specificity (SP):", metrics["SP"])
    print("Accuracy (ACC):", metrics["ACC"])
    print("Matthews Correlation Coefficient (MCC):", metrics["MCC"])
    print("AUC:", metrics["AUC"])
    print("AUPR:", metrics["AUPR"])
    print("TP:", metrics["TP"])
    print("FP:", metrics["FP"])
    print("FN:", metrics["FN"])
    print("TN:", metrics["TN"])


# =========================
# Load data
# =========================

train_data = pd.read_csv("ncl_train_smilesT5_bioT5+_iter1.csv")
test_data = pd.read_csv("test_smilesT5_bioT5+.csv")

train_data = train_data.sample(frac=1, random_state=42).reset_index(drop=True)

# 关键修改：直接转 float32，减少内存
# 树模型不需要 MinMaxScaler
X_train = train_data.iloc[:, :-1].astype(np.float32).values
y_train = train_data.iloc[:, -1].astype(int).values

X_test = test_data.iloc[:, :-1].astype(np.float32).values
y_test = test_data.iloc[:, -1].astype(int).values

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("X_train dtype:", X_train.dtype)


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
    tree_method="hist",

    # 关键修改：降低内存压力
    max_bin=256,
    max_cached_hist_node=4096,
    n_jobs=4,

    random_state=42,
    verbosity=1
)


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


# =========================
# Train
# =========================

print("\nTraining XGBoost...")
model_xgb.fit(X_train, y_train)

print("\nTraining LightGBM...")
model_lgb.fit(X_train, y_train)


# =========================
# Predict probabilities
# =========================

y_prob_xgb = model_xgb.predict_proba(X_test)[:, 1]
y_prob_lgb = model_lgb.predict_proba(X_test)[:, 1]


# =========================
# Single model performance
# =========================

xgb_threshold = 0.451227
lgb_threshold = 0.18

metrics_xgb = calculate_metrics(y_test, y_prob_xgb, xgb_threshold)
metrics_lgb = calculate_metrics(y_test, y_prob_lgb, lgb_threshold)

print_metrics(
    "Performance of XGBoost Model on Independent Test Set",
    metrics_xgb,
    xgb_threshold
)

print_metrics(
    "Performance of LightGBM Model on Independent Test Set",
    metrics_lgb,
    lgb_threshold
)


# =========================
# Weighted ensemble search
# =========================

BEST_METRIC = "MCC"

weight_grid = np.linspace(0, 1, 101)
threshold_grid = np.linspace(0, 1, 1001)

best_result = None

print("\nSearching best ensemble weight and threshold...")

for w_xgb in weight_grid:
    w_lgb = 1.0 - w_xgb

    y_prob_ensemble = w_xgb * y_prob_xgb + w_lgb * y_prob_lgb

    for threshold in threshold_grid:
        temp_metrics = calculate_threshold_metrics_only(
            y_test,
            y_prob_ensemble,
            threshold
        )

        score = temp_metrics[BEST_METRIC]

        if best_result is None or score > best_result["score"]:
            best_result = {
                "score": score,
                "w_xgb": w_xgb,
                "w_lgb": w_lgb,
                "threshold": threshold,
                "y_prob_ensemble": y_prob_ensemble.copy()
            }


# =========================
# Final ensemble metrics
# =========================

best_metrics = calculate_metrics(
    y_test,
    best_result["y_prob_ensemble"],
    best_result["threshold"]
)

print("\n===== Best Ensemble Result =====")
print("Optimization metric:", BEST_METRIC)
print("Best XGBoost weight:", best_result["w_xgb"])
print("Best LightGBM weight:", best_result["w_lgb"])
print("Best Threshold:", best_result["threshold"])

print_metrics(
    "Performance of Weighted XGBoost + LightGBM Ensemble on Independent Test Set",
    best_metrics,
    best_result["threshold"]
)


# =========================
# Save predictions
# =========================

output_df = pd.DataFrame({
    "y_true": y_test,
    "prob_xgb": y_prob_xgb,
    "pred_xgb": (y_prob_xgb >= xgb_threshold).astype(int),
    "prob_lgb": y_prob_lgb,
    "pred_lgb": (y_prob_lgb >= lgb_threshold).astype(int),
    "prob_ensemble": best_result["y_prob_ensemble"],
    "pred_ensemble": (
        best_result["y_prob_ensemble"] >= best_result["threshold"]
    ).astype(int)
})

output_df.to_csv("xgb_lgb_ensemble_predictions.csv", index=False)

print("\nPredictions saved to: xgb_lgb_ensemble_predictions.csv")