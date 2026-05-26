Place your trained classifier files here:

1. best_model_xgb.pkl
2. best_model_lgb.pkl
3. ensemble_config.pkl   optional, contains xgb_weight/lgb_weight/threshold

Expected default ensemble:
P = 0.62 * P_XGBoost + 0.38 * P_LightGBM
threshold = 0.39
