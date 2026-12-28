"""
forecaster.py
Trains an XGBoost model to forecast weekly sales per store-department.
Evaluates directional accuracy and outputs predictions.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import os
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from feature_engineering import load_data, build_features


def train_model(X_train, y_train):
    model = xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    return model


def directional_accuracy(y_true, y_pred, y_prev):
    """
    Measures whether the model correctly predicts the direction of week-over-week change.
    True direction: did sales go up or down vs last week?
    """
    actual_dir = np.sign(y_true.values - y_prev.values)
    pred_dir   = np.sign(y_pred - y_prev.values)
    correct    = (actual_dir == pred_dir) & (actual_dir != 0)
    return correct.sum() / (actual_dir != 0).sum()


def run_forecast():
    print("[MODEL] Loading data...")
    sales, stores, features = load_data()

    print("[MODEL] Engineering features...")
    X, y, meta, feature_cols = build_features(sales, stores, features)

    # Time-based train/test split — last 20% of weeks as test
    cutoff = meta["Date"].quantile(0.80)
    train_mask = meta["Date"] <= cutoff
    test_mask  = meta["Date"] >  cutoff

    X_train, y_train = X[train_mask], y[train_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]
    meta_test        = meta[test_mask].copy()

    print(f"[MODEL] Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    print("[MODEL] Training XGBoost...")
    model = train_model(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_prev = X_test["Sales_Lag_1w"]

    # Metrics
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    da   = directional_accuracy(y_test, y_pred, y_prev)

    print("\n" + "="*50)
    print("MODEL PERFORMANCE")
    print("="*50)
    print(f"  MAE               : ${mae:,.2f}")
    print(f"  RMSE              : ${rmse:,.2f}")
    print(f"  Directional Acc.  : {da:.1%}")
    print("="*50 + "\n")

    # Feature importance
    fi = pd.Series(model.feature_importances_, index=feature_cols)
    fi = fi.sort_values(ascending=False)
    print("[MODEL] Top 5 features:")
    for feat, score in fi.head(5).items():
        print(f"  {feat:<30} {score:.4f}")

    # Save predictions
    meta_test = meta_test.reset_index(drop=True)
    meta_test["Predicted_Sales"] = y_pred
    meta_test["Prev_Sales"]      = y_prev.values
    meta_test["Error"]           = meta_test["Weekly_Sales"] - meta_test["Predicted_Sales"]
    meta_test.to_csv("data/predictions.csv", index=False)
    print("\n[MODEL] Predictions saved to data/predictions.csv")

    # Save model
    os.makedirs("model", exist_ok=True)
    with open("model/xgb_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("[MODEL] Model saved to model/xgb_model.pkl")

    return model, meta_test, da


if __name__ == "__main__":
    run_forecast()
