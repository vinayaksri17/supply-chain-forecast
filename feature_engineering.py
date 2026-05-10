"""
feature_engineering.py
Builds model-ready features from raw sales, store, and economic data.
"""

import pandas as pd
import numpy as np


def load_data():
    sales    = pd.read_csv("data/train.csv", parse_dates=["Date"])
    stores   = pd.read_csv("data/stores.csv")
    features = pd.read_csv("data/features.csv", parse_dates=["Date"])
    return sales, stores, features


def build_features(sales, stores, features):
    df = sales.merge(stores, on="Store", how="left")
    df = df.merge(features.drop(columns=["IsHoliday"]), on="Date", how="left")

    # Date features
    df["Week"]  = df["Date"].dt.isocalendar().week.astype(int)
    df["Month"] = df["Date"].dt.month
    df["Year"]  = df["Date"].dt.year
    df["Quarter"] = df["Date"].dt.quarter

    # Lag features (previous 1, 2, 4 weeks)
    df = df.sort_values(["Store", "Dept", "Date"])
    for lag in [1, 2, 4]:
        df[f"Sales_Lag_{lag}w"] = (
            df.groupby(["Store", "Dept"])["Weekly_Sales"]
            .shift(lag)
        )

    # Rolling mean (4-week and 12-week)
    for window in [4, 12]:
        df[f"Sales_RollingMean_{window}w"] = (
            df.groupby(["Store", "Dept"])["Weekly_Sales"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )

    # Encode store type
    df["Type_Enc"] = df["Type"].map({"A": 0, "B": 1, "C": 2})

    # Holiday flag as int
    df["IsHoliday"] = df["IsHoliday"].astype(int)

    df = df.dropna(subset=[c for c in df.columns if "Lag" in c or "Rolling" in c])

    feature_cols = [
        "Store", "Dept", "Week", "Month", "Year", "Quarter",
        "IsHoliday", "Type_Enc", "Size",
        "Temperature", "Fuel_Price", "CPI", "Unemployment",
        "Sales_Lag_1w", "Sales_Lag_2w", "Sales_Lag_4w",
        "Sales_RollingMean_4w", "Sales_RollingMean_12w",
    ]

    X = df[feature_cols]
    y = df["Weekly_Sales"]
    meta = df[["Store", "Dept", "Date", "Weekly_Sales"]]

    print(f"[FEATURES] Built feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")
    return X, y, meta, feature_cols


if __name__ == "__main__":
    sales, stores, features = load_data()
    X, y, meta, cols = build_features(sales, stores, features)
    print(f"[FEATURES] Feature columns: {cols}")
