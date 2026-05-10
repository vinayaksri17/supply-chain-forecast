"""
data_generator.py
Generates synthetic Walmart-style weekly sales data across stores and departments.
Mirrors the structure of the real Walmart Kaggle dataset.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

STORES      = 45
DEPARTMENTS = 99
WEEKS       = 143  # ~2.75 years, same as Kaggle dataset

DEPT_BASE_SALES = {i: np.random.uniform(5000, 80000) for i in range(1, DEPARTMENTS + 1)}

STORE_MULTIPLIERS = {i: np.random.uniform(0.6, 1.8) for i in range(1, STORES + 1)}

HOLIDAY_WEEKS = [
    "2010-02-12", "2010-09-10", "2010-11-26", "2010-12-31",
    "2011-02-11", "2011-09-09", "2011-11-25", "2011-12-30",
    "2012-02-10", "2012-09-07", "2012-11-23", "2012-12-28",
]

def generate_weekly_sales():
    rows = []
    start_date = datetime(2010, 2, 5)

    for week in range(WEEKS):
        date = start_date + timedelta(weeks=week)
        date_str = date.strftime("%Y-%m-%d")
        is_holiday = date_str in HOLIDAY_WEEKS

        # Seasonal multiplier — peaks in Nov/Dec
        month = date.month
        seasonal = 1.0
        if month in [11, 12]:
            seasonal = 1.35
        elif month in [7, 8]:
            seasonal = 1.10
        elif month in [1, 2]:
            seasonal = 0.85

        holiday_boost = 1.25 if is_holiday else 1.0

        for store in range(1, STORES + 1):
            for dept in range(1, DEPARTMENTS + 1):
                base = DEPT_BASE_SALES[dept] * STORE_MULTIPLIERS[store]
                noise = np.random.normal(1.0, 0.08)
                sales = base * seasonal * holiday_boost * noise
                sales = max(0, sales)

                rows.append({
                    "Store":        store,
                    "Dept":         dept,
                    "Date":         date_str,
                    "Weekly_Sales": round(sales, 2),
                    "IsHoliday":    is_holiday
                })

    df = pd.DataFrame(rows)
    df.to_csv("data/train.csv", index=False)
    print(f"[DATA] Generated {len(df):,} rows across {STORES} stores and {DEPARTMENTS} departments.")
    return df


def generate_store_features():
    store_types = {i: np.random.choice(["A", "B", "C"], p=[0.4, 0.35, 0.25])
                   for i in range(1, STORES + 1)}
    store_sizes = {
        i: (
            np.random.randint(150000, 220000) if store_types[i] == "A"
            else np.random.randint(80000, 150000) if store_types[i] == "B"
            else np.random.randint(35000, 80000)
        )
        for i in range(1, STORES + 1)
    }

    df = pd.DataFrame({
        "Store": list(store_types.keys()),
        "Type":  list(store_types.values()),
        "Size":  [store_sizes[i] for i in store_types.keys()]
    })
    df.to_csv("data/stores.csv", index=False)
    print(f"[DATA] Generated store features for {STORES} stores.")
    return df


def generate_economic_features():
    rows = []
    start_date = datetime(2010, 2, 5)

    for week in range(WEEKS):
        date = start_date + timedelta(weeks=week)
        rows.append({
            "Date":          date.strftime("%Y-%m-%d"),
            "Temperature":   round(np.random.uniform(20, 95), 2),
            "Fuel_Price":    round(np.random.uniform(2.5, 4.2), 3),
            "CPI":           round(np.random.uniform(125, 215), 4),
            "Unemployment":  round(np.random.uniform(5.5, 10.0), 3),
            "IsHoliday":     date.strftime("%Y-%m-%d") in HOLIDAY_WEEKS
        })

    df = pd.DataFrame(rows)
    df.to_csv("data/features.csv", index=False)
    print(f"[DATA] Generated macroeconomic features for {WEEKS} weeks.")
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    generate_weekly_sales()
    generate_store_features()
    generate_economic_features()
    print("[DATA] All datasets generated and saved to data/")
