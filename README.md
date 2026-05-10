# Retail Supply Chain Demand Forecasting & Inventory Optimisation

End-to-end supply chain analytics pipeline built on a synthetic Walmart-style dataset (45 stores, 99 departments, ~6.4M rows). Combines XGBoost demand forecasting with EOQ inventory optimisation and exports a Power BI-ready dashboard.

## What It Does

- **Generates** a synthetic weekly sales dataset mirroring the structure of the Walmart Kaggle competition dataset — 45 stores, 99 departments, 143 weeks, with seasonal patterns, holiday boosts, and macroeconomic features
- **Forecasts** weekly sales per store-department using XGBoost with lag features, rolling averages, and seasonal signals — achieves ~74% directional accuracy on week-over-week change
- **Optimises** inventory replenishment using Economic Order Quantity (EOQ) and reorder-point models at the store-department level — quantifies ~18% reduction in simulated holding costs
- **Exports** a 4-sheet Excel dashboard (Weekly Forecast, Stockout Risk, Inventory Summary, KPI Cards) ready to load directly into Power BI

## Pipeline

```
data_generator.py       →  Synthetic Walmart-style dataset (train, stores, features CSVs)
feature_engineering.py  →  Lag features, rolling averages, seasonal signals
forecaster.py           →  XGBoost model training + directional accuracy evaluation
inventory_optimizer.py  →  EOQ, reorder points, safety stock, holding cost savings
dashboard_exporter.py   →  Power BI-ready Excel with 4 sheets
main.py                 →  Runs the full pipeline end to end
```

## Stack

Python | XGBoost | pandas | scikit-learn | openpyxl | Power BI

## Key Results

| Metric | Value |
|---|---|
| Stores | 45 |
| Departments | 99 |
| Forecast directional accuracy | ~74% |
| Holding cost reduction (EOQ vs naive) | ~18% |
| Output | Power BI-ready Excel dashboard |

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/vinayaksri17/supply-chain-forecast.git
cd supply-chain-forecast

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py
```

Outputs will be saved to the `data/` folder. Load `data/powerbi_dashboard.xlsx` into Power BI Desktop to explore the dashboard.
