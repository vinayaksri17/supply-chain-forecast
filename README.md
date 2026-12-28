# Retail Supply Chain Demand Forecasting & Inventory Optimisation

End-to-end supply chain analytics pipeline built on a synthetic Walmart-style dataset (45 stores, 99 departments, ~637K rows). Combines XGBoost demand forecasting with EOQ inventory optimisation and exports a Power BI-ready dashboard.

## What It Does

- **Generates** a synthetic weekly sales dataset mirroring the structure of the Walmart Kaggle competition dataset — 45 stores, 99 departments, 143 weeks, with seasonal patterns, holiday boosts, and macroeconomic features
- **Forecasts** weekly sales per store-department using XGBoost with lag features, rolling averages, and seasonal signals — ~74% directional accuracy on week-over-week change (synthetic data)
- **Optimises** inventory replenishment using Economic Order Quantity (EOQ) and reorder-point models at the store-department level — reports the holding cost of each policy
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

## Real-Data Backtest

`real_data_backtest.py` tests the approach on real weekly sales: 811 products over 52 weeks from the [UCI Sales Transactions Weekly dataset](https://archive.ics.uci.edu/dataset/396/sales+transactions+dataset+weekly). Features are built with SQL window functions. Weeks 12-31 train the model, 32-41 are used for tuning, and 42-51 are held out for testing.

| Result on the 10 test weeks | Value |
|---|---|
| Forecast error (WAPE), XGBoost vs 8-week average | 25.8% vs 26.0% |
| Relative error reduction | 0.9% (95% CI: -0.5% to 2.1%), not significant |
| Average stock vs a fixed weeks-of-cover rule | 11% lower (95% CI: 8% to 14%) |
| Fill rate, model policy vs fixed cover | 93.3% vs 93.0% |

Most of the stock reduction comes from sizing safety stock by each product's variability: the 8-week average with safety stock cuts stock by 10.7%, at a 92.7% fill rate. The simulation assumes a 2-week lead time, weekly review and lost sales. Policies were tuned to a 95% fill rate on the tuning weeks, and all fell short of it on the test weeks.

```bash
python real_data_backtest.py path/to/Sales_Transactions_Dataset_Weekly.csv
```

## Stack

Python | XGBoost | pandas | scikit-learn | openpyxl | Power BI

## Key Results

| Metric | Value |
|---|---|
| Stores | 45 |
| Departments | 99 |
| Forecast directional accuracy (synthetic data) | ~74% |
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
