"""
main.py
End-to-end pipeline runner.

Pipeline:
  1. Generate synthetic Walmart-style dataset
  2. Engineer features
  3. Train XGBoost forecaster → evaluate directional accuracy
  4. Run EOQ inventory optimisation
  5. Export Power BI-ready Excel dashboard
"""

import os
import time

def banner(title):
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)


def main():
    banner("SUPPLY CHAIN FORECAST & INVENTORY OPTIMISATION")
    print("  Walmart-style retail | 45 stores | 99 departments")
    print("  XGBoost forecasting + EOQ optimisation")

    # ── Step 1: Generate data ─────────────────────────────────────────────────
    banner("STEP 1/4 — Generating dataset")
    os.makedirs("data", exist_ok=True)
    from data_generator import generate_weekly_sales, generate_store_features, generate_economic_features
    generate_weekly_sales()
    generate_store_features()
    generate_economic_features()

    # ── Step 2 & 3: Forecast ──────────────────────────────────────────────────
    banner("STEP 2/4 — Training XGBoost forecast model")
    t0 = time.time()
    from forecaster import run_forecast
    model, predictions, directional_acc = run_forecast()
    print(f"  Training time: {time.time() - t0:.1f}s")

    # ── Step 4: Inventory optimisation ────────────────────────────────────────
    banner("STEP 3/4 — Running EOQ inventory optimisation")
    from inventory_optimizer import run_inventory_optimization
    inv_results = run_inventory_optimization()

    # ── Step 5: Export dashboard ──────────────────────────────────────────────
    banner("STEP 4/4 — Exporting Power BI dashboard")
    from dashboard_exporter import export_dashboard
    export_dashboard()

    # ── Summary ───────────────────────────────────────────────────────────────
    banner("PIPELINE COMPLETE — KEY RESULTS")
    saving_pct = (
        (inv_results["Naive_Holding_Cost"].sum() - inv_results["Optimised_Holding_Cost"].sum())
        / inv_results["Naive_Holding_Cost"].sum() * 100
    )
    print(f"  Directional forecast accuracy : {directional_acc:.1%}")
    print(f"  Holding cost reduction        : {saving_pct:.1f}%")
    print(f"  Store-dept combinations       : {len(inv_results):,}")
    print(f"\n  Outputs:")
    print(f"    data/train.csv                   — raw sales data")
    print(f"    data/predictions.csv             — forecast vs actuals")
    print(f"    data/inventory_optimization.csv  — EOQ + reorder points")
    print(f"    data/powerbi_dashboard.xlsx      — Power BI ready dashboard")
    print(f"\n  Load data/powerbi_dashboard.xlsx into Power BI to view the dashboard.")
    print("=" * 55)


if __name__ == "__main__":
    main()
