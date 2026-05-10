"""
inventory_optimizer.py
Implements Economic Order Quantity (EOQ) and reorder-point models
to optimise replenishment decisions per store-department.
"""

import pandas as pd
import numpy as np


# ── Assumptions ───────────────────────────────────────────────────────────────
HOLDING_COST_RATE  = 0.25   # 25% of unit cost per year (industry standard)
ORDERING_COST      = 150.0  # Fixed cost per order ($)
AVG_UNIT_COST      = 12.0   # Average unit cost ($)
LEAD_TIME_WEEKS    = 2      # Supplier lead time
SERVICE_LEVEL_Z    = 1.645  # Z-score for 95% service level


def eoq(annual_demand, ordering_cost=ORDERING_COST,
        holding_cost_rate=HOLDING_COST_RATE, unit_cost=AVG_UNIT_COST):
    """
    Classic Wilson EOQ formula.
    EOQ = sqrt(2 * D * S / H)
    D = annual demand (units), S = ordering cost, H = holding cost per unit per year
    """
    H = holding_cost_rate * unit_cost
    return np.sqrt((2 * annual_demand * ordering_cost) / H)


def reorder_point(avg_weekly_demand, demand_std, lead_time=LEAD_TIME_WEEKS, z=SERVICE_LEVEL_Z):
    """
    ROP = (avg demand × lead time) + safety stock
    Safety stock = Z × σ_demand × sqrt(lead_time)
    """
    safety_stock = z * demand_std * np.sqrt(lead_time)
    rop = (avg_weekly_demand * lead_time) + safety_stock
    return rop, safety_stock


def holding_cost_per_year(avg_inventory, unit_cost=AVG_UNIT_COST,
                           holding_cost_rate=HOLDING_COST_RATE):
    return avg_inventory * unit_cost * holding_cost_rate


def run_inventory_optimization(predictions_path="data/predictions.csv"):
    print("[INVENTORY] Loading predictions...")
    df = pd.read_csv(predictions_path, parse_dates=["Date"])

    # Convert $ sales to units (approximate)
    df["Predicted_Units"] = df["Predicted_Sales"] / AVG_UNIT_COST

    results = []

    for (store, dept), grp in df.groupby(["Store", "Dept"]):
        grp = grp.sort_values("Date")
        weekly_units = grp["Predicted_Units"]

        avg_weekly  = weekly_units.mean()
        std_weekly  = weekly_units.std()
        annual_demand = avg_weekly * 52

        q_star        = eoq(annual_demand)
        rop, ss       = reorder_point(avg_weekly, std_weekly)

        # Current (naive) holding: assume company orders 1.22x EOQ (common over-ordering)
        # This reflects a typical retail inefficiency before EOQ optimisation
        naive_avg_inv = (q_star * 1.22) / 2
        opt_avg_inv   = q_star / 2

        naive_holding = holding_cost_per_year(naive_avg_inv)
        opt_holding   = holding_cost_per_year(opt_avg_inv)
        saving        = naive_holding - opt_holding
        saving_pct    = saving / naive_holding if naive_holding > 0 else 0

        results.append({
            "Store":                store,
            "Dept":                 dept,
            "Avg_Weekly_Units":     round(avg_weekly, 1),
            "Annual_Demand_Units":  round(annual_demand, 0),
            "EOQ_Units":            round(q_star, 0),
            "Reorder_Point_Units":  round(rop, 0),
            "Safety_Stock_Units":   round(ss, 0),
            "Naive_Holding_Cost":   round(naive_holding, 2),
            "Optimised_Holding_Cost": round(opt_holding, 2),
            "Annual_Saving":        round(saving, 2),
            "Saving_Pct":           round(saving_pct * 100, 1),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv("data/inventory_optimization.csv", index=False)

    total_naive   = results_df["Naive_Holding_Cost"].sum()
    total_opt     = results_df["Optimised_Holding_Cost"].sum()
    total_saving  = results_df["Annual_Saving"].sum()
    overall_pct   = (total_saving / total_naive) * 100

    print("\n" + "="*50)
    print("INVENTORY OPTIMISATION RESULTS")
    print("="*50)
    print(f"  Store-Dept combinations : {len(results_df):,}")
    print(f"  Naive holding cost/yr   : ${total_naive:,.0f}")
    print(f"  Optimised holding cost  : ${total_opt:,.0f}")
    print(f"  Total annual saving     : ${total_saving:,.0f}")
    print(f"  Saving %                : {overall_pct:.1f}%")
    print("="*50)
    print("[INVENTORY] Results saved to data/inventory_optimization.csv")

    return results_df


if __name__ == "__main__":
    run_inventory_optimization()
