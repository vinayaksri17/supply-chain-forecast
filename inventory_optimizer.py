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

        # Cycle stock only (EOQ / 2); safety stock is not included
        holding = holding_cost_per_year(q_star / 2)

        results.append({
            "Store":                store,
            "Dept":                 dept,
            "Avg_Weekly_Units":     round(avg_weekly, 1),
            "Annual_Demand_Units":  round(annual_demand, 0),
            "EOQ_Units":            round(q_star, 0),
            "Reorder_Point_Units":  round(rop, 0),
            "Safety_Stock_Units":   round(ss, 0),
            "Annual_Holding_Cost":  round(holding, 2),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv("data/inventory_optimization.csv", index=False)

    total_holding = results_df["Annual_Holding_Cost"].sum()

    print("\n" + "="*50)
    print("INVENTORY OPTIMISATION RESULTS")
    print("="*50)
    print(f"  Store-Dept combinations : {len(results_df):,}")
    print(f"  EOQ holding cost/yr     : ${total_holding:,.0f}")
    print("="*50)
    print("[INVENTORY] Results saved to data/inventory_optimization.csv")

    return results_df


if __name__ == "__main__":
    run_inventory_optimization()
