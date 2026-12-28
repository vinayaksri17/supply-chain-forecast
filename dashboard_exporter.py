"""
dashboard_exporter.py
Prepares clean, analysis-ready Excel outputs for Power BI ingestion.
Produces four sheets:
  1. Weekly_Forecast  — predicted vs actual sales by store/dept/week
  2. Stockout_Risk    — departments flagged as high stockout risk
  3. Inventory_Summary — EOQ and reorder-point results
  4. KPI_Summary      — top-level metrics card data
"""

import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
import os


RISK_THRESHOLD_PCT = 15.0  # Flag depts where predicted demand exceeds reorder point by < 15%


def style_header(ws, row=1, fill_color="1F3864"):
    fill = PatternFill("solid", fgColor=fill_color)
    font = Font(bold=True, color="FFFFFF", size=11)
    for cell in ws[row]:
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center")


def auto_width(ws):
    for col in ws.columns:
        max_len = max((len(str(c.value)) for c in col if c.value), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)


def build_stockout_risk(predictions_df, inventory_df):
    merged = predictions_df.merge(
        inventory_df[["Store", "Dept", "Reorder_Point_Units", "Safety_Stock_Units"]],
        on=["Store", "Dept"], how="left"
    )
    merged["Predicted_Units"] = merged["Predicted_Sales"] / 12.0

    # Latest week per store-dept
    latest = merged.sort_values("Date").groupby(["Store", "Dept"]).last().reset_index()
    latest["Buffer_Pct"] = (
        (latest["Reorder_Point_Units"] - latest["Predicted_Units"])
        / latest["Reorder_Point_Units"] * 100
    ).clip(lower=0)

    risk = latest[latest["Buffer_Pct"] < RISK_THRESHOLD_PCT].copy()
    risk["Risk_Level"] = pd.cut(
        risk["Buffer_Pct"],
        bins=[-1, 5, 10, 15],
        labels=["Critical", "High", "Moderate"]
    )
    return risk[["Store", "Dept", "Predicted_Units", "Reorder_Point_Units",
                 "Buffer_Pct", "Risk_Level"]].sort_values("Buffer_Pct")


def export_dashboard(
    predictions_path="data/predictions.csv",
    inventory_path="data/inventory_optimization.csv",
    output_path="data/powerbi_dashboard.xlsx"
):
    print("[EXPORT] Loading data...")
    pred_df  = pd.read_csv(predictions_path, parse_dates=["Date"])
    inv_df   = pd.read_csv(inventory_path)

    # ── Sheet 1: Weekly Forecast ──────────────────────────────────────────────
    forecast_df = pred_df[["Store", "Dept", "Date", "Weekly_Sales",
                            "Predicted_Sales", "Error"]].copy()
    forecast_df["Date"] = forecast_df["Date"].dt.strftime("%Y-%m-%d")
    forecast_df["Abs_Error_Pct"] = (
        (forecast_df["Error"].abs() / forecast_df["Weekly_Sales"].replace(0, np.nan)) * 100
    ).round(2)

    # ── Sheet 2: Stockout Risk ────────────────────────────────────────────────
    risk_df = build_stockout_risk(pred_df, inv_df)
    risk_df["Buffer_Pct"] = risk_df["Buffer_Pct"].round(2)

    # ── Sheet 3: Inventory Summary ────────────────────────────────────────────
    inv_summary = inv_df[[
        "Store", "Dept", "Avg_Weekly_Units", "EOQ_Units",
        "Reorder_Point_Units", "Safety_Stock_Units",
        "Annual_Holding_Cost"
    ]].copy()

    # ── Sheet 4: KPI Summary ──────────────────────────────────────────────────
    actual_dir = np.sign(pred_df["Weekly_Sales"] - pred_df["Prev_Sales"])
    pred_dir   = np.sign(pred_df["Predicted_Sales"] - pred_df["Prev_Sales"])
    moved      = actual_dir != 0
    directional_acc = (actual_dir == pred_dir)[moved].mean()
    kpi_df = pd.DataFrame({
        "KPI": [
            "Stores Covered",
            "Departments Covered",
            "Total Store-Dept Combinations",
            "Forecast Directional Accuracy",
            "Avg Absolute Error %",
            "High/Critical Stockout Risk Depts",
            "EOQ Holding Cost per Year ($)"
        ],
        "Value": [
            45,
            99,
            f"{len(inv_df):,}",
            f"{directional_acc:.1%}",
            f"{forecast_df['Abs_Error_Pct'].mean():.1f}%",
            f"{len(risk_df[risk_df['Risk_Level'].isin(['Critical','High'])])}",
            f"${inv_df['Annual_Holding_Cost'].sum():,.0f}"
        ]
    })

    # ── Write to Excel ────────────────────────────────────────────────────────
    wb = Workbook()

    sheets = [
        ("Weekly_Forecast",   forecast_df),
        ("Stockout_Risk",     risk_df),
        ("Inventory_Summary", inv_summary),
        ("KPI_Summary",       kpi_df),
    ]

    for i, (sheet_name, df) in enumerate(sheets):
        ws = wb.active if i == 0 else wb.create_sheet()
        ws.title = sheet_name
        for r in dataframe_to_rows(df, index=False, header=True):
            ws.append(r)
        style_header(ws)
        auto_width(ws)

    wb.save(output_path)
    print(f"[EXPORT] Dashboard exported → {output_path}")
    print(f"         Sheets: {[s[0] for s in sheets]}")
    print(f"         Rows  : Forecast={len(forecast_df):,} | Risk={len(risk_df):,} | Inv={len(inv_summary):,}")


if __name__ == "__main__":
    export_dashboard()
