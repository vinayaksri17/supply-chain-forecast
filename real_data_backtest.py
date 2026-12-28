"""
real_data_backtest.py
Demand forecasting and inventory simulation on REAL weekly sales (811 products, 52 weeks).

Data: UCI "Sales Transactions Dataset Weekly" (id 396),
https://archive.ics.uci.edu/dataset/396/sales+transactions+dataset+weekly

Usage: python real_data_backtest.py path/to/Sales_Transactions_Dataset_Weekly.csv

Weeks 12-31 train, 32-41 validate (every choice is made here), 42-51 test (scored once).
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

VAL, TEST, END = 32, 42, 52
LEAD = 2             # assumption: supplier lead time in weeks, reviewed weekly
TARGET_FILL = 0.95   # assumption: share of demand served from stock
SEED = 42

# Every window ends at the previous week, so no feature sees the week it predicts.
FEATURE_SQL = """
SELECT product, week, units,
  LAG(units, 1) OVER p AS lag1, LAG(units, 2) OVER p AS lag2,
  LAG(units, 3) OVER p AS lag3, LAG(units, 4) OVER p AS lag4,
  AVG(units) OVER (p ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING) AS ma4,
  AVG(units) OVER (p ROWS BETWEEN 8 PRECEDING AND 1 PRECEDING) AS ma8,
  AVG(units) OVER (p ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING) AS ma12,
  AVG(units) OVER (p ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS mean_all,
  AVG(units * units) OVER (p ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING) AS sq12
FROM sales WINDOW p AS (PARTITION BY product ORDER BY week)
"""
BASELINES = ["lag1", "ma4", "ma8", "ma12", "mean_all"]


def load(path):
    raw = pd.read_csv(path)
    # The file's "Normalized" columns use full-year min/max, which leaks the future: raw weeks only.
    weeks = [f"W{i}" for i in range(END)]
    long = raw[["Product_Code"] + weeks].melt("Product_Code", var_name="week", value_name="units")
    long["week"] = long["week"].str[1:].astype(int)
    long["units"] = long["units"].astype(float)
    con = sqlite3.connect(":memory:")
    long.rename(columns={"Product_Code": "product"}).to_sql("sales", con, index=False)
    df = pd.read_sql(FEATURE_SQL, con).sort_values(["product", "week"], ignore_index=True)
    df["sd12"] = np.sqrt((df.sq12 - df.ma12 ** 2).clip(lower=0))
    # Mean sales across all products in the previous week captures market-wide moves.
    df["market_lag1"] = df["week"].map(df.groupby("week")["units"].mean().shift(1))
    return df


def fit(train, features, rounds, valid=None):
    params = dict(objective="count:poisson", eta=0.05, max_depth=4, min_child_weight=20,
                  subsample=0.8, colsample_bytree=0.8, seed=SEED, nthread=4)
    evals = [(xgb.DMatrix(valid[features], valid.units), "valid")] if valid is not None else []
    return xgb.train(params, xgb.DMatrix(train[features], train.units), rounds, evals=evals,
                     early_stopping_rounds=30 if evals else None, verbose_eval=False)


def wape(y, f):
    return np.abs(y - f).sum() / y.sum()


def grid(df, col):
    return df.pivot(index="product", columns="week", values=col).to_numpy()


def bootstrap_ci(y, f, base, reps=2000):
    """95% CI for relative WAPE reduction; resamples products, whose weeks are correlated."""
    ef, eb = np.abs(y - f).sum(1), np.abs(y - base).sum(1)
    idx = np.random.default_rng(SEED).integers(0, len(y), (reps, len(y)))
    return np.percentile(1 - ef[idx].sum(1) / eb[idx].sum(1), [2.5, 97.5])


def simulate(demand, target):
    """Weekly order-up-to policy with lost sales. Returns served units and end-of-week stock."""
    stock, pipeline = target[:, 0].copy(), [np.zeros(len(demand)) for _ in range(LEAD)]
    served, held = np.zeros_like(demand), np.zeros_like(demand)
    for t in range(demand.shape[1]):
        stock += pipeline.pop(0)
        pipeline.append(np.maximum(target[:, t] - stock - sum(pipeline), 0))
        served[:, t] = np.minimum(stock, demand[:, t])
        stock = stock - served[:, t]
        held[:, t] = stock
    return served, held


def run_policy(demand, make_target, knobs):
    """Pick the leanest knob that reaches the target fill rate on validation, then score on test."""
    n = TEST - VAL
    for k in knobs:
        served, held = simulate(demand, make_target(k))
        if served[:, :n].sum() / demand[:, :n].sum() >= TARGET_FILL:
            return dict(knob=round(float(k), 2), fill=served[:, n:].sum() / demand[:, n:].sum(),
                        stock=held[:, n:].sum(0).mean()), served[:, n:].sum(1), held[:, n:].sum(1)
    raise ValueError("no setting reached the target fill rate")


def self_check():
    d = np.full((1, 6), 5.0)
    served, held = simulate(d, np.full((1, 6), 15.0))
    assert served.sum() == 30 and held[0, -1] == 0   # cover = lead + 1 weeks exactly meets steady demand
    assert simulate(d, np.zeros((1, 6)))[0].sum() == 0


def main(path):
    self_check()
    df = load(path)
    features = [c for c in df.columns if c not in ("product", "units", "sq12")]
    tr, va, te = (df[df.week.between(a, b - 1)] for a, b in ((12, VAL), (VAL, TEST), (TEST, END)))
    first = fit(tr, features, 1000, va)
    rounds = first.best_iteration + 1
    final = fit(pd.concat([tr, va]), features, rounds)

    df["xgb"] = np.nan
    df.loc[va.index, "xgb"] = first.predict(xgb.DMatrix(va[features]), iteration_range=(0, rounds))
    df.loc[te.index, "xgb"] = final.predict(xgb.DMatrix(te[features]))
    va, te = df.loc[va.index], df.loc[te.index]
    best = min(BASELINES, key=lambda b: wape(va.units, va[b]))
    y, f, b = (grid(te, c) for c in ("units", "xgb", best))
    lo, hi = bootstrap_ci(y, f, b)

    sim = pd.concat([va, te])
    demand, model, base, sd = (grid(sim, c) for c in ("units", "xgb", best, "sd12"))
    h = LEAD + 1
    knobs = np.arange(0, 8, 0.05)
    runs = {
        "fixed weeks of cover": run_policy(demand, lambda k: k * base, knobs),
        "baseline + safety stock": run_policy(demand, lambda k: h * base + k * sd * h ** .5, knobs),
        "xgboost + safety stock": run_policy(demand, lambda k: h * model + k * sd * h ** .5, knobs),
    }
    policies = {name: run[0] for name, run in runs.items()}
    # Paired bootstrap over products: stock saved and fill-rate change versus fixed cover.
    idx = np.random.default_rng(SEED).integers(0, len(y), (2000, len(y)))
    _, served0, held0 = runs["fixed weeks of cover"]
    versus = {}
    for name in list(runs)[1:]:
        _, served, held = runs[name]
        saved = 1 - held[idx].sum(1) / held0[idx].sum(1)
        fill = (served - served0)[idx].sum(1) / y.sum(1)[idx].sum(1)
        versus[name] = dict(stock_cut=round(1 - held.sum() / held0.sum(), 4),
                            stock_cut_ci95=np.percentile(saved, [2.5, 97.5]).round(4).tolist(),
                            fill_change_ci95=np.percentile(fill, [2.5, 97.5]).round(4).tolist())
    out = dict(
        products=int(df["product"].nunique()), product_weeks=len(df), rounds=rounds, best_baseline=best,
        test_wape={c: round(wape(te.units, te[c]), 4) for c in BASELINES + ["xgb"]},
        wape_reduction_vs_best=round(1 - wape(y, f) / wape(y, b), 4),
        wape_reduction_ci95=[round(lo, 4), round(hi, 4)],
        bias=round(te.xgb.sum() / te.units.sum() - 1, 4),
        policies={k: {a: round(float(v), 4) for a, v in p.items()} for k, p in policies.items()},
        versus_fixed_cover=versus,
    )
    print(json.dumps(out, indent=2))
    Path("data").mkdir(exist_ok=True)
    te[["product", "week", "units", best, "xgb"]].to_csv("data/real_forecast.csv", index=False)
    pd.DataFrame(policies).T.to_csv("data/real_policies.csv", index_label="policy")


if __name__ == "__main__":
    main(sys.argv[1])
