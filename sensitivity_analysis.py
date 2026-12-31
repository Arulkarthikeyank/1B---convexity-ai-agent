import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("data/bond_portfolio_data.csv")

    features = ["CouponRate", "YearsToMaturity", "YieldToMaturity", "ModifiedDuration", "Convexity"]
    X = df[features]
    y = df["CleanPrice"]

    rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
    xgb = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42).fit(X, y)

    # Benchmark bond = median maturity bond in portfolio
    sample = df.sort_values("YearsToMaturity").iloc[len(df) // 2]
    base_price = sample["CleanPrice"]
    mod_d = sample["ModifiedDuration"]
    conv = sample["Convexity"]

    shocks_bps = np.linspace(-200, 200, 50)
    rows = []
    for bps in shocks_bps:
        dy = bps / 10000.0
        analyt_pct = (-mod_d * dy + 0.5 * conv * (dy ** 2)) * 100.0

        row_in = pd.DataFrame([{
            "CouponRate": sample["CouponRate"],
            "YearsToMaturity": sample["YearsToMaturity"],
            "YieldToMaturity": sample["YieldToMaturity"] + dy,
            "ModifiedDuration": mod_d,
            "Convexity": conv,
        }])
        rf_pct = (rf.predict(row_in)[0] - base_price) / base_price * 100.0
        xgb_pct = (xgb.predict(row_in)[0] - base_price) / base_price * 100.0
        ens_pct = 0.5 * rf_pct + 0.5 * xgb_pct

        rows.append({
            "Shock_bps": bps,
            "Analytical_Pct": analyt_pct,
            "RF_Pct": rf_pct,
            "XGB_Pct": xgb_pct,
            "Ensemble_Pct": ens_pct,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv("data/ml_vs_analytical_sensitivity.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(out_df["Shock_bps"], out_df["Analytical_Pct"], label="Analytical (Dur+Conv)", linewidth=2.5, color="black")
    plt.plot(out_df["Shock_bps"], out_df["RF_Pct"], "--", label="Random Forest", alpha=0.8)
    plt.plot(out_df["Shock_bps"], out_df["XGB_Pct"], ":", label="XGBoost", linewidth=2, alpha=0.9)
    plt.title(f"ML vs Analytical Price Sensitivity ({sample['BondID']})")
    plt.xlabel("Yield Shock (bps)")
    plt.ylabel("Price Change (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/09_ml_vs_analytical_sensitivity.png", dpi=150)
    plt.close()

    print("Saved: data/ml_vs_analytical_sensitivity.csv, outputs/09_ml_vs_analytical_sensitivity.png")


if __name__ == "__main__":
    main()