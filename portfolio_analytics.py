import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def price_impact(mv: float, mod_dur: float, conv: float, delta_y: float) -> dict:
    """Duration + Convexity P&L approximation for a parallel yield shift delta_y (in decimal)."""
    dur_pnl = -mod_dur * delta_y * mv
    conv_pnl = 0.5 * conv * (delta_y**2) * mv
    return {
        "Duration_PnL_INR": dur_pnl,
        "Convexity_PnL_INR": conv_pnl,
        "Net_PnL_INR": dur_pnl + conv_pnl,
        "Pct_Impact": (dur_pnl + conv_pnl) / mv * 100.0,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("data/bond_portfolio_data.csv")

    total_mv = df["MarketValue_INR"].sum()
    port_mod_dur = (df["ModifiedDuration"] * df["PortfolioWeight"]).sum()
    port_conv = (df["Convexity"] * df["PortfolioWeight"]).sum()
    port_dv01 = (df["DV01_Per100Face"] * df["Quantity"] / 100.0).sum()

    print("=== PORTFOLIO-LEVEL RISK METRICS ===")
    print(f"Total Market Value (INR): {total_mv:,.2f}")
    print(f"Portfolio Modified Duration: {port_mod_dur:.4f} years")
    print(f"Portfolio Convexity: {port_conv:.4f}")
    print(f"Portfolio DV01 (INR / 1bp): {port_dv01:,.2f}")

    # KRD contribution by KeyRateBucket
    krd = df.groupby("KeyRateBucket").apply(
        lambda g: (g["ModifiedDuration"] * g["PortfolioWeight"]).sum(),
        include_groups=False,
    )
    krd_sum = krd.sum()
    print(
        f"\nSum of KRD Contributions: {krd_sum:.4f} (Diff vs ModDur: {abs(krd_sum - port_mod_dur):.6f})"
    )

    # Scenario P&L Table
    shocks_bps = [-200, -100, -50, -25, 25, 50, 100, 200, 300]
    rows = []
    for bps in shocks_bps:
        res = price_impact(total_mv, port_mod_dur, port_conv, bps / 10000.0)
        res["Shock_bps"] = bps
        rows.append(res)
    shock_df = pd.DataFrame(rows)[
        [
            "Shock_bps",
            "Duration_PnL_INR",
            "Convexity_PnL_INR",
            "Net_PnL_INR",
            "Pct_Impact",
        ]
    ]
    print("\n=== PARALLEL SHIFT SCENARIO IMPACT ===")
    print(shock_df.round(2).to_string(index=False))
    shock_df.to_csv("data/parallel_shift_impact.csv", index=False)

    # Chart 1: Duration Contribution by Credit Rating (Pie)
    dur_by_rating = df.groupby("CreditRating").apply(
        lambda g: (g["ModifiedDuration"] * g["PortfolioWeight"]).sum(),
        include_groups=False,
    )
    plt.figure(figsize=(7, 7))
    plt.pie(
        dur_by_rating, labels=dur_by_rating.index, autopct="%1.1f%%", startangle=140
    )
    plt.title("Portfolio Duration Contribution by Credit Rating")
    plt.tight_layout()
    plt.savefig("outputs/01_duration_by_rating_pie.png", dpi=150)
    plt.close()

    # Chart 2: Key Rate Duration (Bar)
    plt.figure(figsize=(10, 5))
    krd.sort_values(ascending=False).plot(kind="bar", color="#2b6cb0")
    plt.title("Key Rate Duration (KRD) Contribution by Tenor Bucket")
    plt.xlabel("Key Rate Bucket")
    plt.ylabel("Duration Contribution (Years)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("outputs/02_krd_bar_chart.png", dpi=150)
    plt.close()

    # Chart 3: DV01 by Currency (Bar)
    dv01_ccy = (
        df.groupby("Currency")
        .apply(
            lambda g: (g["DV01_Per100Face"] * g["Quantity"] / 100.0).sum(),
            include_groups=False,
        )
        .sort_values(ascending=False)
    )
    plt.figure(figsize=(8, 5))
    dv01_ccy.plot(kind="bar", color="#2f855a")
    plt.title("Portfolio DV01 Exposure by Currency (INR per 1bp)")
    plt.xlabel("Currency")
    plt.ylabel("DV01 (INR)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("outputs/03_dv01_by_currency.png", dpi=150)
    plt.close()

    # Chart 4: KRD Heatmap (Credit Rating x Tenor Bucket)
    pivot_krd = df.pivot_table(
        index="CreditRating",
        columns="KeyRateBucket",
        values="ModifiedDuration",
        aggfunc=lambda s: (s * df.loc[s.index, "PortfolioWeight"]).sum(),
        fill_value=0.0,
    )
    plt.figure(figsize=(11, 5))
    sns.heatmap(pivot_krd, annot=True, fmt=".3f", cmap="YlGnBu")
    plt.title("KRD Contribution Heatmap (Credit Rating × Tenor Bucket)")
    plt.tight_layout()
    plt.savefig("outputs/04_krd_heatmap.png", dpi=150)
    plt.close()

    print("\nSaved 4 charts to outputs/ folder and data/parallel_shift_impact.csv")


if __name__ == "__main__":
    main()
