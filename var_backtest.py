import numpy as np
import pandas as pd
from scipy.stats import norm


def main():
    mc_df = pd.read_csv("data/monte_carlo_scenarios.csv")
    port_df = pd.read_csv("data/bond_portfolio_data.csv")

    total_mv = port_df["MarketValue_INR"].sum()
    port_dur = (port_df["ModifiedDuration"] * port_df["PortfolioWeight"]).sum()
    pnl = mc_df["PnL_Total_INR"].values

    # Historical/Simulated VaR vs Parametric VaR
    yield_std = (mc_df["ParallelShift_bps"] / 10000.0).std()
    for conf in [0.95, 0.99]:
        mc_var = np.percentile(pnl, (1 - conf) * 100)
        param_var = -total_mv * port_dur * norm.ppf(conf) * yield_std
        breaches = int(np.sum(pnl < mc_var))
        expected = int(round((1 - conf) * len(pnl)))
        print(f"Confidence {int(conf*100)}% | MC VaR: {mc_var:,.2f} | Parametric VaR: {param_var:,.2f} | Breaches: {breaches} (Expected: {expected})")


if __name__ == "__main__":
    main()