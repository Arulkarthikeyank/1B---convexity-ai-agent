import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class BondRiskMC:
    def __init__(self, portfolio_df: pd.DataFrame, n_sims: int = 1000, seed: int = 42):
        self.portfolio = portfolio_df
        self.n = n_sims
        self.seed = seed
        self.total_mv = portfolio_df["MarketValue_INR"].sum()
        self.port_dur = (portfolio_df["ModifiedDuration"] * portfolio_df["PortfolioWeight"]).sum()
        self.port_conv = (portfolio_df["Convexity"] * portfolio_df["PortfolioWeight"]).sum()
        self.results = None

    def generate_scenarios(self, vol_p=0.010, vol_t=0.005, vol_b=0.003):
        """Generate correlated 3-factor yield curve shocks using Cholesky decomposition."""
        np.random.seed(self.seed)
        corr = np.array([
            [1.0, -0.3,  0.1],
            [-0.3, 1.0,  0.2],
            [0.1,  0.2,  1.0],
        ])
        L = np.linalg.cholesky(corr)
        z = np.random.normal(0, 1, (self.n, 3))
        correlated = z @ L.T

        self.parallel = correlated[:, 0] * vol_p
        self.twist = correlated[:, 1] * vol_t
        self.butterfly = correlated[:, 2] * vol_b

    def compute_pnl(self) -> pd.DataFrame:
        dur_pnl = -self.port_dur * self.parallel * self.total_mv
        conv_pnl = 0.5 * self.port_conv * (self.parallel ** 2) * self.total_mv
        total_pnl = dur_pnl + conv_pnl

        self.results = pd.DataFrame({
            "ScenarioID": np.arange(1, self.n + 1),
            "ParallelShift_bps": self.parallel * 10000,
            "TwistFactor_bps": self.twist * 10000,
            "ButterflyFactor_bps": self.butterfly * 10000,
            "PnL_DurationEffect_INR": dur_pnl,
            "PnL_ConvexityEffect_INR": conv_pnl,
            "PnL_Total_INR": total_pnl,
            "PnL_Pct": (total_pnl / self.total_mv) * 100.0,
        })
        return self.results

    def var(self, conf: float = 0.95) -> float:
        return np.percentile(self.results["PnL_Total_INR"], (1 - conf) * 100)

    def cvar(self, conf: float = 0.95) -> float:
        v = self.var(conf)
        return self.results.loc[self.results["PnL_Total_INR"] <= v, "PnL_Total_INR"].mean()


def main():
    os.makedirs("outputs", exist_ok=True)
    port_df = pd.read_csv("data/bond_portfolio_data.csv")

    mc = BondRiskMC(port_df, n_sims=1000)
    mc.generate_scenarios(vol_p=0.010, vol_t=0.005, vol_b=0.003)
    res_df = mc.compute_pnl()

    var_95, cvar_95 = mc.var(0.95), mc.cvar(0.95)
    var_99, cvar_99 = mc.var(0.99), mc.cvar(0.99)

    print("=== MONTE CARLO VaR & CVaR SUMMARY (1,000 Scenarios) ===")
    print(f"VaR 95%  (INR): {var_95:,.2f}")
    print(f"CVaR 95% (INR): {cvar_95:,.2f}")
    print(f"VaR 99%  (INR): {var_99:,.2f}")
    print(f"CVaR 99% (INR): {cvar_99:,.2f}")
    print(f"Max Loss (INR): {res_df['PnL_Total_INR'].min():,.2f}")
    print(f"Max Gain (INR): {res_df['PnL_Total_INR'].max():,.2f}")

    # Extreme move comparison (>150 bps)
    extreme = res_df[res_df["ParallelShift_bps"].abs() > 150]
    if not extreme.empty:
        avg_conv_cushion = extreme["PnL_ConvexityEffect_INR"].mean()
        print(f"\nExtreme Scenarios (|shift| > 150bps): {len(extreme)} scenarios")
        print(f"Avg Convexity Cushion (INR): {avg_conv_cushion:,.2f}")

    res_df.to_csv("data/mc_simulated_output.csv", index=False)

    # Chart 1: P&L Distribution Histogram with VaR lines
    plt.figure(figsize=(10, 5))
    plt.hist(res_df["PnL_Total_INR"] / 1e5, bins=50, color="#3182ce", alpha=0.75, edgecolor="white")
    plt.axvline(var_95 / 1e5, color="orange", linestyle="--", linewidth=2, label=f"VaR 95%: {var_95/1e5:.2f}L")
    plt.axvline(var_99 / 1e5, color="red", linestyle="--", linewidth=2, label=f"VaR 99%: {var_99/1e5:.2f}L")
    plt.title("Monte Carlo Portfolio P&L Distribution (1,000 3-Factor Scenarios)")
    plt.xlabel("P&L (INR Lakhs)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/05_mc_pnl_histogram.png", dpi=150)
    plt.close()

    # Chart 2: Duration-Only vs Duration+Convexity Scatter
    plt.figure(figsize=(10, 5))
    plt.scatter(res_df["ParallelShift_bps"], res_df["PnL_DurationEffect_INR"] / 1e5, s=12, alpha=0.5, label="Duration Only")
    plt.scatter(res_df["ParallelShift_bps"], res_df["PnL_Total_INR"] / 1e5, s=12, alpha=0.5, label="Duration + Convexity")
    plt.title("Yield Shift vs Portfolio P&L (Convexity Effect Visible at Tails)")
    plt.xlabel("Parallel Shift (bps)")
    plt.ylabel("P&L (INR Lakhs)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/06_duration_vs_convexity_scatter.png", dpi=150)
    plt.close()

    print("\nSaved: data/mc_simulated_output.csv, outputs/05_mc_pnl_histogram.png, outputs/06_duration_vs_convexity_scatter.png")


if __name__ == "__main__":
    main()