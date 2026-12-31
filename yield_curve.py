import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt


def nelson_siegel(tau, b0, b1, b2, lam):
    x = np.maximum(tau / lam, 1e-6)
    f1 = (1 - np.exp(-x)) / x
    f2 = f1 - np.exp(-x)
    return b0 + b1 * f1 + b2 * f2


def svensson(tau, b0, b1, b2, b3, lam1, lam2):
    x1 = np.maximum(tau / lam1, 1e-6)
    x2 = np.maximum(tau / lam2, 1e-6)
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = ((1 - np.exp(-x2)) / x2) - np.exp(-x2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


def r2_and_rmse(y_true, y_pred):
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot, rmse


def main():
    os.makedirs("outputs", exist_ok=True)
    yc = pd.read_csv("data/yield_curve_history.csv")
    latest_date = yc["CurveDate"].max()
    sub = yc[yc["CurveDate"] == latest_date].sort_values("Tenor_Years")

    tau = sub["Tenor_Years"].values
    y = sub["Yield"].values

    # Fit Nelson-Siegel
    res_ns = minimize(lambda p: np.sum((y - nelson_siegel(tau, *p)) ** 2),
                      x0=[0.07, -0.01, 0.01, 2.0],
                      bounds=[(-1, 1), (-1, 1), (-1, 1), (0.1, 20.0)])
    y_ns = nelson_siegel(tau, *res_ns.x)
    r2_ns, rmse_ns = r2_and_rmse(y, y_ns)

    # Fit Svensson
    res_sv = minimize(lambda p: np.sum((y - svensson(tau, *p)) ** 2),
                      x0=[0.07, -0.01, 0.01, 0.005, 2.0, 5.0],
                      bounds=[(-1, 1), (-1, 1), (-1, 1), (-1, 1), (0.1, 20.0), (0.1, 20.0)])
    y_sv = svensson(tau, *res_sv.x)
    r2_sv, rmse_sv = r2_and_rmse(y, y_sv)

    print(f"=== YIELD CURVE FIT ({latest_date}) ===")
    print(f"Nelson-Siegel | R2: {r2_ns:.4f} | RMSE: {rmse_ns*10000:.2f} bps | Params: {np.round(res_ns.x, 4)}")
    print(f"Svensson      | R2: {r2_sv:.4f} | RMSE: {rmse_sv*10000:.2f} bps | Params: {np.round(res_sv.x, 4)}")

    # Plot Fitted vs Actual
    tau_grid = np.linspace(tau.min(), tau.max(), 200)
    plt.figure(figsize=(10, 5))
    plt.scatter(tau, y * 100, color="black", zorder=5, label="Actual Spot Yield")
    plt.plot(tau_grid, nelson_siegel(tau_grid, *res_ns.x) * 100, "--", label=f"Nelson-Siegel (R²={r2_ns:.4f})")
    plt.plot(tau_grid, svensson(tau_grid, *res_sv.x) * 100, "-", label=f"Svensson (R²={r2_sv:.4f})")
    plt.title(f"INR Yield Curve Fit – {latest_date}")
    plt.xlabel("Tenor (Years)")
    plt.ylabel("Yield (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/07_yield_curve_fit.png", dpi=150)
    plt.close()

    out_df = sub[["CurveDate", "Tenor_Years", "TenorLabel", "Yield", "ZeroRate", "ForwardRate"]].copy()
    out_df["NS_Fitted"] = y_ns
    out_df["SV_Fitted"] = y_sv
    out_df.to_csv("data/yield_curve_fitted.csv", index=False)
    print("Saved: data/yield_curve_fitted.csv, outputs/07_yield_curve_fit.png")


if __name__ == "__main__":
    main()