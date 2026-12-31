import os
import pandas as pd
import matplotlib.pyplot as plt
import shap
from xgboost import XGBRegressor


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("data/bond_portfolio_data.csv")

    features = ["CouponRate", "YearsToMaturity", "YieldToMaturity", "ModifiedDuration", "Convexity"]
    X = df[features]
    y = df["CleanPrice"]

    model = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig("outputs/10_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.dependence_plot("YieldToMaturity", shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig("outputs/11_shap_dependence_ytm.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved: outputs/10_shap_summary.png, outputs/11_shap_dependence_ytm.png")


if __name__ == "__main__":
    main()