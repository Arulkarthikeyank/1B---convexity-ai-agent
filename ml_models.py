import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import tensorflow as tf


def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2}


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("data/bond_portfolio_data.csv")

    features = ["CouponRate", "YearsToMaturity", "YieldToMaturity", "ModifiedDuration", "Convexity"]
    target = "CleanPrice"

    X = df[features].copy()
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # 1. Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    # 2. XGBoost
    xgb = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)

    # 3. Neural Network (128-64-32-1)
    tf.random.set_seed(42)
    nn = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(len(features),)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    nn.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.005), loss="mse")
    nn.fit(X_train_sc, y_train, epochs=80, batch_size=16, verbose=0)
    nn_pred = nn.predict(X_test_sc, verbose=0).flatten()

    # Model Comparison Table
    results = pd.DataFrame([
        evaluate("Random Forest", y_test, rf_pred),
        evaluate("XGBoost", y_test, xgb_pred),
        evaluate("Neural Network", y_test, nn_pred),
    ])
    print("=== ML MODEL COMPARISON (Test Set) ===")
    print(results.round(4).to_string(index=False))
    results.to_csv("data/ml_model_comparison.csv", index=False)

    # Save Predictions for Power BI
    pred_df = pd.DataFrame({
        "Actual_CleanPrice": y_test,
        "RF_Pred": rf_pred,
        "XGB_Pred": xgb_pred,
        "NN_Pred": nn_pred,
    })
    pred_df.to_csv("data/ml_predictions.csv", index=False)

    # Chart: Feature Importance (RF & XGBoost)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    pd.Series(rf.feature_importances_, index=features).sort_values().plot(kind="barh", ax=axes[0], color="#2b6cb0")
    axes[0].set_title("Random Forest Feature Importance")
    pd.Series(xgb.feature_importances_, index=features).sort_values().plot(kind="barh", ax=axes[1], color="#2f855a")
    axes[1].set_title("XGBoost Feature Importance")
    plt.tight_layout()
    plt.savefig("outputs/08_ml_feature_importance.png", dpi=150)
    plt.close()

    print("\nSaved: data/ml_model_comparison.csv, data/ml_predictions.csv, outputs/08_ml_feature_importance.png")


if __name__ == "__main__":
    main()