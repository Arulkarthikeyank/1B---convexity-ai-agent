# Project 1B: Data Analyst – Convexity Sensitivity AI Agent

## Overview
Fixed income risk analytics and AI-driven convexity sensitivity engine for a 300-bond multi-currency portfolio (Total MV: INR 32,059,345.97). Built in Python and R with Monte Carlo VaR/CVaR, Yield Curve Modelling (Nelson-Siegel & Svensson), Machine Learning price prediction, and SHAP explainability.

## Key Results
- **Portfolio Modified Duration:** 4.2031 years
- **Portfolio Convexity:** 44.0614
- **Portfolio DV01:** INR 8,948.25 per bp
- **Monte Carlo VaR (95% / 99%):** -INR 2,044,077.51 / -INR 2,655,641.35
- **Monte Carlo CVaR (95% / 99%):** -INR 2,479,827.13 / -INR 3,035,145.30
- **Yield Curve Fit (2024-10-30):** Nelson-Siegel R² = 0.9464 (8.43 bps RMSE) | Svensson R² = 0.9579 (7.47 bps RMSE)
- **Best ML Model (Test Set):** Neural Network — RMSE: 2.5568, MAE: 1.6962, R²: 0.8346

## Project Structure
- `bond_pricing.py` — First-principles bond pricing, Macaulay/Modified Duration, Convexity, DV01
- `portfolio_analytics.py` — Portfolio aggregation, KRD breakdown, parallel shift scenario table & charts
- `monte_carlo.py` — 3-factor correlated Monte Carlo engine (Cholesky), VaR/CVaR & tail scatter plots
- `var_backtest.py` — Kupiec POF VaR backtest vs. parametric VaR
- `yield_curve.py` — Nelson-Siegel & Svensson fitting
- `ml_models.py` — Random Forest, XGBoost & Keras Neural Network comparison
- `sensitivity_analysis.py` — ML vs. analytical price sensitivity across ±200 bps
- `shap_explainability.py` — SHAP summary & dependence plots
- `duration_convexity_analysis.R` / `sensitivity_visualization.R` — R implementation & ggplot2 charts

## How to Run
```bash
pip install numpy pandas scipy scikit-learn xgboost tensorflow matplotlib seaborn plotly shap openpyxl xlsxwriter
python bond_pricing.py
python portfolio_analytics.py
python monte_carlo.py
python var_backtest.py
python yield_curve.py
python ml_models.py
python sensitivity_analysis.py
python shap_explainability.py