import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg


def add_section_page(pdf, header, subtitle, paragraphs):
    fig = plt.figure(figsize=(8.5, 11))
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    ax.add_patch(plt.Rectangle((0, 0.91), 1, 0.09, color="#1F4E78", transform=ax.transAxes))
    ax.text(0.06, 0.955, header, color="white", fontsize=16, fontweight="bold", va="center")
    ax.text(0.06, 0.928, subtitle, color="#CBD5E1", fontsize=9, va="center")

    y = 0.87
    for title, body in paragraphs:
        ax.text(0.06, y, title, fontsize=11.5, fontweight="bold", color="#1F4E78", va="top")
        y -= 0.03
        ax.text(0.06, y, body, fontsize=9.8, color="#1E293B", va="top", linespacing=1.45)
        y -= 0.035 + 0.021 * (body.count("\n") + 1)

    ax.text(0.5, 0.03, "Project 1B: Data Analyst – Convexity Sensitivity AI Agent | Strictly Private & Confidential",
            fontsize=8, color="#64748B", ha="center")
    pdf.savefig(fig)
    plt.close(fig)


def add_chart_page(pdf, header, img_paths, captions):
    fig = plt.figure(figsize=(8.5, 11))
    fig.patch.set_facecolor("#FFFFFF")
    ax_hdr = fig.add_axes([0, 0.91, 1, 0.09])
    ax_hdr.axis("off")
    ax_hdr.add_patch(plt.Rectangle((0, 0), 1, 1, color="#1F4E78", transform=ax_hdr.transAxes))
    ax_hdr.text(0.06, 0.5, header, color="white", fontsize=15, fontweight="bold", va="center")

    n = len(img_paths)
    top = 0.88
    slot = 0.80 / n
    for i, (path, cap) in enumerate(zip(img_paths, captions)):
        y_bottom = top - (i + 1) * slot + 0.05
        if os.path.exists(path):
            ax_img = fig.add_axes([0.08, y_bottom, 0.84, slot - 0.08])
            ax_img.imshow(mpimg.imread(path))
            ax_img.axis("off")
        fig.text(0.5, y_bottom - 0.025, cap, ha="center", fontsize=9, color="#334155")

    fig.text(0.5, 0.03, "Project 1B: Data Analyst – Convexity Sensitivity AI Agent | Strictly Private & Confidential",
             fontsize=8, color="#64748B", ha="center")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    out_pdf = "421_MeghaSubramani_MainReport.pdf"
    with PdfPages(out_pdf) as pdf:
        # Cover / Executive Summary
        add_section_page(pdf, "Project 1B: Main Report", "Data Analyst – Convexity Sensitivity AI Agent | Megha Subramani", [
            ("Executive Summary",
             "This report presents an end-to-end fixed income risk analytics and AI-driven convexity\n"
             "sensitivity engine for a 300-bond multi-currency portfolio (Total MV: INR 32,059,345.97).\n"
             "Implemented in Python, R, Excel, and Power BI design specifications, the solution combines\n"
             "classical bond mathematics with 3-factor Monte Carlo simulation, yield curve modelling,\n"
             "and machine learning price prediction."),
            ("Core Portfolio Risk Metrics",
             "• Total Market Value: INR 32,059,345.97 (300 bonds across SOV, AAA, AA, and A ratings)\n"
             "• Portfolio Modified Duration: 4.2031 years (KRD sum matches to 0.000000 error)\n"
             "• Portfolio Convexity: 44.0614\n"
             "• Portfolio DV01: INR 8,948.25 per 1 basis point move\n"
             "• +100 bps Shock Impact: Duration -INR 13.47L | Convexity +INR 0.71L | Net -INR 12.77L"),
            ("Part A: Duration, Convexity & Yield Curve Summary",
             "• Yield Curve Fit (2024-10-30): Nelson-Siegel R² = 0.9464 (RMSE: 8.43 bps)\n"
             "• Svensson Extension: R² = 0.9579 (RMSE: 7.47 bps)\n"
             "• Monte Carlo (1,000 3-Factor Scenarios):\n"
             "    - VaR 95%: -INR 2,044,077.51  |  CVaR 95%: -INR 2,479,827.13\n"
             "    - VaR 99%: -INR 2,655,641.35  |  CVaR 99%: -INR 3,035,145.30\n"
             "    - Extreme Moves (>150 bps, 133 scenarios): Avg Convexity Cushion INR 266,006.29\n"
             "• VaR Backtest (Kupiec POF): 50/50 breaches at 95% | 10/10 breaches at 99%"),
            ("Part A (cont.): Machine Learning Benchmark (Test Set)",
             "• Neural Network (Keras 128-64-32-1): RMSE = 2.5568 | MAE = 1.6962 | R² = 0.8346\n"
             "• XGBoost Regressor: RMSE = 3.2148 | MAE = 1.6079 | R² = 0.7385\n"
             "• Random Forest Regressor: RMSE = 4.0624 | MAE = 1.9349 | R² = 0.5825"),
        ])

        # Charts Page 1: Portfolio & KRD
        add_chart_page(pdf, "Part A: Portfolio Risk & KRD Decomposition",
                       ["outputs/02_krd_bar_chart.png", "outputs/04_krd_heatmap.png"],
                       ["Key Rate Duration (KRD) Contribution by Tenor Bucket",
                        "KRD Contribution Heatmap (Credit Rating × Tenor Bucket)"])

        # Charts Page 2: Monte Carlo & Yield Curve
        add_chart_page(pdf, "Part A: Monte Carlo VaR & Yield Curve Fit",
                       ["outputs/05_mc_pnl_histogram.png", "outputs/07_yield_curve_fit.png"],
                       ["Monte Carlo Portfolio P&L Distribution (1,000 3-Factor Scenarios)",
                        "INR Yield Curve Fit – Nelson-Siegel vs. Svensson (2024-10-30)"])

        # Charts Page 3: ML & SHAP
        add_chart_page(pdf, "Part A: Machine Learning & SHAP Explainability",
                       ["outputs/08_ml_feature_importance.png", "outputs/10_shap_summary.png"],
                       ["Random Forest & XGBoost Feature Importance",
                        "SHAP Summary Plot – Feature Impact on Clean Bond Price"])

        # Parts B, C, D, E, F
        add_section_page(pdf, "Parts B–F: Gamification, Case Studies & Methodology",
                         "Bond Risk Lab, Real-World Analysis & Submission Summary", [
            ("Part B: Bond Risk Lab (Gamified Simulation Concept)",
             "A browser-based simulation platform training fixed income analysts through 6 campaign\n"
             "levels (Single Bond → Multi-Bond → KRD → Monte Carlo → ML → Crisis Mode), a 1,000-point\n"
             "scoring rubric, 7 progression ranks, and 20 achievement badges. Target 5-year revenue\n"
             "scales from INR 63 lakh (Year 1) to INR 35 crore (Year 5) via B2B SaaS & certifications."),
            ("Part C: Real-World Case Studies",
             "• RBI Rate Hike Cycle (2022–23, +250 bps): Positive convexity cushioned long gilt losses\n"
             "  by ~3–5%; non-parallel flattening punished KRD-unaware short-end portfolios.\n"
             "• Silicon Valley Bank Collapse (Mar 2023): Negative convexity in Agency MBS amplified\n"
             "  unrealised losses as prepayments slowed and effective duration extended.\n"
             "• Indian Gilt Fund Rally (2019–20, -250 bps): Positive convexity added 3–9% alpha bonus.\n"
             "• Tata Sons Perpetual Bonds: Yield-dependent duration=(1+y)/y and convexity=2/y²."),
            ("Part D & E: Consolidated Deliverables & Tools Used",
             "• Python: NumPy, Pandas, SciPy, scikit-learn, XGBoost, TensorFlow/Keras, SHAP, Matplotlib\n"
             "• R: caret (GBM), xgboost, ggplot2 (duration_convexity_analysis.R, sensitivity_visualization.R)\n"
             "• Excel: 421_MeghaSubramani_Validation.xlsx (5 formula-driven, formatted tabs)\n"
             "• Deck: 421_MeghaSubramani_Presentation.pdf (10-slide executive presentation)\n"
             "• Power BI: Star schema & DAX measures documented for interactive deployment."),
            ("Part F: Self-Assessment & Validation Check",
             "• Bond pricing & duration cross-checked against Excel formulas (zero formula errors).\n"
             "• KRD sum reconciles with Portfolio Modified Duration (4.2031 yrs, diff = 0.000000).\n"
             "• Monte Carlo VaR validated against Parametric VaR & Kupiec POF breach targets.\n"
             "• ML models evaluated on held-out 80/20 test split with SHAP explainability.\n"
             "• Repository prepared for private upload to Zetheta's assigned GitHub repository."),
        ])

    print(f"Saved: {out_pdf} (5-page consolidated report)")


if __name__ == "__main__":
    main()