import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg


def add_text_slide(pdf, title, bullets, subtitle="Project 1B: Data Analyst – Convexity Sensitivity AI Agent"):
    fig = plt.figure(figsize=(11, 6.2))
    fig.patch.set_facecolor("#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    # Header bar
    ax.add_patch(plt.Rectangle((0, 0.85), 1, 0.15, color="#1F4E78", transform=ax.transAxes))
    ax.text(0.05, 0.925, title, color="white", fontsize=20, fontweight="bold", va="center")
    ax.text(0.05, 0.875, subtitle, color="#CBD5E1", fontsize=10, va="center")

    # Bullet body
    y = 0.76
    for b in bullets:
        ax.text(0.06, y, f"•  {b}", fontsize=13, color="#1E293B", va="top")
        y -= 0.10

    ax.text(0.95, 0.03, "ZeTheta WorkBridge | Strictly Private & Confidential", fontsize=8, color="#64748B", ha="right")
    pdf.savefig(fig)
    plt.close(fig)


def add_image_slide(pdf, title, img_path, caption=""):
    fig = plt.figure(figsize=(11, 6.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax_hdr = fig.add_axes([0, 0.86, 1, 0.14])
    ax_hdr.axis("off")
    ax_hdr.add_patch(plt.Rectangle((0, 0), 1, 1, color="#1F4E78", transform=ax_hdr.transAxes))
    ax_hdr.text(0.05, 0.5, title, color="white", fontsize=19, fontweight="bold", va="center")

    if os.path.exists(img_path):
        ax_img = fig.add_axes([0.08, 0.12, 0.84, 0.70])
        ax_img.imshow(mpimg.imread(img_path))
        ax_img.axis("off")
    else:
        ax_hdr.text(0.5, -2.5, f"[Chart not found: {img_path}]", ha="center", fontsize=12)

    if caption:
        fig.text(0.5, 0.05, caption, ha="center", fontsize=10, color="#334155")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    out_pdf = "421_MeghaSubramani_Presentation.pdf"
    with PdfPages(out_pdf) as pdf:
        add_text_slide(pdf, "1. Executive Summary", [
            "300-bond multi-currency fixed income portfolio (Total MV: INR 32,059,345.97)",
            "Built end-to-end Convexity Sensitivity AI Agent in Python, R, Excel & Power BI",
            "Portfolio Modified Duration: 4.2031 yrs | Convexity: 44.0614 | DV01: INR 8,948.25/bp",
            "1,000-scenario 3-factor Monte Carlo engine & ML price predictors deployed",
            "Designed Bond Risk Lab gamified training simulation platform",
        ])
        add_image_slide(pdf, "2. Market Overview & Yield Curve Fit", "outputs/07_yield_curve_fit.png",
                        "Nelson-Siegel R² = 0.9464 (8.43 bps RMSE) | Svensson R² = 0.9579 (7.47 bps RMSE)")
        add_image_slide(pdf, "3. Duration & Convexity Framework (KRD)", "outputs/02_krd_bar_chart.png",
                        "Key Rate Duration sum matches Portfolio Modified Duration (4.2031 yrs) with 0.000000 error")
        add_image_slide(pdf, "4. Portfolio Analytics: Rating & Tenor Heatmap", "outputs/04_krd_heatmap.png",
                        "Decomposed interest rate risk across Credit Rating × Tenor Bucket")
        add_image_slide(pdf, "5. Monte Carlo VaR & Convexity Tail Effect", "outputs/05_mc_pnl_histogram.png",
                        "VaR 95%: -INR 20.44L | CVaR 95%: -INR 24.80L | VaR 99%: -INR 26.56L | CVaR 99%: -INR 30.35L")
        add_image_slide(pdf, "6. ML Model Comparison & Feature Importance", "outputs/08_ml_feature_importance.png",
                        "Best Model: Neural Network (RMSE 2.5568, R² 0.8346) vs XGBoost (R² 0.7385) & RF (R² 0.5825)")
        add_text_slide(pdf, "7. Bond Risk Lab (Gamified Simulation)", [
            "Browser-based training platform for Treasury, ALM & fixed income analysts",
            "6 progressive campaign levels: Single Bond → Multi-Bond → KRD → MC → ML → Crisis Mode",
            "1,000-point scoring rubric across accuracy, VaR, ML quality, curve fit & speed",
            "7 analyst progression ranks and 20 achievement badges for retention",
        ])
        add_text_slide(pdf, "8. Real-World Case Study Highlights", [
            "RBI 2022–23 Rate Hike (+250 bps): Convexity cushioned long gilt losses by ~3–5%",
            "SVB Collapse (Mar 2023): Negative convexity in Agency MBS amplified HTM losses",
            "Indian Gilt Rally 2019–20 (-250 bps): Positive convexity delivered 3–9% alpha bonus",
            "Tata Sons Perpetuals: Dynamic yield-dependent duration=(1+y)/y & convexity=2/y²",
        ])
        add_text_slide(pdf, "9. Business Model & 5-Year Revenue", [
            "B2B SaaS Bank Treasury Training: INR 12,000–20,000 / user / year",
            "Insurance/Pension Training & University Licensing (INR 2–5 lakh / institution)",
            "Retail CFA/FRM Prep & Certification: INR 4,999–7,999 / candidate",
            "5-Year Target Revenue: INR 63L (Y1) → INR 8Cr (Y3) → INR 35Cr (Y5)",
        ])
        add_text_slide(pdf, "10. Key Learnings & Next Steps", [
            "Convexity materially cushions tail losses (+INR 2.66L avg on >150 bps shocks)",
            "Non-parallel curve shifts require KRD decomposition rather than single ModDur",
            "ML (Neural Networks / XGBoost) accelerates stress testing across large portfolios",
            "Next Steps: Push all code/deliverables to Zetheta private GitHub repo & submit",
        ])

    print(f"Saved: {out_pdf} (10 slides)")


if __name__ == "__main__":
    main()
    