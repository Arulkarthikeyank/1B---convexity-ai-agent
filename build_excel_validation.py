import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side


def style_sheet(ws, num_cols, freeze_cell="A2"):
    """Apply dark header, zebra striping, thin borders, and freeze panes."""
    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True, size=11)
    zebra_fill = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for c in range(1, num_cols + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

    ws.row_dimensions[1].height = 24
    for r in range(2, ws.max_row + 1):
        for c in range(1, num_cols + 1):
            cell = ws.cell(row=r, column=c)
            cell.border = border
            if r % 2 == 1:
                cell.fill = zebra_fill

    ws.freeze_panes = freeze_cell


def apply_fmt(ws, col_idx, fmt, start_row=2):
    for r in range(start_row, ws.max_row + 1):
        ws.cell(row=r, column=col_idx).number_format = fmt


def main():
    wb = Workbook()
    port_df = pd.read_csv("data/bond_portfolio_data.csv")
    mc_df = pd.read_csv("data/mc_simulated_output.csv")
    yc_df = pd.read_csv("data/yield_curve_fitted.csv")

    # ── TAB 1: Bond Pricing Validation (5 Test Bonds) ──
    ws1 = wb.active
    ws1.title = "1_Bond_Pricing"
    ws1.append(["BondID", "CouponRate", "YearsToMaturity", "YTM", "Python_CleanPrice", "Excel_PRICE_Formula", "Diff"])
    for i, r in port_df.head(5).iterrows():
        row_idx = i + 2
        excel_formula = f"=PV(D{row_idx}/2, ROUND(C{row_idx}*2,0), -B{row_idx}*100/2, -100)"
        ws1.append([r["BondID"], r["CouponRate"], r["YearsToMaturity"], r["YieldToMaturity"], r["CleanPrice"], excel_formula, f"=E{row_idx}-F{row_idx}"])
    style_sheet(ws1, 7)
    apply_fmt(ws1, 2, "0.00%")
    apply_fmt(ws1, 3, "0.0000")
    apply_fmt(ws1, 4, "0.00%")
    apply_fmt(ws1, 5, "#,##0.0000")
    apply_fmt(ws1, 6, "#,##0.0000")
    apply_fmt(ws1, 7, "0.0000")

    # ── TAB 2: Duration & Convexity Validation ──
    ws2 = wb.create_sheet("2_Duration_Convexity")
    ws2.append(["BondID", "MacD_Python", "ModD_Python", "ModD_Formula_Check", "Convexity_Python", "DV01_Formula"])
    for i, r in port_df.head(10).iterrows():
        row_idx = i + 2
        mod_formula = f"=B{row_idx}/(1+{r['YieldToMaturity']}/2)"
        dv01_formula = f"=C{row_idx}*{r['CleanPrice']}/10000"
        ws2.append([r["BondID"], r["MacaulayDuration"], r["ModifiedDuration"], mod_formula, r["Convexity"], dv01_formula])
    style_sheet(ws2, 6)
    for col_i in [2, 3, 4, 5, 6]:
        apply_fmt(ws2, col_i, "0.0000")

    # ── TAB 3: Portfolio Aggregation Crosscheck ──
    ws3 = wb.create_sheet("3_Portfolio_Aggregation")
    ws3.append(["Metric", "Value", "Notes"])
    total_mv = float(port_df["MarketValue_INR"].sum())
    port_dur = float((port_df["ModifiedDuration"] * port_df["PortfolioWeight"]).sum())
    port_conv = float((port_df["Convexity"] * port_df["PortfolioWeight"]).sum())
    port_dv01 = float((port_df["DV01_Per100Face"] * port_df["Quantity"] / 100.0).sum())

    ws3.append(["Total Market Value (INR)", total_mv, "Sum of MarketValue_INR across 300 bonds"])
    ws3.append(["Portfolio Modified Duration (yrs)", port_dur, "Weighted by PortfolioWeight"])
    ws3.append(["Portfolio Convexity", port_conv, "Weighted by PortfolioWeight"])
    ws3.append(["Portfolio DV01 (INR / 1bp)", port_dv01, "Sum(DV01_Per100Face * Quantity / 100)"])
    ws3.append(["+100bps Duration P&L (INR)", "=-B3*0.01*B2", "Formula-driven linear impact"])
    ws3.append(["+100bps Convexity P&L (INR)", "=0.5*B4*(0.01^2)*B2", "Formula-driven quadratic adjustment"])
    ws3.append(["+100bps Net P&L (INR)", "=B6+B7", "Duration + Convexity combined"])
    style_sheet(ws3, 3)
    for r_i in [2, 5, 6, 7, 8]:
        ws3.cell(row=r_i, column=2).number_format = "#,##0.00"
    ws3.cell(row=3, column=2).number_format = "0.0000"
    ws3.cell(row=4, column=2).number_format = "0.0000"

    # ── TAB 4: VaR Validation (Parametric vs Monte Carlo) ──
    ws4 = wb.create_sheet("4_VaR_Validation")
    ws4.append(["Confidence", "MC_VaR_INR", "MC_CVaR_INR", "Parametric_VaR_INR", "Diff_INR"])
    pnl = mc_df["PnL_Total_INR"].values
    vol = float((mc_df["ParallelShift_bps"] / 10000.0).std())
    for idx, (label, z, q) in enumerate([("95%", 1.6449, 5), ("99%", 2.3263, 1)], start=2):
        mc_var = float(np.percentile(pnl, q))
        mc_cvar = float(pnl[pnl <= mc_var].mean())
        param_formula = f"=-'3_Portfolio_Aggregation'!B2*'3_Portfolio_Aggregation'!B3*{z}*{vol:.6f}"
        ws4.append([label, mc_var, mc_cvar, param_formula, f"=B{idx}-D{idx}"])
    style_sheet(ws4, 5)
    for col_i in [2, 3, 4, 5]:
        apply_fmt(ws4, col_i, "#,##0.00")

    # ── TAB 5: Nelson-Siegel Fitted Yield Curve ──
    ws5 = wb.create_sheet("5_Yield_Curve_NS")
    ws5.append(["Tenor_Years", "TenorLabel", "Actual_Yield", "NS_Fitted", "SV_Fitted", "NS_Error_bps"])
    for i, r in yc_df.iterrows():
        row_idx = i + 2
        ws5.append([r["Tenor_Years"], r["TenorLabel"], r["Yield"], r["NS_Fitted"], r["SV_Fitted"], f"=(C{row_idx}-D{row_idx})*10000"])
    style_sheet(ws5, 6)
    apply_fmt(ws5, 1, "0.00")
    apply_fmt(ws5, 3, "0.00%")
    apply_fmt(ws5, 4, "0.00%")
    apply_fmt(ws5, 5, "0.00%")
    apply_fmt(ws5, 6, "0.00")

    # Auto-adjust column widths
    for ws in wb.worksheets:
        for col in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 4, 15), 42)

    out_path = "421_MeghaSubramani_Validation.xlsx"
    wb.save(out_path)
    print(f"Saved polished workbook: {out_path} (5 formatted tabs)")


if __name__ == "__main__":
    main()