import numpy as np
import pandas as pd

def bond_price(
    face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2
) -> float:
    """Calculate clean bond price from discounted cash flows."""
    n = int(round(years * freq))
    if n <= 0:
        return face
    c = face * coupon_rate / freq
    r = ytm / freq
    pv_coupons = sum(c / (1 + r) ** t for t in range(1, n + 1))
    pv_principal = face / (1 + r) ** n
    return pv_coupons + pv_principal


def macaulay_duration(
    face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2
) -> float:
    """Weighted average time to receive cash flows (in years)."""
    n = int(round(years * freq))
    if n <= 0:
        return 0.0
    c = face * coupon_rate / freq
    r = ytm / freq
    price = bond_price(face, coupon_rate, ytm, years, freq)
    weighted_pv = 0.0
    for t in range(1, n + 1):
        cf = c if t < n else c + face
        pv = cf / (1 + r) ** t
        weighted_pv += (t / freq) * pv
    return weighted_pv / price


def modified_duration(
    face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2
) -> float:
    """First-order percentage price sensitivity per 1% yield change."""
    mac_d = macaulay_duration(face, coupon_rate, ytm, years, freq)
    return mac_d / (1 + ytm / freq)


def convexity(
    face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2
) -> float:
    """Second-order curvature of the price-yield relationship."""
    n = int(round(years * freq))
    if n <= 0:
        return 0.0
    c = face * coupon_rate / freq
    r = ytm / freq
    price = bond_price(face, coupon_rate, ytm, years, freq)
    conv_sum = 0.0
    for t in range(1, n + 1):
        cf = c if t < n else c + face
        pv = cf / (1 + r) ** t
        conv_sum += t * (t + 1) * pv
    return conv_sum / (price * (freq**2) * (1 + r) ** 2)


def dv01(
    face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2
) -> float:
    """Price change (in currency units) for a 1 basis point (0.01%) yield move."""
    mod_d = modified_duration(face, coupon_rate, ytm, years, freq)
    price = bond_price(face, coupon_rate, ytm, years, freq)
    return mod_d * price / 10000.0


def main():
    df = pd.read_csv("data/bond_portfolio_data.csv")

    # Test 1: Validate standard benchmark bonds (from PDF Worked Examples)
    test_bonds = [
        ("7.26% GOI 2033", 100, 0.0726, 0.0735, 9.0, 2),
        ("91-Day T-Bill", 100, 0.0000, 0.0650, 0.25, 4),
        ("8.50% AAA Corp 2027", 100, 0.0850, 0.0820, 3.0, 2),
    ]
    print("=== BENCHMARK BOND VALIDATION ===")
    for name, face, cpn, ytm, yrs, freq in test_bonds:
        p = bond_price(face, cpn, ytm, yrs, freq)
        macd = macaulay_duration(face, cpn, ytm, yrs, freq)
        modd = modified_duration(face, cpn, ytm, yrs, freq)
        conv = convexity(face, cpn, ytm, yrs, freq)
        d01 = dv01(face, cpn, ytm, yrs, freq)
        print(
            f"{name:22s} | Price: {p:8.4f} | MacD: {macd:6.4f} | ModD: {modd:6.4f} | Conv: {conv:8.4f} | DV01: {d01:.4f}"
        )

    # Test 2: Compute metrics across all 300 bonds
    df["Calc_Price"] = df.apply(
        lambda r: bond_price(
            r["FaceValue"],
            r["CouponRate"],
            r["YieldToMaturity"],
            r["YearsToMaturity"],
            int(r["CouponFrequency"]),
        ),
        axis=1,
    )
    df["Calc_MacD"] = df.apply(
        lambda r: macaulay_duration(
            r["FaceValue"],
            r["CouponRate"],
            r["YieldToMaturity"],
            r["YearsToMaturity"],
            int(r["CouponFrequency"]),
        ),
        axis=1,
    )
    df["Calc_ModD"] = df.apply(
        lambda r: modified_duration(
            r["FaceValue"],
            r["CouponRate"],
            r["YieldToMaturity"],
            r["YearsToMaturity"],
            int(r["CouponFrequency"]),
        ),
        axis=1,
    )
    df["Calc_Conv"] = df.apply(
        lambda r: convexity(
            r["FaceValue"],
            r["CouponRate"],
            r["YieldToMaturity"],
            r["YearsToMaturity"],
            int(r["CouponFrequency"]),
        ),
        axis=1,
    )
    df["Calc_DV01"] = df.apply(
        lambda r: dv01(
            r["FaceValue"],
            r["CouponRate"],
            r["YieldToMaturity"],
            r["YearsToMaturity"],
            int(r["CouponFrequency"]),
        ),
        axis=1,
    )

    # Summary statistics by Credit Rating & Sector
    summary_rating = df.groupby("CreditRating")[
        ["ModifiedDuration", "Convexity", "DV01_Per100Face"]
    ].agg(["count", "mean", "median", "min", "max"])
    summary_sector = df.groupby("Sector")[
        ["ModifiedDuration", "Convexity", "DV01_Per100Face"]
    ].agg(["count", "mean", "median", "min", "max"])

    print("\n=== SUMMARY BY CREDIT RATING ===")
    print(summary_rating.round(4))
    print("\n=== SUMMARY BY SECTOR ===")
    print(summary_sector.round(4))

    # Save enriched portfolio and summaries
    df.to_csv("data/bond_portfolio_calculated.csv", index=False)
    summary_rating.to_csv("data/summary_by_rating.csv")
    summary_sector.to_csv("data/summary_by_sector.csv")
    print(
        "\nSaved: data/bond_portfolio_calculated.csv, summary_by_rating.csv, summary_by_sector.csv"
    )


if __name__ == "__main__":
    main()
