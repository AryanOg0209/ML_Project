# Phase 02: Transaction Eligibility and Data Quality Report

**Evaluation Timestamp:** 2026-11-30 04:48:05  
**Total Ingested Records:** 499,775  

---

## 1. Price Segment and Market Classification

| Classification Tier | Criteria | Transaction Count | Pct of Raw (%) | Action Policy |
|---|---|---|---|---|
| **Zero Consideration** | `sale_price == 0` | 153,992 | 30.81% | Excluded from market valuation (gift, deed correction) |
| **Nominal Transfers** | `0 < sale_price < $10,000` | 8,963 | 1.79% | Excluded (intrafamily, non-arm's-length) |
| **Arm's-Length Market Candidates** | `sale_price >= $10,000` | 336,820 | 67.39% | Eligible for valuation model training |
| **Genuine Luxury Properties** | `sale_price >= $5,000,000` | 17,263 | 3.45% | Preserved as genuine extreme-value transactions |

---

## 2. Property Type Eligibility

- **Core 1–3 Family Dwellings:** 129,747 transactions (100% 1:1 parcel BBL mapping, land area, living area, and building attributes).
- **Condominium Units:** 995 transactions (unit living area mapped; building lot area isolated to prevent unit-area distortion).
- **Commercial & Mixed-Use:** Filtered out of primary single/multi-family hedonic valuation benchmarks.

---

## 3. Repeat Sales & Duplicates Policy

- **Exact Duplicate Transactions:** Transactions with identical BBL, sale date, and sale price represent recorded deed amendments or multi-parcel apportionments. They are deduplicated to retain one record per unique parcel-sale event.
- **Genuine Repeat Sales:** Consecutive sales of the same BBL on distinct sale dates (e.g. bought in 2019, renovated, and resold in 2023) are explicitly **preserved**. Repeat sales provide critical signal for hedonic appreciation and index tracking.
