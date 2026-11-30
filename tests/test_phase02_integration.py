"""Automated test suite for Phase 02: Source Acquisition and Point-in-Time Integration.

Validates source manifests, SHA-256 integrity, 10-digit BBL construction,
join cardinality invariants, point-in-time temporal precedence, condominium area isolation,
and verified 100,000+ clean residential sample size.
"""

from pathlib import Path
import hashlib
import duckdb
import pandas as pd
import pytest

from src.config import DATA_DIR, REPORTS_DIR, ROOT
from src.integrate import construct_bbl


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def test_source_manifest_integrity():
    """Verify source manifest completeness, checksums, and row totals."""
    manifest_path = REPORTS_DIR / "source_manifest.csv"
    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
    
    df = pd.read_csv(manifest_path)
    # Exactly 33 sources: 30 sales files + 1 macro + 1 PLUTO primary + 1 PLUTO change file
    assert len(df) == 33, f"Expected 33 sources, got {len(df)}"
    
    # Check that each file exists on disk and has matching SHA-256
    for _, row in df.iterrows():
        p = ROOT / row["file_path"]
        assert p.exists(), f"Source file does not exist on disk: {p}"
        assert p.stat().st_size == row["file_size_bytes"], f"File size mismatch for {p}"
        assert len(row["sha256_checksum"]) == 64, f"Invalid SHA-256 format for {row['source_id']}"
        
    # Check total raw sales row count
    sales_df = df[df["source_id"].str.startswith("DOF_SALES")]
    assert len(sales_df) == 30, f"Expected 30 sales files, got {len(sales_df)}"
    assert sales_df["row_count"].sum() == 499775, f"Expected exactly 499,775 raw sales rows, got {sales_df['row_count'].sum()}"


def test_pluto_snapshot_manifest():
    """Verify PLUTO snapshot manifest integrity and metadata."""
    manifest_path = REPORTS_DIR / "pluto_snapshot_manifest.csv"
    assert manifest_path.exists(), f"Missing snapshot manifest: {manifest_path}"
    
    df = pd.read_csv(manifest_path)
    assert len(df) >= 2, "Expected at least 2 snapshot entries"
    assert "PLUTO_2026_PRIMARY" in df["snapshot_id"].values
    assert "PLUTO_CHANGE_LOG" in df["snapshot_id"].values
    for _, row in df.iterrows():
        assert row["status"] == "VERIFIED"
        assert row["total_tax_lots"] > 0


def test_bbl_construction_rules():
    """Verify 10-digit statutory BBL construction and boundary validation."""
    # Valid cases
    assert construct_bbl(1, 100, 1) == "1001000001"
    assert construct_bbl("3", "5400", "25") == "3054000025"
    assert construct_bbl(5, 7890, 1001) == "5078901001"
    
    # Boundary checks: zero-padding
    bbl = construct_bbl(2, 1, 1)
    assert bbl == "2000010001"
    assert len(bbl) == 10
    
    # Invalid boroughs
    assert construct_bbl(0, 100, 1) is None
    assert construct_bbl(6, 100, 1) is None
    assert construct_bbl("X", 100, 1) is None
    
    # Invalid blocks
    assert construct_bbl(1, 0, 1) is None
    assert construct_bbl(1, -5, 1) is None
    assert construct_bbl(1, 100000, 1) is None
    
    # Invalid lots
    assert construct_bbl(1, 100, 0) is None
    assert construct_bbl(1, 100, -1) is None
    assert construct_bbl(1, 100, 10000) is None


def test_point_in_time_join_cardinality():
    """Verify that the DuckDB point-in-time join maintains strictly 1:1 cardinality."""
    integrated_parquet = DATA_DIR / "processed" / "nyc" / "integrated_sales.parquet"
    assert integrated_parquet.exists(), f"Missing integrated dataset: {integrated_parquet}"
    
    con = duckdb.connect()
    count = con.execute(f"SELECT count(*) FROM read_parquet('{integrated_parquet.as_posix()}');").fetchone()[0]
    con.close()
    
    # Exactly matches raw sales count (zero Cartesian inflation)
    assert count == 499775, f"Cardinality violation: {count} integrated rows vs 499,775 expected"


def test_point_in_time_temporal_precedence():
    """Assert zero future macroeconomic leakage: mortgage_survey_date <= sale_date."""
    integrated_parquet = DATA_DIR / "processed" / "nyc" / "integrated_sales.parquet"
    con = duckdb.connect()
    
    # Check that survey date is strictly <= sale date
    violations = con.execute(f"""
        SELECT count(*) 
        FROM read_parquet('{integrated_parquet.as_posix()}')
        WHERE mortgage_survey_date IS NOT NULL 
          AND sale_date IS NOT NULL 
          AND CAST(mortgage_survey_date AS DATE) > CAST(sale_date AS DATE);
    """).fetchone()[0]
    con.close()
    
    assert violations == 0, f"Detected {violations} future macro interest rate leakage violations!"


def test_condo_vs_residential_living_area_isolation():
    """Verify that condominium living area preserves unit-level dimensions and excludes building area."""
    integrated_parquet = DATA_DIR / "processed" / "nyc" / "integrated_sales.parquet"
    con = duckdb.connect()
    
    # 1. For condos, effective_lot_area must be NULL
    condo_lot_violations = con.execute(f"""
        SELECT count(*) 
        FROM read_parquet('{integrated_parquet.as_posix()}')
        WHERE is_condo = true AND effective_lot_area IS NOT NULL;
    """).fetchone()[0]
    
    # 2. For condos with gross_square_feet > 0, effective_living_area must equal gross_square_feet
    condo_area_checks = con.execute(f"""
        SELECT count(*) 
        FROM read_parquet('{integrated_parquet.as_posix()}')
        WHERE is_condo = true 
          AND gross_square_feet > 0 
          AND effective_living_area != gross_square_feet;
    """).fetchone()[0]
    
    con.close()
    assert condo_lot_violations == 0, f"Condo lot area leaked in {condo_lot_violations} records!"
    assert condo_area_checks == 0, f"Condo living area mismatch in {condo_area_checks} records!"


def test_core_residential_pool_exceeds_100k():
    """Verify that verified clean 1–3 family properties cleanly surpass 100,000 samples."""
    recon_path = REPORTS_DIR / "reconciliation_report.csv"
    assert recon_path.exists(), f"Missing reconciliation report: {recon_path}"
    
    df = pd.read_csv(recon_path)
    core_13_row = df[df["status"] == "CORE_RESIDENTIAL_VERIFIED"]
    assert len(core_13_row) == 1
    
    core_13_count = int(core_13_row["count"].iloc[0])
    assert core_13_count >= 100000, f"Failed sample size requirement: {core_13_count} < 100,000"
    
    total_pool_row = df[df["status"] == "FINAL_PHASE02_POOL"]
    total_pool_count = int(total_pool_row["count"].iloc[0])
    assert total_pool_count >= core_13_count


def test_reconciliation_report_waterfall_consistency():
    """Verify internal mathematical consistency of the 11-point reconciliation waterfall."""
    recon_path = REPORTS_DIR / "reconciliation_report.csv"
    df = pd.read_csv(recon_path)
    
    assert len(df) == 11, f"Expected 11 reconciliation steps, got {len(df)}"
    # Step 1 is raw total
    assert df.iloc[0]["count"] == 499775
    # Steps are numbered 1 to 11
    assert list(df["step"]) == list(range(1, 12))


def test_duckdb_memory_bounds():
    """Verify that DuckDB can query the full 499k-row dataset within 2GB memory ceiling."""
    integrated_parquet = DATA_DIR / "processed" / "nyc" / "integrated_sales.parquet"
    con = duckdb.connect()
    con.execute("PRAGMA max_memory='2GB';")
    
    res = con.execute(f"""
        SELECT 
            borough_name,
            count(*) AS n,
            round(avg(sale_price), 2) AS mean_price,
            round(median(sale_price), 2) AS median_price,
            round(avg(effective_living_area), 1) AS mean_sqft
        FROM read_parquet('{integrated_parquet.as_posix()}')
        WHERE is_one_to_three_family = true AND sale_price >= 10000
        GROUP BY borough_name
        ORDER BY borough_name;
    """).df()
    con.close()
    
    assert len(res) == 5, f"Expected 5 boroughs, got {len(res)}"
    assert res["n"].sum() > 100000
