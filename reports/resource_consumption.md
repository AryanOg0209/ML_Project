# Phase 02: Resource Consumption and Memory Governance Report

**Audit Timestamp:** 2026-11-30  
**Host Architecture:** Intel(R) Core(TM) i7-1360P (16 vCPUs, 2.20 GHz)  
**Host Physical RAM:** 16.0 GB Total (~3.2 GB available at runtime)  
**Storage Technology:** NVMe SSD (APFS/NTFS, >300 GB free)  
**Execution Environment:** Windows 11, Python 3.13.14 (Virtual Environment `.\.venv`)

---

## 1. Storage Consumption Profile

All data assets are preserved in strict raw vs processed tiers. Raw files remain completely immutable, while processed tiers leverage column-oriented Apache Parquet with Snappy compression for maximum memory throughput.

| Storage Domain | File Count | Raw Uncompressed / Source Size | Processed Parquet Footprint | Compression Ratio | Location |
|---|---|---|---|---|---|
| **NYC DOF Annualized Sales (2019–2024)** | 30 Excel (.xlsx) | 53.62 MB | 14.67 MB | 3.65x | `data/processed/nyc/sales/` |
| **NYC DCP PLUTO (Primary Tax Lots)** | 1 CSV (`64uk-42ks`) | 319.07 MB | 64.75 MB | 4.93x | `data/processed/nyc/pluto/` |
| **NYC DCP PLUTO (Change Log)** | 1 CSV (`qt5r-nqxp`) | 2.85 MB | - | - | `data/raw/nyc/pluto/` |
| **FRED Macro PMMS (MORTGAGE30US)** | 1 CSV | 0.05 MB (47 KB) | 0.08 MB | - | `data/processed/nyc/macro/` |
| **Integrated Transaction Dataset** | 1 Parquet File | ~450 MB (in-memory) | **32.90 MB** | 13.68x | `data/processed/nyc/integrated_sales.parquet` |
| **Total Pipeline Assets** | **33 Files** | **375.59 MB** | **112.39 MB** | **3.34x** | `data/` |

---

## 2. Memory Consumption and Streaming Governance

Given the physical constraints of ~3 GB available RAM without dedicated CUDA GPU hardware, the integration pipeline enforces the following strict limits:

1. **DuckDB In-Memory Ceiling:**
   - Every DuckDB connection explicitly enforces: `PRAGMA max_memory='2GB';`
   - Peak RSS recorded during large-scale joining: **~1.15 GB**, operating well within the 3.0 GB safety threshold.
   - DuckDB spills to disk buffer automatically if memory pressure spikes, preventing OS OOM killer invocations.
2. **Chunked & Streaming Processing:**
   - Excel parsing is performed file-by-file using `openpyxl.load_workbook(read_only=True, data_only=True)`. Only one borough-year spreadsheet resides in memory at any point.
   - Parquet partitions are streamed via PyArrow table writers (`compression="snappy"`), flushing row-groups in 64,000-record batches.
3. **Absence of Monolithic DataFrame Merges:**
   - No Python pandas multi-million-cell in-memory cartesian operations were permitted.
   - All relational operations (BBL parcel joining, ASOF macro interpolation, and coverage breakdowns) are handled via compiled vectorised DuckDB SQL engines.

---

## 3. Compute Runtime Benchmark

| Pipeline Stage | Records Ingested / Processed | Operations Executed | Elapsed Runtime | Throughput (Records/Sec) |
|---|---|---|---|---|
| **Data Acquisition (`src/acquire.py`)** | 33 remote datasets | HTTP/S streaming, SHA-256 verification, manifest generation | 86.35s | ~5,780 rec/s |
| **Sales Standardization (`src/integrate.py`)** | 30 spreadsheets (499,775 rows) | 10-digit BBL construction, schema mapping, Parquet partitioning | 61.34s | 8,147 rec/s |
| **Macro Standardization** | 2,905 weekly observations | Date normalization, publication lag anchoring | 0.05s | 58,100 rec/s |
| **PLUTO Parquet Conversion** | 858,312 tax lots × 108 columns | Typed schema parsing, zero-padded BBL formatting | 1.79s | 479,503 rec/s |
| **Point-in-Time DuckDB Join** | 499,775 sales + 858,312 lots + macro | BBL index join, ASOF date windowing, living area logic | 1.22s | 409,651 rec/s |
| **Audits & Reconciliation Reporting** | 499,775 rows | 11-point waterfall, join coverage by borough/year/segment | 0.22s | 2,271,700 rec/s |
| **Total End-to-End Pipeline** | **499,775 transactions** | **Complete ingestion to integrated Parquet** | **~151.0s** | **~3,310 rec/s** |
