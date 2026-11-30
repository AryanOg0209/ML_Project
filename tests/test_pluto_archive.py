from zipfile import ZipFile

import pytest

from src.pluto_archive import validate_archive


def test_accepts_citywide_pluto_csv_without_extracting(tmp_path):
    path = tmp_path / "release.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("nested/pluto.csv", "BBL,LotArea,BldgArea,Version\n" +
                         "".join(f"{b}000010001.0,100,50,20v7\n" for b in range(1,6)))
    count, schema = validate_archive(path, "20v7")
    assert count == 5
    assert schema == {"nested/pluto.csv": ["bbl", "bldgarea", "lotarea", "version"]}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(("name", "content", "error"), [
    ("readme.txt", "code archive", "citywide"),
    ("pluto.csv", "BBL,LotArea,BldgArea\n1000010001,100,50\n1000010001.0,100,50", "Duplicate"),
    ("pluto.csv", "BBL,LotArea,BldgArea,Version\n1000010001,100,50,26v3", "version"),
    ("pluto.csv", "BBL,LotArea,BldgArea\n1000010001,100", "Malformed"),
])
def test_rejects_invalid_archives(tmp_path, name, content, error):
    path = tmp_path / "release.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(name, content)
    with pytest.raises(ValueError, match=error):
        validate_archive(path, "20v7")


def test_local_resume_runs_historical_join_without_output_prices(tmp_path, monkeypatch):
    import hashlib
    import json

    import duckdb

    from src import pluto_archive
    from src.pluto_comparison import profile_historical_fields

    path = tmp_path / "release.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("pluto.csv", "BBL,LotArea,BldgArea,Version\n" +
                         "".join(f"{b}000010001,100,50,20v7\n" for b in range(1,6)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{
        "release_id": "20v7", "filename": path.name,
        "download_url": "https://www.nyc.gov/release.zip",
        "reference_date": "2020-12-01",
        "verified_available_at": "2020-12-15T12:00:00+00:00",
        "evidence_url": "https://www.nyc.gov/evidence",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }]))

    def fixture_sales(con, directory):
        con.execute("""
            CREATE TABLE development AS SELECT 'sale' AS transaction_id, '1000010001' AS bbl,
            DATE '2021-01-01' AS sale_date, 2021 AS sale_year,
            TIMESTAMPTZ '2021-01-01T05:00:00Z' AS prediction_timestamp,
            NULL::VARCHAR AS exclusion_reason, 100000 AS sale_price
        """)

    monkeypatch.setattr(pluto_archive, "development_sales", fixture_sales)
    monkeypatch.setattr(pluto_archive, "PHASE", tmp_path)
    output = tmp_path / "matches.parquet"
    output_hashes = []
    for attempt in range(2):
        if attempt:
            def unexpected_normalization(*args):
                pytest.fail("Validated archive should reuse its verified cache")
            monkeypatch.setattr(pluto_archive, "normalize_archive", unexpected_normalization)
        pluto_archive.resume(tmp_path, manifest, output)
        output_hashes.append(hashlib.sha256(output.read_bytes()).hexdigest())
        with duckdb.connect() as con:
            rows = con.read_parquet(str(output))
            assert "sale_price" not in rows.columns
            assert rows.project("release_id, join_status, bldgarea").fetchall() == [
                ("20v7", "matched_exact_bbl", "50")
            ]
            rows.create_view("hist")
            profile = profile_historical_fields(con).filter("field IN ('bldgarea', 'yearbuilt')").fetchall()
            assert profile == [
                (2021, "bldgarea", 1, 0, 1, 50.0, 50.0, 1),
                (2021, "yearbuilt", 1, 1, 0, None, None, None),
            ]
    assert output_hashes[0] == output_hashes[1]


def test_rejects_non_zip(tmp_path):
    from zipfile import BadZipFile

    path = tmp_path / "damaged.zip"
    path.write_bytes(b"PK incomplete")
    with pytest.raises(BadZipFile):
        validate_archive(path, "20v7")


def test_manifest_cannot_backdate_archive_capture():
    from src.pluto_archive import validate_provenance

    record = {
        "download_url": "https://www.nyc.gov/release.zip",
        "evidence_url": "https://web.archive.org/web/20201031050102id_/https://www.nyc.gov/release.zip",
        "reference_date": "2020-09-30",
        "verified_available_at": "2020-10-31T05:01:02+00:00",
    }
    validate_provenance(record)
    with pytest.raises(ValueError, match="precedes"):
        validate_provenance({**record, "verified_available_at": "2020-10-30T00:00:00+00:00"})
    with pytest.raises(ValueError, match="publisher"):
        validate_provenance({**record, "download_url": "https://example.invalid/release.zip"})
