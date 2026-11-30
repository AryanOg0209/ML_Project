import duckdb
import pytest

from src.phase02b import historical_join


@pytest.fixture
def historical_db():
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE releases(release_id VARCHAR, available_at TIMESTAMPTZ,
                                  reference_date DATE, evidence_url VARCHAR);
            INSERT INTO releases VALUES ('a','2020-01-01T05:00:00Z','2019-12-01','fixture'),
                                        ('b','2021-01-01T05:00:00Z','2020-12-01','fixture');
            CREATE TABLE parcels(release_id VARCHAR, bbl VARCHAR, area INTEGER);
            INSERT INTO parcels VALUES ('a','1000010001',100),('b','1000010002',200);
            CREATE TABLE development(transaction_id VARCHAR, bbl VARCHAR, sale_date DATE,
                                     prediction_timestamp TIMESTAMPTZ, exclusion_reason VARCHAR);
            INSERT INTO development VALUES
                ('before','1000010001','2020-01-01','2020-01-01T04:59:59Z',NULL),
                ('boundary','1000010001','2020-01-01','2020-01-01T05:00:00Z',NULL),
                ('disappeared','1000010001','2021-01-01','2021-01-01T05:00:00Z',NULL),
                ('new','1000010002','2021-01-01','2021-01-01T05:00:00Z',NULL),
                ('excluded','1000010002','2021-01-01','2021-01-01T05:00:00Z','outside_primary_scope');
        """)
        yield con


def test_historical_boundary_and_no_fallback(historical_db):
    historical_join(historical_db)
    rows = historical_db.execute(
        'SELECT transaction_id, release_id, join_status, area FROM matched ORDER BY transaction_id'
    ).fetchall()
    assert rows == [
        ('before', None, 'no_prior_snapshot', None),
        ('boundary', 'a', 'matched_exact_bbl', 100),
        ('disappeared', 'b', 'unmatched_parcel', None),
        ('new', 'b', 'matched_exact_bbl', 200),
    ]


@pytest.mark.parametrize("mutation", [
    "INSERT INTO parcels SELECT * FROM parcels WHERE release_id='a'",
    "UPDATE parcels SET bbl='1000000001' WHERE release_id='a'",
    "UPDATE releases SET evidence_url=NULL WHERE release_id='a'",
    "UPDATE releases SET reference_date='2025-01-01' WHERE release_id='a'",
])
def test_invalid_historical_inputs_fail(historical_db, mutation):
    historical_db.execute(mutation)
    with pytest.raises(ValueError):
        historical_join(historical_db)
