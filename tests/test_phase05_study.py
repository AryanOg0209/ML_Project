import numpy as np
import pandas as pd
import pytest

from src.phase05_study import Frequencies, original_metrics, preprocessor, transform_target


def test_encoder_imputer_and_scaler_ignore_validation_poisoning():
    train = pd.DataFrame({"space":[1.,3.,np.nan], "zone":["A","B",np.nan]})
    validator = pd.DataFrame({"space":[999999.], "zone":["unseen"]})
    p = preprocessor(train,["zone"],"median","onehot",indicators=True)
    p.fit(train)
    before = p.named_transformers_["numeric"].named_steps["simpleimputer"].statistics_.copy()
    assert np.isfinite(p.transform(validator)).all()
    np.testing.assert_array_equal(before,[2.])
    np.testing.assert_array_equal(before,p.named_transformers_["numeric"].named_steps["simpleimputer"].statistics_)
    assert p.named_transformers_["numeric"].named_steps["simpleimputer"].indicator_.features_.tolist()==[0]
    assert "unseen" not in p.named_transformers_["category"].named_steps["onehotencoder"].categories_[0]


def test_frequency_and_structural_zero():
    f = Frequencies().fit([["a"],["a"],["b"]])
    np.testing.assert_allclose(f.transform([["a"],["unknown"]]),[[2/3],[0.]])
    X = pd.DataFrame({"area":[0.,10,np.nan],"zone":["A","B","C"]})
    p = preprocessor(X,["zone"],"mean","onehot")
    p.fit(X)
    assert p.named_transformers_["numeric"].named_steps["simpleimputer"].statistics_.tolist()==[5.]


@pytest.mark.parametrize("mode",["raw","log1p","boxcox"])
def test_original_scale_round_trip(mode):
    price = np.array([10000,123456,222222,600000,3000000],dtype=float)
    encoded,inverse = transform_target(price,mode)
    np.testing.assert_allclose(inverse(encoded),price,rtol=1e-10)
    assert original_metrics(price,inverse(encoded))["rmsle"]<1e-9


def test_boxcox_invalid_labels_and_clipping():
    with pytest.raises(ValueError,match="positive"):
        transform_target([1000,0],"boxcox")
    _,inverse=transform_target([1000,5000],"log1p")
    assert inverse([-1.,0.]).tolist()==[0.,0.]
    with pytest.raises(ValueError,match="misaligned"):
        original_metrics([100],[-1])


def test_historical_encoding_excludes_same_day_and_future_updates():
    from src.phase05_historical_encoding import encode

    query = pd.DataFrame({"sale_date":pd.to_datetime(["2021-03-01","2021-03-01"]),"zone":["R","unseen"]})
    reference = pd.DataFrame({"sale_date":pd.to_datetime(["2021-01-01"]*4),
                "available_at":pd.to_datetime(["2021-02-01","2021-02-01","2021-03-01","2021-04-01"]),
                "zone":["R","C","R","R"],"log_price":[12.,10.,100.,100.]})
    score,count = encode(query,reference)
    assert count.tolist()==[1,0]
    np.testing.assert_allclose(score,[1/21,0])
    reference.loc[2:,"log_price"]=99999
    np.testing.assert_array_equal(encode(query,reference)[0],score)

def test_acris_matching_uses_exact_parcels_and_conservative_availability():
    from src.nyc_acris import resolve

    sales = pd.DataFrame({
        "transaction_id": ["eligible", "ambiguous", "wrong_parcel", "late"],
        "bbl": ["a", "b", "c", "d"],
        "sale_date": pd.to_datetime(["2021-01-01"] * 4),
        "sale_price": [200000.0] * 4,
    })
    deeds = pd.DataFrame({
        "document_id": list("ABCDE"),
        "sale_date": pd.to_datetime(["2021-01-01"] * 5),
        "sale_price": [200000.0] * 5,
        "recorded": pd.to_datetime(["2021-01-10"] * 5),
        "modified": pd.to_datetime(["2021-01-12"] * 4 + ["2021-12-31"]),
    })
    legal = pd.DataFrame({"document_id": list("ABCDE"), "bbl": ["a", "b", "b", "x", "d"]})
    result = resolve(sales, deeds, legal)
    assert result.transaction_id.tolist() == ["eligible"]
    assert result.available_at.tolist() == [pd.Timestamp("2021-01-13")]


def test_interactions_use_only_positive_denominators():
    from src.phase05_supplement import interactions

    X = pd.DataFrame({"lotarea": [10., 0., np.nan], "bldgarea": [5., 6., 7.],
                      "lotfront": [2., 2., 2.], "lotdepth": [3., 4., np.nan]})
    result = interactions(X)
    np.testing.assert_allclose(result.building_to_lot_area, [.5, np.nan, np.nan])
    np.testing.assert_allclose(result.lot_frontage_times_depth, [6., 8., np.nan])
