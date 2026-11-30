import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.phase04_split import fit_fold_transformer, fold, historical_reference, strict_roles, verify_primary


def data():
    return pd.DataFrame({
        "transaction_id":["a","b","c","d","e","f","g"],
        "sale_date":pd.to_datetime(["2019-01-01","2020-01-01","2021-06-01","2022-01-01","2022-05-01","2023-01-01","2024-01-01"]),
        "sale_year":[2019,2020,2021,2022,2022,2023,2024],
        "role":["train","train","train","validation","validation","calibration","final"],
        "property_hash":["x","x","y","y","z","w","x"],
        "borough_name":["queens","queens","bronx","bronx","brooklyn","manhattan","queens"],
    })


def test_primary_reserves_later_roles_and_preserves_repeat_within_role():
    source=data()
    result=strict_roles(source)
    verify_primary(result)
    assert set(result.loc[result.purge_reason.ne(""),"transaction_id"])=={"a","b","c"}
    source.loc[6,"property_hash"]="new"
    result=strict_roles(source)
    assert result.loc[result.transaction_id.isin(["a","b"]),"purge_reason"].eq("").all()
    result.loc[2,"purge_reason"]=""
    with pytest.raises(ValueError,match="purge"):
        verify_primary(result)


def test_temporal_same_day_and_embargo():
    source=data().set_index("transaction_id")
    train=source.loc[["a"]].copy()
    val=source.loc[["b"]].copy()
    val["sale_date"]=train.sale_date.iloc[0]
    with pytest.raises(ValueError,match="Temporal"):
        fold("temporal","test",train,val,temporal=True)
    val["sale_date"]=train.sale_date.iloc[0]+pd.Timedelta(days=2)
    with pytest.raises(ValueError,match="embargo"):
        fold("temporal","test",train,val,embargo_days=2,temporal=True)
    assert len(fold("temporal","test",train,val,embargo_days=1,temporal=True))==2


def test_protected_fold_and_geo_collision_raise():
    source=data().set_index("transaction_id")
    with pytest.raises(PermissionError,match="Calibration"):
        fold("random","x",source.loc[["a"]],source.loc[["f"]])
    with pytest.raises(ValueError,match="Group"):
        fold("geo","x",source.loc[["a"]],source.loc[["b"]],groups="borough_name")


def test_fold_fit_ignores_validation_and_handles_unseen_category():
    X=pd.DataFrame({"number":[1.,3.,999.],"boro":["queens","bronx","never_seen"]},index=["a","b","c"])
    y=pd.Series([100,200,-99],index=X.index)
    assignment=pd.DataFrame({"transaction_id":X.index,"assignment":["train","train","validation"]})
    pre=ColumnTransformer([("numeric",StandardScaler(),["number"]),
                           ("category",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["boro"])])
    actual=fit_fold_transformer(pre,X,y,assignment)
    assert actual.named_transformers_["numeric"].mean_.tolist()==[2.]
    assert actual.named_transformers_["category"].categories_[0].tolist()==["bronx","queens"]
    assert actual.transform(X.loc[["c"]])[0,1:].tolist()==[0.,0.]
    assert not hasattr(pre,"transformers_")
    with pytest.raises(ValueError,match="forbidden"):
        fit_fold_transformer(pre,X.assign(sale_price=y),y,assignment)


def test_reference_is_invariant_to_unavailable_own_and_protected_targets():
    reference=pd.DataFrame({
        "transaction_id":["ok","late","same_day","own","protected","outside","unknown"],
        "sale_date":pd.to_datetime(["2020-01-01","2020-01-01","2020-02-01","2020-01-01","2020-01-01","2020-01-01","2020-01-01"]),
        "available_at":pd.to_datetime(["2020-01-02","2020-03-01","2020-02-01","2020-01-02","2020-01-02","2020-01-02",None]),
        "property_hash":["a","a","a","a","blocked","a","a"],"sale_price":[100,200,300,400,500,600,700],
    })
    allowed=reference.transaction_id[reference.transaction_id.ne("outside")]
    kwargs=dict(cutoff=pd.Timestamp("2020-02-01"),transaction_id="own",allowed_ids=allowed,protected_groups=["blocked"])
    assert historical_reference(reference,**kwargs).transaction_id.tolist()==["ok"]
    original=historical_reference(reference,**kwargs).sale_price.mean()
    reference.loc[reference.transaction_id.ne("ok"),"sale_price"]=10**9
    assert historical_reference(reference,**kwargs).sale_price.mean()==original


def test_checksum_failure_precedes_payload_read(tmp_path):
    from src.phase04_verify import content
    from src.phase03_clean import digest

    path=tmp_path/"folds.parquet"
    pd.DataFrame({"transaction_id":["a"]}).to_parquet(path, index=False)
    hashes={path.name:digest(path)}
    assert content(tmp_path,path.name,hashes).transaction_id.tolist()==["a"]
    path.write_bytes(b"altered")
    with pytest.raises(ValueError,match="checksum"):
        content(tmp_path,path.name,hashes)


def test_repeat_sale_report_counts_restored_training_sales(tmp_path):
    from src.phase04_split import write_diagnostics

    source=data().iloc[[0,1]].copy()
    source["purge_reason"]=["property_in_later_protected_role",""]
    source["sale_price"]=[100.,200.]
    source["price_segment"]=["Q1","Q2"]
    source["property_type"]="single_family"
    rows=pd.DataFrame({"scheme":["known_property_sensitivity"]*2,"fold":["smoke"]*2,
                       "assignment":["train","validation"],"transaction_id":["a","b"]})
    write_diagnostics(source,rows,tmp_path)
    output=pd.read_csv(tmp_path/"fold_counts.csv").iloc[0]
    assert (output.train,output.validation,output.shared_properties)==(1,1,1)
