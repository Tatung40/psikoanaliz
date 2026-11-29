"""Deterministic observed-cell and category contracts; no estimation campaigns."""
import numpy as np
import pandas as pd
import pytest
from core.missing_imputation import apply, diagnose


def nominal():
    return pd.DataFrame({"ID":["p1","p2","p3","p4"],
                         "A":["red",None,"red","blue"],
                         "B":["x","x",pd.NA,"y"],"Group":[1,1,2,2]},
                        index=pd.Index([11,17,23,31],name="row"))


@pytest.mark.parametrize("method",["keep","listwise","mode"])
def test_nominal_operations_preserve_observed_labels_ids_and_original(method):
    original=nominal();before=original.copy(deep=True)
    result=apply(original,["A","B"],method)
    pd.testing.assert_frame_equal(original,before)
    pd.testing.assert_frame_equal(result[["ID","Group"]],original.loc[result.index,["ID","Group"]])
    for column in ("A","B"):
        observed=original.loc[result.index,column].notna()
        pd.testing.assert_series_equal(result.loc[observed.index[observed],column],
                                       original.loc[observed.index[observed],column])
    if method=="mode":
        assert result["A"].tolist()==["red","red","red","blue"]
        assert result["B"].tolist()==["x","x","x","y"]
    elif method=="listwise":assert result.index.tolist()==[11,31]
    else:pd.testing.assert_frame_equal(result,original)


def test_nominal_diagnostics_use_real_missingness_and_do_not_assume_numeric_scores():
    x=nominal();r=diagnose(x,["A","B"])
    assert r["missing"]==2 and r["complete_rows"]==2
    assert r["nominal"] and not r["binary"] and r["recommended"]=="mode"
    complete=x.fillna({"A":"red","B":"x"})
    assert diagnose(complete,["A","B"])["missing"]==0


@pytest.mark.parametrize("method",["zero","median","knn"])
def test_nominal_labels_cannot_be_silently_numeric_or_metric(method):
    with pytest.raises(ValueError,match="sayısal"):
        apply(nominal(),["A","B"],method,binary_round=True)


@pytest.mark.parametrize("operation",["diagnose","keep","listwise","zero","mode","median","knn"])
def test_actual_nonfinite_numeric_values_are_not_missing(operation):
    x=pd.DataFrame({"a":[1.,np.inf,np.nan],"b":[2.,3.,4.]})
    with pytest.raises(ValueError,match="Sonsuz"):
        diagnose(x,["a","b"]) if operation=="diagnose" else apply(x,["a","b"],operation)
    assert apply(x,["b"],"keep").equals(x)  # Unselected columns remain untouched.


@pytest.mark.parametrize("columns",[[],["a","a"],["absent"]])
def test_invalid_column_selection_is_rejected_in_diagnostics_and_application(columns):
    x=pd.DataFrame({"a":[1.,np.nan]})
    with pytest.raises(ValueError):diagnose(x,columns)
    with pytest.raises(ValueError):apply(x,columns,"keep")


def test_duplicate_frame_columns_are_rejected():
    x=pd.DataFrame([[1,2]],columns=["a","a"])
    with pytest.raises(ValueError):diagnose(x,["a"])
    with pytest.raises(ValueError):apply(x,["a"],"keep")


def test_categorical_and_nullable_mode_retain_existing_categories_and_values():
    x=pd.DataFrame({"cat":pd.Categorical(["B",None,"A","A"],categories=["A","B"],ordered=False),
                    "integer":pd.Series([2,pd.NA,2,4],dtype="Int64")})
    out=apply(x,list(x),"mode")
    assert out["cat"].dtype==x["cat"].dtype and out["cat"].tolist()==["B","A","A","A"]
    assert out["integer"].tolist()==[2,2,2,4]
    assert x.isna().sum().sum()==2


def test_named_columns_axis_keeps_diagnostics_item_column_contract():
    x=pd.DataFrame({"a":[1.,np.nan],"b":[2.,3.]});x.columns.name="original_name"
    assert diagnose(x,list(x))["per_item"].columns.tolist()==["item","missing_rate"]


@pytest.mark.parametrize("neighbors",[0,-1,1.5,True])
def test_knn_requires_positive_integer_count(neighbors):
    with pytest.raises(ValueError,match="tamsayı"):
        apply(pd.DataFrame({"x":[1.,np.nan,3.],"y":[2.,4.,6.]}),["x","y"],"knn",neighbors=neighbors)


def test_all_missing_nominal_column_cannot_be_fabricated():
    with pytest.raises(ValueError,match="Tamamı eksik"):
        apply(pd.DataFrame({"x":[None,None]}),["x"],"mode")


def test_nullable_integer_median_promotes_only_when_fractional_result_is_needed():
    x=pd.DataFrame({"x":pd.Series([2,3,pd.NA],dtype="Int64")})
    out=apply(x,["x"],"median")
    assert out["x"].tolist()==[2.,3.,2.5] and x["x"].isna().sum()==1


def test_all_missing_diagnostics_do_not_assert_a_binary_observed_scale():
    x=pd.DataFrame({"x":[None,None],"y":[np.nan,np.nan]})
    r=diagnose(x,list(x))
    assert r["missing"]==4 and not r["binary"] and r["recommended"]=="keep"
    from core.missing_advisor import advise
    advice=advise(x,list(x),"Unknown analysis")
    assert advice["pattern"]["data_type"]=="unknown"
    assert set(advice["allowed"])=={"listwise"}


@pytest.mark.parametrize("kind",["nominal","ordinal"])
@pytest.mark.parametrize("method",["zero","median","knn"])
def test_explicit_categorical_schema_blocks_metric_or_zero_imputation(kind,method):
    x=pd.DataFrame({"score":[1.,2.,3.,np.nan],"ID":["a","b","c","d"]})
    with pytest.raises(ValueError,match="kategorilerde"):
        apply(x,["score"],method,variable_types={"score":kind})


def test_ordinal_category_mode_and_mixed_frame_preserve_schema():
    x=pd.DataFrame({"ordered":pd.Categorical(["orta",None,"orta","üst"],
                    categories=["alt","orta","üst"],ordered=True),
                    "nominal":["B","A",None,"A"],"value":[1.5,2.5,3.5,4.5]})
    r=apply(x,["ordered","nominal"],"mode",
            variable_types={"ordered":"ordinal","nominal":"nominal"})
    assert r["ordered"].dtype==x["ordered"].dtype and r["ordered"].tolist()==["orta","orta","orta","üst"]
    assert r["nominal"].tolist()==["B","A","A","A"] and r["value"].equals(x["value"])
