import numpy as np
import pandas as pd
import pytest
from core.missing_regression import regression_impute


def fixture():
    x=np.arange(12,dtype=float)-5
    group=np.tile([0.,1.],6)
    data=pd.DataFrame({"ID":[f"p{i}" for i in range(12)],"x":x,"group":group,
                       "y":1+2*x-.5*group,"z":-2+.25*x+3*group},
                      index=pd.Index(np.arange(12)*3+7,name="original_row"))
    data.loc[data.index[[2,7]],"y"]=np.nan
    data.loc[data.index[[1,8]],"z"]=np.nan
    return data


TYPES={"x":"continuous","group":"binary","y":"continuous","z":"continuous"}


def test_actual_ols_imputation_coefficients_and_original_values():
    x=fixture();before=x.copy(deep=True)
    result=regression_impute(x,["y","z"],["x","group"],variable_types=TYPES)
    out=result["data"];pd.testing.assert_frame_equal(x,before)
    assert out.index.equals(x.index) and out["ID"].equals(x["ID"])
    assert out[["x","group"]].equals(x[["x","group"]])
    np.testing.assert_allclose(out.y,1+2*x.x-.5*x.group,atol=1e-12,rtol=0)
    np.testing.assert_allclose(out.z,-2+.25*x.x+3*x.group,atol=1e-12,rtol=0)
    for c in ("y","z"):assert out.loc[x[c].notna(),c].equals(x.loc[x[c].notna(),c])
    assert result["inferential_status"]=="WITHHELD"
    assert not {"SE","CI","p","p_value"} & set(result["coefficients"])
    assert result["diagnostics"].N_imputed.tolist()==[2,2]


def test_target_order_does_not_create_chained_fills():
    x=fixture()
    a=regression_impute(x,["y","z"],["x","group"],variable_types=TYPES)
    b=regression_impute(x,["z","y"],["x","group"],variable_types=TYPES)
    pd.testing.assert_frame_equal(a["data"],b["data"])


def test_missing_predictor_on_missing_target_refuses_not_silently_fills():
    x=fixture();x.loc[x.index[2],"x"]=np.nan
    with pytest.raises(ValueError,match="zincirleme"):
        regression_impute(x,["y"],["x","group"],variable_types=TYPES)


def test_missing_predictor_training_exclusions_are_reported_rows_not_deleted():
    x=fixture();x.loc[x.index[0],"x"]=np.nan
    r=regression_impute(x,["y"],["x","group"],variable_types=TYPES)
    assert len(r["data"])==len(x) and r["data"]["x"].isna().sum()==1
    assert r["diagnostics"].N_train.iloc[0]==9


@pytest.mark.parametrize("kind",["nominal","ordinal","binary",None])
def test_explicit_noncontinuous_or_unknown_target_schema_refuses(kind):
    types=dict(TYPES,y=kind)
    with pytest.raises(ValueError,match="continuous"):
        regression_impute(fixture(),["y"],["x","group"],variable_types=types)


def test_raw_nominal_predictors_are_not_silently_encoded():
    x=fixture();x["group"]=["A","B"]*6
    with pytest.raises(ValueError,match="sayısal"):
        regression_impute(x,["y"],["x","group"],variable_types=TYPES)


def test_singular_design_is_not_pseudoinverted():
    x=fixture();x["group"]=2*x.x+1
    with pytest.raises(ValueError,match="rank/condition"):
        regression_impute(x,["y"],["x","group"],variable_types=dict(TYPES,group="continuous"))


def test_constant_predictor_and_insufficient_training_refuse():
    x=fixture();x["group"]=1.
    with pytest.raises(ValueError,match="sabit"):
        regression_impute(x,["y"],["x","group"],variable_types=TYPES)
    with pytest.raises(ValueError,match="eğitim"):
        regression_impute(fixture().iloc[:4],["y"],["x","group"],variable_types=TYPES)


def test_no_missing_target_does_not_fit():
    x=fixture();x["y"]=1+2*x.x
    r=regression_impute(x,["y"],["x","group"],variable_types=TYPES)
    assert r["status"]=="NOT NEEDED" and r["coefficients"].empty
    pd.testing.assert_frame_equal(r["data"],x)


def test_binary_outcome_cannot_receive_continuous_imputation():
    x=fixture();x["y"]=[0,1,np.nan,0,1,0,1,0,1,0,1,0]
    with pytest.raises(ValueError,match="İkili"):
        regression_impute(x,["y"],["x","group"],variable_types=TYPES)
