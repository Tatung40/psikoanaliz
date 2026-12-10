import io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ui.equating_view import ctt_compute


def test_conditional_eg_reuses_actual_see_and_same_export_table():
    data=pd.read_csv(Path(__file__).resolve().parents[1]/"validation/equating/fixtures/ctt_eg.csv")
    args=("EG","linear",None,None,None,20,25,None)
    old=ctt_compute(data,*args)
    new=ctt_compute(data,*args,conditional_eg=True)
    a=old["tables"]["Puan dönüşüm tablosu"]; b=new["tables"]["Puan dönüşüm tablosu"]
    assert "%95 GA alt" not in a
    np.testing.assert_array_equal(a["y_eşdeğeri"],b["y_eşdeğeri"])
    np.testing.assert_array_equal(a["SEE (analitik, EG)"],b["SEE (analitik, EG)"])
    np.testing.assert_array_equal(b["%95 GA alt"],b["y_eşdeğeri"]-1.96*b["SEE (analitik, EG)"])
    np.testing.assert_array_equal(b["%95 GA üst"],b["y_eşdeğeri"]+1.96*b["SEE (analitik, EG)"])
    exported=pd.read_csv(io.StringIO(b.to_csv(index=False)))
    np.testing.assert_allclose(exported["%95 GA alt"],b["%95 GA alt"],rtol=1e-14,atol=1e-14)
    assert "Finite-sample coverage" in new["meta"]["Conditional_interval"]
    assert exported["Method"].eq(new["meta"]["Conditional_interval"]).all()
    with pytest.raises(ValueError,match="Conditional EG linear"):
        ctt_compute(data,"EG","mean",None,None,None,20,25,None,conditional_eg=True)
