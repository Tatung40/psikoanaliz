"""Malformed upload regression: refuse before any bootstrap or estimation."""
import pandas as pd
import pytest
@pytest.mark.parametrize("columns",[{},{"x":[1,2]},{"y":[1,2]}])
def test_frequency_profile_missing_columns_is_caught_valueerror(columns,monkeypatch):
 import core.frequency_qualified_intervals as Q
 from ui.equating_view import ctt_compute
 def forbidden(*a,**kw):pytest.fail("Malformed upload must fail before the interval producer")
 monkeypatch.setattr(Q,"compute",forbidden)
 with pytest.raises(ValueError,match="SG verisi"):
  ctt_compute(pd.DataFrame(columns),"SG","linear",None,None,None,7,7,None,frequency_profile=True,frequency_population=True,frequency_seed=1)
