"""Stable effect sizes and admitted-sample accounting; no new inference scope."""
import numpy as np
import pytest
from core.dif_classical import _nagelkerke, _nagelkerke_delta, _prepare

def test_precision_at_small_likelihood_improvements():
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec=80
        for n,l0,b,a in ((10**15,-1000.,-500.,-499.99999999999994),(1000,-700.,-699.,-698.9999999999999),(1000,-700.,-690.,-680.)):
            N=Decimal(n);L0,B,A=map(Decimal.from_float,(l0,b,a))
            den=1-(2*L0/N).exp()
            r=(1-(2*(L0-A)/N).exp())/den
            d=((2*(L0-B)/N).exp()-(2*(L0-A)/N).exp())/den
            assert _nagelkerke(a,l0,n)==pytest.approx(float(r),rel=1e-12,abs=1e-300)
            assert _nagelkerke_delta(a,b,l0,n)==pytest.approx(float(d),rel=1e-12,abs=1e-300)
    assert np.isnan(_nagelkerke(-1,0,40))
    assert np.isnan(_nagelkerke_delta(-1,-2,0,40))
    assert _nagelkerke_delta(-2,-2,-10,40)==0

def test_effective_N_and_selected_response_missing_refusal():
    data=np.tile([[0,1,0],[1,0,1]],(21,1)).astype(float)
    data[-2:]=np.nan
    groups=["R"]*20+["F"]*20+["outside"]*2
    x,g,names=_prepare(data,groups,"R","F",False)
    assert len(x)==40 and g.sum()==20 and len(names)==3
    data[1,0]=np.nan
    with pytest.raises(ValueError,match="eksiksiz"):_prepare(data,groups,"R","F",False)

def test_all225_completed_independent_Rmpfr_values():
    import json
    from pathlib import Path
    raw=json.loads((Path(__file__).resolve().parents[1]/"validation/global_output_closure/MASTER_DIF_R_REFERENCE.json").read_text())
    assert raw["version"]=="1.1.3"and len(raw["rows"])==225
    for r in raw["rows"]:
        got=(_nagelkerke(r["LL_full"],r["LL_null"],r["N"]),_nagelkerke_delta(r["LL_full"],r["LL_restricted"],r["LL_null"],r["N"]))
        for value,key in zip(got,("R2","delta_R2")):
            assert abs(value-r[key])<=1e-300+1e-12*abs(r[key])
