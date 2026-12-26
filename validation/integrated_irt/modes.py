"""Check the wrapper on fixed coefficients, without calibration."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from mirt.models.dichotomous import ThreeParameterLogistic
from mirt.results.fit_result import FitResult
from core.irt_binary_methods import person_scores
from core.irt_modal_completion import person_scores as scores

D = Path(__file__).resolve().parents[2]/"tests/fixtures/irt_b11"
x = pd.read_csv(D/"data_irt3pl_ok.csv").to_numpy(float)
p = pd.read_csv(D/"py_items_irt3pl_ok.csv").iloc[:,1:].to_numpy(float)
p[0,0] = 5
m = ThreeParameterLogistic(n_items=x.shape[1])
m.set_parameters(discrimination=p[:,0],difficulty=p[:,1],guessing=p[:,2])
m._is_fitted=True
# Fixed-item carrier. No item fit or likelihood claim.
f = FitResult(model=m,log_likelihood=float('nan'),n_iterations=0,converged=True,
              standard_errors={},aic=float('nan'),bic=float('nan'),n_observations=len(x),n_parameters=36)
o = SimpleNamespace(model="3PL",n_items=x.shape[1],fit=f)
np.savetxt("steep.csv",p,delimiter=",")
for method in ("MLE","MAP"):
    old=person_scores(o,x,method=method)
    new=scores(o,x,method=method)
    fail=old.Durum.str.startswith("Durağanlık")
    changed=new.Durum.str.contains("Newton")
    pd.testing.assert_frame_equal(old[~changed],new[~changed])
    assert not (changed & ~fail).any()
    print(method,fail.sum(),changed.sum())
    np.savetxt(method+".modes",np.c_[x[changed],new.loc[changed,["Yetenek (θ)","SH (θ)"]]],delimiter=",")
