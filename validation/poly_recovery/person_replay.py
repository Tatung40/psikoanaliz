"""No refit. Compare the delivered GH241 route to the retained native and R audit."""
from types import SimpleNamespace
import numpy as np
import json
import pandas as pd
from mirt.results.fit_result import FitResult
from .native import OUT,write,SETTINGS
from core.irt_masked_univariate import observed_EAP

d=OUT/'10'
r=json.loads((d/'native.json').read_text())
v=json.loads((d/'person.json').read_text())
ref=json.loads((d/'correction/reference.json').read_text())
assert r["passed"] and ref["passed"] and ref["person"]
frame=pd.read_csv(d/'x.csv')
ll,k=r["ll"],r["free"]
fit=FitResult.from_dict(dict(model=dict(name=r["model"],n_items=r["J"],n_factors=1,
    item_names=list(frame),n_categories=[4]*r["J"],free_parameter_masks=r["masks"]),
    parameters=r["parameters"],log_likelihood=ll,aic=-2*ll+2*k,bic=-2*ll+k*np.log(r["N"]),
    n_parameters=k,n_observations=r["N"],converged=r["converged"],n_iterations=r["iter"]))
obj=SimpleNamespace(model=r["model"],fit=fit,n_items=r["J"],n_categories=4,estimation="ML",
                    masked_profile={"case":"GPCM"},solver_settings=SETTINGS)
a=observed_EAP(obj,frame.to_numpy())
gaps=dict(theta=max(abs(a["Yetenek (θ)"]-v["theta"])),sd=max(abs(a["Posterior SS (θ)"]-v["sd"])),
          audit=max(a["Quadrature max fark"]))
write(d/'replayed.json',gaps)
assert max(gaps['theta'],gaps['sd'])<=1e-12 and gaps["audit"]<=1e-6
