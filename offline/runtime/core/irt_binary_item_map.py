"""Explicit additional 1PL/2PL MAP profiles. Existing ML/3PL/4PL paths unchanged.

Only native public mirt APIs are used. Priors are in the stored physical
coordinates; no density Jacobian or transformed-prior substitution.
"""
import numpy as np
from core.irt_python_mirt_adapter import PythonMirtResult,normalize_solver_settings

def fit_binary_item_map(responses,*,model,common_discrimination=False,max_iter=500,tol=1e-4,n_quadpts=21):
    if model not in ("1PL","2PL") or (common_discrimination and model!="1PL"):
        raise ValueError("Bu ek MAP yolu yalnız sabit/ortak-a 1PL ve 2PL içindir.")
    x=np.asarray(responses,float)
    if x.ndim!=2 or min(x.shape)<3 or not np.isfinite(x).all() or not np.isin(x,[0,1]).all() or np.any(np.ptp(x,axis=0)==0):
        raise ValueError("Eksiksiz 0/1 yanıtlar ve her maddede iki yanıt kategorisi gerekir.")
    settings=normalize_solver_settings(max_iter=max_iter,tol=tol,n_quadpts=n_quadpts)
    import mirt
    from mirt.estimation.priors import NormalPrior,LogNormalPrior
    fixed=model=="1PL" and not common_discrimination
    priors={"difficulty":NormalPrior(mu=0,sigma=2)} if fixed else {"discrimination":LogNormalPrior(mu=0,sigma=.5)}
    kwargs=dict(model="1PL" if fixed else "2PL",priors=priors,**settings)
    if common_discrimination:kwargs["constraints"]=[{"parameter":"discrimination","items":list(range(x.shape[1]))}]
    fit=mirt.fit_mirt(x.astype(int),**kwargs)
    return PythonMirtResult("python_mirt",model,len(x),x.shape[1],None,fit,estimation="MAP",solver_settings=settings)
