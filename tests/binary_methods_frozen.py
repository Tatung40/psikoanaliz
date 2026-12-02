"""Archived-parameter integration fixtures. No optimization or scientific revalidation.

The test-only cache returns actual frozen coefficients at the same observed data.
It does not establish convergence, estimator accuracy or a new scientific claim.
"""
import io,json,hashlib,os
from pathlib import Path
import numpy as np
import pandas as pd
from mirt.results.fit_result import FitResult
from core.irt_python_mirt_adapter import PythonMirtResult
from validation.binary_methods.compare import native

ROOT=Path(__file__).resolve().parents[1]

def evidence():
    return json.loads((ROOT/"validation/binary_methods/EVIDENCE.json").read_text())

def archived(model="2PL",estimation="ML",common=False):
    e=evidence()
    if estimation=="MAP" and model in ("1PL","2PL"):
        case="1PL_common"if model=="1PL"and common else"1PL_fixed"if model=="1PL"else"2PL"
        parameters=pd.read_csv(io.StringIO(e["item_map_files"][case+"/Python_items.csv"]))
        metadata=e["item_map_report"]["cases"][case]["Python"]
    else:
        parameters=pd.read_csv(io.StringIO(e["person_files"][model+"/items.csv"]))
        metadata=None
    for name,value in (("a",1.),("c",0.),("d",1.)):
        if name not in parameters:parameters[name]=value
    stem={"1PL":"irt1pl_ok","2PL":"irt2pl_ok","3PL":"irt3pl_ok","4PL":"irt4pl_ok"}[model]
    data=pd.read_csv(ROOT/"tests/fixtures"/("irt_b10"if model in ("1PL","2PL")else"irt_b11")/("data_"+stem+".csv"))
    assert len(data.columns)==len(parameters)
    native_family="2PL"if model=="1PL"and common else model
    if model=="1PL"and common and metadata is None:
        # The fixed-a archive is an admissible a=1 member of the common-a model.
        assert np.array_equal(parameters.a,np.ones(len(parameters)))
    obj=native(native_family,parameters)
    if metadata is None:
        from scipy.special import logsumexp
        z,w=np.polynomial.hermite.hermgauss(61)
        p=np.asarray(obj.probability((np.sqrt(2)*z)[:,None]),float)
        x=data.to_numpy(float)
        ll=float(logsumexp(x@np.log(p).T+(1-x)@np.log1p(-p).T+np.log(w/np.sqrt(np.pi)),axis=1).sum())
        lp=None
    else:ll=metadata["logLik"];lp=metadata["logPosterior"]
    k=len(parameters)*{"1PL":1,"2PL":2,"3PL":3,"4PL":4}[model]+int(model=="1PL"and common)
    fit=FitResult(model=obj,log_likelihood=ll,n_iterations=0,converged=True,
        standard_errors={},aic=-2*ll+2*k,bic=-2*ll+np.log(len(data))*k,
        n_observations=len(data),n_parameters=k,log_posterior=lp,
        latent_mean=np.zeros(1),latent_covariance=np.eye(1))
    out=PythonMirtResult("python_mirt",model,len(data),len(parameters),None,fit,
        estimation=estimation,solver_settings=dict(max_iter=500,tol=1e-4,n_quadpts=61))
    return data,out

def install_cache(log=None):
    """Isolated test-process dependency cache; unexpected requests fail closed."""
    import mirt
    original=mirt.fit_mirt
    def cached(responses,model="2PL",**kwargs):
        estimation="MAP"if kwargs.get("priors")is not None else"ML"
        common=model=="2PL"and bool(kwargs.get("constraints"))
        family="1PL"if model=="1PL"or common else model
        data,out=archived(family,estimation,common)
        np.testing.assert_array_equal(np.asarray(responses),data.to_numpy())
        if log:
            with open(log,"a")as stream:
                stream.write(json.dumps(dict(model=family,estimation=estimation,common=common,
                    input_sha256=hashlib.sha256(np.asarray(responses).tobytes()).hexdigest()))+"\n")
        return out.fit
    mirt.fit_mirt=cached
    return original
