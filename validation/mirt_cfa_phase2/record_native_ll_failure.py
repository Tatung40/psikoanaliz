"""Evidence completion WITHOUT calibration: a Python fit whose saved native logLik failed the registered
native/common logLik gate (1e-6) during save_native. Loads the saved fit.json, records metadata/boundaries
exactly as save_native would (minus the aborted assertion) and flags the gate failure; compare() then reports it."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from mirt.estimation.quadrature import GaussHermiteQuadrature
from mirt.results.fit_result import FitResult
from validation.mirt_cfa_phase2.runner import read,ll,dump,H
def record(folder):
    folder=Path(folder);dest=folder/"Python";cfg=read(folder)
    assert not (dest/"metadata.json").exists(),"metadata already present"
    result=FitResult.from_dict(json.loads((dest/"fit.json").read_text()))
    q=cfg["q"];grid=GaussHermiteQuadrature(cfg["n_quadpts"],q);cov=np.asarray(result.latent_covariance)
    data=pd.read_csv(folder/"data.csv").to_numpy()
    _,_=None,None
    pg,_=H.native_outputs(result.model,grid.nodes);common=ll(data,pg,H.masses(grid.nodes,grid.weights,cov))
    from core.irt_mirt_diagnostics import native_boundaries
    native_boundaries(result).to_csv(dest/"boundaries.csv",index=False)
    dump(dest/"metadata.json",dict(converged=bool(result.converged),iterations=result.n_iterations,logLik=result.log_likelihood,common_logLik=common,
        covariance=cov,AIC=result.aic,BIC=result.bic,parameter_count=result.n_parameters,model=result.model.model_name,
        MAP_convergence="Not exposed by native score API; numerical comparison only",n_persons=len(data),
        latent_covariance_eigenvalues=np.linalg.eigvalsh(cov),log_posterior=result.log_posterior,
        native_common_LL_gate="FAIL: saved native logLik differs from logLik at the saved parameters by "+repr(abs(result.log_likelihood-common)),
        recorded_without_calibration=True))
    return abs(result.log_likelihood-common)
if __name__=="__main__":print(record(sys.argv[1]))
