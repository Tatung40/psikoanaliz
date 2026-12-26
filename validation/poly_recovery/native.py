"""One persistent-process parity pass. Never imports a production override."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from core.irt_python_mirt_adapter import fit_python_mirt
from core.irt_masked_univariate import fit_partial
from core.polytomous_information import coordinates,physical,slope_intercept
from validation.polytomous_mc_study import truth

ROOT=Path(__file__).parent
OUT=Path("validation-output/poly-recovery")
MODELS="GRM GRM GRM GPCM GPCM NRM NRM PCM PCM GRM GPCM".split()
DOC=json.loads((ROOT/"manifest.json").read_text())
SETTINGS=dict(n_quadpts=61,tol=1e-8,max_iter=1000)


def write(path,x):
    with path.open('x',encoding="utf8",newline="\n") as handle:
        json.dump(x,handle,default=lambda y:y.tolist(),allow_nan=False)
        handle.write("\n")


def data(idx,stage=0,rep=0):
    model=MODELS[idx]
    seed=[20261225,320,2941,idx,stage,rep,int(idx==9)]
    if idx==10:
        x=pd.read_csv("validation/evidence/p5_browser/poly_ordinal.csv").to_numpy(float)
        seed=None
    else:
        rng=np.random.default_rng(np.random.SeedSequence(seed))
        th=rng.standard_normal(500)[:,None,None]+(.35 if idx==9 else 0)
        p=truth(model) if idx==0 else {k:np.array(a) for k,a in DOC['truth'][model].items()}
        if model=='NRM':
            P=softmax(p['slopes']*th+p['intercepts'],axis=-1)
        else:
            a=p['discrimination'][:,None]
            if model=='GRM':
                F=expit(a*(th-p['thresholds']))
                P=-np.diff(np.concatenate([np.ones_like(F[:,:,:1]),F,np.zeros_like(F[:,:,:1])],2),axis=2)
            else:
                Z=np.cumsum(a*(th-p['steps']),axis=-1)
                P=softmax(np.pad(Z,((0,0),(0,0),(1,0))),axis=-1)
        x=(rng.random(P.shape[:2])[...,None]>P.cumsum(axis=2)[:,:,:-1]).sum(2).astype(float)
    if idx in (2,4,6,8,10):
        x[np.random.default_rng(2026120502).random(x.shape)<.05]=np.nan
    return model,x,seed


def fit(model,x,settings=SETTINGS):
    route=fit_partial if np.isnan(x).any() else fit_python_mirt
    return route(x,model=model,n_categories=4,estimation="ML",**settings)


def fixed_eap(out,x):
    import mirt
    z,w=np.polynomial.hermite.hermgauss(241)
    s=mirt.fscores(out.fit,x,method="EAP",n_quadpts=241)
    return dict(theta=np.ravel(s.theta),sd=np.ravel(s.standard_error),z=z*2**.5,w=w/np.pi**.5)


def main():
    for f,h in DOC['sha256'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    OUT.mkdir(parents=True,exist_ok=False)
    z,w=np.polynomial.hermite.hermgauss(61)
    for idx in range(len(MODELS)):
        d=OUT/str(idx)
        d.mkdir()
        write(d/'claim.json',dict(index=idx,stage=0,rep=0))
        start=time.process_time()
        r=dict(passed=False)
        try:
            model,x,seed=data(idx)
            r.update(model=model,seed=seed,mask=int(np.isnan(x).sum()),N=len(x),J=x.shape[1],
                     digest=hashlib.sha256(x.tobytes()).hexdigest())
            pd.DataFrame(x,columns=[f"Q{i}" for i in range(x.shape[1])]).to_csv(d/'x.csv',index=False)
            t=time.process_time()
            out=fit(model,x)
            f=out.fit
            r.update(fit_cpu=time.process_time()-t,converged=bool(f.converged),iter=f.n_iterations,
                     ll=f.log_likelihood,se_method=f.se_method,parameters=f.model.parameters,
                     masks=f.model.free_parameter_masks,free=f.n_parameters,shape=np.shape(f.vcov))
            write(d/'fit.json',r)
            rec=physical(out,x)
            v=rec['center'].reshape(x.shape[1],-1)
            canonical,D=slope_intercept(model,v)
            W=D@rec['covariance']@D.T
            assert np.linalg.eigvalsh(W)[0]>0
            r.update(rec,transformed=canonical,delta_SE=np.sqrt(W.diagonal()),
                     z=z*np.sqrt(2),w=w/np.sqrt(np.pi))
            if idx==10:
                write(d/'person.json',fixed_eap(out,x))
            r['passed']=True
        except Exception as e:
            r.update(error=repr(e))
        r['cpu']=time.process_time()-start
        write(d/'native.json',r)
        print(idx,r['model'],r.get('error'),r.get('score'),r.get('oakes_gap'),r['cpu'],flush=True)
        if idx==0:
            control=fit(model,x,{})
            from core.polytomous_inference import parameter_table
            table,_=parameter_table(control,list(map(str,range(x.shape[1]))))
            write(d/'control.json',dict(converged=bool(control.fit.converged),SE=int(table.SH.count()),
                                         settings=control.solver_settings))


if __name__=="__main__":
    main()
