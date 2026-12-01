"""Actual bounded native/R execution; no simulation campaign or fabricated reference."""
import argparse, hashlib, itertools, json, platform, subprocess, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import logsumexp
import mirt
from mirt.estimation.quadrature import GaussHermiteQuadrature
from core.irt_multidim import nominal_start
from validation.mirt_stage1 import compare as H

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,value): path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if hasattr(x,"item") else str(x))+"\n")
def observed_ll(x,p,w):
    if p.ndim==2:p=np.stack((1-p,p),-1)
    ell=np.zeros((len(x),len(w)))
    for j in range(x.shape[1]):
        valid=np.isfinite(x[:,j]) & (x[:,j]>=0)
        ell[valid]+=np.log(np.clip(p[:,j,x[valid,j].astype(int)].T,1e-300,1))
    return float(logsumexp(ell+np.log(w),axis=1).sum())
def engine_for(family,pattern):
    from mirt.models.multidimensional import MultidimensionalModel
    from mirt.models.polytomous import GradedResponseModel,GeneralizedPartialCredit,NominalResponseModel
    k,q=pattern.shape
    if family in ("Rasch","2PL"):
        engine=MultidimensionalModel(k,q,model_type="confirmatory",loading_pattern=pattern)
        engine.set_parameters(slopes=pattern*(1. if family=="Rasch" else 1.2),intercepts=np.zeros(k))
        if family=="Rasch":engine.set_free_parameter_masks(dict(slopes=np.zeros_like(pattern,bool),intercepts=np.ones(k,bool)))
    elif family=="NRM":
        engine=NominalResponseModel(k,4,n_factors=q)
        mask=np.broadcast_to(pattern[:,None,:],(k,4,q)).astype(bool).copy();mask[:,0,:]=False
        im=np.ones((k,4),bool);im[:,0]=False
        engine.set_parameters(slopes=nominal_start(pattern,4),intercepts=np.zeros((k,4)))
        engine.set_free_parameter_masks(dict(slopes=mask,intercepts=im))
    else:
        engine=(GradedResponseModel if family=="GRM" else GeneralizedPartialCredit)(k,4,n_factors=q)
        key="thresholds" if family=="GRM" else "steps"
        engine.set_parameters(**dict(discrimination=pattern*(1. if family=="PCM" else 1.2),
                                    **{key:np.tile(np.linspace(-1,1,3),(k,1))}))
        engine.set_free_parameter_masks(dict(discrimination=np.zeros_like(pattern,bool) if family=="PCM" else pattern.astype(bool),
                                            **{key:np.ones((k,3),bool)}))
    return engine
def r_source(folder):
    original=ROOT/"validation/mirt_stage1/reference.R"
    source=original.read_text()
    replacements={
      "if(mode=='fit'){\n allp":"{\n allp",
      "sc<-matrix(NA,16,2*Q)":"sc<-matrix(NA,nrow(dat),2*Q)",
      "for(n in seq_len(16))":"for(n in seq_len(nrow(dat)))",
      "for(i in seq_len(J))ell<-ell+log(pmax(p[[i]][,dat[n,i]+1],1e-300))":
        "for(i in seq_len(J))if(!is.na(dat[n,i]))ell<-ell+log(pmax(p[[i]][,dat[n,i]+1],1e-300))"}
    for before,after in replacements.items():
        if source.count(before)!=1:raise ValueError("Frozen reference adaptation anchor changed")
        source=source.replace(before,after)
    target=folder/"observed_reference.R";target.write_text(source)
    dump(folder/"reference_adaptation.json",dict(original_sha256=sha(original),replacements=replacements,adapted_sha256=sha(target)))
    return target
def r_run(folder,mode):
    target=folder/mode;target.mkdir(exist_ok=True)
    command=["Rscript",str(r_source(folder)),str(folder.resolve()),mode]
    run=subprocess.run(command,text=True,capture_output=True,timeout=600)
    (target/"stdout.log").write_text(run.stdout);(target/"stderr.log").write_text(run.stderr)
    if run.returncode:raise RuntimeError("Independent R failed; see "+str(target/"stderr.log"))
    return target
def setup(folder,cfg,data,grid):
    folder.mkdir(parents=True,exist_ok=True);data.to_csv(folder/"data.csv",index=False,na_rep="NA")
    cfg=dict(cfg,data_sha256=sha(folder/"data.csv"));dump(folder/"settings.json",cfg)
    pd.DataFrame(np.column_stack((grid.nodes,grid.weights)),columns=["T1","T2","weight"]).to_csv(folder/"integration.csv",index=False,float_format="%.17g")
    pd.DataFrame(list(itertools.product([-2.,0.,2.],repeat=2)),columns=["T1","T2"]).to_csv(folder/"trace.csv",index=False)
    return cfg
def fixed_case(folder,family,exploratory,index,criteria):
    pattern=np.zeros((10,2),int);pattern[:5,0]=1;pattern[5:,1]=1
    if exploratory:pattern[:]=1;pattern[0,1]=0
    engine=engine_for(family,pattern)
    rng=np.random.default_rng(2026120101+index);C=2 if family in ("Rasch","2PL") else 4
    x=rng.integers(C,size=(80,10)).astype(float)
    mask=np.zeros(x.size,bool);mask[rng.choice(x.size,size=round(.05*x.size),replace=False)]=True
    x[mask.reshape(x.shape)]=np.nan;x[0]=np.nan
    data=pd.DataFrame(x,columns=["M"+str(j+1) for j in range(10)])
    grid=GaussHermiteQuadrature(15,2)
    cfg=setup(folder,dict(name=family,model=family,q=2,k=10,pattern=pattern.tolist(),correlated=False,exploratory=exploratory,N=80,n_quadpts=15,max_iter=2,tol=1e-7),data,grid)
    actual=r_run(folder,"preflight")
    trace=pd.read_csv(folder/"trace.csv").to_numpy();rp,rI=H.arrays(actual,cfg);pp,pI=H.native_outputs(engine,trace)
    rr=json.loads((actual/"metadata.json").read_text())
    ll=observed_ll(x,np.asarray(engine.probability(grid.nodes)),grid.weights)
    # Public native calibration API probe, two EM steps only (not a convergence claim).
    probe_engine=engine_for(family,pattern)
    fit=mirt.EMEstimator(n_quadpts=9,max_iter=2,tol=1e-7,compute_standard_errors=False,accelerate="none").fit(probe_engine,x)
    g=GaussHermiteQuadrature(9,2)
    np.testing.assert_allclose(observed_ll(x,np.asarray(fit.model.probability(g.nodes)),g.weights),fit.log_likelihood,atol=1e-6,rtol=0)
    # Restore preregistered fixed parameters on the fitted API result; no extra fit.
    fit.model.set_parameters(**engine.parameters)
    engine=fit.model
    E=mirt.fscores(fit,x,method="EAP",n_quadpts=15,person_ids=list(range(80)))
    reap=pd.read_csv(actual/"eap.csv")
    checks=dict(probabilities=H.discrepancies(pp,rp,criteria["mapping_probability"]),
                information=H.discrepancies(pI,rI,criteria["mapping_information"]),
                native_logLik=H.discrepancies([ll],[rr["logLik"]],criteria["native_common_logLik"]),
                EAP=H.discrepancies(E.theta,reap[["F1","F2"]].to_numpy(),criteria["calibration_EAP"]),
                SD=H.discrepancies(E.standard_error,reap[["SD1","SD2"]].to_numpy(),criteria["calibration_posterior_SD"]))
    # Same fixed likelihood/prior, independent continuous posterior-mode calculation.
    M=mirt.fscores(fit,x,method="MAP",person_ids=list(range(80)))
    mode_error=objective_error=0.
    for n in range(1,9):
        valid=np.isfinite(x[n])
        def objective(t):
            p=np.asarray(engine.probability(np.asarray(t)[None,:]))
            if p.ndim==2:p=np.stack((1-p,p),-1)
            return float(.5*np.dot(t,t)-sum(np.log(max(p[0,j,int(x[n,j])],1e-300)) for j in np.flatnonzero(valid)))
        ref=minimize(objective,np.zeros(2),method="BFGS",options=dict(gtol=1e-8,maxiter=300))
        mode_error=max(mode_error,float(np.max(abs(np.asarray(M.theta)[n]-ref.x))))
        objective_error=max(objective_error,abs(objective(np.asarray(M.theta)[n])-ref.fun))
    if mode_error>1e-3 or objective_error>1e-6:raise ValueError("MAP diagnostic failed")
    if not all(c["status"]=="PASS" for c in checks.values()):raise ValueError("Fixed native/R comparison failed: "+str(checks))
    result=dict(family=family,exploratory=exploratory,status="PASS / FIXED-PARAMETER NUMERICAL ONLY",checks=checks,MAP_max_parameter_error=mode_error,MAP_max_objective_error=objective_error,api_probe_iterations=fit.n_iterations,api_probe_converged=bool(fit.converged),prior_only_person=0,missing_cells=int(np.isnan(x).sum()))
    dump(folder/"report.json",result);return result
def calibration(folder,criteria):
    cfg,data,truth,grid=H.inputs("2PL_2D",folder)
    data.to_csv(folder/"complete.csv",index=False)
    mask=np.zeros(data.size,bool);rng=np.random.default_rng(2026120102)
    mask[rng.choice(data.size,size=round(.05*data.size),replace=False)]=True
    missing=data.astype(float).mask(mask.reshape(data.shape));cfg=setup(folder,cfg,missing,grid)
    dump(folder/"mask.json",dict(seed=2026120102,positions=np.flatnonzero(mask).tolist(),complete_sha256=sha(folder/"complete.csv")))
    pattern=np.asarray(cfg["pattern"]);start=dict(slopes=pattern*1.2,intercepts=np.zeros(cfg["k"]))
    f=mirt.fit_mirt(missing,model="2PL",spec=mirt.mirt_model(cfg["syntax"],item_names=list(data.columns)),n_factors=2,start_values=start,priors=None,compute_standard_errors=False,accelerate="none",n_quadpts=15,max_iter=1000,tol=1e-7)
    dump(folder/"python_parameters.json",f.model.parameters)
    actual=r_run(folder,"fit");r=json.loads((actual/"metadata.json").read_text());pars=pd.read_csv(actual/"parameters.csv")
    pa=f.model.parameters["slopes"];pd_=f.model.parameters["intercepts"];ra=pars[["a1","a2"]].to_numpy();rd=pars["d"].to_numpy()
    cov=np.eye(2) if f.latent_covariance is None else np.asarray(f.latent_covariance);rcov=np.asarray(r["covariance"])
    trace=pd.read_csv(folder/"trace.csv").to_numpy();pp,pI=H.native_outputs(f.model,trace);rp,rI=H.arrays(actual,cfg)
    from scipy.special import expit
    pll=observed_ll(missing.to_numpy(),f.model.probability(grid.nodes),H.masses(grid.nodes,grid.weights,cov))
    rll=observed_ll(missing.to_numpy(),expit(grid.nodes@ra.T+rd),H.masses(grid.nodes,grid.weights,rcov))
    scores=mirt.fscores(f,missing.to_numpy(),method="EAP",n_quadpts=15,person_ids=list(data.index));rs=pd.read_csv(actual/"eap.csv")
    checks=dict(slopes=H.discrepancies(pa,ra,criteria["calibration_parameters"]),intercepts=H.discrepancies(pd_,rd,criteria["calibration_parameters"]),covariance=H.discrepancies(cov,rcov,criteria["calibration_covariance"]),probabilities=H.discrepancies(pp,rp,criteria["calibration_probability"]),IIF=H.discrepancies(pI,rI,criteria["calibration_information"]),TIF=H.discrepancies(pI.sum(1),rI.sum(1),len(data.columns)*criteria["calibration_information"]),EAP=H.discrepancies(scores.theta,rs[["F1","F2"]].to_numpy(),criteria["calibration_EAP"]),SD=H.discrepancies(scores.standard_error,rs[["SD1","SD2"]].to_numpy(),criteria["calibration_posterior_SD"]),common_logLik=H.discrepancies([pll],[rll],criteria["common_logLik"]),Python_native_LL=H.discrepancies([pll],[f.log_likelihood],criteria["native_common_logLik"]),R_native_LL=H.discrepancies([rll],[r["logLik"]],criteria["native_common_logLik"]))
    result=dict(status="PASS" if f.converged and r["converged"] and all(v["status"]=="PASS" for v in checks.values()) else "FAIL",Python_converged=bool(f.converged),R=r,checks=checks,settings=cfg,calibrations=dict(Python=1,R=1),n_persons=len(data),missing_cells=int(mask.sum()),inference="NOT CERTIFIED")
    dump(folder/"report.json",result)
    if result["status"]!="PASS":raise ValueError("Independent calibration comparison failed")
    return result
def main(out):
    out.mkdir(parents=True,exist_ok=True);report=dict(status="FAIL",fixed=[],calibration=None,versions=dict(Python=platform.python_version(),mirt=mirt.__version__,numpy=np.__version__,scipy=scipy.__version__),protocol_sha256=sha(HERE/"PROTOCOL.md"),criteria_sha256=sha(ROOT/"validation/mirt_stage1/criteria.json"))
    try:
        assert mirt.__version__=="1.2.0"
        criteria=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())
        retained=json.loads((HERE/"EVIDENCE.json").read_text())
        report["fixed"]=list(retained["report"]["fixed"])
        report["retained_run"]=retained["provenance"]["run"]
        for i,(family,efa) in enumerate([(m,False) for m in ("Rasch","2PL","GRM","PCM","GPCM","NRM")]+[(m,True) for m in ("2PL","GRM","GPCM")]):
            if any(r["family"]==family and bool(r["exploratory"])==efa and r["status"].startswith("PASS") for r in report["fixed"]):continue
            report["fixed"].append(fixed_case(out/(family+("_EFA" if efa else "")),family,efa,i,criteria))
            dump(out/"report.json",report)
        report["calibration"]=calibration(out/"M2PL_MCAR",criteria)
        report["status"]="PASS / SCOPED NUMERICAL ONLY"
    except Exception:
        report["error"]=traceback.format_exc();(out/"error.log").write_text(report["error"])
    dump(out/"report.json",report);print(json.dumps({k:v for k,v in report.items() if k not in ("fixed","calibration")},ensure_ascii=False))
    keep={"data.csv","complete.csv","settings.json","report.json","mask.json","parameters.csv","raw_parameters.csv","eap.csv","metadata.json","python_parameters.json","reference_adaptation.json","trace.csv","integration.csv","stderr.log","stdout.log","error.log"}
    payload={str(p.relative_to(out)):p.read_text() for p in out.rglob("*") if p.is_file() and p.name in keep}
    print("MIRT_MISSING_ARCHIVE="+json.dumps(dict(report=report,files=payload),ensure_ascii=False))
    return 0 if report["status"].startswith("PASS") else 1
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args();sys.exit(main(a.output))
