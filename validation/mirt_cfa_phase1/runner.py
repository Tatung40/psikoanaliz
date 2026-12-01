"""Prospective independent CFA experiment; no simulations beyond three fixed fixtures."""
import argparse,hashlib,io,itertools,json,os,platform,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import mirt
from mirt.estimation.quadrature import GaussHermiteQuadrature
from mirt.results.fit_result import FitResult
from core.irt_multidim import fit as production_fit,nominal_start,structure
from validation.mirt_stage1 import compare as H
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MODELS=("Rasch","2PL","GRM","PCM","GPCM","NRM")
SEEDS={"binary":20261201011,"ordinal":20261201012,"nominal":20261201013}
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x))+"\n")
def pattern(j):
    q=np.zeros((j,2),bool);q[:j//2,0]=True;q[j//2:,1]=True;return q
def initial(model,j,c):
    from mirt.models.multidimensional import MultidimensionalModel
    from mirt.models.polytomous import GradedResponseModel,GeneralizedPartialCredit,NominalResponseModel
    p=pattern(j);unit=model in ("Rasch","PCM")
    if model in ("Rasch","2PL"):
        e=MultidimensionalModel(j,2,model_type="confirmatory",loading_pattern=p,item_names=[f"M{i+1}" for i in range(j)])
        e.set_parameters(slopes=p.astype(float)*(1 if unit else 1.2),intercepts=np.zeros(j))
        e.set_free_parameter_masks(dict(slopes=np.zeros_like(p) if unit else p,intercepts=np.ones(j,bool)))
    elif model=="NRM":
        e=NominalResponseModel(j,c,n_factors=2,item_names=[f"M{i+1}" for i in range(j)])
        slopes=np.broadcast_to(p[:,None,:],(j,c,2)).copy();slopes[:,0]=False
        intercepts=np.ones((j,c),bool);intercepts[:,0]=False
        e.set_parameters(slopes=nominal_start(p,c),intercepts=np.zeros((j,c)))
        e.set_free_parameter_masks(dict(slopes=slopes,intercepts=intercepts))
    else:
        e=(GradedResponseModel if model=="GRM" else GeneralizedPartialCredit)(j,c,n_factors=2,item_names=[f"M{i+1}" for i in range(j)])
        key="thresholds" if model=="GRM" else "steps"
        e.set_parameters(**dict(discrimination=p.astype(float)*(1 if unit else 1.2),**{key:np.tile(np.linspace(-1,1,c-1),(j,1))}))
        e.set_free_parameter_masks(dict(discrimination=np.zeros_like(p) if unit else p,**{key:np.ones((j,c-1),bool)}))
    return e
def fixed_result(engine,cov,n):
    # Public deserializer marks a saved fixed model scoreable; no M-step or convergence claim.
    payload=dict(model=dict(name=engine.model_name,n_items=engine.n_items,n_factors=2,
        item_names=list(engine.item_names),n_categories=np.broadcast_to(np.asarray(engine.n_categories,int),(engine.n_items,)).tolist() if engine.is_polytomous else None,
        **({"loading_pattern":engine.loading_pattern.tolist()} if engine.model_name=="MIRT" else {}),
        free_parameter_masks={k:np.zeros_like(v,bool).tolist() for k,v in engine.parameters.items()}),
        parameters={k:v.tolist() for k,v in engine.parameters.items()},latent_covariance=np.asarray(cov).tolist(),latent_mean=[0.,0.],
        log_likelihood=0.,aic=0.,bic=0.,n_parameters=0,n_observations=n,n_iterations=0,converged=False)
    return FitResult.from_dict(payload)
def prepare(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);grid=GaussHermiteQuadrature(15,2)
    cov=np.array([[1.,.2],[.2,1.]])
    shared={}
    for kind,j,c in (("binary",15,2),("ordinal",15,5),("nominal",10,4)):
        folder=out/"datasets"/kind;folder.mkdir(parents=True,exist_ok=True)
        truth=initial("Rasch" if kind=="binary" else "PCM" if kind=="ordinal" else "NRM",j,c)
        if kind=="binary":truth.set_parameters(intercepts=np.linspace(-.8,.8,j))
        elif kind=="ordinal":truth.set_parameters(steps=np.tile([-1.2,-.4,.4,1.2],(j,1))+.3*np.sin(np.arange(1,j+1))[:,None])
        else:
            a=truth.parameters["slopes"]*(1+.15*np.sin(np.arange(1,j+1)))[:,None,None]
            d=.2*np.cos(np.arange(1,j+1)[:,None]*np.arange(c)[None,:]);d[:,0]=0
            truth.set_parameters(slopes=a,intercepts=d)
        theta=np.random.default_rng(SEEDS[kind]).multivariate_normal(np.zeros(2),cov,500)
        x=np.asarray(mirt.simdata(model=truth,n_persons=500,theta=theta,seed=SEEDS[kind]),int)
        frame=pd.DataFrame(x,columns=[f"M{i+1}" for i in range(j)])
        assert all(set(frame[k])==set(range(c)) for k in frame),"Absent category; never replace seed"
        frame.to_csv(folder/"coded.csv",index=False)
        ids=[f"{kind.upper()}-{n+1:04d}" for n in range(500)]
        if kind=="nominal":raw=frame.map(lambda v:"ABCD"[int(v)])
        elif kind=="ordinal":raw=frame+1
        else:raw=frame.copy()
        raw.to_csv(folder/"raw.csv",index=False)
        pd.DataFrame(theta,columns=["F1","F2"]).to_csv(folder/"theta.csv",index=False,float_format="%.17g")
        pd.DataFrame({"ID":ids}).to_csv(folder/"ids.csv",index=False)
        counts={col:{str(v):int((frame[col]==v).sum()) for v in range(c)} for col in frame}
        dump(folder/"truth.json",dict(seed=SEEDS[kind],covariance=cov,parameters=truth.parameters,counts=counts))
        shared[kind]=(frame,raw,ids,c)
    for model in MODELS:
        kind="binary" if model in ("Rasch","2PL") else "nominal" if model=="NRM" else "ordinal"
        data,raw,ids,c=shared[kind];folder=out/model;folder.mkdir(exist_ok=True)
        data.to_csv(folder/"data.csv",index=False);raw.to_csv(folder/"raw.csv",index=False)
        pd.DataFrame({"ID":ids}).to_csv(folder/"ids.csv",index=False)
        p=pattern(data.shape[1]);cfg=dict(name=model+"_CFA_2D_N500",model=model,q=2,k=data.shape[1],N=500,n_categories=c,
            category_labels=list("ABCD") if model=="NRM" else [str(v) for v in range(1,c+1)] if c>2 else ["0","1"],
            pattern=p.astype(int).tolist(),syntax=structure(p,True),correlated=True,covariance_mode="pair",
            seed=SEEDS[kind],dataset=kind,data_sha256=digest(folder/"data.csv"),raw_sha256=digest(folder/"raw.csv"),
            n_quadpts=15,max_iter=3000 if model=="NRM" else 1000,tol=1e-9 if model=="NRM" else 1e-7,
            priors=None,identification="Mean0, unit variances, named positive pure anchors, reference category0")
        dump(folder/"settings.json",cfg)
        pd.DataFrame(np.column_stack((grid.nodes,grid.weights)),columns=["F1","F2","weight"]).to_csv(folder/"integration.csv",index=False,float_format="%.17g")
        pd.DataFrame(list(itertools.product([-2.,-1.,0.,1.,2.],repeat=2)),columns=["F1","F2"]).to_csv(folder/"trace.csv",index=False)
    return out
def read(folder):return json.loads((Path(folder)/"settings.json").read_text())
def ll(x,p,w):
    if p.ndim==2:p=np.stack((1-p,p),-1)
    return H.likelihood(np.asarray(x,int),p,w)
def save_native(folder,result,data,ids,settings):
    from mirt.scoring import ability_posterior
    from scipy.special import logsumexp
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    (folder/"fit.json").write_text(json.dumps(result.to_dict(include_standard_errors=False),indent=2)+"\n")
    grid=GaussHermiteQuadrature(settings["n_quadpts"],2);cov=np.eye(2) if result.latent_covariance is None else np.asarray(result.latent_covariance)
    trace=pd.read_csv(folder.parent/"trace.csv").to_numpy()
    p,I=H.native_outputs(result.model,trace);pg,_=H.native_outputs(result.model,grid.nodes)
    np.savez_compressed(folder/"arrays.npz",probability=p,information=I,grid_probability=pg)
    E=mirt.fscores(result,data,method="EAP",n_quadpts=settings["n_quadpts"],person_ids=ids)
    M=mirt.fscores(result,data,method="MAP",person_ids=ids)
    post=ability_posterior(result,data,n_quadpts=settings["n_quadpts"],person_ids=ids,batch_size=128)
    mu=np.asarray(post.mean);points=np.asarray(post.points);weights=np.asarray(post.weights)
    pc=np.einsum("nk,nkr,nks->nrs",weights,points[None,:,:]-mu[:,None,:],points[None,:,:]-mu[:,None,:],optimize=True)
    np.testing.assert_allclose(mu,E.theta,atol=1e-10,rtol=0)
    np.testing.assert_allclose(np.diagonal(pc,axis1=1,axis2=2),np.asarray(E.standard_error)**2,atol=1e-10,rtol=0)
    pd.DataFrame(dict(ID=ids,F1=np.asarray(E.theta)[:,0],F2=np.asarray(E.theta)[:,1],SD1=np.asarray(E.standard_error)[:,0],SD2=np.asarray(E.standard_error)[:,1])).to_csv(folder/"eap.csv",index=False,float_format="%.17g")
    pd.DataFrame(dict(ID=ids,F1=np.asarray(M.theta)[:,0],F2=np.asarray(M.theta)[:,1])).to_csv(folder/"map.csv",index=False,float_format="%.17g")
    pd.DataFrame([dict(ID=ids[n],Row=r,Column=c,Covariance=pc[n,r,c]) for n in range(len(data)) for r in range(2) for c in range(2)]).to_csv(folder/"posterior_covariance.csv",index=False,float_format="%.17g")
    common=ll(data,pg,H.masses(grid.nodes,grid.weights,cov))
    if not result.n_iterations:
        result.log_likelihood=common;result.aic=result.bic=-2*common
        (folder/"fit.json").write_text(json.dumps(result.to_dict(include_standard_errors=False),indent=2)+"\n")
    np.testing.assert_allclose(result.log_likelihood,common,atol=1e-6,rtol=0) if result.n_iterations else None
    from core.irt_mirt_diagnostics import native_boundaries
    native_boundaries(result).to_csv(folder/"boundaries.csv",index=False)
    dump(folder/"metadata.json",dict(converged=bool(result.converged),iterations=result.n_iterations,
        logLik=result.log_likelihood if result.n_iterations else common,common_logLik=common,covariance=cov,
        AIC=result.aic,BIC=result.bic,parameter_count=result.n_parameters,model=result.model.model_name,
        MAP_convergence="Not exposed by native score API; numerical comparison only",n_persons=len(data),latent_covariance_eigenvalues=np.linalg.eigvalsh(cov),log_posterior=result.log_posterior))
def fixed_python(out):
    for model in MODELS:
        folder=out/model;cfg=read(folder);data=pd.read_csv(folder/"data.csv").to_numpy();ids=pd.read_csv(folder/"ids.csv").ID.tolist()
        f=fixed_result(initial(model,cfg["k"],cfg["n_categories"]),[[1.,.25],[.25,1.]],500)
        save_native(folder/"fixed_python",f,data,ids,cfg)
def fit_python(out,model):
    folder=out/model;cfg=read(folder);dest=folder/"Python";dest.mkdir(exist_ok=True)
    if (dest/"fit.json").exists():raise RuntimeError("Refusing duplicate native calibration "+model)
    started=time.monotonic();raw=pd.read_csv(folder/"raw.csv");ids=pd.read_csv(folder/"ids.csv").ID.tolist();raw.index=ids
    try:
        f=production_fit(raw,model,cfg["pattern"],correlated=True,n_quadpts=15,max_iter=cfg["max_iter"],tol=cfg["tol"],
                         labels=cfg["category_labels"] if model=="NRM" else None)
        result=f["fit"]
        (dest/"raw_fit.json").write_text(json.dumps(f["raw_fit"].to_dict(include_standard_errors=False),indent=2)+"\n")
        # Save before scoring; even nonconvergence or scoring errors retain the actual calibration.
        (dest/"fit.json").write_text(json.dumps(result.to_dict(include_standard_errors=False),indent=2)+"\n")
        save_native(dest,result,f["coded"].to_numpy(),ids,cfg)
        dump(dest/"execution.json",dict(status="EXECUTED",attempted=1,calibrations=1,seconds=time.monotonic()-started,
                                       orientation=f["orientation"],converged=bool(result.converged)))
    except Exception:
        (dest/"error.log").write_text(traceback.format_exc())
        dump(dest/"execution.json",dict(status="FAIL",attempted=1,calibrations=int((dest/"fit.json").exists()),seconds=time.monotonic()-started,error=traceback.format_exc()))
def discrepancy(x,y,tolerance=None):
    a=np.asarray(x,float);b=np.asarray(y,float)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():return dict(status="FAIL",max_absolute=None,reason="Shape/nonfinite mismatch")
    d=np.abs(a-b)
    return dict(status=("PASS" if d.max(initial=0)<=tolerance else "FAIL") if tolerance is not None else "MEASURED / NOT CERTIFIED",max_absolute=float(d.max(initial=0)),mean_absolute=float(d.mean()),tolerance=tolerance)
def load_r(folder,cfg):
    p=pd.read_csv(folder/"probabilities.csv").sort_values(["Node","Item","Category"]).Probability.to_numpy().reshape(-1,cfg["k"],cfg["n_categories"])
    I=pd.read_csv(folder/"information.csv").sort_values(["Node","Item","Row","Column"]).Information.to_numpy().reshape(-1,cfg["k"],2,2)
    return p,I
def reference_parameter_payload(model,slopes,intercepts):
    a=np.asarray(slopes);d=np.asarray(intercepts)
    if model in ("Rasch","2PL"):
        if d.ndim!=2 or d.shape[1]!=1:raise ValueError("Binary R intercepts require exactly one coefficient per item")
        return {"slopes":a.tolist(),"intercepts":d[:,0].tolist()}
    if model=="NRM":return {"slopes":a.tolist(),"intercepts":d.tolist()}
    return {"discrimination":a.tolist(),"thresholds" if model=="GRM" else "steps":(-d/a.sum(1)[:,None]).tolist()}
def compare(folder,py="Python",r="fit",fixed=False):
    cfg=read(folder);criteria=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())
    pdest=folder/py;rdest=folder/r
    pm=json.loads((pdest/"metadata.json").read_text());rm=json.loads((rdest/"metadata.json").read_text())
    pa=np.load(pdest/"arrays.npz");rp,rI=load_r(rdest,cfg)
    pe=pd.read_csv(pdest/"eap.csv");re=pd.read_csv(rdest/"eap.csv");pmap=pd.read_csv(pdest/"map.csv");rmap=pd.read_csv(rdest/"map.csv")
    assert pe.ID.tolist()==re.ID.tolist()==pmap.ID.tolist()==rmap.ID.tolist()==pd.read_csv(folder/"ids.csv").ID.tolist(),"ID/order mismatch"
    prefix="mapping" if fixed else "calibration"
    checks=dict(probability=discrepancy(pa["probability"],rp,criteria[prefix+"_probability"]),
        IIF=discrepancy(pa["information"],rI,criteria[prefix+"_information"]),
        TIF=discrepancy(pa["information"].sum(1),rI.sum(1)),
        EAP=discrepancy(pe[["F1","F2"]],re[["F1","F2"]],criteria["calibration_EAP"]),
        SD=discrepancy(pe[["SD1","SD2"]],re[["SD1","SD2"]],criteria["calibration_posterior_SD"]),
        MAP=discrepancy(pmap[["F1","F2"]],rmap[["F1","F2"]]),
        posterior_covariance=discrepancy(pd.read_csv(pdest/"posterior_covariance.csv").Covariance,pd.read_csv(rdest/"posterior_covariance.csv").Covariance),
        covariance=discrepancy(pm["covariance"],rm["covariance"],criteria["calibration_covariance"]))
    f=FitResult.from_dict(json.loads((pdest/"fit.json").read_text()))
    grid=GaussHermiteQuadrature(cfg["n_quadpts"],2);cov=np.asarray(rm["covariance"])
    rg=pd.read_csv(rdest/"integration_probabilities.csv").sort_values(["Node","Item","Category"]).Probability.to_numpy().reshape(len(grid.nodes),cfg["k"],cfg["n_categories"])
    rll=ll(pd.read_csv(folder/"data.csv").to_numpy(),rg,H.masses(grid.nodes,grid.weights,cov));pll=pm["common_logLik"]
    checks.update(common_logLik=discrepancy([pll],[rll],criteria["common_logLik"]),Python_native_LL=discrepancy([pm["logLik"]],[pll],criteria["native_common_logLik"]),R_native_LL=discrepancy([rm["logLik"]],[rll],criteria["native_common_logLik"]))
    if fixed:
        checks["prior_mass"]=discrepancy(H.masses(grid.nodes,grid.weights,np.asarray(pm["covariance"])),pd.read_csv(rdest/"prior.csv").weight,criteria["mapping_prior_mass"])
    else:
        pars=pd.read_csv(rdest/"parameters.csv");model=cfg["model"];C=cfg["n_categories"]
        ra=pars.filter(regex="^a[1-2]$").to_numpy();rd=pars.filter(regex="^d").to_numpy();params=f.model.parameters
        if model=="NRM":
            a=params["slopes"];d=params["intercepts"];ra=ra.reshape(cfg["k"],C,2);rd=rd.reshape(cfg["k"],C)
        else:
            a=params["slopes" if model in ("Rasch","2PL") else "discrimination"]
            d=params["intercepts"][:,None] if model in ("Rasch","2PL") else -a.sum(1)[:,None]*params["thresholds" if model=="GRM" else "steps"]
        checks["slopes"]=discrepancy(a,ra,criteria["calibration_parameters"])
        checks["intercepts"]=discrepancy(d,rd,criteria["calibration_parameters"])
        if model!="NRM":
            native=-params["intercepts"][:,None]/a.sum(1)[:,None] if model in ("Rasch","2PL") else params["thresholds" if model=="GRM" else "steps"]
            checks["difficulty_or_thresholds"]=discrepancy(native,-rd/ra.sum(1)[:,None],criteria["calibration_parameters"])
        expected=(cfg["k"] if model=="Rasch" else 2*cfg["k"] if model=="2PL" else cfg["k"]*(C-1) if model=="PCM" else 2*cfg["k"]*(C-1) if model=="NRM" else cfg["k"]*C)+1
        assert pm["parameter_count"]==rm["parameter_count"]==expected,("Parameter count",pm["parameter_count"],rm["parameter_count"],expected)
        for m in (pm,rm):
            np.testing.assert_allclose(m["AIC"],-2*m["logLik"]+2*expected,atol=1e-6,rtol=0)
            np.testing.assert_allclose(m["BIC"],-2*m["logLik"]+np.log(500)*expected,atol=1e-6,rtol=0)
        # Cross-score saved independent R coefficients with Python, never recalibrate.
        payload=f.to_dict(include_standard_errors=False)
        payload["parameters"]=reference_parameter_payload(model,ra,rd)
        payload["latent_covariance"]=rm["covariance"]
        reference=FitResult.from_dict(payload)
        same=mirt.fscores(reference,pd.read_csv(folder/"data.csv").to_numpy(),method="EAP",n_quadpts=15)
        checks["same_parameter_EAP"]=discrepancy(same.theta,re[["F1","F2"]],criteria["calibration_EAP"])
    registered=[x for x in checks.values() if x["status"]!="MEASURED / NOT CERTIFIED"]
    passed=all(x["status"]=="PASS" for x in registered) and bool(rm["constraints_valid"]) and (fixed or (pm["converged"] and rm["converged"]))
    result=dict(status="PASS / REGISTERED NUMERICAL OUTPUTS ONLY" if passed else "FAIL",
        model=cfg["model"],phase="FIXED PARAMETERS / NO CALIBRATION" if fixed else "INDEPENDENT CALIBRATION",
        Python=pm,R=rm,checks=checks,logLik_Python_minus_R=pll-rll,AIC_Python_minus_R=pm["AIC"]-rm["AIC"],BIC_Python_minus_R=pm["BIC"]-rm["BIC"],
        MAP_all_R_optim_converged=bool(rm.get("MAP_all_converged",False)),limitations="MAP/posterior covariance/TIF measured without equivalence certification; no inferential certificate.")
    dump(folder/("fixed_comparison.json" if fixed else "comparison.json"),result);return result
def execute(out):
    assert mirt.__version__=="1.2.0"
    out=prepare(out)
    if (out/"report.json").exists():raise RuntimeError("No duplicate campaign")
    fixed_python(out)
    process=subprocess.Popen(["Rscript",str(HERE/"batch.R"),str(out.resolve()),str(HERE/"reference.R")],
        stdout=(out/"R_batch_stdout.log").open("w"),stderr=(out/"R_batch_stderr.log").open("w"))
    report=dict(status="FAIL",models={},fixed={},versions=dict(Python=platform.python_version(),mirt=mirt.__version__,numpy=np.__version__),
        protocol_sha256=digest(HERE/"PROTOCOL.md"),criteria_sha256=digest(ROOT/"validation/mirt_stage1/criteria.json"),new_calibrations=dict(Python=0,R=0),calibration_attempts=dict(Python=0,R=0),source_sha256={str(path.relative_to(ROOT)):digest(path) for path in [HERE/"runner.py",HERE/"reference.R",HERE/"batch.R",ROOT/"core/irt_multidim.py"]},execution_head=os.environ.get("GITHUB_SHA","UNKNOWN"))
    started=time.monotonic()
    try:
        while not (out/"R_PREFLIGHT_DONE.json").exists():
            if process.poll() is not None or time.monotonic()-started>1200:raise RuntimeError("R preflight did not complete")
            time.sleep(.25)
        preflight=json.loads((out/"R_PREFLIGHT_DONE.json").read_text())
        if any(case["status"]!="EXECUTED" for case in preflight.values()):raise RuntimeError("Independent R preflight failed: "+json.dumps(preflight))
        for model in MODELS:
            report["fixed"][model]=compare(out/model,"fixed_python","preflight",True)
        if not all(x["status"].startswith("PASS") for x in report["fixed"].values()):
            (out/"STOP").write_text("Failed fixed parameter equivalence; no calibrations authorized\n")
            raise ValueError("Fixed preflight mismatch")
        (out/"PREFLIGHT_COMPARISON_PASS").write_text("All six fixed comparisons passed before any calibration\n")
        for model in MODELS:fit_python(out,model)
        process.wait(timeout=2400)
        for model in MODELS:
            folder=out/model
            try:report["models"][model]=compare(folder)
            except Exception:report["models"][model]=dict(status="FAIL",error=traceback.format_exc())
            px=json.loads((folder/"Python"/"execution.json").read_text());report["new_calibrations"]["Python"]+=px["calibrations"];report["calibration_attempts"]["Python"]+=px["attempted"]
            if (folder/"fit"/"execution.json").exists():
                rx=json.loads((folder/"fit"/"execution.json").read_text());report["new_calibrations"]["R"]+=int(rx["status"]=="EXECUTED");report["calibration_attempts"]["R"]+=int((folder/"fit"/"CALIBRATION_ATTEMPTED").exists())
        report["status"]="PASS / SCOPED NUMERICAL ONLY" if all(x["status"].startswith("PASS") for x in report["models"].values()) else "FAIL / RETAINED EVIDENCE"
    except Exception:
        report["error"]=traceback.format_exc();(out/"STOP").write_text(report["error"])
        # Preserve a failed reference/probe; do not retry or count missing fits as successes.
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:report["R_process"]="still running; no new fits requested"
    report["seconds"]=time.monotonic()-started
    dump(out/"report.json",report)
    payload={}
    keep={".json",".csv",".log",".R"}
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in keep:payload[str(p.relative_to(out))]=p.read_text()
    archive=dict(report=report,files=payload,sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in payload.items()})
    print("CFA_PHASE1_SUMMARY="+json.dumps(report,ensure_ascii=False))
    print("CFA_PHASE1_ARCHIVE="+json.dumps(archive,ensure_ascii=False))
    return 0 if report["status"].startswith("PASS") else 1
def audit(path):
    archive=json.loads(Path(path).read_text())
    for name,text in archive["files"].items():
        assert hashlib.sha256(text.encode()).hexdigest()==archive["sha256"][name],name
    assert archive["report"]["protocol_sha256"]==digest(HERE/"PROTOCOL.md")
    assert archive["report"]["criteria_sha256"]==digest(ROOT/"validation/mirt_stage1/criteria.json")
    assert set(archive["report"]["fixed"])==set(MODELS)
    return dict(integrity="PASS",scientific_status=archive["report"]["status"],new_calibrations=0,
        models={k:v["status"] for k,v in archive["report"]["models"].items()})
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--execute",type=Path);a.add_argument("--audit",type=Path);args=a.parse_args()
    if args.execute:sys.exit(execute(args.execute))
    elif args.audit:print(json.dumps(audit(args.audit)))
    else:a.error("Explicit execution or archive audit required")
