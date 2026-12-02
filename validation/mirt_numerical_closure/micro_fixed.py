"""One no-item-fit native R/Python comparison batch on new fixed patterns."""
import argparse, hashlib, json, os, platform, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import mirt
from scipy.special import logsumexp
from mirt.results.fit_result import FitResult
from core.irt_mirt_scoring import scoring_fit
from validation.mirt_cfa_phase2 import runner as H
from validation.mirt_numerical_closure.runner import put, rrun
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent

def checksum(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def patterns(j):
    n=np.arange(32)[:,None];i=np.arange(j)[None,:]
    return (n*(i+1)+i*i+n//5)%5

def objective_derivatives(theta,x,a,steps,S):
    """Independent convex GPCM negative log posterior in physical theta."""
    theta=np.asarray(theta,float);inv=np.linalg.inv(S)
    value=.5*theta@inv@theta;g=inv@theta;h=inv.copy()
    for i in range(len(a)):
        eta=np.r_[0.,np.cumsum(a[i]@theta-a[i].sum()*steps[i])]
        lp=eta-logsumexp(eta);p=np.exp(lp);c=np.arange(len(p))
        mean=p@c;variance=p@((c-mean)**2)
        value-=lp[int(x[i])]
        g=g+a[i]*(mean-x[i]);h=h+variance*np.outer(a[i],a[i])
    return float(value),g,h

def derivative_audit(x,a,b,S):
    t=np.array([.23,-.41]);v,g,h=objective_derivatives(t,x,a,b,S)
    checks=[]
    for step in (1e-4,5e-5):
        eye=np.eye(2)*step
        gn=np.array([(objective_derivatives(t+d,x,a,b,S)[0]-objective_derivatives(t-d,x,a,b,S)[0])/(2*step) for d in eye])
        hn=np.column_stack([(objective_derivatives(t+d,x,a,b,S)[1]-objective_derivatives(t-d,x,a,b,S)[1])/(2*step) for d in eye])
        checks.append(dict(step=step,score_error=float(np.max(abs(g-gn))),hessian_error=float(np.max(abs(h-hn)))))
    return checks

def verified_restore(block,folder,prefix=""):
    for name,text in block["files"].items():
        assert hashlib.sha256(text.encode()).hexdigest()==block["sha256"][name],name
        if prefix and not name.startswith(prefix):continue
        relative=name[len(prefix):] if prefix else name
        # Restore only canonical inputs and the saved fit; never execute a fit.
        if relative in ("settings.json","integration.csv","trace.csv","Python/fit.json",
                        "fit/raw_parameters.csv","fit/parameters.csv","fit/metadata.json"):
            p=folder/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)

def compare_case(name,block,prefix,out):
    folder=out/name;folder.mkdir()
    verified_restore(block,folder,prefix)
    cfg=json.loads((folder/"settings.json").read_text())
    assert cfg["q"]==2 and cfg["model"]=="GPCM"
    assert json.loads((folder/"fit/metadata.json").read_text())["converged"]
    cached=FitResult.from_dict(json.loads((folder/"Python/fit.json").read_text()))
    raw_before=json.dumps(cached.to_dict(include_standard_errors=False),sort_keys=True)
    j=cfg["k"];x=patterns(j);ids=[name+"-MICRO-"+str(n) for n in range(len(x))]
    pd.DataFrame(x,columns=cached.model.item_names).to_csv(folder/"data.csv",index=False)
    pd.DataFrame({"ID":ids}).to_csv(folder/"ids.csv",index=False)
    trace=np.array([(u,v) for u in range(-3,4) for v in range(-3,4)],float)
    pd.DataFrame(trace,columns=["F1","F2"]).to_csv(folder/"trace.csv",index=False)
    cfg["N"]=len(x);put(folder/"settings.json",cfg)
    rrun([HERE/"fixed_evaluate.R",folder,ROOT],folder/"R_logs",120)
    rmeta=json.loads((folder/"evaluate_saved/metadata.json").read_text())
    assert rmeta["version"]=="1.48" and rmeta["execution"]=="SAVED ESTIMATES / NO M-STEP"
    rpars=pd.read_csv(folder/"evaluate_saved/parameters.csv")
    payload=cached.to_dict(include_standard_errors=False)
    payload["parameters"]=H.reference_parameter_payload("GPCM",rpars[["a1","a2"]].to_numpy(),rpars.filter(regex="^d").to_numpy())
    payload["latent_covariance"]=rmeta["covariance"]
    fixed=FitResult.from_dict(payload);sf=scoring_fit(fixed);S=np.asarray(rmeta["covariance"])
    assert np.linalg.eigvalsh(S).min()>0
    a=sf.model.parameters["discrimination"];b=sf.model.parameters["steps"]
    np.testing.assert_array_equal(sf.model.probability(trace),fixed.model.probability(trace))
    nativeI=np.stack([sf.model.item_information_matrix(trace,i) for i in range(j)],axis=1)
    ri=pd.read_csv(folder/"evaluate_saved/information.csv").sort_values(["Node","Item","Row","Column"]).Information.to_numpy().reshape(len(trace),j,2,2)
    tif=np.asarray(nativeI).sum(1);rtif=ri.sum(1)
    post=mirt.ability_posterior(sf,x,n_quadpts=15,person_ids=ids,batch_size=128)
    mu=np.asarray(post.mean);points=np.asarray(post.points);w=np.asarray(post.weights)
    centered=points[None,:,:]-mu[:,None,:]
    pc=np.einsum("np,npr,nps->nrs",w,centered,centered,optimize=True)
    rpc=pd.read_csv(folder/"evaluate_saved/posterior_covariance.csv")
    assert list(dict.fromkeys(rpc.ID))==ids
    rcv=rpc.sort_values(["ID","Row","Column"])
    # Preserve numeric person ordering explicitly; lexical order is not equivalent.
    rpc["Order"]=rpc.ID.map({v:n for n,v in enumerate(ids)})
    rpcv=rpc.sort_values(["Order","Row","Column"]).Covariance.to_numpy().reshape(len(x),2,2)
    np.testing.assert_allclose(w.sum(1),1,atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.diagonal(pc,axis1=1,axis2=2),np.asarray(post.standard_error)**2,atol=1e-10,rtol=0)
    assert np.linalg.eigvalsh(pc).min()>=-1e-10
    mode=mirt.fscores(sf,x,method="MAP",person_ids=ids)
    maps=np.asarray(mode.theta)
    rmap=pd.read_csv(folder/"evaluate_saved/map.csv");assert rmap.ID.tolist()==ids
    rm=rmap[["F1","F2"]].to_numpy()
    derivatives=derivative_audit(x[0],a,b,S)
    derivative_ok=all(z["score_error"]<=1e-5 and z["hessian_error"]<=1e-4 for z in derivatives)
    physical={}
    for label,values in (("Python",maps),("R",rm)):
        allg=[];mineig=[];values_objective=[]
        for n,t in enumerate(values):
            value,g,h=objective_derivatives(t,x[n],a,b,S)
            allg.append(np.max(abs(t-np.clip(t-g,-6,6))))
            mineig.append(np.linalg.eigvalsh(h).min());values_objective.append(value)
        physical[label]=dict(max_projected_gradient=float(max(allg)),min_hessian_eigenvalue=float(min(mineig)),
            boundary_coordinates=int(np.count_nonzero(np.isclose(abs(values),6,atol=1e-8,rtol=0))),
            objective=values_objective)
    crit=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())
    checks={"IIF":H.discrepancy(nativeI,ri,crit["mapping_information"]),
            "TIF":H.discrepancy(tif,rtif,j*crit["mapping_information"]),
            "posterior_covariance":H.discrepancy(pc,rpcv,1e-10),
            "MAP":H.discrepancy(maps,rm,crit["calibration_EAP"])}
    mapvalid=(rmeta["MAP_all_converged"] and derivative_ok and all(v["max_projected_gradient"]<=1e-5 and v["min_hessian_eigenvalue"]>0 for v in physical.values()))
    if not mapvalid:checks["MAP"]["status"]="FAIL / WITHHELD: convergence or KKT audit"
    assert raw_before==json.dumps(cached.to_dict(include_standard_errors=False),sort_keys=True)
    np.testing.assert_array_equal(x,patterns(j))
    put(folder/"Python_outputs.json",dict(ID=ids,MAP=maps,posterior_covariance=pc,TIF=tif))
    report=dict(checks=checks,physical_MAP=physical,derivative_audit=derivatives,R=rmeta,
        MAP_objective_max_difference=float(np.max(abs(np.asarray(physical["Python"]["objective"])-physical["R"]["objective"]))),
        N=len(x),J=j,dimensions=2,GH=15,ID_order="EXACT",scope="Fixed cached R item coefficients; new deterministic complete patterns; no calibration or inference coverage",
        calibration_count=0,source_fit_converged=True,data_sha256=checksum(folder/"data.csv"))
    report["scientific_status"]="SCOPED NUMERICAL PASS" if all(v["status"]=="PASS" for v in checks.values()) else "PARTIAL / FAILED OUTPUTS WITHHELD"
    put(folder/"comparison.json",report)
    return report

def execute(out):
    assert mirt.__version__=="1.2.0"
    out=Path(out);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    evidence=json.loads((HERE/"EVIDENCE.json").read_text())
    reports={}
    for name,block,prefix in (("M255_fixed",evidence["primary"],"M255_2F_GPCM/"),("EFA_fixed",evidence["efa_precision"],"")):
        reports[name]=compare_case(name,block,prefix,out)
    report=dict(execution="COMPLETED / NO ITEM FITS",reports=reports,calibration_count=0,
        protocol_sha256=checksum(HERE/"MICRO_PROTOCOL.md"),frozen_archive_sha256=checksum(HERE/"EVIDENCE.json"),
        versions=dict(Python=platform.python_version(),mirt=mirt.__version__,numpy=np.__version__),
        source_head=os.environ.get("GITHUB_SHA"),run_id=os.environ.get("GITHUB_RUN_ID"),seconds=time.monotonic()-start)
    files={str(p.relative_to(out)):p.read_text() for p in sorted(out.rglob("*")) if p.is_file() and p.suffix in (".json",".csv",".log",".txt") and p.stat().st_size<4_000_000}
    archive=dict(report=report,files=files,sha256={p:hashlib.sha256(t.encode()).hexdigest() for p,t in files.items()})
    put(out/"MICRO_EVIDENCE.json",archive)
    print("MICRO_REPORT="+json.dumps(report,allow_nan=False))
    # A scientifically failed output stays withheld. Successful execution is not certification.
    return 0

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--execute",required=True,type=Path)
    raise SystemExit(execute(p.parse_args().execute))
