"""Deterministic validation only. Run from a fresh output directory with PYTHONPATH at repository root."""
import time,sys,traceback,json,hashlib
from pathlib import Path
start=time.process_time(),time.perf_counter()
import numpy as np,pandas as pd
from scipy.special import expit
from core.irt_masked_univariate import fit_partial,curvature,observed_EAP
def sim(N,J,k,miss,seed):
    r=np.random.default_rng(seed);a=r.uniform(.8,1.9,J);b=np.linspace(-1.6,1.8,J);c=.18 if k>2 else 0.;d=.93 if k>3 else 1.;t=r.normal(size=N)
    if k==1:a[:]=1.3
    x=(r.random((N,J))<c+(d-c)*expit(a*(t[:,None]-b))).astype(float)
    if miss=="block":h=N//3;x[:h,2*J//3:]=np.nan;x[-h:,:J//3]=np.nan
    else:x[r.random(x.shape)<.15]=np.nan
    return x

from core.irt_observed_binary import fit_numeric
ROOT=Path(__file__).resolve().parents[2]
def run(tag):
    k=int(tag[1])
    model=f"{k}PL"
    est="MAP" if tag.endswith("MAP") else "ML"
    common=tag=="c1ML"
    if tag[0] in "cfs":
        N,J={"c1ML":(600,7),"s2ML":(700,15),"s3MAP":(800,9),"s4MAP":(1000,8)}[tag]
        x=sim(N,J,k,"block" if k==2 else "r",20261225+k)
    else:
        x=pd.read_csv(ROOT/f"tests/fixtures/irt_b{10 if k==2 else 11}/data_irt{k}pl_ok.csv").to_numpy(float)
        if tag.startswith("x"):x=x[:700,:9]
        if tag.startswith("y"):x=x[700:,:9]
    N,J=x.shape
    names=[f"I{j}" for j in range(J)]
    partial=bool(np.isnan(x).any())
    def save(n,v):
        np.savetxt(f"{tag}.{n}",v,delimiter=",",fmt="%.17g")
    save("x",np.where(np.isnan(x),-1,x))
    before=time.process_time()
    o=(fit_partial(x,model=model,estimation=est,common_discrimination=common,items=names,
             max_iter=500,tol=1e-4,n_quadpts=61) if partial else fit_numeric(x,model,est,names))
    fitcpu=time.process_time()-before
    r=curvature(o,x,names)
    t=r["tables"]
    e=observed_EAP(o,x)
    co=o.fit.coef()
    P=np.column_stack([co[k].to_numpy(float) if k in co else np.full(J,v) for k,v in
                         (("discrimination",1.),("difficulty",0.),("guessing",0.),("upper",1.))])
    save("par",P)
    save("cov",t["Ortak_Kovaryans"].iloc[:,1:].to_numpy(float))
    save("eap",e[["Yetenek (θ)","SH (θ)"]].to_numpy(float))
    rec=dict(r["metadata"],tag=tag,shape=[N,J],fit_information_cpu=fitcpu,
             sha256=hashlib.sha256(Path(tag+".x").read_bytes()).hexdigest())
    rec.update(cpu=time.process_time()-start[0],wall=time.perf_counter()-start[1])
    print(json.dumps(rec,ensure_ascii=False,allow_nan=False))
    Path(tag+".json").write_text(json.dumps(rec,ensure_ascii=False,allow_nan=False),encoding="utf8")
if __name__=="__main__":
    failed=[]
    for tag in sys.argv[1:]:
        try:run(tag)
        except Exception:
            traceback.print_exc()
            failed.append(tag)
    if failed:raise SystemExit(str(failed))
