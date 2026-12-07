import itertools,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax,roots_hermitenorm
from validation.global_output_closure.second_mfrm_kernel import contrast,fit
case=sys.argv[1];cfg=next(x for x in json.loads(Path("validation/global_output_closure/MASTER_SECOND_MFRM_EXPANSION_PROTOCOL.json").read_text())["cases"]if x["id"]==case)
d=Path("validation-output/master/second_mfrm_pilot");d.mkdir(parents=True,exist_ok=True);start=time.process_time();rng=np.random.default_rng(cfg["seed"])
contexts=list(itertools.product(*(range(k)for k in cfg["levels"])));X=np.array([np.concatenate([contrast(k)[index]for k,index in zip(cfg["levels"],cell)])for cell in contexts]);D=X.shape[1];N=cfg["N"];K=3
beta=np.concatenate([np.linspace(-.6,.4,k)[:-1]for k in cfg["levels"]]);theta=rng.normal(.15,.9,N);tau=np.array([-.8,.05,.75]);eta=X@beta
p=softmax((theta[:,None,None]-eta[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)],axis=2)
x=np.array([[rng.choice(4,p=p[n,j])for j in range(len(contexts))]for n in range(N)],float)
if cfg["missing"]:
 missing=(np.arange(N)[:,None]+2*np.arange(len(contexts))[None,:])%5==0;x[missing]=np.nan
assert np.isfinite(x).any(0).all()and np.isfinite(x).any(1).all()and np.linalg.matrix_rank(np.c_[np.ones(len(X)),X])==D+1
pd.DataFrame(x).to_csv(d/"data.csv",header=False,index=False);np.savetxt(d/"design.csv",X,delimiter=",");(d/"FIXTURE.json").write_text(json.dumps(cfg))
try:
 rec=fit(x,X,K);rec["generation_and_native_CPU"]=time.process_time()-start
 v=np.array(rec["center"]);t=np.linspace(-4,4,41);steps=contrast(K)@v[D:D+K-1];P=softmax((t[:,None,None]-(X@v[:D])[None,:,None])*np.arange(4)[None,None,:]-np.r_[0,np.cumsum(steps)],axis=2)
 rec["probability_nodes"]=t.tolist();rec["probability"]=P.tolist();gh,gw=roots_hermitenorm(61);rec["GH_nodes"]=gh.tolist();rec["GH_weights"]=(gw/np.sqrt(2*np.pi)).tolist();rec["K"]=K;rec["N"]=N;rec["new_item_calibrations"]=1
 (d/"PYTHON_RAW.json").write_text(json.dumps(rec));print("SECOND_MFRM_EXPANSION_NATIVE="+json.dumps(dict(case=case,passed=rec["passed"],CPU=rec["generation_and_native_CPU"],scoreN=rec["score_per_person"],condition=rec["condition"])),flush=True)
 assert rec["passed"],"Prospective native prerequisite failed; no R"
except Exception as e:
 (d/"NATIVE_FAILURE.json").write_text(json.dumps(dict(error=str(e),CPU_seconds=time.process_time()-start)));raise
