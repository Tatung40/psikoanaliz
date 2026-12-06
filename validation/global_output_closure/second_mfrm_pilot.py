import itertools,json,time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from validation.global_output_closure.second_mfrm_kernel import contrast,fit,objective
d=Path("validation-output/master/second_mfrm_pilot");d.mkdir(parents=True,exist_ok=True);start=time.process_time()
rng=np.random.default_rng(219407);contexts=list(itertools.product(range(4),range(3)));X=np.array([np.r_[contrast(4)[i],contrast(3)[r]]for i,r in contexts]);N=90;K=3
theta=rng.normal(.15,.9,N);beta=np.r_[[-.6,-.2,.25],[-.3,.1]];tau=np.array([-.8,.05,.75]);eta=X@beta
p=softmax((theta[:,None,None]-eta[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)],axis=2)
x=np.array([[rng.choice(4,p=p[n,j])for j in range(len(contexts))]for n in range(N)])
np.savetxt(d/"data.csv",x,delimiter=",",fmt="%d");np.savetxt(d/"design.csv",X,delimiter=",")
try:
 rec=fit(x,X,K);rec["generation_and_native_CPU"]=time.process_time()-start
 # Also evaluate deterministic common probability grid at actual point for independent R mapping.
 v=np.array(rec["center"]);cats=np.arange(4);t=np.linspace(-4,4,41);steps=contrast(K)@v[5:7];P=softmax((t[:,None,None]-(X@v[:5])[None,:,None])*cats[None,None,:]-np.r_[0,np.cumsum(steps)],axis=2)
 rec["probability_nodes"]=t.tolist();rec["probability"]=P.tolist();gh,gw=__import__("scipy").special.roots_hermitenorm(61);rec["GH_nodes"]=gh.tolist();rec["GH_weights"]=(gw/np.sqrt(2*np.pi)).tolist();rec["K"]=K;rec["N"]=N;rec["new_item_calibrations"]=1
 (d/"PYTHON_RAW.json").write_text(json.dumps(rec));print("SECOND_MFRM_NATIVE="+json.dumps({k:rec[k]for k in("passed","logLik","optimizer_success","iterations","CPU_seconds","condition","stability","score_per_person")}),flush=True)
except Exception as e:
 (d/"NATIVE_FAILURE.json").write_text(json.dumps(dict(error=str(e),CPU_seconds=time.process_time()-start)));raise
