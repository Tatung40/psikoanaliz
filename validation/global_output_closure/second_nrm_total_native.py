import json,time
from pathlib import Path
import numpy as np
from scipy.special import roots_hermitenorm,logsumexp
from core.irt_nominal_total import grid
out=Path("validation-output/master/second_nrm_total");out.mkdir(parents=True,exist_ok=True);start=time.process_time()
p=json.loads(Path("validation/global_output_closure/MASTER_SECOND_NRM_ITEM_POINT.json").read_text())["fit"]["parameters"]
a=np.array(p["slopes"]);b=np.array(p["intercepts"]);s=np.array([np.roll([0,1,3,4],j%4)for j in range(8)]);masks=list(range(1,256))
fine=grid(a,b,s,masks,481);coarse=grid(a,b,s,masks,241)
z,_=roots_hermitenorm(241);logits=z[:,None,None]*a[None,:,:]+b[None,:,:];prob=np.exp(logits-logsumexp(logits,axis=2,keepdims=True))
perm=np.array([2,0,3,1]);aa=a[:,perm]-a[:,perm[:1]];bb=b[:,perm]-b[:,perm[:1]];other=grid(aa,bb,s[:,perm],[1,85,255],481)
label=max(float(np.max(abs(other[m][field]-fine[m][field])))for m in other for field in("theta","SD","mass"))
serial=lambda x:{str(m):{k:v.tolist()for k,v in q.items()}for m,q in x.items()}
payload=dict(point=p,weights=s.tolist(),nodes=z.tolist(),probability=prob.tolist(),fine=serial(fine),coarse=serial(coarse),label_gap=label,CPU_seconds=time.process_time()-start,itemfits=0,MC=0)
(out/"PYTHON_RAW.json").write_text(json.dumps(payload));print("SECOND_NRM_NATIVE_CPU="+str(payload["CPU_seconds"]),flush=True)
