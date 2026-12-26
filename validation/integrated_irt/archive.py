"""Unpack original MAP chart and mask. No response generation or calibration."""
import base64, zlib, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd


def archived():
    folder=Path(__file__).resolve().parents[1]
    book=json.loads((folder/"mega_scientific_closure/U_ORIGINAL_RAW.json").read_bytes())
    def read(name):
        f=book["profiles"]["partial_3PL_MAP"]["files"][name+".json"]
        raw=zlib.decompress(base64.b64decode(f["zlib_base64"]))
        assert hashlib.sha256(raw).hexdigest()==f["sha256"]
        return json.loads(raw)
    cfg=read("CONFIG")
    x=pd.read_csv(folder.parent/cfg["source"]).astype(float).mask(np.asarray(cfg["mask"],bool))
    digest=hashlib.sha256(x.to_csv(index=False,lineterminator="\n").encode()).hexdigest()
    assert digest=="4d5ea529ab160f61f4d4baec9a4f155f2e9d996d2012ee232caa6d3228103cd0"
    return x,cfg,read("Python_INFORMATION"),read("NATIVE_FIT")


def comparison():
    from core.irt_observed_binary import Engine
    x,cfg,r,fit=archived()
    start=time.process_time()
    engine=Engine(x,"3PL","MAP")
    v=np.asarray(r["center"])
    ll,obj,g,I=engine(v,True)
    cov=np.linalg.inv(I)
    sd=np.array(r["SE"])
    result=dict(LL=abs(ll-fit["log_likelihood"]),posterior=abs(obj-fit["log_posterior"]),
                score=max(abs(g))/len(x),condition=np.linalg.cond(I),
                rel_SE=max(abs(np.sqrt(cov.diagonal())/sd-1)),
                standardized=np.max(abs(cov-r["covariance"])/np.outer(sd,sd)),
                cpu=time.process_time()-start)
    print(result)
    assert result["standardized"]<=1e-5 and result["rel_SE"]<=1e-5
    assert max(result["LL"],result["posterior"])<=1e-6 and result["score"]<=1e-5
    assert result["condition"]<=1e8 and np.linalg.eigvalsh(I)[0]>0
    return result

if __name__=="__main__":
    comparison()
