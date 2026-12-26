"""One end-to-end call per revision. Invoke with the revision root as cwd."""
import time
start=time.process_time(),time.perf_counter()
import sys, json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from archive import archived
from core.irt_masked_univariate import fit_partial,curvature,observed_EAP
from core.irt_python_mirt_report import build_report
from reports.irt_masked_report import exports
x,cfg,_,_=archived()
items=list(x)
t=time.process_time()
o=fit_partial(x.to_numpy(),model="3PL",estimation="MAP",**cfg["settings"])
fit=time.process_time()-t
t=time.process_time()
d=curvature(o,x.to_numpy(),items)
info=time.process_time()-t
s=observed_EAP(o,x.to_numpy())
assert s["Yetenek (θ)"].isna().all()
report=build_report(o,model="3PL",items=items)
assert not report.errors
files=exports(report,d,x,s)
cov=d["tables"]["Ortak_Kovaryans"].iloc[:,1:].to_numpy(float)
result=dict(fit=fit,information=info,cpu=time.process_time()-start[0],wall=time.perf_counter()-start[1],
            zip_bytes=len(files["zip"]),LL=o.fit.log_likelihood,score=d["metadata"]["KKT_N"])
if sys.platform=="win32":
    import ctypes
    data=(ctypes.c_size_t*10)()
    data[0]=ctypes.sizeof(data)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(data),ctypes.sizeof(data))
    result["peakMiB"]=data[1]/2**20
else:
    import resource
    result["peakMiB"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
print(json.dumps(result))
np.savetxt(sys.argv[1],cov)
