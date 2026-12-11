"""One paired registered seed416 diagnostic. No threshold or historical hash changes."""
import hashlib, json, platform, os, contextlib
from importlib import metadata
from pathlib import Path
from unittest.mock import patch
import numpy as np

def paired(data, fit_call):
    import mirt.estimation.em as EM
    import core.irt_4pl_batch as B
    import core.irt_4pl_batch_runtime as R
    from threadpoolctl import threadpool_info
    if not R.environment_supported() or not R._install():
        raise AssertionError("Unsupported diagnostic ABI")
    traces = {"serial": {}, "batch": {}}
    state = {"mode": "serial", "step": -1, "item": 0}
    original_step, original_minimize = R._ORIGINAL, EM.minimize
    original_batch, original_group = B.batched_step, B.grouped
    def record(item, x, f, g):
        key = (state["step"], item)
        traces[state["mode"]].setdefault(key, []).append((np.array(x,copy=True),np.asarray(f).copy(),np.array(g,copy=True)))
    def serial_step(*a, **k):
        state["step"] += 1; state["item"] = 0
        return original_step(*a, **k)
    def minimize(fun, *a, **k):
        item = state["item"]; state["item"] += 1
        def objective(x):
            f,g = fun(x); record(item,x,f,g); return f,g
        return original_minimize(objective,*a,**k)
    def batch_step(*a, **k):
        state["step"] += 1
        return original_batch(*a, **k)
    def group(problems, X, ids, verify):
        f,g = original_group(problems,X,ids,verify)
        for row,item in enumerate(ids):record(item,X[row],f[row],g[row])
        return f,g
    def outputs(fit):
        V=np.asarray(fit.vcov() if callable(fit.vcov) else fit.vcov)
        return [fit.coef().to_numpy(),V,np.sqrt(np.diag(V)),np.asarray(fit.log_likelihood),
                np.asarray(fit.n_iterations),np.asarray(fit.converged)]
    with patch.object(R,"environment_supported",return_value=False), patch.object(R,"_ORIGINAL",serial_step), patch.object(EM,"minimize",minimize):
        serial=fit_call(data)
    state.update(mode="batch",step=-1,item=0)
    with patch.object(B,"batched_step",batch_step),patch.object(B,"grouped",group):
        batch=fit_call(data)
    A,C=outputs(serial),outputs(batch)
    differences={}
    for name,a,b in zip(("parameters","covariance","SE","logLik","iterations","converged"),A,C):
        differences[name]={"bitwise":a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),
            "max_abs":float(np.max(np.abs(a.astype(float)-b.astype(float)))),
            "serial_sha256":hashlib.sha256(a.tobytes()).hexdigest(),"batch_sha256":hashlib.sha256(b.tobytes()).hexdigest()}
    first=None
    for key in sorted(set(traces["serial"])|set(traces["batch"])):
        left,right=traces["serial"].get(key,[]),traces["batch"].get(key,[])
        for i in range(max(len(left),len(right))):
            if i>=min(len(left),len(right)):
                first={"EM_step":key[0],"item":key[1],"evaluation":i,"reason":"evaluation count","serial":len(left),"batch":len(right)};break
            deltas={}
            for name,a,b in zip(("x","f","g"),left[i],right[i]):
                if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():
                    deltas[name]={"max_abs":float(np.max(np.abs(a-b))),"serial":a.tolist(),"batch":b.tolist()}
            if deltas:
                first={"EM_step":key[0],"item":key[1],"evaluation":i,"differences":deltas};break
        if first is not None:break
    report={"fixture":"D4 seed416 N3000/J12","differences":differences,"first_trajectory_divergence":first,
        "serial_trace_evaluations":sum(map(len,traces["serial"].values())),
        "batch_trace_evaluations":sum(map(len,traces["batch"].values())),
        "versions":{p:metadata.version(p) for p in ("mirt","numpy","scipy","pandas")},
        "platform":platform.platform(),"machine":platform.machine(),"processor":platform.processor(),
        "BLAS":threadpool_info(),"thread_env":{p:os.environ.get(p) for p in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
        "binary_sha256":{},"serial_outputs":[v.tolist() for v in A],"batch_outputs":[v.tolist() for v in C],
        "archive_limit":"Historical artifact contains hashes, not numeric arrays/trajectories; cross-run numerical deltas cannot be reconstructed from hashes."}
    import scipy.optimize._lbfgsb as native
    for module in (np,native):
        p=Path(module.__file__);report["binary_sha256"][module.__name__]=hashlib.sha256(p.read_bytes()).hexdigest()
    out=Path("integration-output");out.mkdir(exist_ok=True)
    (out/"seed416_diagnostic.json").write_text(json.dumps(report,indent=2)+"\n")
    print("PAIRED_DIAGNOSTIC="+json.dumps({k:report[k] for k in ("differences","first_trajectory_divergence","versions","BLAS")}),flush=True)
    assert first is None and all(d["bitwise"] for d in differences.values()), "Actual paired production regression; diagnostic archived"
    return batch
