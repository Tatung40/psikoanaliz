"""One bounded CPU-dispatch diagnostic: registered D4 seed416, no new DGP."""
import hashlib, json, os, pathlib, platform, subprocess, sys, time

ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/"dispatch-output"
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def child():
    # NumPy/SciPy imported ONLY after the requested dispatch environment exists.
    import resource
    resource.setrlimit(resource.RLIMIT_CPU,(45,50))
    import numpy as np
    import scipy.optimize._lbfgsb as native
    import mirt
    from importlib import metadata
    from unittest.mock import patch
    from threadpoolctl import threadpool_info
    sys.path.insert(0,str(ROOT))
    from validation.binary_certification.common import simulate
    from core.irt_python_mirt_adapter import fit_python_mirt
    import core.irt_4pl_batch_runtime as runtime
    x=simulate("4PL",3000,12,416)
    identity=dict(sha256=hashlib.sha256(x.tobytes()).hexdigest(),shape=list(x.shape),
                  dtype=str(x.dtype),strides=list(x.strides))
    # Original public serial estimator; no accelerator/ABI admission expansion.
    with patch.object(runtime,"environment_supported",return_value=False):
        f=fit_python_mirt(x,model="4PL",estimation="MAP",
                         max_iter=50000,tol=1e-10,n_quadpts=61).fit
    V=np.asarray(f.vcov() if callable(f.vcov) else f.vcov)
    arrays=[f.coef().to_numpy(),V,np.sqrt(np.diag(V)),np.asarray(f.log_likelihood),
            np.asarray(f.n_iterations),np.asarray(f.converged)]
    pools=threadpool_info()
    binaries={str(native.__file__):sha(native.__file__)}
    import numpy._core._multiarray_umath as multiarray
    binaries[str(multiarray.__file__)]=sha(multiarray.__file__)
    for pool in pools:binaries[pool["filepath"]]=sha(pool["filepath"])
    for path in pathlib.Path(mirt.__file__).parent.glob("*.so"):binaries[str(path)]=sha(path)
    return dict(requested_coretype=os.environ["OPENBLAS_CORETYPE"],input=identity,
        generation_sources={p:sha(ROOT/p) for p in
            ("validation/binary_certification/common.py","validation/irt_3pl4pl_root_cause.py")},
        settings=dict(seed=416,N=3000,J=12,n_quadpts=61,max_iter=50000,tol=1e-10,
                      estimator="original serial 4PL MAP",priors="original default_priors(4PL)"),
        versions={p:metadata.version(p) for p in ("mirt","numpy","scipy","pandas")},
        python=sys.version,platform=platform.platform(),BLAS=pools,binary_sha256=binaries,
        output_sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],
        item_outputs=[a.tolist() for a in arrays])

def main():
    OUT.mkdir(exist_ok=True)
    proof=json.loads((ROOT/"validation/performance/PRODUCTION_AMENDMENT.json").read_text())
    target=proof["fixtures"][0]["result_sha256"]
    flags=set()
    cpu=pathlib.Path("/proc/cpuinfo").read_text()
    for line in cpu.splitlines():
        if line.startswith("flags"):flags.update(line.partition(":")[2].split())
    candidates=[("Haswell",{"avx2","fma"}),("SkylakeX",{"avx512f","avx512dq","avx512bw","avx512vl"}),
                ("Cooperlake",{"avx512f","avx512_bf16"}),("Sandybridge",{"avx"}),("Nehalem",{"sse4_2"})]
    report=dict(status="UNPROVEN",historical_run=48561954812,historical_hashes=target,
                cpu_model=[x for x in cpu.splitlines() if x.startswith("model name")][:1],
                cases=[],limit="At most five serial fits; one fixed registered fixture; no numerical gates changed.")
    start=time.monotonic()
    for core,required in candidates:
        if time.monotonic()-start>240:
            report["bounded_stop"]="wall budget";break
        if not required<=flags:
            report["cases"].append(dict(core=core,status="SKIPPED_UNSUPPORTED_ISA"));continue
        env=dict(os.environ,OPENBLAS_CORETYPE=core,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                 MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:
            run=subprocess.run([sys.executable,__file__,"--child"],env=env,capture_output=True,text=True,timeout=55)
            if run.returncode:
                case=dict(core=core,status="EXECUTION_FAILED",returncode=run.returncode,stderr=run.stderr[-3000:])
            else:
                row=json.loads(run.stdout.splitlines()[-1])
                (OUT/(core+".json")).write_text(json.dumps(row,indent=2)+"\n")
                # A requested type must actually be selected by BOTH BLAS libraries.
                actual=[p["architecture"].lower() for p in row["BLAS"]]
                honored=len(actual)>=2 and all(a==core.lower() for a in actual)
                match=row["output_sha256"]==target
                case=dict(core=core,status="EXECUTED",dispatch_honored=honored,
                          actual_architectures=actual,historical_hashes_reproduced=match,
                          input=row["input"],output_sha256=row["output_sha256"])
                if match:
                    report["status"]="HISTORICAL_HASHES_REPRODUCED"
                    report["matching_coretype"]=core
                    report["dispatch_witness_verified"]=honored
                if report.get("input") is None:report["input"]=row["input"]
                if row["input"]!=report["input"]:raise AssertionError("Input changed across dispatch variants")
                if report.get("binary_sha256") is None:report["binary_sha256"]=row["binary_sha256"]
                if row["binary_sha256"]!=report["binary_sha256"]:raise AssertionError("Binaries changed across dispatch variants")
            report["cases"].append(case)
            print(json.dumps(case),flush=True)
        except subprocess.TimeoutExpired:
            report["cases"].append(dict(core=core,status="TIMEOUT"))
        (OUT/"REPORT.json").write_text(json.dumps(report,indent=2)+"\n")
        if report["status"]=="HISTORICAL_HASHES_REPRODUCED":break
    report["seconds"]=time.monotonic()-start
    report["interpretation"]=("Exact reproduction is a dispatch witness, not a retrospective CI PASS. "
        "Original CPU metadata was not archived. Historical failures and hashes remain immutable. "
        "If UNPROVEN: retain historical evidence separately; prospectively require same-environment "
        "serial/batch bitwise trajectories and outputs with input/source/binary/dispatch fingerprints, "
        "while keeping original independent scientific admission thresholds unchanged. "
        "This proposal is not implemented by this diagnostic.")
    (OUT/"REPORT.json").write_text(json.dumps(report,indent=2)+"\n")
    print("DISPATCH_DIAGNOSTIC_STATUS="+report["status"],flush=True)

if __name__=="__main__":
    if "--child" in sys.argv:print(json.dumps(child()))
    else:main()
