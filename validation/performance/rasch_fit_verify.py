"""One original/current Rasch analysis per complete/missing fixture; reuse current fits in unchanged R tests."""
import importlib.util,hashlib,json,pathlib,resource,subprocess,sys,time,types,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/"performance-output";OUT.mkdir(exist_ok=True)
def run():
    import numpy as np,pandas as pd
    old_commit="53733c3c6bc06771f10296375a7416e63244e3cc"
    old_blob="c98a7621de756660569872d304a02cbde8690aca"
    raw=urllib.request.urlopen("https://raw.githubusercontent.com/Tatung40/psikoanaliz/"+old_commit+"/core/rasch.py",timeout=30).read()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==old_blob
    baseline=types.ModuleType("_rasch_baseline");baseline.__file__=str(ROOT/"core/rasch.py")
    exec(compile(raw,baseline.__file__,"exec"),baseline.__dict__)
    spec=importlib.util.spec_from_file_location("_r_contract",ROOT/"tests/test_rasch_external_reference.py")
    contracts=importlib.util.module_from_spec(spec);spec.loader.exec_module(contracts)
    def same(a,b):
        if isinstance(a,pd.DataFrame):pd.testing.assert_frame_equal(a,b,check_exact=True)
        elif isinstance(a,pd.Series):pd.testing.assert_series_equal(a,b,check_exact=True)
        elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:same(a[k],b[k])
        elif isinstance(a,(tuple,list)):
            assert len(a)==len(b)
            for x,y in zip(a,b):same(x,y)
        elif isinstance(a,(float,np.floating)) and np.isnan(a):assert np.isnan(b)
        else:assert a==b,(type(a),type(b))
    results={}
    contracts.test_mirt_setup_recorded()
    for case in contracts.CASES:
        data=contracts._data(case)
        start=time.perf_counter();old=baseline.rasch_analysis(data);old_time=time.perf_counter()-start
        start=time.perf_counter();new=contracts._ours(case);new_time=time.perf_counter()-start
        same(old,new)
        # Existing independent R assertions/tolerances, sharing the already computed fit.
        for check in (contracts.test_mirt_fixed_parameter_loglik,contracts.test_mirt_free_mml_estimates,
                      contracts.test_mirt_standard_errors):
            check(case)
        results[case]={"baseline_full_analysis_seconds":old_time,"optimized_full_analysis_seconds":new_time,
                       "all_outputs_exact":True,"existing_R_contracts_passed":3,
                       "iterations":new["fit"]["iterations"],"converged":bool(new["fit"]["converged"])}
        (OUT/"rasch_fit_results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(case,json.dumps(results[case]),flush=True)
    (OUT/"rasch_fit_summary.json").write_text(json.dumps({"baseline_commit":old_commit,"baseline_blob":old_blob,
        "cases":results,"software_fit_calls":4,"independent_R_refits":0,
        "process_peak_rss_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "limits":["One paired full-analysis timing per fixture; descriptive, not robust application speedup.",
                  "Peak RSS is whole-process high-water mark, not per-fit attributable.",
                  "No raw responses or person-score arrays archived."]},indent=2)+"\n")
if __name__=="__main__":run()
