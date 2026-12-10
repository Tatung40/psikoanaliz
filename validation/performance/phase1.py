"""Bounded Phase-1 profiling. No estimators, simulations or production changes."""
import ast, cProfile, hashlib, importlib.util, io, json, os, pathlib, pstats, resource, statistics, subprocess, sys, time, tracemalloc
ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=ROOT/"performance-output"
BASE="262b07d979fdcd1e8b053d2239a9e53310046ee5"

def load_catalog_module():
    # Deliberately isolated: ui.__init__ installs Streamlit presentation wrappers.
    # This measures catalog/lookup costs, NOT full Streamlit cold-start time.
    spec=importlib.util.spec_from_file_location("_phase1_i18n",ROOT/"ui/i18n.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def index_for(catalog):
    index={}
    for key,row in catalog.items():
        if not key.startswith("fmt."): index.setdefault(row["tr"],key)
    return index

def optimized(module,index,text,locale):
    key=index.get(text)
    return module.t(key,locale) if key is not None else text

def outcome(call):
    try:return ("value",call())
    except Exception as exc:return ("exception",type(exc).__name__,str(exc))

def rss_bytes():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform=="darwin" else value*1024

def cold():
    tracemalloc.start();start=time.perf_counter()
    module=load_catalog_module()
    elapsed=time.perf_counter()-start
    peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    return dict(seconds=elapsed,python_peak_bytes=peak,process_peak_rss_bytes=rss_bytes(),catalog_entries=len(module.CATALOG))

def census():
    rows=[]
    for path in [ROOT/"app.py",*sorted((ROOT/"pages").glob("*.py")),*sorted((ROOT/"ui").glob("*.py")),
                 *sorted((ROOT/"reports").glob("*.py")),*sorted((ROOT/"core").glob("*.py"))]:
        tree=ast.parse(path.read_text(encoding="utf-8"))
        calls=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                name=ast.unparse(node.func)
                if any(t in name.lower() for t in ("fit","hessian","gradient","quadrature","cache","to_csv","to_excel","savefig","docx","translate","export")):
                    calls.append(dict(line=node.lineno,call=name))
        rows.append(dict(path=str(path.relative_to(ROOT)),sha256=digest(path),candidates=calls))
    return rows

def run():
    OUT.mkdir(exist_ok=True)
    result=dict(base=BASE,head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                scope="Isolated i18n import/lookup plus whole-application static call census. No model runtime or numerical speedup claimed.",
                python=sys.version,platform=sys.platform,threads={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                cold=[json.loads(subprocess.check_output([sys.executable,__file__,"--cold"],cwd=ROOT,text=True)) for _ in range(3)],
                source_census=census())
    module=load_catalog_module();index=index_for(module.CATALOG)
    texts=list(dict.fromkeys(row["tr"] for key,row in module.CATALOG.items() if not key.startswith("fmt.")))
    texts+=["__unknown_phase1_label__","", "  Ana Sayfa  "]
    checks=0
    for text in texts:
        for locale in ("tr","en","invalid"):
            old=outcome(lambda:module.label(text,locale))
            new=outcome(lambda:optimized(module,index,text,locale))
            assert old==new,(text,locale,old,new)
            checks+=1
    # Explicitly preserve first-match semantics; STATIC uses different last-match semantics.
    synthetic={"a":{"tr":"x","en":"first"},"b":{"tr":"x","en":"last"},"fmt.x":{"tr":"z","en":"z"}}
    assert index_for(synthetic)=={"x":"a"}
    timed=texts[:32]+texts[-32:] # bounded labels from both catalog ends, plus misses
    def workload(fn):
        for _ in range(5):
            for text in timed:
                for locale in ("tr","en"): outcome(lambda:fn(text,locale))
    measurements={}
    for name,fn in (("baseline",module.label),("candidate_index",lambda text,locale:optimized(module,index,text,locale))):
        samples=[]
        for _ in range(3):
            start=time.perf_counter();workload(fn);samples.append(time.perf_counter()-start)
        tracemalloc.start();workload(fn);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        measurements[name]=dict(seconds=samples,median_seconds=statistics.median(samples),python_peak_bytes=peak)
    tracemalloc.start();index_for(module.CATALOG);index_peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    result.update(lookup=measurements,index_construction_peak_bytes=index_peak,equivalence_cases=checks,
                  production_changes=0,new_model_fits=0,numerical_arrays_changed=0,
                  limitations=["Historical benchmarks are not this baseline's measurements.",
                               "tracemalloc excludes most native allocations; RSS is process high-water mark.",
                               "Three samples are descriptive; no timing gate or extrapolated whole-app speedup.",
                               "Static call census flags review candidates, not proven redundant computation.",
                               "No user/session data retained; only developer-owned catalog/source metadata."])
    profiler=cProfile.Profile();profiler.runcall(workload,module.label)
    buffer=io.StringIO();pstats.Stats(profiler,stream=buffer).sort_stats("cumulative").print_stats(25)
    (OUT/"label_cprofile.txt").write_text(buffer.getvalue())
    (OUT/"phase1.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"equivalence_cases":checks,"lookup":measurements,"new_model_fits":0}))
if __name__=="__main__":
    if "--cold" in sys.argv:print(json.dumps(cold()))
    else:run()
