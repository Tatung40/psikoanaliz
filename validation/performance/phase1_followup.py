"""New index-construction and production presentation measurements; no fits."""
import cProfile,hashlib,urllib.request,io,json,pathlib,pstats,statistics,subprocess,sys,time,tracemalloc,types
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from phase1 import load_catalog_module,index_for,outcome,rss_bytes
def run():
    import numpy as np,pandas as pd
    from docx import Document
    out=ROOT/"performance-output";out.mkdir(exist_ok=True)
    m=load_catalog_module()
    baseline_commit="262b07d979fdcd1e8b053d2239a9e53310046ee5"
    baseline_blob="e7089236bda49e27029f28d5744e07867e0c3bbb"
    raw=urllib.request.urlopen("https://raw.githubusercontent.com/Tatung40/psikoanaliz/"+baseline_commit+"/ui/i18n.py",timeout=30).read()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==baseline_blob,"baseline source identity mismatch"
    (out/"baseline_i18n.py").write_bytes(raw)
    source=raw.decode("utf-8")
    b=types.ModuleType("_baseline");b.__file__=str(ROOT/"ui/i18n.py")
    exec(compile(source,b.__file__,"exec"),b.__dict__)
    labels=list(dict.fromkeys(r["tr"] for r in m.CATALOG.values()))+["__unknown__","",None,1,[]]
    checks=0
    for text in labels:
        for locale in ("tr","en","invalid"):
            assert outcome(lambda:b.label(text,locale))==outcome(lambda:m.label(text,locale))
            checks+=1
    samples=[]
    for _ in range(3):
        start=time.perf_counter();index=index_for(m.CATALOG);samples.append(time.perf_counter()-start)
    tracemalloc.start();index=index_for(m.CATALOG);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    data=pd.DataFrame({"Parametre":["a","b"]*50,"Kestirim":np.linspace(-2,2,100),"SH":np.linspace(.01,.2,100),"User":["Ana Sayfa"]*100})
    saved=data.copy(deep=True);keep=frozenset({"User","Ana Sayfa"})
    for module in (m,b):module.protected=lambda:keep
    csv=data.to_csv(index=False)
    xb=io.BytesIO();data.to_excel(xb,index=False)
    doc=Document();doc.add_paragraph("Kullanım Kılavuzu");doc.add_paragraph("Ana Sayfa")
    db=io.BytesIO();doc.save(db)
    jobs={"frame":lambda x:x.frame(data,"en",keep),
          "csv":lambda x:x.export_bytes(csv,"report.csv",locale="en"),
          "xlsx":lambda x:x.export_bytes(xb.getvalue(),"report.xlsx",locale="en"),
          "docx":lambda x:x.export_bytes(db.getvalue(),"report.docx",locale="en")}
    def semantic(name,value):
        if name=="frame":return value
        if name=="csv":return pd.read_csv(io.StringIO(value.decode("utf-8-sig") if isinstance(value,bytes) else value))
        if name=="xlsx":return pd.read_excel(io.BytesIO(value))
        return [p.text for p in Document(io.BytesIO(value)).paragraphs]
    results={}
    for name,job in jobs.items():
        outputs={};results[name]={}
        for tag,module in (("baseline",b),("indexed",m)):
            module._en.cache_clear();profiler=cProfile.Profile()
            tracemalloc.start();start=time.perf_counter();value=profiler.runcall(job,module)
            elapsed=time.perf_counter()-start;p=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            warm=[]
            for _ in range(3):
                start=time.perf_counter();job(module);warm.append(time.perf_counter()-start)
            outputs[tag]=semantic(name,value)
            results[name][tag]={"first_call_profiled_s":elapsed,"warm_samples_s":warm,
                                "warm_median_s":statistics.median(warm),"python_peak_bytes":p}
            buf=io.StringIO();pstats.Stats(profiler,stream=buf).sort_stats("cumulative").print_stats(25)
            (out/(name+"_"+tag+".txt")).write_text(buf.getvalue())
        if name=="docx":assert outputs["baseline"]==outputs["indexed"]
        else:pd.testing.assert_frame_equal(outputs["baseline"],outputs["indexed"])
    pd.testing.assert_frame_equal(data,saved)
    result={"baseline_commit":baseline_commit,"baseline_blob":baseline_blob,"lookup_regression_cases":checks,"index_construction_s":samples,"index_construction_peak_bytes":peak,
            "index_retained_dict_bytes":sys.getsizeof(m._LABEL_KEYS),"production_paths":results,
            "process_peak_rss_bytes":rss_bytes(),"model_fits":0,
            "limits":["Dependency imports excluded; first call profiled, warm calls unprofiled.",
                      "Presentation fixture only; no full-app or estimator speedup claim.",
                      "Protected set supplied identically; its construction is excluded.",
                      "tracemalloc excludes most native allocations.",
                      "Office semantic content compared; ZIP timestamps can differ."]}
    (out/"followup.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":run()
