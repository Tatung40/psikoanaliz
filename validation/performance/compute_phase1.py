"""Bounded production computational profiling; existing fixture bytes only, zero fits/simulations."""
import cProfile,hashlib,io,json,pathlib,pstats,statistics,subprocess,sys,time,tracemalloc,traceback,resource
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/"performance-output";OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def candidate(params,x1,x0,z,lw,n):
    import numpy as np
    from scipy.special import expit,log_expit,logsumexp
    b,log_sd=params[:-1],params[-1];sd=np.exp(log_sd)
    eta=sd*z[:,None]-b[None,:]
    lp=x1@log_expit(eta).T+x0@log_expit(-eta).T+lw
    norm=logsumexp(lp,axis=1);post=np.exp(lp-norm[:,None])
    p=expit(eta);obs=x1+x0
    resid=post.T@x1-(post.T@obs)*p
    gb=-resid.sum(axis=0);gs=float((resid*(sd*z)[:,None]).sum())
    return -float(norm.sum())/n,-np.r_[gb,gs]/n
def main():
    import numpy as np,pandas as pd
    from core import rasch as R,irt_mg as I,equating_ctt as E,generalizability_advanced as G
    from core.item_analysis import compute_item_statistics
    from mirt.models.multidimensional import MultidimensionalModel
    from mirt.estimation.quadrature import GaussHermiteQuadrature
    inputs={}
    def read(p):
        f=ROOT/p;inputs[p]=sha(f);return pd.read_csv(f)
    missing=read("tests/fixtures/rasch/data_rasch_missing.csv")
    complete=read("tests/fixtures/rasch/data_rasch_main.csv")
    truth=read("tests/fixtures/rasch/truth_rasch_missing.csv")
    x=missing.to_numpy(float)[:500] # bounded existing prefix, not a new scientific scope
    obs=np.isfinite(x);x1=np.where(obs,x,0.);x0=np.where(obs,1-x,0.)
    params=np.r_[truth.b.to_numpy(float),0.];z,lw=R._grid(41)
    jobs={"Rasch_objective_gradient":lambda:R._objective(params,x1,x0,z,lw,len(x)),
          "Rasch_observed_information":lambda:R._information(params,x1,x0,z,lw)}
    # Candidate stays in benchmark only until actual measurements justify production integration.
    eqchecks=0
    if "--only" not in sys.argv:
        for fixture in (missing,complete):
            xx=fixture.to_numpy(float)[:500];oo=np.isfinite(xx)
            one=np.where(oo,xx,0.);zero=np.where(oo,1-xx,0.)
            for j in range(len(params)):
                for sign in (-1,1):
                    v=params.copy();v[j]+=sign*1e-5*max(1.,abs(v[j]))
                    old=R._objective(v,one,zero,z,lw,len(xx));new=candidate(v,one,zero,z,lw,len(xx))
                    np.testing.assert_array_equal(old[0],new[0]);np.testing.assert_array_equal(old[1],new[1]);eqchecks+=1
    jobs["Rasch_candidate_eta_reuse"]=lambda:candidate(params,x1,x0,z,lw,len(x))
    design=I.Design("2PL",["anchor"]*x.shape[1],groups=1)
    groups=np.zeros(len(x),int);parts=I._parts(np.nan_to_num(x),obs,groups,1)
    irt_start=I.start_values(np.nan_to_num(x),obs,design,groups)
    quad=I.Quadrature(points=41)
    jobs["IRT_2PL_likelihood_gradient"]=lambda params=irt_start:I.negloglik(params,design,parts,quad,len(x))
    dif=read("validation/evidence/p5_browser/dif_binary.csv")
    gx=(dif.grup=="B").to_numpy(int);dx=dif.drop(columns="grup").to_numpy(float);do=np.isfinite(dx)
    dd=I.Design("2PL",["anchor"]*(dx.shape[1]-1)+["ab"],groups=2)
    dp=I._parts(np.nan_to_num(dx),do,gx,2);ds=I.start_values(np.nan_to_num(dx),do,dd,gx)
    jobs["DIF_two_group_likelihood_gradient"]=lambda:I.negloglik(ds,dd,dp,quad,len(dx))
    pattern=np.zeros((x.shape[1],2));pattern[:len(pattern)//2,0]=1;pattern[len(pattern)//2:,1]=1
    model=MultidimensionalModel(len(pattern),2,model_type="confirmatory",loading_pattern=pattern)
    model.set_parameters(slopes=pattern*1.2,intercepts=np.zeros(len(pattern)))
    grid=GaussHermiteQuadrature(15,2)
    jobs["MIRT_native_probability_GH225"]=lambda:model.probability(grid.nodes)
    gt=read("validation/gtheory_advanced/examples/multivariate.csv")
    jobs["GTheory_multivariate_MoM"]=lambda:G.multivariate(gt,"Person","Item","Dimension","Score")
    eq=read("validation/equating/fixtures/ctt_eg.csv")
    fx=E.freq(eq.loc[eq.form=="X","score"],20);fy=E.freq(eq.loc[eq.form=="Y","score"],25)
    jobs["Equating_linear"]=lambda:E.equate_groups(fx,fy,"linear")
    jobs["Equating_equipercentile"]=lambda:E.equate_groups(fx,fy,"equipercentile")
    clean=complete.iloc[:500].copy();items=list(clean)
    jobs["CTT_item_statistics"]=lambda:compute_item_statistics(clean,items,is_dichotomous=True)
    results={};failed=False
    def fingerprint(value):
        # Compare repeated deterministic results; do NOT claim independent-R verification.
        import pickle
        return hashlib.sha256(pickle.dumps(value,protocol=4)).hexdigest()
    selected = sys.argv[sys.argv.index("--only")+1] if "--only" in sys.argv else None
    if selected is not None: assert selected in jobs
    for name,fn in jobs.items():
        if selected is not None and name!=selected: continue
        try:
            start=time.perf_counter();first=fn();elapsed=time.perf_counter()-start
            digest=fingerprint(first);times=[]
            for _ in range(3):
                start=time.perf_counter();again=fn();times.append(time.perf_counter()-start)
                assert fingerprint(again)==digest,"Repeated fixed-input result changed"
            prof=cProfile.Profile();tracemalloc.start();prof.runcall(fn);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            report=io.StringIO();pstats.Stats(prof,stream=report).sort_stats("cumulative").print_stats(30)
            (OUT/(name+"_profile.txt")).write_text(report.getvalue())
            results[name]={"first_call_s":elapsed,"warm_samples_s":times,"warm_median_s":statistics.median(times),
                           "python_peak_bytes":peak,"result_sha256":digest,"passed":True}
        except Exception as exc:
            print(name,traceback.format_exc(),file=sys.stderr,flush=True)
            failed=True;results[name]={"passed":False,"error":str(exc),"traceback":traceback.format_exc()}
            if tracemalloc.is_tracing():tracemalloc.stop()
        (OUT/"compute_results.json").write_text(json.dumps(results,indent=2)+"\n")
    ranked=sorted(({"path":k,**v} for k,v in results.items() if v["passed"]),key=lambda r:r["warm_median_s"],reverse=True)
    summary={"head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "fixtures":inputs,"ranked_within_bounded_workloads":ranked,"candidate_exact_checks":eqchecks,
        "new_fits":0,"simulations":0,"production_changes":0,"process_peak_rss_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "limits":["First call after imports, not whole-application startup.",
                  "Fixed parameter kernels do not measure EM iteration counts or optimizer convergence.",
                  "Workload sizes differ; rankings are not whole-app resource shares.",
                  "G-Theory MoM only; REML fit not rerun. MIRT probability kernel, not full calibration.",
                  "tracemalloc excludes most native allocation. No independent R proof replaced.",
                  "No raw responses, person scores or posterior matrices archived.",
                  "Candidate removes duplicate eta construction but remains benchmark-only until measured."]}
    (OUT/"compute_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))
    if failed:raise SystemExit(1)
if __name__=="__main__":main()
