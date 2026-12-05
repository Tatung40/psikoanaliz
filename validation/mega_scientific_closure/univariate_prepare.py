"""Minimal necessary 1D partial fits and genuine independent complete-form fits.
No repeated completed fit. All manifests/prerequisites persist before R parsing.
"""
import concurrent.futures,json,time,traceback
from pathlib import Path
import numpy as np,pandas as pd,mirt
from core.irt_b14 import prepare_polytomous
ROOT=Path("validation-output/mega/univariate");ROOT.mkdir(parents=True,exist_ok=True)
D=1796491584.
def save(p,x):p.write_text(json.dumps(x,indent=2,default=lambda v:v.tolist()if hasattr(v,"tolist")else str(v))+"\n")
def run(case,estimation="ML",design="partial",form=None):
 d=ROOT/(design+"_"+case+"_"+estimation+("_"+form if form else""));d.mkdir(exist_ok=True);start=time.perf_counter();rec=dict(case=case,estimation=estimation,design=design,form=form,calibration_attempted=False,calibration_completed=False)
 try:
  if time.time()>=D:raise TimeoutError("Original shared campaign deadline")
  binary=case in("1PL_fixed","1PL_common","2PL","3PL");common=case=="1PL_common";fixed=case=="1PL_fixed";model="1PL"if fixed else"2PL"if common else case
  if design=="link"and case=="2PL":
   source="tests/fixtures/irt_b10/data_dif2pl_none.csv";frame=pd.read_csv(source);x=frame.loc[frame.Grup==form].drop(columns="Grup")
  else:
   source=("tests/fixtures/irt_b11/data_irt3pl_ok.csv"if case=="3PL"else"tests/fixtures/irt_b10/data_irt1pl_ok.csv"if case.startswith("1PL")else"tests/fixtures/irt_b10/data_irt2pl_ok.csv")if binary else("validation/evidence/p5_browser/poly_nominal.csv"if case=="NRM"else"validation/evidence/p5_browser/poly_ordinal.csv")
   x=pd.read_csv(source)
   if design=="link":
    cut=len(x)//2;x=x.iloc[:cut]if form=="A"else x.iloc[cut:]
  labels=("0","1")
  if not binary:x,labels=prepare_polytomous(x,"GPCM"if case=="PCM"else case,**({"categories":("A","B","C","D")}if case=="NRM"else{}))
  x=pd.DataFrame(x).reset_index(drop=True).astype(float);J=x.shape[1];C=2 if binary else len(labels)
  mask=np.zeros(x.shape,bool)
  if design=="partial":
   mask=np.random.default_rng(2026120502).random(x.shape)<.05;x=x.mask(mask)
  assert not mask.all(0).any()and all(set(x[c].dropna())==set(range(C))for c in x)
  x.to_csv(d/"data.csv",index=False);q,w=np.polynomial.hermite.hermgauss(61);pd.DataFrame(dict(theta=q*np.sqrt(2),weight=w/np.sqrt(np.pi))).to_csv(d/"integration.csv",index=False)
  cfg=dict(case=case,model=model,common=common,fixed=fixed,estimation=estimation,design=design,form=form,source=source,labels=list(labels),n_categories=C,N=len(x),J=J,settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61),mask=mask.astype(int).tolist(),sampling="observed data, independent rows; complete linking groups disjoint actual public synthetic participants",prior=None)
  kwargs=dict(model=model,max_iter=1000,tol=1e-8,n_quadpts=61,priors=None,compute_standard_errors=False)
  if common:kwargs["constraints"]=[dict(parameter="discrimination",items=list(range(J)))]
  if not binary:kwargs.update(n_categories=C,se_method="oakes")
  if estimation=="MAP":
   from mirt.estimation.priors import NormalPrior,LogNormalPrior,default_priors
   if fixed:kwargs["priors"]={"difficulty":NormalPrior(mu=0,sigma=2)};cfg["prior"]="b~N(0,2) per item"
   elif case=="3PL":kwargs["priors"]=default_priors("3PL");cfg["prior"]="a~LogNormal(0,.5),b~N(0,2),c~Beta(2,8), native physical coordinates"
   else:kwargs["priors"]={"discrimination":LogNormalPrior(mu=0,sigma=.5)};cfg["prior"]="a~LogNormal(0,.5) per item; common-a preserves J-fold prior"
  save(d/"CONFIG.json",cfg);rec["calibration_attempted"]=True;save(d/"NATIVE_STARTED.json",dict(time=time.time()))
  f=mirt.fit_mirt(x.to_numpy(float),**kwargs)
  save(d/"NATIVE_FIT.json",f.to_dict(include_standard_errors=False))
  rec.update(calibration_completed=True,converged=bool(f.converged),logLik=float(f.log_likelihood),logPosterior=getattr(f,"log_posterior",None),n_parameters=f.n_parameters,n_iterations=f.n_iterations,parameter_keys=list(f.model.parameters))
 except Exception:rec["error"]=traceback.format_exc()
 rec["seconds"]=time.perf_counter()-start;save(d/"NATIVE_EXECUTION.json",rec);return rec
if __name__=="__main__":
 tasks=[(case,est,"partial",None)for case in("1PL_fixed","1PL_common","2PL","3PL")for est in("ML","MAP")]+[(case,"ML","partial",None)for case in("GRM","PCM","GPCM","NRM")]+[(case,"ML","link",form)for case in("1PL_fixed","3PL")for form in("A","B")]+[("2PL","ML","link",form)for form in("R","F")]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:records=list(pool.map(lambda t:run(*t),tasks))
 save(ROOT/"NATIVE_EXECUTIONS.json",records);print("MEGA_UNIV_NATIVE="+json.dumps(records))
 