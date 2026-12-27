"""Registered scalar observed-response ML/MAP profiles; no inference promotion."""
import hashlib,json
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd
from core.irt_python_mirt_adapter import PythonMirtResult,normalize_solver_settings
ROOT=Path(__file__).resolve().parents[1]
SETTINGS=dict(max_iter=1000,tol=1e-8,n_quadpts=61)
SETTINGS_4PL=dict(max_iter=50000,tol=1e-10,n_quadpts=61)  # registered D4 4PL solver (MAP4PL_PROTOCOL.json)
ASSETS=("validation/mega_scientific_closure/U_EVIDENCE.json","validation/mega_scientific_closure/univariate_kernel.py","validation/global_output_batch5/joint_kernel.py","validation/binary_methods/EVIDENCE.json","validation/mega_scientific_closure/PARTIAL_EAP_EVIDENCE.json","validation/mega_scientific_closure_ii/GRM_INFORMATION.json","validation/mega_scientific_closure_ii/GRM_EAP.json","validation/mega_scientific_closure_iii/GPCM_INFORMATION.json","core/irt_gpcm_joint_refinement.py","validation/global_output_closure/RECOVERY3PL_INFORMATION_EVIDENCE.json","validation/global_output_closure/MAP3PL_INFORMATION_EVIDENCE.json","validation/global_output_closure/MAP4PL_INFORMATION_EVIDENCE.json","core/map4pl_observed_information.py")
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),ROOT/"validation/poly_recovery/routes.json",ROOT/"core/irt_observed_binary.py",ROOT/"core/irt_observed_polytomous.py",ROOT/"core/irt_joint_newton.py",ROOT/"core/irt_map3_precision_check.py",*(ROOT/x for x in ASSETS)))
def _profile(model,common,estimation,shape,settings,n_categories=None):
 case="1PL_common"if model=="1PL"and common else"1PL_fixed"if model=="1PL"else model
 if case=="4PL":
  if version("mirt")!="1.2.0"or estimation!="MAP"or settings!=SETTINGS_4PL or tuple(shape)!=(3000,12)or common or n_categories not in(None,2):raise ValueError("Eksik yanıtlı kestirim bu model/örneklem/çözücü profilinde doğrulanmadı.")
 elif version("mirt")!="1.2.0"or case not in("1PL_fixed","1PL_common","2PL","3PL","PCM","NRM","GRM","GPCM")or estimation not in(("ML",)if case in("PCM","NRM","GRM","GPCM")else("ML","MAP"))or settings!=SETTINGS or tuple(shape)!=((3000,12)if case=="3PL"else(500,8)if case in("PCM","NRM","GRM","GPCM")else(1200,10)if case=="2PL"else(1000,10))or(case in("PCM","NRM","GRM","GPCM")and n_categories!=4)or(case=="3PL"and(n_categories not in(None,2)or common)):raise ValueError("Eksik yanıtlı kestirim bu model/örneklem/çözücü profilinde doğrulanmadı.")
 proof=json.loads((ROOT/(ASSETS[11]if case=="4PL"else(ASSETS[10]if estimation=="MAP"else ASSETS[9])if case=="3PL"else ASSETS[7]if case=="GPCM"else ASSETS[5]if case=="GRM"else ASSETS[0])).read_text())["models"].get("partial_"+case+"_"+estimation,{})
 if not proof.get("passed")or not proof.get("gates")or not all(proof["gates"].values()):raise ValueError("Eksik yanıtlı kestirim için bağımsız R kapıları geçmedi.")
 return dict(case=case,model="1PL"if case=="1PL_fixed"else"2PL"if case=="1PL_common"else case,common=case=="1PL_common",fixed=case=="1PL_fixed",estimation=estimation,N=shape[0],J=shape[1],n_categories=4 if case in("PCM","NRM","GRM","GPCM")else 2,settings=settings)
def _data(responses,C=2):
 x=np.asarray(responses,float)
 if x.ndim!=2 or np.isinf(x).any()or not np.isnan(x).any()or not np.isin(x[np.isfinite(x)],np.arange(C)).all()or np.isnan(x).all(0).any()or np.count_nonzero(~np.isnan(x).all(1))<30 or any(set(c[np.isfinite(c)])!=set(range(C))for c in x.T):raise ValueError("Tanımlı gözlenen kategori kodları ve her maddede tüm kategoriler gerekli; tamamen eksik maddeler kestirilemez.")
 return x
def resolve(model,common,estimation,shape,settings,n_categories=None):
 from core.irt_observed_binary import REGISTERED, MASKED, SETTINGS as precision, VERSION
 if model in REGISTERED and tuple(shape)!=REGISTERED[model]:
  case=("1PL_common" if common else "1PL_fixed") if model=="1PL" else model
  if (version("mirt")=="1.2.0" and settings==precision and n_categories in (None,2)
      and (case,estimation) in MASKED and (not common or model=="1PL")):
   return dict(case=case,solver=VERSION)
  raise ValueError("Eksik yanıtlı kestirim bu model/örneklem/çözücü profilinde doğrulanmadı.")
 from core import irt_observed_polytomous as poly
 if model in poly.MODELS and not (tuple(shape)+(n_categories,)==poly.REGISTERED and settings==SETTINGS):
  # The registered N500/J8/C4 profile with its own settings keeps its evidence and never falls through.
  if version("mirt")=="1.2.0" and settings==poly.SETTINGS and estimation=="ML" and not common:
   return dict(case=model,solver=poly.VERSION)
  raise ValueError(poly.REASONS["PROFILE"])
 return _profile(model,common,estimation,shape,settings,n_categories)

def fit_partial(responses,*,model,items=None,estimation="ML",common_discrimination=False,n_categories=None,max_iter=500,tol=1e-4,n_quadpts=21,natural=False,trapezoid=False):
 x=_data(responses,n_categories or 2);settings=normalize_solver_settings(max_iter=max_iter,tol=tol,n_quadpts=n_quadpts);cfg=resolve(model,common_discrimination,estimation,x.shape,settings,n_categories)
 if type(natural) is not bool or natural and not cfg.get("solver"):raise ValueError("Sınır dışı arama yalnız GRM, GPCM, 2PL ve 3PL için ML ile kullanılabilir.")
 if cfg.get("solver"):
  if model not in("1PL","2PL","3PL","4PL"):
   if trapezoid:raise ValueError("Hata sınırı kanıtlanmış integral yalnız 2PL ve 3PL ML içindir.")
   from core.irt_observed_polytomous import fit_numeric as fit_polytomous
   return fit_polytomous(x,model,n_categories,items,natural)
  from core.irt_observed_binary import fit_numeric
  return fit_numeric(x,cfg["case"],estimation,items,natural,trapezoid)
 if trapezoid:raise ValueError("Hata sınırı kanıtlanmış integral yalnız 2PL ve 3PL ML içindir.")
 if model in("1PL","2PL")and n_categories not in(None,2):raise ValueError("İkili modelde iki kategori gerekir.")
 import mirt
 kwargs=dict(model=cfg["model"],**settings,priors=None,compute_standard_errors=False)
 if model in("PCM","NRM","GRM","GPCM"):kwargs.update(n_categories=cfg["n_categories"],se_method="oakes")
 if cfg["common"]:kwargs["constraints"]=[dict(parameter="discrimination",items=list(range(x.shape[1])))]
 if estimation=="MAP":
  from mirt.estimation.priors import NormalPrior,LogNormalPrior,default_priors
  # 3PL MAP: the exact archived/validated estimand (a~LogNormal(0,.5), b~N(0,2), c~Beta(2,8)); see MAP3PL_INFORMATION_EVIDENCE.json.
  kwargs["priors"]={"difficulty":NormalPrior(mu=0,sigma=2)}if cfg["fixed"]else default_priors("3PL")if cfg["case"]=="3PL"else default_priors("4PL")if cfg["case"]=="4PL"else{"discrimination":LogNormalPrior(mu=0,sigma=.5)}
 fit=mirt.fit_mirt(x,**kwargs) # NaN survives; no imputation or deletion.
 refinement=None
 if cfg["case"]=="GPCM":
  from core.irt_gpcm_joint_refinement import refine
  fit,refinement=refine(fit,x)
 out=PythonMirtResult("python_mirt",model,len(x),x.shape[1],cfg["n_categories"]if model in("PCM","NRM","GRM","GPCM")else None,fit,scientific_status="AVAILABLE WITH LIMITED EVIDENCE / observed responses",estimation=estimation,solver_settings=settings)
 if refinement is not None:cfg["joint_refinement"]=refinement
 out.masked_profile=cfg
 return out
def curvature(outcome,responses,item_names):
 if getattr(outcome,"numeric_binding",None) is not None:
  if outcome.model not in("1PL","2PL","3PL","4PL"):
   from core.irt_observed_polytomous import tables as polytomous_tables
   return polytomous_tables(outcome,responses,item_names)
  from core.irt_observed_binary import tables
  return tables(outcome,responses,item_names)
 from mirt.results.fit_result import FitResult
 from validation.mega_scientific_closure.univariate_kernel import vector,information
 x=_data(responses,outcome.n_categories or 2);cfg=_profile(outcome.model,bool(getattr(outcome,"masked_profile",{}).get("common")),outcome.estimation,x.shape,outcome.solver_settings,outcome.n_categories);fit=outcome.fit;names=list(map(str,item_names))
 if len(names)!=x.shape[1]or len(set(names))!=len(names)or not fit.converged:raise ValueError("Yakınsayan kestirim ve değişmeyen madde sırası gerekli.")
 if cfg["case"] in ("GRM","PCM","GPCM","NRM"):
  from core.polytomous_observed_uncertainty import review, NOTES
  result=review(outcome,x,names)
  if result["covariance"] is None:
   raise ValueError(result["code"]+" — "+result["reason"])
  info=result["diagnostics"]
  tables={"Parametre_SH_GA":result["table"]}
  if result["covariance"] is not None:
   # Keep the pre-existing partial-data item-major labels and order.
   # The new long table is field-major. Apply the same permutation to both axes.
   from core.polytomous_information import layout
   long=result["table"]
   fields=layout(outcome.model,outcome.n_categories)
   positions={v:k for k,v in enumerate(long[["Madde","Parametre","İndeks"]].itertuples(index=False,name=None))}
   order=[positions[n,field,k] for n in names for field,k in fields]
   labels=[f"{n}:"+("a" if field=="discrimination" else
       f"threshold{k+1}" if field=="thresholds" else f"step{k+1}" if field=="steps" else
       f"a{k}" if field=="slopes" else f"d{k}") for n in names for field,k in fields]
   V=result["covariance"].iloc[:,1:].to_numpy()[np.ix_(order,order)]
   cov=pd.DataFrame(V,columns=labels,index=labels).rename_axis("Parametre").reset_index()
   tables.update(Ortak_Kovaryans=cov,Madde_Egrilik_SS=pd.DataFrame({
    "Parametre":labels,"Kestirim":long.Kestirim.to_numpy()[order],
    "Gözlenen bilgi eğrilik SS":long.SH.to_numpy()[order],"Belirsizlik türü":NOTES["CI_SCOPE"]}))
  return dict(tables=tables,metadata=dict(Durum=result["code"],Belirsizlik=result["reason"] or NOTES["CI_SCOPE"],
    LogLik=info.get("LL"),LogPrior=0.,Amaç=info.get("LL"),KKT_N=info.get("score"),Koşul=info.get("condition"),
    Kararlılık=info.get("stability"),Eksik_hücre=int(np.isnan(x).sum()),GA_p="WITHHELD",
    Kestirim_yolu="ML EM + sınırlı ortak iyileştirme; aynı olabilirlik/sınırlar" if outcome.model=="GPCM" else "Önceden kayıtlı kestirim"))
 if cfg["case"]=="4PL":return _curvature_4pl(outcome,x,names,fit)
 for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  value=getattr(fit,field,None)
  if value is not None and not np.array_equal(np.asarray(value),expected):raise ValueError("Doğrulanan ölçek yalnız N(0,1).")
 m=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model;v=vector(cfg,m.parameters)
 if fit.n_parameters!=len(v)or fit.model.n_factors!=1:raise ValueError("Serbest parametre eşlemesi uyuşmuyor.")
 if cfg["common"]and not np.allclose(m.parameters["discrimination"],m.parameters["discrimination"][0],rtol=0,atol=1e-12):raise ValueError("Ortak-a eşitlik kısıtı bozuldu.")
 if cfg["case"]=="NRM":
  a=np.asarray(m.parameters["slopes"]);b=np.asarray(m.parameters["intercepts"])
  if not np.array_equal(a[:,0],np.zeros(x.shape[1]))or not np.array_equal(b[:,0],np.zeros(x.shape[1]))or np.max(abs(a))>=4.9999 or np.max(abs(b))>=5.9999:raise ValueError("Nominal referans/sınır kapısı geçmedi.")
 else:
  a=np.asarray(m.parameters.get("discrimination",np.ones(x.shape[1])));b=np.asarray(m.parameters["steps"if cfg["case"]in("PCM","GPCM")else"thresholds"if cfg["case"]=="GRM"else"difficulty"])
  if np.max(abs(b))>=5.9999 or(cfg["case"]not in("1PL_fixed","PCM")and not np.all((a>.1001)&(a<4.9999))):raise ValueError("Sınırdaki parametre için eğrilik belirsizliği kapalı.")
 if cfg["case"]=="3PL":
  c=np.asarray(m.parameters["guessing"])
  if c.shape!=(x.shape[1],)or not np.all((c>.0001)&(c<.4999)):raise ValueError("Sınırdaki tahmin parametresi için eğrilik belirsizliği kapalı.")
  if not all(np.asarray(m.free_parameter_masks[k],bool).all()for k in("discrimination","difficulty","guessing")):raise ValueError("Tam serbest 3PL madde maskesi gerekli.")
 if cfg["case"]=="GRM"and np.any(np.diff(b,axis=1)<=1e-6):raise ValueError("Sıralı eşik kapısı geçmedi.")
 if cfg["case"]=="GPCM"and not all(np.asarray(m.free_parameter_masks[k],bool).all()for k in("discrimination","steps")):raise ValueError("Tam serbest GPCM madde maskesi gerekli.")
 if cfg["case"]=="3PL" and outcome.estimation=="MAP":
  from core.irt_map3_precision_check import registered
  rec=registered(x,v)
  if fit.log_posterior is None or not abs(rec["common_objective"]-fit.log_posterior)<=1e-6:raise ValueError("Gözlenen veri durağanlık/bilgi kapısı geçmedi; belirsizlik gösterilmez.")
 else:
  z,w=np.polynomial.hermite.hermgauss(61);rec=information(cfg,m,x,z*np.sqrt(2),w/np.sqrt(np.pi),v)
 if not rec["preflight"]or not np.isfinite(rec["common_logLik"])or not np.isfinite(fit.log_likelihood)or abs(rec["common_logLik"]-fit.log_likelihood)>1e-6:raise ValueError("Gözlenen veri durağanlık/bilgi kapısı geçmedi; belirsizlik gösterilmez.")
 note="Posterior eğrilik SS; örnekleme SH/GA değil."if outcome.estimation=="MAP"else"Gözlenen marjinal ML bilgi eğrilik SS; örnekleme kapsaması/GA sertifikası değil."
 J=x.shape[1];labels=([f"{n}:b"for n in names]if cfg["fixed"]else["Ortak:a"]+[f"{n}:b"for n in names]if cfg["common"]else[f"{n}:a"for n in names]+[f"{n}:b"for n in names])
 if cfg["case"]=="3PL":labels=[f"{n}:a"for n in names]+[f"{n}:b"for n in names]+[f"{n}:c"for n in names]
 if cfg["case"]=="GRM":labels=[label for n in names for label in([f"{n}:a"]+[f"{n}:threshold{k}"for k in range(1,4)])]
 if cfg["case"]=="PCM":labels=[f"{n}:step{k}"for n in names for k in range(1,4)]
 if cfg["case"]=="GPCM":labels=[label for n in names for label in([f"{n}:a"]+[f"{n}:step{k}"for k in range(1,4)])]
 if cfg["case"]=="NRM":labels=[label for n in names for label in([f"{n}:a{k}"for k in range(1,4)]+[f"{n}:d{k}"for k in range(1,4)])]
 col="Posterior eğrilik SS"if outcome.estimation=="MAP"else"Gözlenen bilgi eğrilik SS"
 cov=np.asarray(rec["covariance"]);table=pd.DataFrame({"Parametre":labels,"Kestirim":v,col:rec["SE"],"Belirsizlik türü":note})
 return dict(tables={"Madde_Egrilik_SS":table,"Ortak_Kovaryans":pd.DataFrame(cov,index=labels,columns=labels).rename_axis("Parametre").reset_index()},metadata=dict(Durum="AVAILABLE WITH LIMITED EVIDENCE",Belirsizlik=note,LogLik=rec["common_logLik"],LogPrior=rec["common_logPrior"],Amaç=rec["common_objective"],KKT_N=rec["score_per_person"],Koşul=rec["condition"],Kararlılık=rec["information_stability"],Eksik_hücre=int(np.isnan(x).sum()),GA_p="WITHHELD",Kestirim_yolu=("ML EM + sınırlı ortak iyileştirme; aynı olabilirlik/sınırlar"if cfg["case"]=="GPCM"else"Önceden kayıtlı kestirim")))
def _curvature_4pl(outcome,x,names,fit):
 """Registered partial 4PL MAP (MAP4PL_INFORMATION_EVIDENCE.json): exact Louis posterior curvature, all cross blocks."""
 from mirt.results.fit_result import FitResult
 from core.map4pl_observed_information import information
 for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  value=getattr(fit,field,None)
  if value is not None and not np.array_equal(np.asarray(value),expected):raise ValueError("Doğrulanan ölçek yalnız N(0,1).")
 m=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model;p=m.parameters
 if fit.n_parameters!=48 or fit.model.n_factors!=1 or not all(np.asarray(m.free_parameter_masks[k],bool).all()for k in("discrimination","difficulty","guessing","upper")):raise ValueError("Tam serbest 4PL madde maskesi gerekli.")
 v=np.r_[p["discrimination"],p["difficulty"],p["guessing"],p["upper"]].astype(float)
 q,w=np.polynomial.hermite.hermgauss(61);rec=information(v,x,q*np.sqrt(2),w/np.sqrt(np.pi))
 if not rec["preflight"]or not np.isfinite(rec["common_logLik"])or not np.isfinite(fit.log_likelihood)or abs(rec["common_logLik"]-fit.log_likelihood)>1e-6:raise ValueError("Gözlenen veri durağanlık/bilgi/iç nokta kapısı geçmedi; belirsizlik gösterilmez.")
 note="Posterior eğrilik SS; örnekleme SH/GA değil. 4PL c/d için Wald GA kapalıdır."
 labels=[f"{n}:{k}"for k in("a","b","c","d")for n in names]
 cov=np.asarray(rec["covariance"]);table=pd.DataFrame({"Parametre":labels,"Kestirim":v,"Posterior eğrilik SS":rec["SE"],"Belirsizlik türü":note})
 return dict(tables={"Madde_Egrilik_SS":table,"Ortak_Kovaryans":pd.DataFrame(cov,index=labels,columns=labels).rename_axis("Parametre").reset_index()},metadata=dict(Durum="AVAILABLE WITH LIMITED EVIDENCE",Belirsizlik=note,LogLik=rec["common_logLik"],LogPrior=rec["common_logPrior"],Amaç=rec["common_objective"],KKT_N=rec["score_per_person"],Koşul=rec["condition"],Kararlılık=rec["information_stability"],Eksik_hücre=int(np.isnan(x).sum()),GA_p="WITHHELD",Kestirim_yolu="Native mirt1.2 4PL MAP EM (tol1e-10, max_iter50000, GH61) + kesin Louis posterior eğriliği"))
def observed_EAP(outcome,responses,identifiers=None):
 """Native GH241 EAP of the observed responses, each row checked against the posterior with a proved error (core.irt_exact_eap)."""
 import mirt
 from core.irt_binary_persons import QUADRATURE_TOL
 x=np.asarray(responses,float);ids=pd.Series(list(identifiers)if identifiers is not None else list(range(1,len(x)+1)))
 if x.ndim!=2 or x.shape[1]!=outcome.n_items or np.isinf(x).any()or not np.isin(x[np.isfinite(x)],range(outcome.n_categories or 2)).all()or len(ids)!=len(x)or ids.isna().any()or ids.duplicated().any():raise ValueError("Yanıt kodları, kimlikler veya madde sırası uyuşmuyor.")
 observed=np.isfinite(x).sum(1);rows=np.flatnonzero(observed>0);t=np.full(len(x),np.nan);sd=t.copy();delta=0.;gaps=np.zeros(len(x));method=np.full(len(x),"EAP",object)
 from core.polytomous_observed_uncertainty import supported
 numeric=getattr(outcome,"numeric_binding",None) is not None
 if numeric:
  if outcome.model in("1PL","2PL","3PL","4PL"):from core.irt_observed_binary import verified
  else:from core.irt_observed_polytomous import verified
  verified(outcome,x)
 if (outcome.model in("3PL","4PL") and not numeric) or (outcome.model=="GPCM" and not numeric and not (
     supported("GPCM",True,True) and getattr(outcome,"masked_profile",{}).get("case")=="GPCM"
     and outcome.fit.converged and outcome.estimation=="ML" and outcome.solver_settings==SETTINGS
     and version("mirt")=="1.2.0" and x.shape==(500,8) and outcome.n_categories==4)):
  return pd.DataFrame({"Birey":ids,"Ham puan":np.where(observed>0,np.nansum(x,1),np.nan),"Gözlenen madde":observed,"Yetenek (θ)":t,"SH (θ)":sd,"Yöntem":"EAP","Model":outcome.model,"Belirsizlik türü":"WITHHELD / bu eksik-yanıt EAP profili için bağımsız R kanıtı yok","Durum":np.where(observed>0,"EAP/SS bastırıldı; yöntem ikame edilmedi","Yanıt yok; puan bastırıldı")})
 if outcome.model in("PCM","NRM","GRM"):
  old=json.loads((ROOT/(ASSETS[6]if outcome.model=="GRM"else ASSETS[4])).read_text())["models"].get(outcome.model,{})
  if not old.get("passed")or not all(old.get("gates",{}).values()):raise ValueError("Bağımsız eksik-yanıt EAP kanıtı yok.")
 elif outcome.model!="GPCM" and (not numeric or outcome.model in ("1PL","2PL")):
  old=json.loads((ROOT/ASSETS[3]).read_text())["person_report"]["models"]["1PL"if outcome.model=="1PL"else"2PL"]["methods"]["EAP"]
  if not(old["theta_pass"]and old["uncertainty_pass"]and old["quadrature_pass"]):raise ValueError("Bağımsız EAP kanıtı yok.")
 def score(n):
  s=mirt.fscores(outcome.fit,x[rows],method="EAP",n_quadpts=n,person_ids=ids.iloc[rows].tolist())
  if list(s.person_ids)!=ids.iloc[rows].tolist():raise ValueError("Kişi sırası değişti.")
  return np.asarray(s.theta).ravel(),np.asarray(s.standard_error).ravel()
 if len(rows):
  def difference(left,right):
   if any(not np.isfinite(a).all() or np.any(b[1]<=0) for b in (left,right) for a in b):raise ValueError("EAP quadrature/belirsizlik kapısı geçmedi.")
   return max(float(np.max(abs(a-b)))for a,b in zip(left,right))
  coarse,chosen=score(121),score(241);delta=difference(coarse,chosen)
  if delta>QUADRATURE_TOL:delta=difference(chosen,score(481))
  from core.irt_exact_eap import METHOD,corrected  # library grids share a probability floor; the proved posterior decides
  t[rows],sd[rows],new,bound=corrected(outcome.fit.model,outcome.model,x[rows],*chosen)
  method[rows[new]]=METHOD;gaps[rows]=np.where(new|(delta>QUADRATURE_TOL),bound,delta)
 return pd.DataFrame({"Birey":ids,**({} if numeric and outcome.model=="NRM" else {"Ham puan":np.where(observed>0,np.nansum(x,1),np.nan)}),"Gözlenen madde":observed,"Yetenek (θ)":t,"SH (θ)":sd,"Posterior SS (θ)":sd,"Yöntem":method,"Model":outcome.model,"Belirsizlik türü":"Gözlenen yanıtlara ve madde kestirimlerine koşullu posterior SS; örnekleme SH değil","Durum":np.where(observed>0,"Hesaplandı; koşullu","Yanıt yok; puan bastırıldı"),"Quadrature max fark":np.where(observed>0,gaps,delta)})
