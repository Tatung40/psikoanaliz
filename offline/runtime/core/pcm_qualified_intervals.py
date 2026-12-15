"""Qualified PCM block-coverage intervals. Population declaration is never inferred from responses."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
SETTINGS=dict(max_iter=1000,tol=1e-8,n_quadpts=61)
PROFILE="PCM_N500_J8_C4_linear_steps_N01"
ASSETS=tuple("validation/global_output_closure/"+n for n in("MASTER_FOURTH_PCM_COVERAGE_EVIDENCE.json","MASTER_FOURTH_PCM_PILOT_EVIDENCE.json","MASTER_FOURTH_PCM_WALD_PROTOCOL.json","MASTER_FOURTH_PCM_CONFIRMATION_START.json","MASTER_FOURTH_PCM_KERNEL_LOCK.json"))+("core/pcm_observed_information.py",)
def fingerprint():
 return tuple(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()if(ROOT/p).is_file()else"MISSING"for p in("core/pcm_qualified_intervals.py",*ASSETS))
def _proof():
 from importlib.metadata import version
 p=json.loads((ROOT/ASSETS[0]).read_text());r=json.loads((ROOT/ASSETS[1]).read_text());cfg=json.loads((ROOT/ASSETS[2]).read_text());start=json.loads((ROOT/ASSETS[3]).read_text());lock=json.loads((ROOT/ASSETS[4]).read_text())
 b=(ROOT/ASSETS[5]).read_bytes();sha=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
 if version("mirt")!="1.2.0"or sha!=lock["git_blob_sha1"]or p["run"]!="47875030300"or not p["complete"]or p["fixed_R"]!=5000 or not p["all_profiles_passed"]or not r["passed"]or not start["pilot_passed"]or cfg["confirmation"]["R"]!=5000:raise ValueError("PCM GA kanıtı/kaynak kapsamı doğrulanmadı.")
 for profile in("complete","partial"):
  q=p["profiles"][profile];v=r["profiles"][profile]
  if not q["passed"]or not all(q["gates"].values())or q["dataset_clusters"]!=5000 or q["parameter_denominator"]!=120000 or not(.925<=q["coverage_block"]<=.975 and q["MCSE"]<=.004 and q["refusal_rate"]<=.01 and q["coverage_block"]-2.690*q["MCSE"]>=.925 and q["coverage_block"]+2.690*q["MCSE"]<=.975)or not v["passed"]or not all(v["gates"].values()):raise ValueError("PCM GA sayısal/kapsama kapısı geçmedi.")
 return p
def population():
 """Exact model population whose coverage was confirmed; not an estimate from the user's data."""
 b=np.linspace(-1,1,8)[:,None]+np.array([-.8,0,.8])
 return pd.DataFrame({"Madde sırası":np.arange(1,9),"Adım 1":b[:,0],"Adım 2":b[:,1],"Adım 3":b[:,2]})
def profile(outcome,responses):
 x=np.asarray(responses,float)
 if getattr(outcome,"model",None)!="PCM"or getattr(outcome,"estimation",None)!="ML"or getattr(outcome,"solver_settings",None)!=SETTINGS or(outcome.n_persons,outcome.n_items,outcome.n_categories)!=(500,8,4)or x.shape!=(500,8)or np.isinf(x).any()or not np.isin(x[np.isfinite(x)],range(4)).all():raise ValueError("GA kayıtlı PCM N500/J8/C4/ML profili dışında.")
 if not np.isnan(x).any():return"complete"
 expected=(np.arange(500)[:,None]+2*np.arange(8)[None,:])%17==0
 if not np.array_equal(np.isnan(x),expected):raise ValueError("Eksik yanıt GA yalnız kayıtlı, yanıttan bağımsız maskede doğrulandı.")
 return"partial"
def intervals(outcome,responses,item_names,*,population_declared=False,population_profile=PROFILE):
 """No item refit. Exact registered population assumption plus actual runtime gates are mandatory."""
 if population_declared is not True or population_profile!=PROFILE:raise ValueError("Kayıtlı popülasyon ve bağımsız üretim varsayımı açıkça beyan edilmeli; veriden çıkarılamaz.")
 proof=_proof();which=profile(outcome,responses);x=np.asarray(responses,float);fit=outcome.fit;names=list(map(str,item_names))
 if len(names)!=8 or len(set(names))!=8 or not fit.converged or fit.n_parameters!=24:raise ValueError("Yakınsama/24 serbest adım/madde kimliği kapısı geçmedi.")
 for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  value=getattr(fit,field,None)
  if value is not None and not np.array_equal(np.asarray(value),expected):raise ValueError("Kayıtlı kişi dağılımı N(0,1).")
 from mirt.results.fit_result import FitResult
 model=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
 if not np.array_equal(model.parameters["discrimination"],np.ones(8))or np.asarray(model.free_parameter_masks["discrimination"]).any()or not np.asarray(model.free_parameter_masks["steps"]).all():raise ValueError("PCM sabit eğim/serbest adım maskesi uyuşmuyor.")
 v=np.asarray(model.parameters["steps"],float).ravel();original=v.copy()
 if v.shape!=(24,)or not np.isfinite(v).all()or np.max(abs(v))>=5.9999:raise ValueError("Sınırdaki madde adımı için GA kapalı.")
 from core.pcm_observed_information import information
 q,w=np.polynomial.hermite.hermgauss(61);z=information(v,x,q*np.sqrt(2),w/np.sqrt(np.pi))
 if not z["preflight"]or abs(z["common_logLik"]-fit.log_likelihood)>1e-6 or not np.array_equal(original,np.asarray(fit.model.parameters["steps"]).ravel()):raise ValueError("Gerçek durağanlık/bilgi/koşulluluk/kararlılık kapısı geçmedi.")
 se=np.asarray(z["SE"]);labels=[n+":adım"+str(k)for n in names for k in range(1,4)]
 table=pd.DataFrame({"Madde":np.repeat(names,3),"Adım":np.tile([1,2,3],8),"Kestirim":v,"SH":se,"%95 GA alt":v-1.96*se,"%95 GA üst":v+1.96*se,"Bilimsel kapsam":"Kayıtlı PCM popülasyonu; blok ortalaması kapsama","Popülasyon beyanı":True})
 covariance=pd.DataFrame(z["covariance"],index=labels,columns=labels).rename_axis("Parametre").reset_index()
 r=proof["profiles"][which]
 note="Yalnız gösterilen kayıtlı PCM popülasyonu ve bağımsız N(0,1) kişiler varsayımı altında; popülasyon örneklemden doğrulanamaz. Kanıt madde-adım bloğunun ortalama noktasal GA kapsamasıdır; her parametreye veya tüm aralıklara eşzamanlı garanti değildir."
 return dict(tables={"PCM_Adim_GA":table,"PCM_Ortak_Kovaryans":covariance,"Kayitli_Populasyon":population()},metadata={"Bilimsel durum":"SCOPED CERTIFIED / kayıtlı PCM blok kapsaması","Profil":which,"Popülasyon":population_profile,"Popülasyon beyanı":True,"Bağımsız doğrulama veri kümesi":5000,"Doğrulama blok kapsaması":r["coverage_block"],"Doğrulama küme MCSE":r["MCSE"],"Doğrulama ret oranı":r["refusal_rate"],"KKT_N":z["score_per_person"],"Koşul":z["condition"],"Kararlılık":z["information_stability"],"Sınırlılık":note,"Eksik_hücre":int(np.isnan(x).sum()),"Madde yeniden kestirimi":False},warnings=[note]+(["Yalnız kayıtlı yanıttan bağımsız maske; MAR/MNAR veya başka eksik desenleri kapsamaz."]if which=="partial"else[]))
