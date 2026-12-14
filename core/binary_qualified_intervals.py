"""AMENDED limited-evidence Wald intervals for registered partial binary 1PL/2PL profiles.

Evidence class: post-interim budget-only amendment (BINWALD_COMPLETION_AMENDMENT.json). The original
protocol verdict is INCOMPLETE and is shown with every result. This is never an independent prospective
certificate. Population declaration is never inferred from responses; no item refit.
"""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
SETTINGS=dict(max_iter=1000,tol=1e-8,n_quadpts=61)
G="validation/global_output_closure/"
ASSETS=tuple(G+n for n in("MASTER_BINWALD_AMENDED_EVIDENCE.json","MASTER_BINWALD_PILOT_EVIDENCE.json","MASTER_BINWALD_PROTOCOL.json","BINWALD_CONFIRMATION_START.json","BINWALD_COMPLETION_AMENDMENT.json","MASTER_BINWALD_CONFIRMATION_EVIDENCE.json","BINWALD_KERNEL_LOCK.json"))+("core/binary_observed_information.py",)
CASES=("1PL_fixed","1PL_common","2PL")
EVIDENCE_CLASS="AMENDED LIMITED EVIDENCE (post-interim budget-only amendment; NOT independent prospective confirmation)"
def fingerprint():
 return tuple(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()if(ROOT/p).is_file()else"MISSING"for p in("core/binary_qualified_intervals.py",*ASSETS))
def _blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def _proof():
 from importlib.metadata import version
 e,pilot,cfg,start,amend,original,lock=(json.loads((ROOT/p).read_text())for p in ASSETS[:7])
 kernel=(ROOT/ASSETS[7]).read_bytes()
 if version("mirt")!="1.2.0"or _blob(kernel)!=lock["files"][G+"binwald_information.py"]or e["run"]!=48131918639 or e["fixed_R"]!=5000 or not e["all_complete"]or not e["all_blocks_passed"]or e["historical_promotions"]!=0 or not pilot["passed"]or len(pilot["records"])!=6 or not all(r["passed"]for r in pilot["records"].values())or original["status"]!="INCOMPLETE — ZERO QUALIFICATION"or not amend["decided_after_interim_results"]or cfg["confirmation"]["R"]!=5000:raise ValueError("İkili GA düzeltilmiş kanıtı/kaynağı doğrulanamadı.")
 for c in CASES:
  blocks=("b",)if c=="1PL_fixed"else("a","b")
  expected={c+"|"+est+"|item_"+block for est in("ML","MAP")for block in blocks}
  if set(e["cases"][c]["blocks"])!=expected:raise ValueError("Kayıtlı tüm GA blokları için kanıt gerekli.")
  for k,v in e["cases"][c]["blocks"].items():
   if not v["passed"]or set(v["gates"])!={"fixed_R","coverage","simultaneous","MCSE","refusal"}or not all(v["gates"].values())or v["datasets"]!=5000 or not(.925<=v["coverage_block"]<=.975 and v["MCSE"]<=.004 and v["refusal_rate"]<=.01 and v["simultaneous_interval"][0]>=.925 and v["simultaneous_interval"][1]<=.975):raise ValueError("İkili GA kapsama kapısı geçmedi.")
 return e,cfg
def population(case):
 cfg=json.loads((ROOT/ASSETS[2]).read_text())["registered_profiles"][case];J=cfg["J"];v=np.asarray(cfg["truth"])
 a=np.ones(J)if case=="1PL_fixed"else np.repeat(v[0],J)if case=="1PL_common"else v[:J];b=v if case=="1PL_fixed"else v[1:]if case=="1PL_common"else v[J:]
 return pd.DataFrame({"Madde sırası":np.arange(1,J+1),"a":a,"b":b})
def _case(outcome):
 prof=getattr(outcome,"masked_profile",None)or{}
 return prof.get("case")
def profile(outcome,responses):
 x=np.asarray(responses,float);case=_case(outcome)
 if case not in CASES or getattr(outcome,"estimation",None)not in("ML","MAP")or getattr(outcome,"solver_settings",None)!=SETTINGS:raise ValueError("GA kayıtlı ikili kısmi profil dışında.")
 cfg=json.loads((ROOT/ASSETS[2]).read_text())["registered_profiles"][case];N,J=cfg["N"],cfg["J"]
 if x.shape!=(N,J)or(outcome.n_persons,outcome.n_items)!=(N,J)or np.isinf(x).any()or not np.isin(x[np.isfinite(x)],(0,1)).all():raise ValueError("GA kayıtlı N/J profili dışında.")
 if not np.array_equal(np.isnan(x),np.random.default_rng(2026120502).random((N,J))<.05):raise ValueError("GA yalnız kayıtlı, yanıttan bağımsız %5 maskede doğrulandı.")
 return case
def intervals(outcome,responses,item_names,*,population_declared=False,population_profile=None):
 """No item refit. Registered population declaration plus actual runtime gates are mandatory."""
 case=profile(outcome,responses)
 if population_declared is not True or population_profile!=case:raise ValueError("Kayıtlı popülasyon ve bağımsız üretim varsayımı açıkça beyan edilmeli; veriden çıkarılamaz.")
 e,_=_proof();x=np.asarray(responses,float);fit=outcome.fit;names=list(map(str,item_names));J=x.shape[1]
 if len(names)!=J or len(set(names))!=J or not fit.converged:raise ValueError("Yakınsama/madde kimliği kapısı geçmedi.")
 for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  value=getattr(fit,field,None)
  if value is not None and not np.array_equal(np.asarray(value),expected):raise ValueError("Kayıtlı kişi dağılımı N(0,1).")
 from mirt.results.fit_result import FitResult
 from validation.mega_scientific_closure.univariate_kernel import vector
 model=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model;v=vector(outcome.masked_profile,model.parameters)
 if fit.n_parameters!=len(v)or not np.isfinite(v).all():raise ValueError("Serbest parametre eşlemesi uyuşmuyor.")
 from core.binary_observed_information import information
 q,w=np.polynomial.hermite.hermgauss(61);z=information(case,outcome.estimation,v,x,q*np.sqrt(2),w/np.sqrt(np.pi))
 if not z["preflight"]or not np.isfinite(z["common_logLik"])or not np.isfinite(fit.log_likelihood)or abs(z["common_logLik"]-fit.log_likelihood)>1e-6:raise ValueError("Gerçek durağanlık/bilgi/koşulluluk/kararlılık/iç nokta kapısı geçmedi.")
 se=np.asarray(z["SE"]);labels=([n+":b"for n in names]if case=="1PL_fixed"else["Ortak:a"]+[n+":b"for n in names]if case=="1PL_common"else[n+":a"for n in names]+[n+":b"for n in names])
 blocks=["b"]*J if case=="1PL_fixed"else["a"]+["b"]*J if case=="1PL_common"else["a"]*J+["b"]*J
 ev={k.split("|")[2]:val for k,val in e["cases"][case]["blocks"].items()if k.split("|")[1]==outcome.estimation}
 table=pd.DataFrame({"Parametre":labels,"Blok":blocks,"Kestirim":v,"SH":se,"%95 GA alt":v-1.96*se,"%95 GA üst":v+1.96*se,"Kanıt sınıfı":EVIDENCE_CLASS,"Popülasyon beyanı":True})
 cov=pd.DataFrame(z["covariance"],index=labels,columns=labels).rename_axis("Parametre").reset_index()
 history=pd.DataFrame([dict(Aşama="Özgün protokol (run 48125572952)",Sonuç="INCOMPLETE — sıfır nitelendirme (CPU sınırı)"),dict(Aşama="Ara sonuçlar görüldükten sonra bütçe değişikliği 1 (run 48131918639)",Sonuç="Aynı tohumlarla R=5000 tamamlandı; tüm bloklar kapıları geçti"),dict(Aşama="Açıklama",Sonuç="Ara kapsama değerleri değişiklikten önce görüldü; başlangıç öncesi 38 kopyalık yerel 2PL duman testi")])
 note="Yalnız gösterilen kayıtlı popülasyon, birbirinden bağımsız N(0,1) kişiler ve kayıtlı %5 yanıttan bağımsız maske altında; popülasyon örneklemden doğrulanamaz. Kanıt madde bloğunun ortalama noktasal GA kapsamasıdır; her parametre veya eşzamanlı garanti değildir. Düzeltilmiş kanıttır; bağımsız ileriye dönük doğrulama değildir."
 meta={"Bilimsel durum":"AVAILABLE WITH LIMITED EVIDENCE / AMENDED — kayıtlı blok kapsaması","Kanıt sınıfı":EVIDENCE_CLASS,"Profil":case,"Kestirim":outcome.estimation,"Popülasyon beyanı":True,"Doğrulama veri kümesi":5000,"Özgün protokol sonucu":"INCOMPLETE — ZERO QUALIFICATION","Sınırlılık":note,"Madde yeniden kestirimi":False,"KKT_N":z["score_per_person"],"Koşul":z["condition"],"Kararlılık":z["information_stability"]}
 for k,val in ev.items():meta["Blok %s kapsama"%k]=val["coverage_block"];meta["Blok %s MCSE"%k]=val["MCSE"];meta["Blok %s ret oranı"%k]=val["refusal_rate"]
 return dict(tables={"Ikili_GA":table,"Ikili_Ortak_Kovaryans":cov,"Kayitli_Populasyon":population(case),"Kanit_Gecmisi":history},metadata=meta,warnings=[note,"Yalnız kayıtlı yanıttan bağımsız maske; MAR/MNAR veya başka eksik desenleri kapsamaz."])
