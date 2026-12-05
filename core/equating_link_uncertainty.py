"""Full independent-form ML delta covariance; registered numerical scopes only."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/mega_scientific_closure/L_EVIDENCE.json","validation/mega_scientific_closure/U_EVIDENCE.json","validation/mega_scientific_closure/link_kernel.py","validation/mega_scientific_closure/univariate_kernel.py","validation/global_output_batch5/joint_kernel.py")
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),*(ROOT/x for x in ASSETS)))
def _digest(packet):
 payload={k:v for k,v in packet.items()if k!="sha256"}
 for field in("center","covariance"):
  if isinstance(payload.get(field),np.ndarray):payload[field]=payload[field].tolist()
 return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
def eligible_packet(outcome):
 from mirt.models.dichotomous import OneParameterLogistic
 fixed=outcome.model=="1PL"and isinstance(outcome.fit.model,OneParameterLogistic)
 return bool(outcome.estimation=="ML"and outcome.solver_settings==dict(max_iter=1000,tol=1e-8,n_quadpts=61)and((fixed and(outcome.n_persons,outcome.n_items)==(500,10))or(outcome.model=="2PL"and outcome.n_items==12 and outcome.n_persons in(800,1200))))
def sampling_packet(outcome,responses,item_names):
 from mirt.results.fit_result import FitResult
 from validation.mega_scientific_closure.univariate_kernel import vector,information
 if not eligible_packet(outcome)or not outcome.fit.converged:raise ValueError("Tam ortak ML kovaryansı bu profil için doğrulanmadı.")
 x=np.asarray(responses,float);names=list(map(str,item_names));J=x.shape[1]
 if x.shape!=(outcome.n_persons,outcome.n_items)or not np.isfinite(x).all()or not np.isin(x,[0,1]).all()or len(names)!=J or len(set(names))!=J:raise ValueError("Eksiksiz aynı sıra 0/1 yanıtlar ve benzersiz madde kimlikleri gerekir.")
 fixed=outcome.model=="1PL";case="1PL_fixed"if fixed else"2PL";keys=("A","B")if fixed else("F","R")
 proof=json.loads((ROOT/ASSETS[1]).read_text())["models"]
 if not all(proof["link_"+case+"_ML_"+k].get("passed")for k in keys):raise ValueError("Bağımsız tam ML kovaryans kapısı geçmedi.")
 fit=outcome.fit;model=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
 for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  val=getattr(fit,field,None)
  if val is not None and not np.array_equal(np.asarray(val),expected):raise ValueError("Doğrulanmış ölçek N(0,1).")
 cfg=dict(case=case,J=J,n_categories=2,fixed=fixed,common=False,estimation="ML");v=vector(cfg,model.parameters)
 a=np.ones(J)if fixed else np.asarray(model.parameters["discrimination"]);b=np.asarray(model.parameters["difficulty"])
 if np.max(abs(b))>=5.9999 or(not fixed and not np.all((a>.1001)&(a<4.9999)))or fit.n_parameters!=len(v):raise ValueError("Serbest parametre/sınır kapısı geçmedi.")
 q,w=np.polynomial.hermite.hermgauss(61);rec=information(cfg,model,x,q*np.sqrt(2),w/np.sqrt(np.pi),v)
 if not rec["preflight"]or abs(rec["common_logLik"]-fit.log_likelihood)>1e-6:raise ValueError("ML durağanlık/bilgi kapısı geçmedi.")
 packet=dict(schema="psikoanaliz-full-ML-form-1",model=case,N=len(x),J=J,items=names,center=v.tolist(),covariance=rec["covariance"],estimation="ML",latent_mean=0.,latent_variance=1.,settings=outcome.solver_settings,score_per_person=rec["score_per_person"],condition=rec["condition"],stability=rec["information_stability"],response_sha256=hashlib.sha256(x.tobytes()).hexdigest(),status="LIMITED numerical observed ML sampling covariance; no CI coverage",source_note="Full joint item covariance at actual converged ML fit; no MAP/diagonal substitute")
 packet["sha256"]=_digest(packet);return packet
def link(form_x,form_y,method,*,independent_forms_declared=False):
 from validation.mega_scientific_closure.link_kernel import covariance,forms
 from core.equating_irt import gauss_normal,tcc
 if independent_forms_declared is not True:raise ValueError("Kohortların bağımsızlığı açıkça belirtilmeli; çapraz-form kovaryansı varsayılmaz.")
 for p in(form_x,form_y):
  if p.get("settings")!=dict(max_iter=1000,tol=1e-8,n_quadpts=61)or not((p.get("model")=="1PL_fixed"and(p.get("N"),p.get("J"))==(500,10))or(p.get("model")=="2PL"and p.get("N")in(800,1200)and p.get("J")==12)):raise ValueError("Kayıtlı form profili dışında kovaryans aktarılamaz.")
  if p.get("schema")!="psikoanaliz-full-ML-form-1"or p.get("sha256")!=_digest(p)or p.get("estimation")!="ML"or p.get("latent_mean")!=0 or p.get("latent_variance")!=1 or not(p.get("score_per_person",np.inf)<=1e-5) or not(p.get("condition",np.inf)<=1e8) or not(p.get("stability",np.inf)<=.001):raise ValueError("Değiştirilmiş veya kapsam dışı ML paketi.")
 if form_x["model"]!=form_y["model"]or form_x["items"]!=form_y["items"]or form_x["response_sha256"]==form_y["response_sha256"]:raise ValueError("Aynı madde sırası, model ve bağımsız iki ayrı form gerekir.")
 case=form_x["model"];ref=json.loads((ROOT/ASSETS[0]).read_text())["models"].get(case,{}).get("methods",{}).get(method,{})
 if not ref.get("passed")or not all(ref.get("gates",{}).values()):raise ValueError("Bu bağlantılama belirsizliği için R kapıları geçmedi.")
 fixed=case=="1PL_fixed";J=form_x["J"];z=covariance(form_x["center"],form_y["center"],form_x["covariance"],form_y["covariance"],J,method,fixed=fixed)
 C=z["covariance"];table=pd.DataFrame([dict(A=z["A"],B=z["B"],SE_A=np.sqrt(C[0,0]),SE_B=np.sqrt(C[1,1]),Cov_AB=C[0,1])]);t,w=gauss_normal(30)
 X=forms(form_x["center"],J,fixed);Y=forms(form_y["center"],J,fixed);moved=[i.to_base(z["A"],z["B"])for i in X]
 return dict(meta={"Model ailesi":case,"Bağlantılama yöntemi":method,"A":z["A"],"B":z["B"],"D":1,"Izgara":"GH30 / N01","Bilimsel durum":"AVAILABLE WITH LIMITED EVIDENCE","Kovaryans":"Tam ortak ML; bağımsız kohortlar, çapraz-form sıfır yalnız açık beyanla","Form_X_SHA":form_x["sha256"],"Form_Y_SHA":form_y["sha256"]},tables={"Bağlantılama belirsizliği":table,"AB kovaryansı":pd.DataFrame(C,index=["A","B"],columns=["A","B"]).rename_axis("Parametre").reset_index(),"Test karakteristik eğrileri":pd.DataFrame({"theta":t,"X (önce)":tcc(X,t,D=1),"X (Y ölçeğinde)":tcc(moved,t,D=1),"Y":tcc(Y,t,D=1)})},warnings=["Belirsizlik madde örnekleme kovaryansına koşulludur; GA kapsaması doğrulanmadı."])
