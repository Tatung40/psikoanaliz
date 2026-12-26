"""Full independent-form ML delta covariance; registered numerical scopes only."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/mega_scientific_closure/L_EVIDENCE.json","validation/mega_scientific_closure/U_EVIDENCE.json","validation/mega_scientific_closure/link_kernel.py","validation/mega_scientific_closure/univariate_kernel.py","validation/global_output_batch5/joint_kernel.py","validation/global_output_closure/MASTER_PCM_LINK_EVIDENCE.json","validation/global_output_closure/MASTER_PCM_X_ITEM_POINT.json","validation/global_output_closure/MASTER_PCM_Y_ITEM_POINT.json","validation/global_output_closure/MASTER_SECOND_PCM_CURVE_EVIDENCE.json","validation/global_output_closure/master_pcm_curve.py","validation/global_output_closure/LINK3PL_INSTANCE_EVIDENCE.json")
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),*(ROOT/x for x in ASSETS+POLY_ASSETS)))
def _digest(packet):
 payload={k:v for k,v in packet.items()if k!="sha256"}
 for field in("center","covariance"):
  if isinstance(payload.get(field),np.ndarray):payload[field]=payload[field].tolist()
 return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
def eligible_packet(outcome):
 if outcome.model in("GRM","GPCM"):return bool(outcome.estimation=="ML"and outcome.solver_settings==dict(max_iter=1000,tol=1e-8,n_quadpts=61)and(outcome.n_persons,outcome.n_items,outcome.n_categories)==(500,8,4))
 if outcome.model=="PCM":return bool(outcome.estimation=="ML"and outcome.solver_settings==dict(max_iter=1000,tol=1e-8,n_quadpts=61)and(outcome.n_persons,outcome.n_items,outcome.n_categories)==(500,8,4))
 from mirt.models.dichotomous import OneParameterLogistic
 fixed=outcome.model=="1PL"and isinstance(outcome.fit.model,OneParameterLogistic)
 return bool(outcome.estimation=="ML"and outcome.solver_settings==dict(max_iter=1000,tol=1e-8,n_quadpts=61)and((fixed and(outcome.n_persons,outcome.n_items)==(500,10))or(outcome.model=="2PL"and outcome.n_items==12 and outcome.n_persons in(800,1200))or(outcome.model=="3PL"and(outcome.n_persons,outcome.n_items)==(6000,8))))
def sampling_packet(outcome,responses,item_names):
 if getattr(outcome,"numeric_binding",None) is not None:
  return _precision_packet(outcome,responses,item_names)
 if outcome.model in("GRM","GPCM"):return _poly_sampling_packet(outcome,responses,item_names)
 if outcome.model=="PCM":return _pcm_sampling_packet(outcome,responses,item_names)
 from mirt.results.fit_result import FitResult
 from validation.mega_scientific_closure.univariate_kernel import vector,information
 if not eligible_packet(outcome)or not outcome.fit.converged:raise ValueError("Tam ortak ML kovaryansı bu profil için doğrulanmadı.")
 x=np.asarray(responses,float);names=list(map(str,item_names));J=x.shape[1]
 if x.shape!=(outcome.n_persons,outcome.n_items)or not np.isfinite(x).all()or not np.isin(x,[0,1]).all()or len(names)!=J or len(set(names))!=J:raise ValueError("Eksiksiz aynı sıra 0/1 yanıtlar ve benzersiz madde kimlikleri gerekir.")
 fixed=outcome.model=="1PL";three=outcome.model=="3PL";case="1PL_fixed"if fixed else"3PL"if three else"2PL";keys=("A","B")if fixed else("F","R")
 if three:
  p3=json.loads((ROOT/ASSETS[10]).read_text())
  if not(p3["forms"]["passed"]and all(f["passed"]and all(f["gates"].values())for f in p3["forms"]["forms"].values())):raise ValueError("Bağımsız tam ML kovaryans kapısı geçmedi.")
 else:
  proof=json.loads((ROOT/ASSETS[1]).read_text())["models"]
  if not all(proof["link_"+case+"_ML_"+k].get("passed")for k in keys):raise ValueError("Bağımsız tam ML kovaryans kapısı geçmedi.")
 fit=outcome.fit;model=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
 for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  val=getattr(fit,field,None)
  if val is not None and not np.array_equal(np.asarray(val),expected):raise ValueError("Doğrulanmış ölçek N(0,1).")
 cfg=dict(case=case,J=J,n_categories=2,fixed=fixed,common=False,estimation="ML");v=vector(cfg,model.parameters)
 a=np.ones(J)if fixed else np.asarray(model.parameters["discrimination"]);b=np.asarray(model.parameters["difficulty"])
 if three:
  c=np.asarray(model.parameters["guessing"])
  if not np.all((c>.0001)&(c<.4999))or not all(np.asarray(model.free_parameter_masks[k],bool).all()for k in("discrimination","difficulty","guessing")):raise ValueError("Sınırdaki/sabit tahmin parametresi için kovaryans kapalı.")
 if np.max(abs(b))>=5.9999 or(not fixed and not np.all((a>.1001)&(a<4.9999)))or fit.n_parameters!=len(v):raise ValueError("Serbest parametre/sınır kapısı geçmedi.")
 q,w=np.polynomial.hermite.hermgauss(61);rec=information(cfg,model,x,q*np.sqrt(2),w/np.sqrt(np.pi),v)
 if not rec["preflight"]or abs(rec["common_logLik"]-fit.log_likelihood)>1e-6:raise ValueError("ML durağanlık/bilgi kapısı geçmedi.")
 packet=dict(schema="psikoanaliz-full-ML-form-1",model=case,N=len(x),J=J,items=names,center=v.tolist(),covariance=rec["covariance"],estimation="ML",latent_mean=0.,latent_variance=1.,settings=outcome.solver_settings,score_per_person=rec["score_per_person"],condition=rec["condition"],stability=rec["information_stability"],response_sha256=hashlib.sha256(x.tobytes()).hexdigest(),status="LIMITED numerical observed ML sampling covariance; no CI coverage",source_note="Full joint item covariance at actual converged ML fit; no MAP/diagonal substitute")
 packet["sha256"]=_digest(packet);return packet
def _validated_link(form_x,form_y,method,*,independent_forms_declared=False):
 from validation.mega_scientific_closure.link_kernel import covariance,forms
 from core.equating_irt import gauss_normal,tcc
 if independent_forms_declared is not True:raise ValueError("Kohortların bağımsızlığı açıkça belirtilmeli; bağımlı formlar için çapraz kovaryans referansı gerekir.")
 if any(p.get("schema")==PRECISION for p in (form_x,form_y)):
  return _precision_link(form_x,form_y,method)
 if any(p.get("model")in("GRM","GPCM")for p in(form_x,form_y)):return _poly_link(form_x,form_y,method)
 if any(p.get("model")=="PCM"for p in(form_x,form_y)):return _pcm_link(form_x,form_y,method)
 for p in(form_x,form_y):
  if p.get("settings")!=dict(max_iter=1000,tol=1e-8,n_quadpts=61)or not((p.get("model")=="1PL_fixed"and(p.get("N"),p.get("J"))==(500,10))or(p.get("model")=="2PL"and p.get("N")in(800,1200)and p.get("J")==12)or(p.get("model")=="3PL"and(p.get("N"),p.get("J"))==(6000,8))):raise ValueError("Kayıtlı form profili dışında kovaryans aktarılamaz.")
  if p.get("schema")!="psikoanaliz-full-ML-form-1"or p.get("sha256")!=_digest(p)or p.get("estimation")!="ML"or p.get("latent_mean")!=0 or p.get("latent_variance")!=1 or not(p.get("score_per_person",np.inf)<=1e-5) or not(p.get("condition",np.inf)<=1e8) or not(p.get("stability",np.inf)<=.001):raise ValueError("Değiştirilmiş veya kapsam dışı ML paketi.")
 if form_x["model"]!=form_y["model"]or form_x["items"]!=form_y["items"]or form_x["response_sha256"]==form_y["response_sha256"]:raise ValueError("Aynı madde sırası, model ve bağımsız iki ayrı form gerekir.")
 case=form_x["model"];ref=json.loads((ROOT/ASSETS[10 if case=="3PL"else 0]).read_text())["models"].get(case,{}).get("methods",{}).get(method,{})
 if not ref.get("passed")or not all(ref.get("gates",{}).values()):raise ValueError("Bu bağlantılama belirsizliği için R kapıları geçmedi.")
 return _binary_result(form_x,form_y,method,case)


def _binary_result(form_x,form_y,method,case):
 from validation.mega_scientific_closure.link_kernel import covariance,forms
 from core.equating_irt import gauss_normal,tcc
 fixed=case=="1PL_fixed";three=case=="3PL";J=form_x["J"];z=covariance(form_x["center"],form_y["center"],form_x["covariance"],form_y["covariance"],J,method,fixed=fixed,three=three)
 C=z["covariance"];table=pd.DataFrame([dict(A=z["A"],B=z["B"],SE_A=np.sqrt(C[0,0]),SE_B=np.sqrt(C[1,1]),Cov_AB=C[0,1])]);t,w=gauss_normal(30)
 X=forms(form_x["center"],J,fixed,three);Y=forms(form_y["center"],J,fixed,three);moved=[i.to_base(z["A"],z["B"])for i in X]
 return dict(meta={"Model ailesi":case,"Bağlantılama yöntemi":method,"A":z["A"],"B":z["B"],"D":1,"Izgara":"GH30 / N01","Bilimsel durum":"AVAILABLE WITH LIMITED EVIDENCE","Kovaryans":"Tam ortak ML; bağımsız kohortlar, çapraz-form sıfır yalnız açık beyanla","Form_X_SHA":form_x["sha256"],"Form_Y_SHA":form_y["sha256"]},tables={"Bağlantılama belirsizliği":table,"AB kovaryansı":pd.DataFrame(C,index=["A","B"],columns=["A","B"]).rename_axis("Parametre").reset_index(),"Test karakteristik eğrileri":pd.DataFrame({"theta":t,"X (önce)":tcc(X,t,D=1),"X (Y ölçeğinde)":tcc(moved,t,D=1),"Y":tcc(Y,t,D=1)})},warnings=["Belirsizlik madde örnekleme kovaryansına koşulludur; GA kapsaması doğrulanmadı."])

def _pcm_proof():
 p=json.loads((ROOT/ASSETS[5]).read_text())
 if not p["passed"]or not p["form_comparison"]["passed"]or not p["link_comparison"]["passed"]or not p["R_mean_reference"]["passed"]or not all(v["passed"]and all(v["gates"].values())for v in p["form_comparison"]["forms"].values()):
  raise ValueError("PCM tam ML kovaryans/bağlantılama R kapıları geçmedi.")
 return p
def archived_pcm_form(form,item_parameters=None):
 """Restore actual completed calibration items only; never a new fit or substitute covariance."""
 from mirt.results.fit_result import FitResult
 from core.irt_python_mirt_adapter import PythonMirtResult
 if form not in("X","Y"):raise ValueError("Kayıtlı PCM formu bulunamadı.")
 _pcm_proof();point=json.loads((ROOT/ASSETS[6 if form=="X"else 7]).read_text())["fit"]
 if item_parameters is not None and(set(item_parameters)!=set(point["parameters"])or any(np.shape(item_parameters[k])!=np.shape(v)or not np.array_equal(np.asarray(item_parameters[k]),np.asarray(v))for k,v in point["parameters"].items())):raise ValueError("Arşiv madde katsayıları değişmiş.")
 return PythonMirtResult("python_mirt","PCM",500,8,4,FitResult.from_dict(point),estimation="ML",solver_settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61))
def _pcm_sampling_packet(outcome,responses,item_names):
 from importlib.metadata import version
 from mirt.results.fit_result import FitResult
 from validation.mega_scientific_closure.univariate_kernel import vector,information
 _pcm_proof()
 if version("mirt")!="1.2.0"or not eligible_packet(outcome)or not outcome.fit.converged:raise ValueError("PCM tam ML kovaryansı kayıtlı profil dışında.")
 x=np.asarray(responses,float);names=list(map(str,item_names))
 if x.shape!=(500,8)or not np.isfinite(x).all()or not np.isin(x,range(4)).all()or len(names)!=8 or len(set(names))!=8 or any(set(v)!=set(range(4))for v in x.T):raise ValueError("Eksiksiz N500/J8/C4 yanıtlar ve aynı benzersiz madde sırası gerekli.")
 fit=outcome.fit;m=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
 for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  value=getattr(fit,field,None)
  if value is not None and not np.array_equal(np.asarray(value),expected):raise ValueError("PCM form ölçeği yalnız N(0,1).")
 cfg=dict(case="PCM",J=8,n_categories=4,fixed=False,common=False,estimation="ML")
 v=vector(cfg,m.parameters)
 if m.n_factors!=1 or fit.n_parameters!=24 or len(v)!=24 or np.max(abs(v))>=5.9999 or not np.array_equal(m.parameters["discrimination"],np.ones(8)):raise ValueError("PCM sabit eğim/serbest adım/sınır kapısı geçmedi.")
 if not np.asarray(m.free_parameter_masks["steps"],bool).all()or np.asarray(m.free_parameter_masks["discrimination"],bool).any():raise ValueError("PCM tam24 serbest adım maskesi gerekli.")
 q,w=np.polynomial.hermite.hermgauss(61);rec=information(cfg,m,x,q*np.sqrt(2),w/np.sqrt(np.pi),v)
 if not rec["preflight"]or abs(rec["common_logLik"]-fit.log_likelihood)>1e-6:raise ValueError("PCM gerçek ML durağanlık/bilgi kapısı geçmedi.")
 packet=dict(schema="psikoanaliz-full-ML-form-1",model="PCM",N=500,J=8,n_categories=4,items=names,center=v.tolist(),covariance=rec["covariance"],estimation="ML",latent_mean=0.,latent_variance=1.,settings=dict(outcome.solver_settings),score_per_person=rec["score_per_person"],condition=rec["condition"],stability=rec["information_stability"],response_sha256=hashlib.sha256(x.tobytes()).hexdigest(),proof_sha256=hashlib.sha256((ROOT/ASSETS[5]).read_bytes()).hexdigest(),status="LIMITED numerical full marginalML observed information; no CI coverage",source_note="Full24 step covariance with fixed slopes1, fixed N01 identification. No MAP or diagonal substitute.")
 packet["sha256"]=_digest(packet);return packet
def _pcm_link(form_x,form_y,method):
 from core.equating_irt import Item,gauss_normal,tcc
 _pcm_proof();proofhash=hashlib.sha256((ROOT/ASSETS[5]).read_bytes()).hexdigest()
 if method not in("mean (A=1)","haebara","stocking-lord"):raise ValueError("PCM bağlantılama yöntemi doğrulanmadı.")
 for p in(form_x,form_y):
  if p.get("model")!="PCM"or(p.get("N"),p.get("J"),p.get("n_categories"))!=(500,8,4)or p.get("settings")!=dict(max_iter=1000,tol=1e-8,n_quadpts=61)or p.get("proof_sha256")!=proofhash:raise ValueError("PCM formu kayıtlı kapsam/kanıt dışında.")
  if p.get("schema")!="psikoanaliz-full-ML-form-1"or p.get("sha256")!=_digest(p)or p.get("estimation")!="ML"or p.get("latent_mean")!=0 or p.get("latent_variance")!=1 or not(p.get("score_per_person",np.inf)<=1e-5)or not(p.get("condition",np.inf)<=1e8)or not(p.get("stability",np.inf)<=.001):raise ValueError("Değiştirilmiş/kapsam dışı tam PCM ML paketi.")
  c=np.asarray(p["center"],float);V=np.asarray(p["covariance"],float)
  if c.shape!=(24,)or V.shape!=(24,24)or not np.isfinite(c).all()or not np.isfinite(V).all()or np.max(abs(c))>=5.9999 or not np.allclose(V,V.T,rtol=0,atol=1e-12)or np.linalg.eigvalsh(V)[0]<=0 or np.linalg.cond(V)>1e8:raise ValueError("Tam pozitif tanımlı24×24 PCM kovaryansı gerekli.")
 if form_x["items"]!=form_y["items"]or len(set(form_x["items"]))!=8 or form_x["response_sha256"]==form_y["response_sha256"]:raise ValueError("Aynı çapa sırası ve farklı bağımsız kohortlar gerekli.")
 a=np.asarray(form_x["center"]);b=np.asarray(form_y["center"]);D=np.ones(24)/24
 var=float(D@np.asarray(form_x["covariance"])@D+D@np.asarray(form_y["covariance"])@D)
 if not np.isfinite(var)or var<=0:raise ValueError("Geçersiz PCM bağlama varyansı.")
 A=1.;B=float(np.mean(b-a));C=np.array([[0.,0.],[0.,var]]);t,w=gauss_normal(30)
 if method!="mean (A=1)":
  proof=json.loads((ROOT/ASSETS[8]).read_text());key={"haebara":"HB","stocking-lord":"SL"}[method];ref=proof["methods"][key]
  if not proof.get("passed")or not proof["comparison"]["methods"][key]["passed"]or not ref["passed"]or not all(ref["gates"].values()):raise ValueError("Bağımsız PCM eğri bağlantılama R kapıları geçmedi.")
  from validation.global_output_closure.master_pcm_curve import solve
  V=np.zeros((48,48));V[:24,:24]=form_x["covariance"];V[24:,24:]=form_y["covariance"]
  z=solve(np.r_[a,b],V,key,t,w)
  if not z["passed"]:raise ValueError("PCM bağlantılama durağanlık/bilgi/kararlılık kapısı geçmedi.")
  A,B=z["AB"];C=np.asarray(z["covariance"])
 X=[Item("gpcm",[1.,*steps],name)for name,steps in zip(form_x["items"],a.reshape(8,3))]
 Y=[Item("gpcm",[1.,*steps],name)for name,steps in zip(form_y["items"],b.reshape(8,3))]
 return dict(meta={"Model ailesi":"PCM","Bağlantılama yöntemi":method,"A":A,"B":B,"D":1,"Bilimsel durum":"AVAILABLE WITH LIMITED EVIDENCE","Kovaryans":"Tam24 serbest adım ML kovaryansı; açıkça beyan edilen bağımsız kohortlar","Form_X_SHA":form_x["sha256"],"Form_Y_SHA":form_y["sha256"]},tables={"Bağlantılama belirsizliği":pd.DataFrame([dict(A=A,B=B,SE_A=np.sqrt(C[0,0]),SE_B=np.sqrt(C[1,1]),Cov_AB=C[0,1])]),"AB kovaryansı":pd.DataFrame(C,index=["A","B"],columns=["A","B"]).rename_axis("Parametre").reset_index(),"Test karakteristik eğrileri":pd.DataFrame({"theta":t,"X (önce)":tcc(X,t,D=1),"X (Y ölçeğinde)":tcc([i.to_base(A,B)for i in X],t,D=1),"Y":tcc(Y,t,D=1)})},warnings=(["A=1 sabittir; SE(A)=Cov(A,B)=0 yapısal sonuçtur, köşegen kovaryans yaklaşımı değildir."]if method=="mean (A=1)"else["A serbest eğri hizalamasıdır; dönüştürülmüş eğimler 1/A olur. Sabit eğimli PCM/Rasch tanımlamasını koruyan A=1 bağının yerine geçmez."])+["Sayısal tam ML kovaryans yayılımı; güven aralığı/örnekleme kapsaması doğrulanmadı. Bağımlı kohortlar bu kapsamda değildir."])

POLY_ASSETS=tuple("validation/global_output_closure/MASTER_SECOND_"+m+"_LINK_EVIDENCE.json"for m in("GRM","GPCM"))+("core/irt_polytomous_link_kernel.py","validation/global_output_closure/MASTER_SECOND_POLY_KERNEL_LOCK.json")
def _poly_proof(model):
 if model not in("GRM","GPCM"):raise ValueError("Bu polytomous bağlantılama modeli doğrulanmadı.")
 p=json.loads((ROOT/POLY_ASSETS[0 if model=="GRM"else 1]).read_text())
 lock=json.loads((ROOT/POLY_ASSETS[3]).read_text())
 if hashlib.sha256((ROOT/POLY_ASSETS[2]).read_bytes()).hexdigest()!=lock["sha256"]:raise ValueError("Bağlantılama çekirdeği bağımsız R ile doğrulanmış kaynakla eşleşmedi.")
 if not p["passed"]or not p["comparison"]["passed"]or not all(x["passed"]for x in p["comparison"]["forms"].values())or not all(x["passed"]and all(x["gates"].values())for x in p["R_methods"].values()):raise ValueError("Bağımsız R tam ML form/belirsizlik kapıları geçmedi.")
 return p
def archived_poly_form(model,form,item_parameters=None):
 from mirt.results.fit_result import FitResult
 from core.irt_python_mirt_adapter import PythonMirtResult
 p=_poly_proof(model)
 if form not in("X","Y"):raise ValueError("Kayıtlı form bulunamadı.")
 fit=p["forms"][form]["fit"]
 if item_parameters is not None and(set(item_parameters)!=set(fit["parameters"])or any(not np.array_equal(np.asarray(item_parameters[k]),v)for k,v in fit["parameters"].items())):raise ValueError("Gerçek arşiv madde katsayıları değişmiş.")
 return PythonMirtResult("python_mirt",model,500,8,4,FitResult.from_dict(fit),estimation="ML",solver_settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61))
def _poly_sampling_packet(outcome,responses,item_names):
 from importlib.metadata import version
 from mirt.results.fit_result import FitResult
 from validation.mega_scientific_closure.univariate_kernel import vector,information
 proof=_poly_proof(outcome.model)
 if version("mirt")!="1.2.0"or not eligible_packet(outcome)or not outcome.fit.converged:raise ValueError("Tam ML form kovaryansı doğrulanmış profil dışında.")
 x=np.asarray(responses,float);names=list(map(str,item_names))
 if x.shape!=(500,8)or not np.isfinite(x).all()or not np.isin(x,range(4)).all()or len(names)!=8 or len(set(names))!=8 or any(set(col)!=set(range(4))for col in x.T):raise ValueError("Eksiksiz N500/J8/C4 yanıtlar ve aynı benzersiz madde sırası gerekir.")
 fit=outcome.fit;m=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
 for field,expected in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  value=getattr(fit,field,None)
  if value is not None and not np.array_equal(value,expected):raise ValueError("Form ölçeği yalnız N(0,1).")
 cfg=dict(case=outcome.model,J=8,n_categories=4,fixed=False,common=False,estimation="ML");v=vector(cfg,m.parameters);z=v.reshape(8,4)
 if m.n_factors!=1 or fit.n_parameters!=32 or len(v)!=32 or not all(np.asarray(mask,bool).all()for mask in m.free_parameter_masks.values())or not np.all((z[:,0]>.1001)&(z[:,0]<4.9999))or np.max(abs(z[:,1:]))>=5.9999 or(outcome.model=="GRM"and not np.all(np.diff(z[:,1:],axis=1)>1e-4)):raise ValueError("Tam32 serbest koordinat/özdeşlik/sınır kapısı geçmedi.")
 responsehash=hashlib.sha256(x.tobytes()).hexdigest();proofhash=hashlib.sha256((ROOT/POLY_ASSETS[0 if outcome.model=="GRM"else 1]).read_bytes()).hexdigest()
 # Exact already-executed public input/point reuse. No cross-session private-data cache.
 for archived in proof["forms"].values():
  cached=archived["packet"]
  if cached["response_sha256"]==responsehash and cached["items"]==names and np.array_equal(cached["center"],v)and abs(archived["fit"]["log_likelihood"]-fit.log_likelihood)<=1e-12:
   packet=dict(cached,proof_sha256=proofhash,source_note="Actual completed full ML information at identical archived point and response digest; no repeated information/calibration")
   packet["sha256"]=_digest(packet);return packet
 q,w=np.polynomial.hermite.hermgauss(61);rec=information(cfg,m,x,q*np.sqrt(2),w/np.sqrt(np.pi),v)
 if not rec["preflight"]or abs(rec["common_logLik"]-fit.log_likelihood)>1e-6:raise ValueError("Gerçek ML durağanlık/bilgi kapısı geçmedi.")
 packet=dict(schema="psikoanaliz-full-ML-form-1",model=outcome.model,N=500,J=8,n_categories=4,items=names,center=v.tolist(),covariance=rec["covariance"],estimation="ML",latent_mean=0.,latent_variance=1.,settings=dict(outcome.solver_settings),score_per_person=rec["score_per_person"],condition=rec["condition"],stability=rec["information_stability"],response_sha256=responsehash,proof_sha256=proofhash,status="LIMITED numerical full marginalML observed information; no CI coverage",source_note="Full32 item coordinate covariance; no MAP or diagonal substitute")
 packet["sha256"]=_digest(packet);return packet

def _poly_link(form_x,form_y,method):
 from core.equating_irt import Item,gauss_normal,tcc
 from core.polytomous_link_newton import solve
 family=form_x.get("model");proof=_poly_proof(family)
 if method not in("haebara","stocking-lord"):raise ValueError("Yalnız doğrulanmış Haebara veya Stocking–Lord kullanılabilir.")
 proofhash=hashlib.sha256((ROOT/POLY_ASSETS[0 if family=="GRM"else 1]).read_bytes()).hexdigest()
 for p in(form_x,form_y):
  if p.get("model")!=family or(p.get("N"),p.get("J"),p.get("n_categories"))!=(500,8,4)or p.get("settings")!=dict(max_iter=1000,tol=1e-8,n_quadpts=61)or p.get("proof_sha256")!=proofhash or p.get("schema")!="psikoanaliz-full-ML-form-1"or p.get("sha256")!=_digest(p)or p.get("estimation")!="ML"or p.get("latent_mean")!=0 or p.get("latent_variance")!=1 or not(p.get("score_per_person",np.inf)<=1e-5)or not(p.get("condition",np.inf)<=1e8)or not(p.get("stability",np.inf)<=.001):raise ValueError("Değiştirilmiş veya kapsam dışı tam ML form paketi.")
  v=np.asarray(p["center"],float);C=np.asarray(p["covariance"],float)
  if v.shape!=(32,)or C.shape!=(32,32)or not np.isfinite(v).all()or not np.isfinite(C).all()or not np.allclose(C,C.T,rtol=0,atol=1e-12)or np.linalg.eigvalsh(C)[0]<=0 or np.linalg.cond(C)>1e8:raise ValueError("Tam pozitif tanımlı32×32 ML kovaryansı gerekli.")
  z=v.reshape(8,4)
  if not np.all((z[:,0]>.1001)&(z[:,0]<4.9999))or np.max(abs(z[:,1:]))>=5.9999 or(family=="GRM"and not np.all(np.diff(z[:,1:],axis=1)>1e-4)):raise ValueError("Madde sınırı/eşik sırası doğrulanmadı.")
 if form_x["items"]!=form_y["items"]or len(set(form_x["items"]))!=8 or form_x["response_sha256"]==form_y["response_sha256"]:raise ValueError("Aynı8 çapa sırası ve farklı bağımsız kohortlar gerekir.")
 V=np.zeros((64,64));V[:32,:32]=form_x["covariance"];V[32:,32:]=form_y["covariance"];center=np.r_[form_x["center"],form_y["center"]];t,w=gauss_normal(30);z=solve(center,V,family,{"haebara":"HB","stocking-lord":"SL"}[method],t,w)
 if not z["passed"]:raise ValueError("Bağlantılama durağanlık/pozitif bilgi/kararlılık kapısı geçmedi.")
 A,B=z["AB"];C=np.asarray(z["covariance"]);kind="grm"if family=="GRM"else"gpcm"
 X=[Item(kind,v,name)for v,name in zip(np.array(form_x["center"]).reshape(8,4),form_x["items"])];Y=[Item(kind,v,name)for v,name in zip(np.array(form_y["center"]).reshape(8,4),form_y["items"])]
 return dict(meta={"Model ailesi":family,"Bağlantılama yöntemi":method,"A":A,"B":B,"D":1,"Bilimsel durum":"AVAILABLE WITH LIMITED EVIDENCE","Kovaryans":"Tam32 ortak ML form kovaryansı; tüm8 çapa; yalnız açıkça beyan edilen bağımsız kohortlar","Form_X_SHA":form_x["sha256"],"Form_Y_SHA":form_y["sha256"]},tables={"Bağlantılama belirsizliği":pd.DataFrame([dict(A=A,B=B,SE_A=np.sqrt(C[0,0]),SE_B=np.sqrt(C[1,1]),Cov_AB=C[0,1])]),"AB kovaryansı":pd.DataFrame(C,index=["A","B"],columns=["A","B"]).rename_axis("Parametre").reset_index(),"Test karakteristik eğrileri":pd.DataFrame({"theta":t,"X (önce)":tcc(X,t,D=1),"X (Y ölçeğinde)":tcc([i.to_base(A,B)for i in X],t,D=1),"Y":tcc(Y,t,D=1)})},warnings=["Sayısal tam ML kovaryans yayılımı; GA/örnekleme kapsaması veya SEE sertifikası değildir. MAP/eksik yanıt/bağımlı kohortlar doğrulanmış kapsam dışındadır."])


def link(form_x,form_y,method,*,independent_forms_declared=False):
 """Keep original form/R/runtime gates before any conditional region derivation."""
 result=_validated_link(form_x,form_y,method,independent_forms_declared=independent_forms_declared)
 if form_x.get("schema")==PRECISION:return result
 from core.conditional_link_regions import add_link_region
 return add_link_region(result)

PRECISION = "psikoanaliz-2PL-ML-joint-newton-1"


def _precision_packet(outcome, responses, item_names):
    from core.irt_observed_binary import verified, vector
    x = np.asarray(responses, float)
    names = list(map(str, item_names))
    if (outcome.masked_profile.get("natural") or verified(outcome, x, names) != "2PL" or outcome.estimation != "ML"
            or x.shape not in ((700, 9), (500, 9)) or not np.isfinite(x).all()):
        raise ValueError("Tam ortak ML kovaryansı bu profil için doğrulanmadı.")
    buf, review = outcome.numeric_review
    packet = dict(schema=PRECISION, model="2PL", N=len(x), J=9, items=names,
                  center=vector(outcome.fit.model, "2PL").tolist(),
                  covariance=np.frombuffer(buf).reshape(18,18).tolist(),
                  diagnostics=dict(review), settings=dict(outcome.solver_settings),
                  estimation="ML", latent_mean=0., latent_variance=1.,
                  response_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    packet["sha256"] = _digest(packet)
    return packet


def _precision_link(x, y, method):
    from core.irt_observed_binary import SETTINGS, VERSION
    from validation.mega_scientific_closure.link_kernel import gradient
    error = "Değiştirilmiş veya kapsam dışı ML paketi."
    if (method not in ("haebara","stocking-lord") or x["items"] != y["items"]
            or (x["N"], y["N"]) != (700, 500) or x["response_sha256"] == y["response_sha256"]):
        raise ValueError(error)
    for p in (x,y):
        d = p["diagnostics"]
        v = np.asarray(p["center"], float)
        if (p["schema"] != PRECISION or p["sha256"] != _digest(p) or p["model"] != "2PL"
                or p["estimation"] != "ML" or p["latent_mean"] != 0 or p["latent_variance"] != 1
                or p["settings"] != dict(SETTINGS,solver=VERSION) or p["J"] != 9
                or len(p["items"]) != 9 or len(set(p["items"])) != 9 or v.shape != (18,)
                or not np.isfinite(list(d.values())).all() or d["objective"] != d["logLik"]
                or not (0<=d["score"]<=1e-9 and 1<=d["condition"]<=1e8
                        and 0<=d["stability"]<=.001 and 0<=d["identity"]<=.001)
                or not ((v[:9]>.1001).all() and (v[:9]<4.9999).all() and (abs(v[9:])<5.9999).all())):
            raise ValueError(error)
    proof=json.loads((ROOT/ASSETS[0]).read_text())["models"]["2PL"]["methods"][method]
    if not proof.get("passed") or not proof.get("gates") or not all(proof["gates"].values()):
        raise ValueError(error)
    result=_binary_result(x,y,method,"2PL")
    v=np.array([result["meta"]["B"],result["meta"]["A"]])
    def g(u):
        return gradient(u,x["center"],y["center"],9,method,False,False)
    for step in (1e-5,5e-6):
        H=np.column_stack([(g(v+h)-g(v-h))/(2*step) for h in step*np.eye(2)])
        if not np.linalg.eigvalsh((H+H.T)/2)[0]>0:
            raise ValueError(error)
    return result
