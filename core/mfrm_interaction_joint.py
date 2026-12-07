"""Opt-in three-facet interaction ML; original TAM defaults and failed attempts unchanged."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax
from core import mfrm_native_uniform_kernel as K
from core.mfrm_native_gh import prepare_matrix
ROOT=Path(__file__).resolve().parents[1]
ASSETS=tuple("validation/global_output_closure/MASTER_THIRD_INTERACTION_"+p+"_PROOF.json"for p in("COMPLETE","MISSING"))+("validation/global_output_closure/MASTER_THIRD_INTERACTION_PROTOCOL.json","validation/global_output_closure/MASTER_THIRD_TAM_INTERACTION_DESIGN.json")
WARNINGS=["Etkileşim katsayıları ve ortak MML eğrilik SS için sınırlı sayısal kanıt; bütün madde/puanlayıcı/etkileşim/dağılım parametreleri birlikte hesaba katılır.",
"LR yalnız sayısal model karşılaştırma istatistiğidir. Ki-kare p-değeri, etkileşim GA ve örnekleme kapsaması doğrulanmadı.",
"Etkileşimler satır ve sütun toplamı sıfır olacak şekilde tanımlanır; koşullu katılık farklarıdır.",
"Eksik yanıtlar dışlanır; MAR/MNAR mekanizmaları için genel geçerlik iddia edilmez."]
def _blob(p):
 b=p.read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def fingerprint():return tuple(_blob(p)if p.is_file()else"MISSING"for p in(Path(__file__),ROOT/"core/mfrm_native_uniform_kernel.py",ROOT/"core/mfrm_native_gh.py",ROOT/"core/mfrm.py",*(ROOT/x for x in ASSETS)))
def _signature(x):
 z=np.where(np.isfinite(x),x,-1).astype(int);patterns,counts=np.unique(z,axis=0,return_counts=True)
 raw=json.dumps(dict(patterns=patterns.tolist(),counts=counts.tolist()),sort_keys=True,separators=(",",":")).encode()
 return hashlib.sha256(raw).hexdigest()
def _proof(profile):
 if _blob(ROOT/"core/mfrm_native_uniform_kernel.py")!="1bb423702f774cae2e55d720fa0ee1ab649bef85":raise ValueError("Doğrulanmış ortak MML kaynağı değişmiş.")
 p=json.loads((ROOT/ASSETS[0 if profile=="complete"else 1]).read_text());geom=json.loads((ROOT/ASSETS[3]).read_text())
 if geom["Native_TAM_map"]["max_absolute_gap"]!=0 or not p["comparison"]["passed"]or not all(p["comparison"]["interaction_gates"].values()):raise ValueError("Bağımsız R etkileşim kapıları tamamlanmadı.")
 for kind in("base","interaction"):
  if not p["Native"][kind]["passed"]or not p["Native"][kind]["converged"]or not p["R"][kind]["passed"]or not all(p["R"][kind]["gates"].values())or not p["comparison"]["models"][kind]["passed"]:raise ValueError("Tam ortak bilgi veya bağımsız kalibrasyon kapısı geçmedi.")
 return p
def _check(rec,x,X):
 v=np.array(rec["center"]);H=np.array(rec["Hessian"]);V=np.array(rec["covariance"]);ll,g=K.evaluate(v,x,X,gradient=True);ev=np.linalg.eigvalsh(H)
 if not rec["passed"]or not rec["converged"]or not np.isfinite(v).all()or np.exp(v[-1])<=.0011 or max(abs(g))/len(x)>1e-5 or ev[0]<=0 or ev[-1]/ev[0]>1e8 or rec["stability"]>.001 or np.max(abs(H@V-np.eye(len(v))))>1e-8:raise ValueError("Yakınsama/durağanlık/pozitif ortak bilgi/kararlılık kapısı geçmedi.")
 return v,H,V,ll
def _fit(x,X,initial):
 rec=K.fit(x,X,initial)
 if not rec["converged"]:raise ValueError("Ortak MML yakınsamadı; kısmi sonuç raporlanmadı.")
 rec.update(K.information(np.array(rec["center"]),x,X));_check(rec,x,X)
 if rec["logLik"]<rec["initial_logLik"]-1e-8:raise ValueError("Olabilirlik azaldı; sonuç raporlanmadı.")
 return rec
def analyze(df,person,item,rater,score,extra=()):
 if extra:raise ValueError("Bu etkileşim yolu yalnız üç yüzeyli modele aittir.")
 d,report,fields,levels,persons,contexts,X,x=prepare_matrix(df,person,item,rater,score)
 if len(persons)!=300 or tuple(map(len,levels))!=(4,3):raise ValueError("Bu yol 300 yanıtlı birey,4 madde,3 puanlayıcı,C4 ile sınırlıdır.")
 profile="complete"if np.isfinite(x).all()else"missing"
 if profile=="missing"and(len(set((np.isfinite(x)@(2**np.arange(12))).tolist()))>5 or not np.isin(np.isfinite(x).sum(1),[9,10]).all()):raise ValueError("Eksik tasarım beş maske/9–10 gözlenen bağlam kapsamı dışında.")
 proof=_proof(profile);CX,CR=K.contrast(4),K.contrast(3)
 Z=np.array([np.r_[X[j],np.kron(CR[r],CX[i])]for j,(i,r)in enumerate((i,r)for i in range(4)for r in range(3))])
 # Only the already completed public response-pattern multiset is eligible for reuse.
 # There is no shared cache of private user data or cross-session user responses.
 reused=_signature(x)==proof.get("reference_response_pattern_sha256")
 if reused:base=dict(proof["Native"]["base"]);full=dict(proof["Native"]["interaction"]);calls=0
 else:
  base=_fit(x,X,np.r_[np.zeros(5),-.7,0.,0.,0.]);v=np.array(base["center"])
  full=_fit(x,Z,np.r_[v[:5],np.zeros(6),v[5:]]);calls=2
 vb,Hb,Vb,lb=_check(base,x,X);v,H,V,ll=_check(full,x,Z);lr=2*(ll-lb)
 if lr< -1e-8:raise ValueError("İç içe modellerin olabilirlik kapısı geçmedi.")
 G=np.kron(CR,CX);gamma=G@v[5:11];C=G@V[5:11,5:11]@G.T
 if np.any(np.diag(C)<=0):raise ValueError("Etkileşim varyansı pozitif değil.")
 measures=pd.DataFrame([dict(Madde=str(i),Puanlayıcı=str(r),**{"Etkileşim (logit)":gamma[k],"Ortak MML eğrilik SS":np.sqrt(C[k,k])})for k,(r,i)in enumerate((r,i)for r in levels[1]for i in levels[0])])
 labels=[str(r)+" | "+str(i)for r in levels[1]for i in levels[0]]
 t=np.linspace(-4,4,41);tau=np.r_[v[11:13],-v[11:13].sum()];eta=Z@v[:11]
 prob=softmax((t[:,None,None]-eta[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)],axis=2)
 curves=pd.DataFrame([dict(Bağlam="Madde="+str(c[0])+" | Puanlayıcı="+str(c[1]),theta=theta,**{"P"+str(k):prob[q,j,k]for k in range(4)})for j,c in enumerate(contexts)for q,theta in enumerate(t)])
 models=pd.DataFrame([{"Model":"Temel","LogLik":lb,"Parametre":9},{"Model":"Etkileşim","LogLik":ll,"Parametre":15}])
 comparison=pd.DataFrame([dict(LR=lr,df=6,**{"p-değeri":"WITHHELD","Bilimsel durum":"LIMITED / sınırlı sayısal kanıt"})])
 meta={"Model":"Üç yüzeyli RSM etkileşim","N (yanıtlı)":len(persons),"Puanlama sayısı":len(d),"Bilimsel durum":"LIMITED / sınırlı sayısal kanıt","GA/p":"WITHHELD"}
 return dict(metadata=meta,tables={"Model özeti":pd.DataFrame([meta]),"İç içe modeller":models,"LR istatistiği":comparison,"Etkileşim ölçüleri":measures,
  "Etkileşim ortak kovaryansı":pd.DataFrame(C,index=labels,columns=labels).rename_axis("Koordinat").reset_index(),
  "Tam ortak serbest kovaryans":pd.DataFrame(V,columns=list(map(str,range(15)))).rename_axis("Koordinat").reset_index(),"Kategori olasılıkları":curves},
  warnings=list(WARNINGS),technical=dict(fit_calls=calls,archived_public_point_reused=reused,profile=profile,source_fingerprint=fingerprint(),score_per_person=float(max(abs(K.evaluate(v,x,Z,gradient=True)[1]))/len(x)),condition=full["condition"],stability=full["stability"],full_nuisance_included=True))
