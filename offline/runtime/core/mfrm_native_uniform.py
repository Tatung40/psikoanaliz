"""Explicit opt-in exact TAM-target four-facet MML; legacy TAM and normal GH defaults unchanged."""
import hashlib,itertools,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax,logsumexp
from core import mfrm_native_uniform_kernel as K
from core.mfrm_native_person_kernel import warm
ROOT=Path(__file__).resolve().parents[1]
ASSETS=tuple("validation/global_output_closure/MASTER_THIRD_MFRM_"+s+"_PROOF.json"for s in("COMPLETE","MISSING"))+("validation/global_output_closure/MASTER_THIRD_MFRM_UNIFORM_PROTOCOL.json","validation/global_output_closure/MASTER_THIRD_MFRM_EXPANSION_PROTOCOL.json")
WARNINGS=["Dört yüzeyli tam ve bağlantılı eksik tasarımlar için sınırlı sayısal kanıt. Etkileşim modeli ve kullanıcı verisinde evrensel yakınsama doğrulanmadı.",
"Ortak kovaryans ve parametre SS gözlenen MML eğriliğidir; GA, p-değeri ve örnekleme kapsaması doğrulanmadı.",
"EAP/sonsal SS kestirilmiş yüzey ve dağılıma koşulludur. WLE SS beklenen Fisher bilgisine koşulludur; ağırlıklı eğrilik veya kapsama değildir.",
"Eksik yanıtlar olabilirlikten dışlanır; MAR/MNAR mekanizmaları için genel geçerlik iddia edilmez."]
def _blob(p):
 b=p.read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def fingerprint():return tuple(_blob(p)if p.is_file()else"MISSING"for p in(Path(__file__),ROOT/"core/mfrm_native_uniform_kernel.py",ROOT/"core/mfrm_native_person_kernel.py",*(ROOT/n for n in ASSETS)))
def _proof(profile):
 if _blob(ROOT/"core/mfrm_native_uniform_kernel.py")!="1bb423702f774cae2e55d720fa0ee1ab649bef85":raise ValueError("Doğrulanmış MML kaynak eşleşmesi geçmedi.")
 path=ROOT/ASSETS[0 if profile=="complete"else 1]
 if not path.is_file():raise ValueError("Bu veri profili için bağımsız R kanıtı tamamlanmadı.")
 p=json.loads(path.read_text())
 if p["profile"]!=profile or not p["Native"]["passed"]or not p["Native"]["converged"]or not p["R"]["passed"]or not all(p["R"]["gates"].values()):raise ValueError("Bağımsız R kalibrasyon/bilgi kapıları geçmedi.")
 if not p["person_comparison"]["passed"]or not all(p["person_comparison"]["gates"].values())or p["person_comparison"]["maximum_original_coordinate_Warm_score"]>1e-8:raise ValueError("Bağımsız R koşullu kişi-puanı kapıları geçmedi.")
 a=np.asarray(p["Native"]["covariance"]);b=np.asarray(p["R"]["covariance"]);s=np.sqrt(np.diag(b))
 if a.shape!=(10,10)or np.max(abs(a-b)/np.outer(s,s))>.001 or not np.all(abs(np.sqrt(np.diag(a))-s)<=1e-5+.001*abs(s)):raise ValueError("Tam ortak kovaryans R kapısı geçmedi.")
 return p
def prepare_matrix(df,person,item,rater,score,extra=()):
 from core.mfrm import prepare
 if len(extra)>1:raise ValueError("Bu yol üç/dört yüzeyli RSM ile sınırlıdır.")
 if score in df and df[score].isna().all():raise ValueError("Gözlenen puan yok; yetenek hesaplanmadı.")
 d,report=prepare(df,person,item,rater,score,extra);fields=["item",*report["facets"]];levels=[sorted(d[c].unique())for c in fields];persons=list(pd.unique(d.person));contexts=list(itertools.product(*levels))
 if report["categories"]!=[0,1,2,3]or not 20<=len(persons)<=500 or len(contexts)>32 or any(not 2<=len(a)<=6 for a in levels):raise ValueError("Bu yol C4,20–500 yanıtlı birey,2–6 düzey/yüzey ve en çok32 bağlamla sınırlıdır.")
 X=np.array([np.concatenate([K.contrast(len(a))[a.index(v)]for a,v in zip(levels,c)])for c in contexts]);pi={p:i for i,p in enumerate(persons)};ci={c:i for i,c in enumerate(contexts)};x=np.full((len(persons),len(contexts)),np.nan)
 for row in d[["person",*fields,"score"]].itertuples(index=False,name=None):x[pi[row[0]],ci[tuple(row[1:-1])]]=float(row[-1])
 used=np.isfinite(x).any(0)
 if np.linalg.matrix_rank(np.c_[np.ones(used.sum()),X[used]])!=X.shape[1]+1:raise ValueError("Yüzey tasarımı tam sütun sıralı değil; parametreler ayrıştırılamadı.")
 return d,report,fields,levels,persons,contexts,X,x
def analyze(df,person,item,rater,score,extra=()):
 d,report,fields,levels,persons,contexts,X,x=prepare_matrix(df,person,item,rater,score,extra)
 if len(fields)!=3 or tuple(map(len,levels))!=(4,3,2)or len(persons)!=250:raise ValueError("Bu doğrulanmış yol 250 yanıtlı birey,4 madde,3 puanlayıcı,2 ek yüzey düzeyi ve C4 ile sınırlıdır.")
 profile="complete"if np.isfinite(x).all()else"missing";proof=_proof(profile)
 if profile=="missing"and(len(set((np.isfinite(x)@(2**np.arange(24))).tolist()))>5 or not np.isin(np.isfinite(x).sum(1),[19,20]).all()):raise ValueError("Eksik tasarım, doğrulanan beş maske/19–20 gözlenen bağlam kapsamı dışında.")
 D=X.shape[1];initial=np.r_[np.zeros(D),-.7,0.,0.,0.]
 try:
  rec=K.fit(x,X,initial)
  if not rec["converged"]:raise ValueError("Ortak MML yakınsama kapısı geçmedi.")
  point=np.asarray(rec["center"]);rec.update(K.information(point,x,X))
 except TimeoutError as e:raise ValueError("İşlem sınırı aşıldı; kısmi sonuç yayımlanmadı.")from e
 v=np.array(rec["center"]);H=np.array(rec["Hessian"]);V=np.array(rec["covariance"]);ll,g=K.evaluate(v,x,X,gradient=True);eig=np.linalg.eigvalsh(H);D=X.shape[1];baseline=K.evaluate(initial,x,X)
 if not rec["passed"]or not rec["converged"]or not np.isfinite(v).all()or np.exp(v[-1])<=.0011 or max(abs(g))/len(x)>1e-5 or eig[0]<=0 or eig[-1]/eig[0]>1e8 or rec["stability"]>.001 or ll<baseline-32*np.finfo(float).eps*max(1,abs(baseline))or np.max(abs(H@V-np.eye(len(v))))>1e-8:raise ValueError("İç nokta/durağanlık/pozitif ortak bilgi/kararlılık kapısı geçmedi.")
 rows=[];T=[];offset=0
 for field,a in zip(fields,levels):
  C=K.contrast(len(a))
  for level,value,jac in zip(a,C@v[offset:offset+len(a)-1],C):
   row=np.zeros(len(v));row[offset:offset+len(a)-1]=jac;T.append(row);rows.append(dict(Yüzey=field,Düzey=str(level),**{"Ölçü":value}))
  offset+=len(a)-1
 tau=np.r_[v[D:D+2],-v[D:D+2].sum()]
 for k,(value,jac)in enumerate(zip(tau,K.contrast(3))):
  row=np.zeros(len(v));row[D:D+2]=jac;T.append(row);rows.append(dict(Yüzey="Eşik",Düzey=str(k+1),**{"Ölçü":value}))
 for name,value,j,jac in(("Gizil ortalama",v[-2],-2,1.),("Gizil varyans",np.exp(v[-1]),-1,np.exp(v[-1]))):
  row=np.zeros(len(v));row[j]=jac;T.append(row);rows.append(dict(Yüzey="Dağılım",Düzey=name,**{"Ölçü":value}))
 C=np.array(T)@V@np.array(T).T
 if np.any(np.diag(C)<=0):raise ValueError("Dönüştürülmüş varyans pozitif değil.")
 measures=pd.DataFrame(rows);measures["MML eğrilik SS"]=np.sqrt(np.diag(C));labels=[a["Yüzey"]+":"+a["Düzey"]for a in rows]
 schur=np.linalg.inv(H[:D+2,:D+2]-H[:D+2,D+2:]@np.linalg.solve(H[D+2:,D+2:],H[D+2:,:D+2]));schur_gap=float(np.max(abs(schur-V[:D+2,:D+2])))
 if schur_gap>1e-8:raise ValueError("Tam ortak bilgi Schur özdeşliği geçmedi.")
 eta=X@v[:D];mu=v[-2];variance=np.exp(v[-1]);nodes=np.linspace(-6,6,61);masks=np.isfinite(x)@(2**np.arange(24))
 logits=(nodes[:,None,None]-eta[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)];lp=logits-logsumexp(logits,axis=2,keepdims=True)
 observed=np.isfinite(x);y=np.where(observed,x,0).astype(int);logs=np.zeros((len(x),61))
 for j in range(24):logs+=lp[:,j,y[:,j]].T*observed[:,j,None]
 logs-=.5*(nodes-mu)**2/variance;post=np.exp(logs-logsumexp(logs,axis=1)[:,None]);posterior=post@nodes;posterior_SD=np.sqrt(post@(nodes*nodes)-posterior**2)
 wr={int(mask):warm(eta,tau,int(mask))for mask in set(masks.tolist())}
 allids=list(pd.unique(df[person].dropna().astype(str)));lookup={p:i for i,p in enumerate(persons)};people=[]
 for n,p in enumerate(allids):
  row={"Birey":"Kişi_%04d"%(n+1),"Gözlenen puanlama":0,"Ham toplam":np.nan,"EAP":np.nan,"Sonsal SS":np.nan,"WLE":np.nan,"WLE SS (beklenen bilgi)":np.nan,"Durum":"Yanıt yok; puan bastırıldı"}
  if p in lookup:
   i=lookup[p];mask=int(masks[i]);total=int(np.nansum(x[i]))
   row.update({"Gözlenen puanlama":int(np.isfinite(x[i]).sum()),"Ham toplam":total,"EAP":posterior[i],"Sonsal SS":posterior_SD[i],"WLE":wr[mask]["theta"][total],"WLE SS (beklenen bilgi)":wr[mask]["SE"][total],"Durum":"Kestirilmiş yüzeylere koşullu; GA yok"})
  people.append(row)
 t=np.linspace(-4,4,41);pr=softmax((t[:,None,None]-eta[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)],axis=2)
 curves=pd.DataFrame([dict(Bağlam=" | ".join(str(f)+"="+str(a)for f,a in zip(fields,c)),theta=z,**{"P"+str(k):pr[q,j,k]for k in range(4)})for j,c in enumerate(contexts)for q,z in enumerate(t)])
 metadata={"Model":"Dört yüzeyli MML RSM","Yüzey sayısı":len(fields)+1,"N (yanıtlı)":len(persons),"Puanlama sayısı":len(d),"Eksik puan":report["missing_scores_excluded"],"LogLik":ll,"AIC":-2*ll+2*len(v),"BIC (birey N)":-2*ll+np.log(len(persons))*len(v),"Yakınsama":True,"İterasyon":int(rec["iterations"]),"Bilimsel durum":"LIMITED / sınırlı sayısal kanıt","GA/p":"WITHHELD"}
 return dict(metadata=metadata,tables={"Model özeti":pd.DataFrame([metadata]),"Yüzey ve eşik ölçüleri":measures,"Tam ortak ölçü kovaryansı":pd.DataFrame(C,index=labels,columns=labels).rename_axis("Parametre").reset_index(),"Ortak serbest kovaryans":pd.DataFrame(V,columns=list(map(str,range(len(v))))).rename_axis("Koordinat").reset_index(),"Bireyler":pd.DataFrame(people),"Kategori olasılıkları":curves},warnings=list(WARNINGS),technical=dict(score_per_person=float(max(abs(g))/len(x)),condition=float(eig[-1]/eig[0]),stability=rec["stability"],Schur_gap=schur_gap,fit_calls=1,free_center=v.tolist(),profile=profile,objective="Actual TAM finite61 dtheta*dnorm marginal ML; no renormalized prior or estimator substitution",fingerprint=fingerprint()))
