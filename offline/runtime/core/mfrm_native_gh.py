"""Opt-in normal marginal-ML RSM; legacy TAM and its certification remain separate."""
import hashlib,itertools,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax
from core import mfrm_native_gh_kernel as K
from core.mfrm_native_person_kernel import warm
from core.irt_observed_total import rsm_total_grid
ROOT=Path(__file__).resolve().parents[1]
ASSETS=tuple("validation/global_output_closure/"+n for n in("MASTER_SECOND_MFRM_EVIDENCE.json","MASTER_SECOND_MFRM_BOUNDED_NEWTON_EVIDENCE.json","MASTER_SECOND_MFRM_SCORING_EVIDENCE.json","MASTER_SECOND_MFRM_KERNEL_LOCK.json"))
WARNINGS=["Normal MML için bağımsız R uyumu incelenen üç/dört yüzeyli tam ve bağlantılı eksik fikstürlerle sınırlıdır. Kullanıcı verisi için evrensel sertifika veya eski TAM/FACETS eşdeğerliği iddia edilmez.",
"Ortak kovaryans ve parametre SS gözlenen MML eğriliğidir; GA, p-değeri ve örnekleme kapsaması doğrulanmadı.",
"EAP/sonsal SS madde, yüzey ve dağılım kestirimlerine koşulludur. WLE SS beklenen Fisher bilgisine koşulludur; ağırlıklı eğrilik veya kapsama değildir."]
def _blob(p):
 b=p.read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def fingerprint():
 return tuple(_blob(p)if p.is_file()else"MISSING"for p in(Path(__file__),ROOT/"core/mfrm_native_gh_kernel.py",ROOT/"core/mfrm_native_person_kernel.py",ROOT/"core/irt_observed_total.py",*(ROOT/n for n in ASSETS)))
def _proof():
 p=json.loads((ROOT/ASSETS[0]).read_text());r=json.loads((ROOT/ASSETS[1]).read_text())["proof"];s=json.loads((ROOT/ASSETS[2]).read_text())["comparison"];lock=json.loads((ROOT/ASSETS[3]).read_text())
 if any(_blob(ROOT/name)!=digest for name,digest in lock["git_blob_sha1"].items()):raise ValueError("MML çekirdeği doğrulanmış kaynakla eşleşmedi.")
 if not s["passed"]or not all(x["passed"]and all(x["gates"].values())for x in s["profiles"].values()):raise ValueError("Koşullu puanlama R kapısı geçmedi.")
 for case,x in p["records"].items():
  ref=x["R"]
  if not x["Native"]["passed"]or not x["comparison"]["gates"]["SE"]or not x["comparison"]["gates"]["stdcov"]:raise ValueError("Tam ortak bilgi R kapısı geçmedi.")
  if case=="three_missing":
   if not all(v for k,v in ref["gates"].items()if k not in("cold_R_calibration","Rscore"))or ref["R_termination"]!=1 or not r["passed"]or not all(r["gates"].values())or abs(r["initial_R_logLik"]-ref["R_logLik"])>1e-10:raise ValueError("Eksik tasarımın R doğrulama zinciri tamamlanmadı.")
  elif not ref["passed"]or not all(ref["gates"].values()):raise ValueError("Bağımsız MML R kapısı geçmedi.")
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
 _proof();d,report,fields,levels,persons,contexts,X,x=prepare_matrix(df,person,item,rater,score,extra)
 try:rec=K.fit(x,X,3)
 except TimeoutError as e:raise ValueError("İşlem sınırı aşıldı; kısmi sonuç yayımlanmadı.")from e
 v=np.array(rec["center"]);H=np.array(rec["Hessian"]);V=np.array(rec["covariance"]);ll,g=K.objective(v,x,X,3,True);eig=np.linalg.eigvalsh(H);D=X.shape[1];baseline=K.objective(np.r_[np.zeros(D),-.7,0.,0.,0.],x,X,3)
 if not rec["passed"]or not rec["optimizer_success"]or not rec["interior"]or max(abs(g))/len(x)>1e-5 or eig[0]<=0 or eig[-1]/eig[0]>1e8 or rec["stability"]>.001 or ll<baseline-32*np.finfo(float).eps*max(1,abs(baseline))or np.max(abs(H@V-np.eye(len(v))))>1e-8:raise ValueError("İç nokta/durağanlık/pozitif ortak bilgi/kararlılık kapısı geçmedi.")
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
 eta=X@v[:D];mu=v[-2];sigma=np.exp(v[-1]/2);masks=np.isfinite(x)@(2**np.arange(x.shape[1]));unique=sorted(set(masks.tolist()));steps=eta[:,None]+tau[None,:]-mu
 fine=rsm_total_grid(steps,sigma,unique,481);coarse=rsm_total_grid(steps,sigma,unique,241);wr={m:warm(eta,tau,m)for m in unique}
 allids=list(pd.unique(df[person].astype(str)));lookup={p:i for i,p in enumerate(persons)};people=[]
 for n,p in enumerate(allids):
  row={"Birey":"Kişi_%04d"%(n+1),"Gözlenen puanlama":0,"Ham toplam":np.nan,"EAP":np.nan,"Sonsal SS":np.nan,"WLE":np.nan,"WLE SS (beklenen bilgi)":np.nan,"Durum":"Yanıt yok; puan bastırıldı"}
  if p in lookup:
   i=lookup[p];m=int(masks[i]);total=int(np.nansum(x[i]));stable=max(abs(fine[m]["theta"][total]-coarse[m]["theta"][total]),abs(fine[m]["SD"][total]-coarse[m]["SD"][total]))<=1e-6
   row.update({"Gözlenen puanlama":int(np.isfinite(x[i]).sum()),"Ham toplam":total,"WLE":wr[m]["theta"][total],"WLE SS (beklenen bilgi)":wr[m]["SE"][total],"Durum":"Maddelere koşullu; GA yok"if stable else"EAP integrasyon kapısı geçmedi"})
   if stable:row.update(EAP=fine[m]["theta"][total]+mu,**{"Sonsal SS":fine[m]["SD"][total]})
  people.append(row)
 t=np.linspace(-4,4,41);pr=softmax((t[:,None,None]-eta[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)],axis=2)
 curves=pd.DataFrame([dict(Bağlam=" | ".join(str(f)+"="+str(a)for f,a in zip(fields,c)),theta=z,**{"P"+str(k):pr[q,j,k]for k in range(4)})for j,c in enumerate(contexts)for q,z in enumerate(t)])
 metadata={"Model":"Normal MML RSM","Yüzey sayısı":len(fields)+1,"N (yanıtlı)":len(persons),"Puanlama sayısı":len(d),"Eksik puan":report["missing_scores_excluded"],"LogLik":ll,"AIC":-2*ll+2*len(v),"BIC (birey N)":-2*ll+np.log(len(persons))*len(v),"Yakınsama":True,"İterasyon":int(rec["iterations"]),"Bilimsel durum":"LIMITED / sınırlı sayısal kanıt","GA/p":"WITHHELD"}
 return dict(metadata=metadata,tables={"Model özeti":pd.DataFrame([metadata]),"Yüzey ve eşik ölçüleri":measures,"Tam ortak ölçü kovaryansı":pd.DataFrame(C,index=labels,columns=labels).rename_axis("Parametre").reset_index(),"Ortak serbest kovaryans":pd.DataFrame(V).rename_axis("Koordinat").reset_index(),"Bireyler":pd.DataFrame(people),"Kategori olasılıkları":curves},warnings=list(WARNINGS),technical=dict(score_per_person=float(max(abs(g))/len(x)),condition=float(eig[-1]/eig[0]),stability=rec["stability"],Schur_gap=schur_gap,fit_calls=1,free_center=v.tolist(),fingerprint=fingerprint()))
