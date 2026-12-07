"""Proof-gated conditional residual ZSTD; no calibration and no normal-inference claim."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from core.mfrm_residual_standardization import statistics
ROOT=Path(__file__).resolve().parents[1]
PROOF="validation/global_output_closure/MASTER_THIRD_ZSTD_EVIDENCE.json"
PROTOCOL="validation/global_output_closure/MASTER_THIRD_ZSTD_PROTOCOL.json"
TABLE="Koşullu standartlaştırılmış artık uyumu"
NOTE="ZSTD, verilen EAP ölçülerine koşullu artık dönüşümüdür. Kestirilmiş ölçüler ve tekrarlı puanlamalar için standart normal dağılım, p-değeri veya kapsama doğrulanmadı."
def _blob(path):
 b=path.read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),ROOT/"core/mfrm_residual_standardization.py",ROOT/PROOF,ROOT/PROTOCOL))
def _proof():
 p=json.loads((ROOT/PROOF).read_text())
 if p.get("passed")is not True or not p.get("gates")or not all(p["gates"].values())or p.get("max_absolute_difference",float("inf"))>1e-8:raise ValueError("ZSTD bağımsız R kapısı geçmedi.")
 if _blob(ROOT/"core/mfrm_residual_standardization.py")!=p.get("kernel_git_blob_sha1"):raise ValueError("ZSTD çekirdeği doğrulanmış kaynakla eşleşmedi.")
 return p
def conditional_table(data,parameters,theta,facets=("rater",)):
 _proof()
 from core.mfrm import _eta
 facets=tuple(facets)
 if facets!=("rater",):raise ValueError("ZSTD sayısal kapsamı üç-yüzeyli toplamsal C4 modelle sınırlıdır.")
 d=data.copy()
 required=["person","item",*facets,"score"]
 if any(c not in d for c in required)or len(d)==0:raise ValueError("Gözlenen puanlama tablosu yok.")
 if len(parameters.get("tau",[]))!=3 or any(not isinstance(parameters.get(f),dict)for f in("item",*facets)):raise ValueError("C4 yüzey parametreleri gerekli.")
 if not isinstance(theta,pd.Series)or not theta.index.is_unique:raise ValueError("Birey ölçüsü kimlikleri tekil olmalı.")
 th=d.person.map(theta).to_numpy(float);eta=_eta(d,parameters,facets)
 if not np.isfinite(th).all()or not np.isfinite(eta).all():raise ValueError("Gözlenen puanlamalar için sonlu EAP ölçüsü gerekli.")
 rows=[]
 for f in("item",*facets):
  for level,indices in d.groupby(f,sort=True).indices.items():
   z=statistics((th+eta)[indices],d.score.to_numpy(float)[indices],parameters["tau"])
   rows.append({"Yüzey":"Madde"if f=="item"else"Puanlayıcı","Düzey":str(level),
    "Infit ZSTD":z["infit_ZSTD"],"Outfit ZSTD":z["outfit_ZSTD"],"N":z["n"],
    "Sayısal durum":"LIMITED / verilen EAP ölçülerine koşullu"})
 return pd.DataFrame(rows)
def tam_inputs(result,data,person,item,rater,score):
 from core.mfrm import prepare
 d,report=prepare(data,person,item,rater,score)
 order=list(pd.unique(d.person));people=result["persons"]
 if len(order)!=len(people)or "EAP"not in people:raise ValueError("EAP ölçüleri gözlenen birey sırasıyla eşleşmedi.")
 if result.get("show_ids"):
  if list(map(str,people.index))!=order:raise ValueError("EAP birey kimlikleri eşleşmedi.")
 else:
  expected=["Kişi_%04d"%(i+1)for i in range(len(order))]
  if list(people.index)!=expected:raise ValueError("EAP takma ad sırası eşleşmedi.")
  mapping=dict(zip(order,expected));d=d.copy();d["person"]=d.person.map(mapping);order=expected
 theta=pd.Series(people.EAP.to_numpy(float),index=order)
 return d,result["params"],theta
def enrich_native(result,data,person,item,rater,score,extra=()):
 out=dict(result);out["tables"]=dict(result["tables"]);out["warnings"]=list(result["warnings"])
 if extra:return out
 try:
  from core.mfrm_native_gh import prepare_matrix
  from core.mfrm_native_gh_kernel import contrast
  d,report,fields,levels,persons,contexts,X,x=prepare_matrix(data,person,item,rater,score,extra)
  v=np.asarray(result["technical"]["free_center"],float);D=X.shape[1];parameters={};offset=0
  for field,values in zip(fields,levels):
   estimates=contrast(len(values))@v[offset:offset+len(values)-1];offset+=len(values)-1
   parameters[field]=dict(zip(values,estimates))
  parameters["tau"]=np.r_[v[D:D+2],-v[D:D+2].sum()]
  allids=list(pd.unique(data[person].astype(str)));people=result["tables"]["Bireyler"]
  expected=["Kişi_%04d"%(i+1)for i in range(len(allids))]
  if list(people.Birey)!=expected:raise ValueError("Koşullu ölçü sırası eşleşmedi.")
  theta=pd.Series(people.EAP.to_numpy(float),index=allids)
  out["tables"][TABLE]=conditional_table(d,parameters,theta)
  out["warnings"].append(NOTE)
  out["technical"]=dict(result["technical"],conditional_ZSTD_fingerprint=fingerprint())
 except (ValueError,KeyError,TypeError,OSError):
  out["warnings"].append("Koşullu ZSTD, geçerli ölçü/bağımsız kanıt kapsamı sağlanmadığı için raporlanmadı.")
 return out
