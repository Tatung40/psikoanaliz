"""Fixed-point determinant WLE; weighted curvature covariance, no item fitting."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/global_output_closure/MASTER_M255_ITEM_POINT.json","validation/global_output_closure/MASTER_WLE_EVIDENCE.json","validation/global_output_batch2/mirt_wle_kernel.py")
def fingerprint():
 return tuple(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()for p in (str(Path(__file__).relative_to(ROOT)),*ASSETS))
def archived_point(item_parameters=None):
 from mirt.results.fit_result import FitResult
 point=json.loads((ROOT/ASSETS[0]).read_text())["fit"]
 if item_parameters is not None and (set(item_parameters)!=set(point["parameters"])or any(np.shape(item_parameters[k])!=np.shape(v)or not np.array_equal(np.asarray(item_parameters[k]),np.asarray(v))for k,v in point["parameters"].items())):
  raise ValueError("Arşiv madde katsayıları değişmiş; kayıtlı merkez yüklenmedi.")
 return FitResult.from_dict(point)
def person_scores(fit,responses,identifiers=None):
 from importlib.metadata import version
 from validation.global_output_batch2.mirt_wle_kernel import estimate
 proof=json.loads((ROOT/ASSETS[1]).read_text())["report"]["cases"]["M255_native_complete"]
 point=json.loads((ROOT/ASSETS[0]).read_text())["fit"]
 if version("mirt")!="1.2.0"or not proof["passed"]or not all(proof["gates"].values())or not fit.converged or fit.model.n_factors!=2 or fit.model.n_items!=10:
  raise ValueError("Bu çok boyutlu WLE profili bağımsız R kapılarını geçmedi.")
 actual=fit.model.parameters
 if any(k not in actual or np.shape(actual[k])!=np.shape(v)or not np.allclose(actual[k],v,atol=1e-12,rtol=0)for k,v in point["parameters"].items()):
  raise ValueError("WLE kanıtı farklı madde katsayılarına taşınamaz.")
 S=getattr(fit,"latent_covariance",None)
 if S is None or not np.allclose(S,point["latent_covariance"],rtol=0,atol=1e-12):
  raise ValueError("WLE koordinat sistemi doğrulanan örtük ölçekle uyuşmuyor.")
 x=np.asarray(responses,float);ids=list(identifiers)if identifiers is not None else list(range(1,len(x)+1))
 if x.ndim!=2 or x.shape[1]!=10 or len(ids)!=len(x)or pd.Series(ids).isna().any()or pd.Series(ids).duplicated().any()or np.isinf(x).any()or not np.isin(x[np.isfinite(x)],range(5)).all():
  raise ValueError("WLE yanıt/kimlik/kategori sözleşmesi geçersiz.")
 a=np.asarray(actual["discrimination"]);b=np.asarray(actual["steps"]);cache={};rows=[];covs=[]
 for ident,y in zip(ids,x):
  n=int(np.isfinite(y).sum());t=np.full(2,np.nan);C=np.full((2,2),np.nan);kkt=np.nan;reason="Yanıt yok; puan bastırıldı"
  if n==10:
   key=tuple(y.astype(int))
   if key not in cache:cache[key]=estimate(y,a,b)
   z=cache[key];kkt=z["KKT"]
   if z["valid"]:t=np.asarray(z["theta"]);C=np.asarray(z["covariance"]);reason="Hesaplandı; sabit maddelere koşullu"
   else:reason="WLE yakınsama/KKT/bilgi kapısı geçmedi; puan bastırıldı"
  elif n:reason="Bu kısmi WLE profili doğrulanmadı; yanıtlar atanmadı"
  rows.append(dict(ID=ident,F1=t[0],F2=t[1],**{"Ağırlıklı eğrilik SS F1":np.sqrt(C[0,0]),"Ağırlıklı eğrilik SS F2":np.sqrt(C[1,1]),"Gözlenen madde":n,"KKT":kkt,"Yöntem":"WLE","Durum":reason}))
  covs.append(dict(ID=ident,Cov11=C[0,0],Cov12=C[0,1],Cov21=C[1,0],Cov22=C[1,1]))
 return dict(tables={"WLE":pd.DataFrame(rows),"WLEWeightedCovariance":pd.DataFrame(covs)},metadata={"WLE_status":"AVAILABLE WITH LIMITED EVIDENCE / fixed M255 Native item point","WLE_definition":"log L + .5 log det(sum observed full item information)","WLE_uncertainty":"Ağırlıklı amaç eğriliğinin ters matrisi; beklenen Fisher SH/örnekleme kovaryansı/GA değildir.","WLE_item_fit_calls":0,"WLE_person_optimizer_calls":len(cache),"WLE_inferential_status":"WITHHELD"})
