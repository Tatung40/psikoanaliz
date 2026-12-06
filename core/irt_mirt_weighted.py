"""Source-locked determinant WLE at independently referenced item points; no fitting."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/global_output_closure/MASTER_M255_ITEM_POINT.json","validation/global_output_closure/MASTER_WLE_EVIDENCE.json","validation/global_output_batch2/mirt_wle_kernel.py","validation/global_output_closure/MASTER_EFA_ITEM_POINT.json","validation/global_output_closure/MASTER_CANONICAL_ROOT_EVIDENCE.json","validation/global_output_closure/MASTER_SECOND_WLE_SOURCE_GUARDS.json")
def fingerprint():
 return tuple(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()for p in(str(Path(__file__).relative_to(ROOT)),*ASSETS))
def _point(profile):
 if profile not in("M255","EFA"):raise ValueError("Kayıtlı WLE katsayı profili bulunamadı.")
 return json.loads((ROOT/ASSETS[0 if profile=="M255"else 3]).read_text())
def archived_point(item_parameters=None,profile="M255"):
 """Restore actual archived item fit, never a calibration or substituted reference."""
 from mirt.results.fit_result import FitResult
 point=_point(profile)["fit"]
 if item_parameters is not None and(set(item_parameters)!=set(point["parameters"])or any(np.shape(item_parameters[k])!=np.shape(v)or not np.array_equal(np.asarray(item_parameters[k]),np.asarray(v))for k,v in point["parameters"].items())):
  raise ValueError("Arşiv madde katsayıları değişmiş; kayıtlı merkez yüklenmedi.")
 return FitResult.from_dict(point)
def _case_passed(case):
 if case=="M255_native_complete":p=json.loads((ROOT/ASSETS[1]).read_text())["report"]["cases"][case]
 else:p=json.loads((ROOT/ASSETS[4]).read_text())["report"]["cases"].get(case,{})
 return bool(p.get("passed")and p.get("gates")and all(p["gates"].values())and p.get("rows")==32 and p.get("refusals")==0)
def _registered(fit):
 from importlib.metadata import version
 try:anchor=json.loads((ROOT/ASSETS[5]).read_text())
 except (OSError,ValueError)as exc:raise ValueError("WLE doğrulanmış kaynak kaydı yok; puan bastırıldı.")from exc
 if hashlib.sha256((ROOT/ASSETS[2]).read_bytes()).hexdigest()!=anchor["validated_kernel_sha256"]:raise ValueError("WLE sayısal çekirdeği bağımsız R kanıtındaki kaynakla uyuşmuyor.")
 if version("mirt")!="1.2.0"or not fit.converged or fit.model.n_factors!=2:raise ValueError("Bu çok boyutlu WLE profili bağımsız R kapılarını geçmedi.")
 for profile in("M255","EFA"):
  point=_point(profile);ref=point["fit"];actual=fit.model.parameters
  if fit.model.n_items!=len(ref["parameters"]["discrimination"]):continue
  if any(k not in actual or np.shape(actual[k])!=np.shape(v)or not np.allclose(actual[k],v,atol=1e-12,rtol=0)for k,v in ref["parameters"].items()):continue
  S=getattr(fit,"latent_covariance",None)
  expected=ref.get("latent_covariance")
  if profile=="EFA"and expected is None:
   expected=point["coordinate_metadata"]["latent_covariance"]
   if S is None:S=np.eye(2) # archived Native intrinsic fixed unit covariance; independent R coordinates verified
  if S is None or expected is None or not np.allclose(S,expected,rtol=0,atol=1e-12):raise ValueError("WLE koordinat sistemi doğrulanan örtük ölçekle uyuşmuyor.")
  mean=getattr(fit,"latent_mean",None)
  if mean is not None and not np.array_equal(np.asarray(mean),np.zeros(2)):raise ValueError("WLE koordinat ortalaması doğrulanmadı.")
  return profile
 raise ValueError("WLE kanıtı farklı madde katsayılarına taşınamaz.")
def person_scores(fit,responses,identifiers=None):
 from validation.global_output_batch2.mirt_wle_kernel import estimate
 profile=_registered(fit);J=fit.model.n_items
 x=np.asarray(responses,float);ids=list(identifiers)if identifiers is not None else list(range(1,len(x)+1))
 if x.ndim!=2 or x.shape[1]!=J or len(ids)!=len(x)or pd.Series(ids).isna().any()or pd.Series(ids).duplicated().any()or np.isinf(x).any()or not np.isin(x[np.isfinite(x)],range(5)).all():raise ValueError("WLE yanıt/kimlik/kategori sözleşmesi geçersiz.")
 actual=fit.model.parameters;a=np.asarray(actual["discrimination"]);b=np.asarray(actual["steps"]);cache={};rows=[];covs=[]
 partial=np.ones(J,bool);partial[[0,5]if profile=="M255"else[0,1,2]]=False
 for ident,y in zip(ids,x):
  observed=np.isfinite(y);n=int(observed.sum());t=np.full(2,np.nan);C=np.full((2,2),np.nan);kkt=np.nan;reason="Yanıt yok; puan bastırıldı"
  case=profile+"_native_complete"if n==J else profile+"_native_partial"if np.array_equal(observed,partial)else None
  if case is not None and _case_passed(case):
   key=tuple(np.where(observed,y,-1).astype(int))
   if key not in cache:cache[key]=estimate(y,a,b)
   z=cache[key];candidate=np.asarray(z["theta"],float);g=np.asarray(z.get("gradient",[]),float)
   kkt=float(np.max(abs(g)))if g.shape==(2,)and np.isfinite(g).all()else np.inf
   original_gate=bool(candidate.shape==(2,)and np.isfinite(candidate).all()and np.max(abs(candidate))<6-1e-4 and kkt<=1e-5)
   if z["valid"]and original_gate:t=candidate;C=np.asarray(z["covariance"]);reason="Hesaplandı; sabit maddelere koşullu"
   else:reason="WLE yakınsama/KKT/bilgi kapısı geçmedi; puan bastırıldı"
  elif n:reason="Bu katsayı/eksik yanıt maskesi doğrulanmadı; puan bastırıldı"
  rows.append(dict(ID=ident,F1=t[0],F2=t[1],**{"Ağırlıklı eğrilik SS F1":np.sqrt(C[0,0]),"Ağırlıklı eğrilik SS F2":np.sqrt(C[1,1]),"Gözlenen madde":n,"KKT":kkt,"Yöntem":"WLE","Durum":reason}))
  covs.append(dict(ID=ident,Cov11=C[0,0],Cov12=C[0,1],Cov21=C[1,0],Cov22=C[1,1]))
 return dict(tables={"WLE":pd.DataFrame(rows),"WLEWeightedCovariance":pd.DataFrame(covs)},metadata={"WLE_status":"AVAILABLE WITH LIMITED EVIDENCE / fixed "+profile+" Native item point","WLE_definition":"log L + .5 log det(full expected information of observed items)","WLE_uncertainty":"Ağırlıklı amaç eğriliğinin ters matrisi; beklenen Fisher SH/örnekleme kovaryansı/GA değildir.","WLE_registered_profile":profile,"WLE_item_fit_calls":0,"WLE_person_optimizer_calls":len(cache),"WLE_inferential_status":"WITHHELD"})
