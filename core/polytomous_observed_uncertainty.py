"""Numerical observed-item uncertainty, separate from unchanged P4-C1 interval gates.

The independent reference covers four frozen N300/J8/C4 centers only. Same-profile
runtime results have LIMITED evidence; never call this population CI certification.
No likelihood, estimator, prior, covariance algorithm or point estimate is changed.
"""
import json
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PROOF=ROOT/"validation/global_output_batch3/ITEM_COVARIANCE_EVIDENCE.json"
SETTINGS=dict(max_iter=5000,tol=1e-8,n_quadpts=61)
STATUS="LIMITED EVIDENCE — observed-information numerical reference at frozen N300/J8/C4 centers; CI not certified"
def _matrix(outcome,item_names):
 try:
  name=outcome.model;fit=outcome.fit;model=fit.model
  if name not in("GRM","PCM","GPCM","NRM")or version("mirt")!="1.2.0":return None
  if(outcome.n_persons,outcome.n_items,outcome.n_categories)!=(300,8,4):return None
  if outcome.estimation!="ML"or dict(outcome.solver_settings)!=SETTINGS:return None
  if not fit.converged or model.n_factors!=1 or fit.se_method!="oakes":return None
  proof=json.loads(PROOF.read_text());ref=proof["models"][name]
  if not ref["passed"]or not all(ref["gates"].values())or proof["item_calibrations"]!=0 or proof["Monte_Carlo"]!=0:return None
  if ref["score_per_person"]>1e-5 or ref["standardized_covariance_max"]>1e-3:return None
  blocks=model.parameters;se=fit.standard_errors or {};labels=[];signs=[];errors=[]
  flipped=name=="NRM"and np.asarray(blocks["slopes"])[0,-1]<0
  for field,value in blocks.items():
   ar=np.asarray(value,float);ss=np.asarray(se.get(field,np.full(ar.shape,np.nan)),float)
   if not np.isfinite(ar).all()or ss.shape!=ar.shape:return None
   if field=="discrimination":
    if name=="PCM":
     if not np.all(ar==1):return None
     continue
    if np.any(ar<=.1+1e-4)or np.any(ar>=5-1e-4):return None
   if field in("steps","thresholds")and np.any(abs(ar)>=6-1e-4):return None
   if name=="NRM"and(field not in("slopes","intercepts")or np.max(abs(ar[:,0]))!=0):return None
   it=ar.reshape(len(item_names),-1);err=ss.reshape(it.shape)
   for j in range(len(item_names)):
    for k in range(1 if name=="NRM"else 0,it.shape[1]):
     labels.append(f"{field}[{item_names[j]},{k}]");errors.append(err[j,k])
     signs.append(-1. if flipped and field=="slopes"else 1.)
  value=fit.vcov()if callable(fit.vcov)else fit.vcov;C=np.asarray(value,float)
  if C.shape!=(len(labels),len(labels))or not np.isfinite(C).all():return None
  if not np.isfinite(errors).all()or np.any(np.asarray(errors)<=0):return None
  if not np.allclose(np.diag(C),np.asarray(errors)**2,rtol=1e-8,atol=1e-12):return None
  C=(C+C.T)/2;e=np.linalg.eigvalsh(C)
  if e[0]<=0 or e[-1]/e[0]>1e8:return None
  S=np.asarray(signs);return C*S[:,None]*S[None,:],labels
 except (AttributeError,KeyError,ValueError,TypeError,OSError,ImportError,np.linalg.LinAlgError):
  return None
def eligible(outcome,item_names):
 return _matrix(outcome,item_names)is not None
def covariance_table(outcome,item_names):
 result=_matrix(outcome,item_names)
 if result is None:return None
 C,labels=result
 table=pd.DataFrame(C,columns=labels);table.insert(0,"Parametre",labels)
 return table

# New response-aware entry point. Keep the original two-argument Batch3
# adapter and its frozen evidence available for exact historical replays.
REFERENCE=ROOT/"validation/poly_recovery/routes.json"
REFERENCE_SHA="507d59ada471cc21a427581ed9533668690114b30ad5f40139a9d1cb5f162467"

NOTES={
 "MODEL":"Bu model veya kestirim yöntemi için sayısal doğrulama yok.",
 "DATA":"Yanıtlar, eksik gözlemler veya madde sırası kestirimle uyuşmuyor.",
 "CONVERGENCE":"Madde kestirimi yakınsamadı.",
 "PRECISION":"Madde SH için 61 düğüm, 1e-8 tolerans ve 1000 veya 5000 yineleme sınırı gerekir.",
 "IDENTIFICATION":"Serbest parametreler veya gizil ölçek doğrulanan modelle uyuşmuyor.",
 "CATEGORY":"Her maddede tanımlı her kategoriden en az bir geçerli yanıt gerekir.",
 "WALL":"Bir madde parametresi sayısal sınırda veya sınıra çok yakın.",
 "ORDER":"Eşikler sıralı veya yeterince ayrık değil.",
 "LIKELIHOOD":"Gözlenen yanıtlardan hesaplanan olabilirlik kestirimle uyuşmuyor.",
 "STATIONARITY":"Yakınsama bildirilse de madde olabilirliğinin türevi yeterince küçük değil.",
 "INFORMATION":"Gözlenen bilgi matrisi sonlu ve pozitif tanımlı değil.",
 "CONDITION":"Bilgi matrisi güvenilir biçimde terslenemiyor.",
 "STABILITY":"Analitik ve sayısal bilgi matrisleri uyuşmuyor.",
 "PROBABILITY":"Kategori olasılıkları kestirimle uyuşmuyor.",
 "OAKES":"Tam Oakes kovaryansı eksik veya analitik bilgiyle uyuşmuyor.",
 "REFERENCE":"Bu model ve veri koşulu için bağımsız sayısal doğrulama eksik.",
 "CI_SCOPE":"Madde SH gözlenen bilgiye dayanır. Bu koşulda güven aralığı için kapsama kanıtı yok.",
}


def digest():
    import hashlib
    try:
        return hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    except OSError:
        return "missing"


def supported(model,partial,person=False):
    import hashlib
    try:
        raw=REFERENCE.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=REFERENCE_SHA:
            return False
        key=model+("_partial" if partial else "_complete")
        return json.loads(raw)[key]["EAP" if person else "item"] is True
    except (KeyError,ValueError,OSError,TypeError):
        return False


def review(outcome,responses,item_names):
    """Report only the original P4-C1 intervals or audited local item SEs."""
    from core.polytomous_inference import parameter_table
    from core.polytomous_information import physical,layout,Refusal,require
    old,reason=parameter_table(outcome,item_names)
    if old is None:
        return dict(table=None,covariance=None,reason=reason,code="CONVERGENCE")
    partial=np.isnan(responses).any()
    if not partial and old["%95 GA alt"].notna().any():
        return dict(table=old,covariance=None,reason=None,code="P4")
    names=list(map(str,item_names))
    try:
        require(len(names)==outcome.n_items==len(set(names)),"DATA")
        result=physical(outcome,responses)
        require(supported(outcome.model,partial),"REFERENCE")
    except (ValueError,TypeError,AttributeError,IndexError,KeyError,ArithmeticError,np.linalg.LinAlgError) as error:
        code=str(error) if isinstance(error,Refusal) else "DATA"
        old["SH"]=np.nan
        old["Bilimsel durum (SH)"]="NOT CERTIFIED"
        old["Sınırlılık"]=NOTES[code]
        old["Tanı kodu"]=code
        return dict(table=old,covariance=None,reason=NOTES[code],code=code)
    return _present(outcome,names,old,result)


def _present(outcome,names,old,result):
    from core.polytomous_information import layout
    # The public table groups parameters by field. The derivative kernel
    # groups coordinates by item. Orient NRM and its full covariance together.
    fields=layout(outcome.model,outcome.n_categories)
    order={(name,field,k):i*len(fields)+q for i,name in enumerate(names)
           for q,(field,k) in enumerate(fields)}
    keys=list(old[["Madde","Parametre","İndeks"]].itertuples(index=False,name=None))
    permutation=[order[key] for key in keys]
    signs=np.ones(len(keys))
    if outcome.model=="NRM" and outcome.fit.model.parameters["slopes"][0,-1]<0:
        signs[old.Parametre=="slopes"]=-1
    C=result["covariance"][np.ix_(permutation,permutation)]*np.outer(signs,signs)
    labels=[f"{field}[{name},{k}]" for name,field,k in keys]
    cov=pd.DataFrame(C,columns=labels)
    cov.insert(0,"Parametre",labels)
    old["SH"]=np.sqrt(C.diagonal())
    old["SH yöntemi"]="ML · Louis"
    old["Bilimsel durum (SH)"]="Sınırlı sayısal kanıt"
    old["Sınırlılık"]=NOTES["CI_SCOPE"]
    old["Tanı kodu"]="CI_SCOPE"
    return dict(table=old,covariance=cov,reason=None,code="CI_SCOPE",
                diagnostics={k:float(result[k]) for k in ("LL","score","condition","stability")})
