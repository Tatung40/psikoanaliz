"""R-checked conditional polytomous person scores; no item estimation."""
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from core.irt_binary_methods import modal_diagnostics,_objective
from core.irt_nominal_modes import BOUNDS, WALL
SCORING_VERSION="polytomous-person-3-wall-signs"
ROOT=Path(__file__).resolve().parents[1]
EVIDENCE={"EVIDENCE.json":"eeee956b1e60f967b69d2f47e446c95261de5191","EAPSUM_EVIDENCE.json":"9e2319aa48335799b2f30d0c067b58be943c5756"}
MODELS=("GRM","PCM","GPCM","NRM")

@lru_cache(maxsize=1)
def _proof():
    reports={}
    for name,digest in EVIDENCE.items():
        try:
            raw=(ROOT/"validation/global_output_closure"/name).read_bytes()
            if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=digest:continue
            reports[name]=json.loads(raw)["report"]
        except (OSError,ValueError,KeyError,TypeError):continue
    return reports

def supported_methods(model):
    methods=["EAP"]
    if model not in MODELS or version("mirt")!="1.2.0":return methods
    reports=_proof();records=reports.get("EVIDENCE.json",{}).get("models",{}).get(model,{})
    for api,label in (("MAP","MAP"),("ML","MLE"),("WLE","WLE")):
        if records.get(api,{}).get("passed") is True:methods.append(label)
    if reports.get("EAPSUM_EVIDENCE.json",{}).get("models",{}).get(model,{}).get("passed") is True:methods.append("EAPsum")
    return methods

def _information(model,x,t):
    """Expected information of the observed items; the library drops categories with probability <= 1e-10 (core.irt_exact_information)."""
    from core.irt_exact_information import information
    info=np.zeros(len(t))
    for j,column in enumerate(information(model,model.model_name,t).T):info+=column*np.isfinite(x[:,j])
    return info

def _refine_gpcm(model,x,t,se):
    """Three descent Newton steps at most, only after the unchanged KKT gate fails."""
    score=modal_diagnostics(model,x,np.where(np.isfinite(t),t,0.),"MAP")["projected_score"]
    for n in np.flatnonzero(np.isfinite(t)&np.isfinite(score)&(abs(score)>1e-5)):
        value=-float(_objective(model,x[n:n+1],t[n:n+1],"MAP")[0])
        for _ in range(3):
            g=-float(modal_diagnostics(model,x[n:n+1],t[n:n+1],"MAP")["score"][0])
            h=1+float(_information(model,x[n:n+1],t[n:n+1])[0])
            if not np.isfinite(h) or h<=0 or abs(g)<=1e-8:break
            point=float(np.clip(t[n]-g/h,-6.,6.))
            candidate=-float(_objective(model,x[n:n+1],np.array([point]),"MAP")[0])
            if not np.isfinite(candidate) or candidate>value+32*np.finfo(float).eps*max(1,abs(value)):break
            t[n]=point;value=candidate
        h=1+float(_information(model,x[n:n+1],t[n:n+1])[0])
        if np.isfinite(h) and h>0:se[n]=1/np.sqrt(h)
    return t,se

def person_scores(outcome,responses,*,method="EAP",identifiers=None,noninformative_mask_declared=False):
    """Incomplete rows get EAPsum only if the caller declares the mask fixed and noninformative."""
    if method=="EAP":
        from core.irt_binary_persons import binary_person_abilities
        return binary_person_abilities(outcome,responses,identifiers)
    if method not in supported_methods(outcome.model):
        raise ValueError("Bu model/yöntem için bağımsız sayısal doğrulama yok.")
    fit=outcome.fit;obj=fit.model
    if not fit.converged or obj.n_factors!=1 or obj.model_name!=outcome.model:
        raise ValueError("Yakınsamış, tek boyutlu ve eşleşen model gerekli.")
    for name,target in (("latent_mean",[0.]),("latent_covariance",[[1.]])):
        value=getattr(fit,name,None)
        if value is not None and not np.array_equal(np.asarray(value,float),target):
            raise ValueError("Bu puanlama yolu yalnız N(0,1) ölçeğinde doğrulandı.")
    x=np.asarray(responses,float)
    if x.ndim!=2 or not len(x) or x.shape[1]!=outcome.n_items or np.isinf(x).any():
        raise ValueError("Yanıt matrisi ve madde sırası uyuşmuyor.")
    cats=np.asarray(obj._n_categories)
    if (np.isfinite(x)&((x<0)|(x>=cats[None,:])|(x!=np.floor(x)))).any():
        raise ValueError("Yanıtlar geçerli kategori kodları veya NaN olmalıdır.")
    ids=pd.Series(list(identifiers) if identifiers is not None else np.arange(1,len(x)+1))
    if len(ids)!=len(x) or ids.isna().any() or ids.duplicated().any():
        raise ValueError("Birey kimlikleri benzersiz ve satırlarla eşleşmelidir.")
    if method=="EAPsum" and np.isnan(x).any() and noninformative_mask_declared is not True:
        raise ValueError("EAPsum için eksiksiz yanıt gerekir; farklı yöntem ikame edilmez.")
    count=np.isfinite(x).sum(1);rows=np.flatnonzero(count>0)
    theta=np.full(len(x),np.nan);uncertainty=theta.copy();residual=theta.copy()
    status=np.full(len(x),"Yanıt yok; puan bastırıldı",object)
    if len(rows):
        import mirt
        xx=x[rows];api="ML" if method=="MLE" else method
        kwargs={"n_quadpts":241} if method=="EAPsum" else {"bounds":(-6.,6.)}
        whole=np.isfinite(xx).all(1) if method=="EAPsum" else np.ones(len(rows),bool)
        def native(level,**options):
            t,se=np.full((2,len(rows)),np.nan);kept=[]
            if whole.any():
                z=mirt.fscores(fit,xx[whole],method=api,person_ids=ids.iloc[rows[whole]].tolist(),**options)
                t[whole]=np.asarray(z.theta,float).ravel();se[whole]=np.asarray(z.standard_error,float).ravel();kept=list(z.person_ids)
            if not whole.all():
                from core.irt_masked_total import score_rows,STEPS
                t[~whole],se[~whole]=score_rows(obj,outcome.model,xx[~whole],STEPS[level])
            return t,se,kept
        t,se,kept=native(0,**kwargs)
        if t.shape!=(len(rows),) or se.shape!=t.shape or kept!=ids.iloc[rows[whole]].tolist():
            raise ValueError("Birey puanlama kimlik/satır sözleşmesi bozuldu.")
        good=np.isfinite(t);reason=np.full(len(rows),"Sonlu kestirim doğrulanamadı",object)
        if method=="EAPsum":
            ft,fse,_=native(1,n_quadpts=481)
            delta=np.maximum(abs(t-ft),abs(se-fse))
            good&=delta<=1e-6;reason[delta>1e-6]="Posterior integrasyon denetimi geçmedi"
        else:
            if outcome.model=="GPCM" and method=="MAP":t,se=_refine_gpcm(obj,xx,t,se)
            audit=modal_diagnostics(obj,xx,np.where(np.isfinite(t),t,0.),api)
            residual[rows]=audit["projected_score"]
            stationary=np.isfinite(audit["projected_score"])&(abs(audit["projected_score"])<=1e-5)&(audit["derivative_step_difference"]<=1e-6)
            good&=stationary;reason[~stationary]="Durağanlık denetimi geçmedi"
            boundary=abs(t)>=BOUNDS[1]-WALL;good&=~boundary;reason[boundary]="Arama sınırında; puan bastırıldı"
            if method in ("MLE","WLE"):
                info=_information(obj,xx,np.where(np.isfinite(t),t,0.))
                with np.errstate(divide="ignore",invalid="ignore"):se=1/np.sqrt(info)
                good&=np.isfinite(info)&(info>0)
            if method=="MLE" and outcome.model!="NRM":
                total=np.nansum(xx,1);maximum=np.sum(np.where(np.isfinite(xx),cats-1,0),axis=1)
                extreme=(total==0)|(total==maximum);good&=~extreme;reason[extreme]="Uç ordinal örüntü: sonlu MLE yok"
        exact={}
        if method!="EAPsum":
            from core.irt_person_modes import without_floor
            exact=without_floor(outcome,xx,t,method)      # the library floors category probabilities at 1e-10
            for i,q in exact.items():
                good[i]=(q["status"] in ("finite","certified","highest")
                         and BOUNDS[0]+WALL < q["theta"] < BOUNDS[1]-WALL
                         and np.isfinite(q["score"]) and abs(q["score"])<=1e-5)
                if good[i]:t[i],se[i],residual[rows[i]]=q["theta"],q["SE"],q["score"]
                elif not reason[i].startswith("Uç"):reason[i]="Kesin olabilirlikte arama sınırları içinde doğrulanmış çözüm yok; puan bastırıldı"
        valid_se=np.isfinite(se)&(se>0)
        theta[rows[good]]=t[good];uncertainty[rows[good&valid_se]]=se[good&valid_se]
        done=np.where(whole,"Hesaplandı; maddelere koşullu","Hesaplandı; gözlenen form toplamına koşullu")
        done=done.astype(object)
        done[list(exact)]="Hesaplandı; maddelere koşullu (olasılık tabanı olmadan)"
        status[rows]=np.where(good,np.where(valid_se,done,"Puan hesaplandı; belirsizlik doğrulanamadı"),reason)
    terms={"MAP":"Ters log-posterior eğriliği; posterior SS/örnekleme SH değil",
           "MLE":"Gözlenen maddelerin beklenen Fisher bilgisine koşullu SH",
           "WLE":"Gözlenen maddelerin beklenen Fisher bilgisine koşullu SH; ağırlıklı eğrilik değil",
           "EAPsum":"Toplam puana koşullu posterior SS; örnekleme SH değil"}
    result=pd.DataFrame({"Birey":ids,"Gözlenen madde":count,"Yetenek (θ)":theta,"SH (θ)":uncertainty,
        "Yöntem":method,"Model":outcome.model,"Belirsizlik türü":terms[method],"Durum":status,"KKT artık":residual})
    if outcome.model!="NRM":result.insert(1,"Ham puan",np.where(count>0,np.nansum(x,1),np.nan))
    return result

def b14_person_scores(result,*,method="EAP",identifiers=None):
    if method=="EAP":
        from core.irt_b14_persons_info import person_scores as original
        return original(result)
    from types import SimpleNamespace
    return person_scores(SimpleNamespace(model=result["model"],fit=result["result"],n_items=result["k"]),
                         result["coded"].to_numpy(),method=method,identifiers=identifiers)
