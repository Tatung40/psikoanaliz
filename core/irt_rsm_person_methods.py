"""R-checked conditional RSM person methods; no item estimation or default changes."""
from functools import lru_cache
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SCORING_VERSION="rsm-conditional-person-3-qualified-mle-intervals"

@lru_cache(maxsize=1)
def supported_methods():
    try:
        raw=(ROOT/"validation/global_output_batch2/RSM_EVIDENCE.json").read_bytes()
        if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!="3682680b3bc05c7ab80b59007178f8846e0e7e3b":return ()
        proof=json.loads(raw)
        report=proof["report"]
        if version("mirt")!="1.2.0"or proof["provenance"]["run"]!=47098527297 or report["calibrations"]!=0 or report["Monte_Carlo"]!=0:
            return ()
        return tuple(label for api,label in(("MAP","MAP"),("ML","MLE"),("EAPsum","EAPsum"))
                     if report["methods"][api]["passed"]is True and all(report["methods"][api]["checks"].values()))
    except (OSError,ValueError,KeyError,TypeError,PackageNotFoundError):
        return ()

def person_scores(f,*,method="MAP",identifiers=None,conditional_intervals=False,known_items_declared=False,noninformative_mask_declared=False):
    """Score original rows at an existing RSM fit; missingness is never imputed."""
    if method not in supported_methods():
        raise ValueError("Bu RSM birey yöntemi için bağımsız sayısal doğrulama bulunmuyor.")
    if not isinstance(f,dict)or f.get("model",f.get("spec_model"))!="RSM"or not f.get("converged",False):
        raise ValueError("Yakınsamış RSM kestirimi gerekli; madde kestirimi tekrar çalıştırılmaz.")
    sigma=float(f["sd"]);steps=np.asarray(f["steps"],float);C=int(f["C"])
    if C<3 or not np.isfinite(sigma)or sigma<=0 or steps.ndim!=2 or steps.shape[1]!=C-1 or not np.isfinite(steps).all():
        raise ValueError("RSM madde/adım veya örtük ölçek bilgisi geçersiz.")
    observed=np.asarray(f["obs"],bool);coded=np.asarray(f["x"],float)
    if coded.shape!=observed.shape or coded.shape[1]!=len(steps):
        raise ValueError("RSM yanıt maskesi ve madde sırası uyuşmuyor.")
    kept=np.asarray(f.get("kept_rows",np.ones(len(coded),bool)),bool)
    if kept.ndim!=1 or kept.sum()!=len(coded):
        raise ValueError("Katılımcı satır eşleştirmesi geçersiz.")
    x=np.full((len(kept),len(steps)),np.nan);x[kept]=np.where(observed,coded,np.nan)
    values=x[np.isfinite(x)]
    if np.isinf(coded).any()or not np.array_equal(values,np.floor(values))or (values<0).any()or(values>=C).any():
        raise ValueError("RSM yanıtları 0..C−1 tam sayı veya eksik olmalıdır.")
    ids=pd.Series(list(identifiers)if identifiers is not None else np.arange(1,len(x)+1))
    if len(ids)!=len(x)or ids.isna().any()or ids.duplicated().any():
        raise ValueError("Birey kimlikleri eksiksiz, benzersiz ve özgün satır sırasıyla eşleşmelidir.")
    partial_total = method=="EAPsum" and np.isnan(x).any()
    if partial_total:
        from core.irt_observed_total import rsm_total_grid
        proof=json.loads((ROOT/"validation/global_output_closure/MASTER_RSM_EVIDENCE.json").read_text())
        point=json.loads(json.loads((ROOT/"validation/global_output_batch2/RSM_EVIDENCE.json").read_text())["files"]["point.json"])
        archived=steps.shape==(8,3) and abs(sigma-point["sigma"])<=1e-12 and np.allclose(steps,np.asarray(point["delta"])[:,None]+np.asarray(point["tau"])[None,:],rtol=0,atol=1e-12)
        declared_total=noninformative_mask_declared is True and not archived
        if not declared_total and (not proof["report"]["passed"] or not all(proof["report"]["gates"].values()) or steps.shape!=(8,3) or abs(sigma-point["sigma"])>1e-12 or not np.allclose(steps,np.asarray(point["delta"])[:,None]+np.asarray(point["tau"])[None,:],rtol=0,atol=1e-12)):
            raise ValueError("Bu eksik-form EAPsum katsayı/ölçek profili bağımsız R ile doğrulanmadı; yanıtlar atanmaz.")
    import mirt
    from mirt.models import RatingScaleModel
    from core.irt_rsm import to_mirt_parameterization
    delta=np.asarray(f["delta"],float);tau=np.asarray(f["tau"],float)
    if delta.shape!=(len(steps),)or tau.shape!=(C-1,)or not np.allclose(steps,delta[:,None]+tau[None,:],rtol=0,atol=1e-12):
        raise ValueError("RSM ortak adım kısıtı sağlanmıyor.")
    obj=RatingScaleModel(n_items=len(steps),n_categories=C)
    obj.set_parameters(**to_mirt_parameterization(delta,tau));obj._is_fitted=True
    counts=np.isfinite(x).sum(1);rows=np.flatnonzero(counts>0)
    theta=np.full(len(x),np.nan);uncertainty=theta.copy();residual=theta.copy()
    status=np.full(len(x),"Yanıt yok; puan bastırıldı",object)
    if len(rows) and partial_total and declared_total:
        # theta = sigma z: a GPCM with slope sigma and steps/sigma on z ~ N(0,1); the free-sigma scale is restored exactly.
        from core.irt_masked_total import STEPS,rows_by_total
        (t,s),(ft,fs)=(rows_by_total("GPCM",np.full(len(steps),sigma),steps/sigma,np.full(len(steps),C),x[rows],h) for h in STEPS)
        good=np.isfinite(ft)&np.isfinite(fs)&(sigma*np.maximum(abs(t-ft),abs(s-fs))<=1e-6)
        theta[rows]=np.where(good,sigma*ft,np.nan);uncertainty[rows]=np.where(good,sigma*fs,np.nan)
        status[rows]=np.where(good,"Hesaplandı; gözlenen form toplamına koşullu","EAPsum integrasyon denetimi geçmedi; puan bastırıldı")
    elif len(rows) and partial_total:
        masks=np.sum(np.isfinite(x[rows]).astype(np.int64)*(1<<np.arange(x.shape[1])),axis=1)
        totals=np.nansum(x[rows],axis=1).astype(int)
        a=rsm_total_grid(steps,sigma,masks,241);b=rsm_total_grid(steps,sigma,masks,481)
        for row,mask,total in zip(rows,masks,totals):
            v=a[int(mask)];fine=b[int(mask)]
            gap=max(abs(v["theta"][total]-fine["theta"][total]),abs(v["SD"][total]-fine["SD"][total]))
            if gap<=1e-6:
                theta[row]=v["theta"][total];uncertainty[row]=v["SD"][total]
                status[row]="Hesaplandı; gözlenen form toplamına koşullu"
            else:status[row]="EAPsum integrasyon denetimi geçmedi; puan bastırıldı"
    elif len(rows):
        xx=x[rows];api="ML"if method=="MLE"else method
        opts={"n_quadpts":241}if method=="EAPsum"else{"bounds":(-10.,10.)}
        kwargs=dict(prior_mean=np.array([0.]),prior_cov=np.array([[sigma*sigma]]))
        answer=mirt.fscores(obj,xx,method=api,person_ids=ids.iloc[rows].tolist(),**kwargs,**opts)
        t=np.asarray(answer.theta,float).ravel();se=np.asarray(answer.standard_error,float).ravel()
        if t.shape!=(len(rows),)or se.shape!=t.shape or list(answer.person_ids)!=ids.iloc[rows].tolist():
            raise ValueError("RSM birey kestirimi satır/kimlik sözleşmesi bozuldu.")
        good=np.isfinite(t)&np.isfinite(se)&(se>0)
        reason=np.full(len(rows),"Sonlu kestirim/belirsizlik doğrulanamadı",object)
        if method=="EAPsum":
            fine=mirt.fscores(obj,xx,method=api,n_quadpts=481,**kwargs)
            change=np.maximum(abs(t-np.asarray(fine.theta).ravel()),abs(se-np.asarray(fine.standard_error).ravel()))
            good&=change<=1e-6;reason[change>1e-6]="EAPsum integrasyon denetimi geçmedi"
        else:
            from core.irt_rsm import category_log_probs
            def loglik(v):
                lp=category_log_probs(v,steps)
                onehot=(np.arange(C)[None,None,:]==xx[:,:,None])&np.isfinite(xx)[:,:,None]
                return np.einsum("nkc,nkc->n",onehot,lp)
            # Check the actual native mode against the existing stable physical
            # RSM likelihood. A clipped/different objective is refused, not repaired.
            matched=abs(loglik(t)-np.asarray(obj.log_likelihood(xx,t[:,None]),float))<=1e-8
            good&=matched;reason[~matched]="Olabilirlik tutarlılığı denetimi geçmedi; puan bastırıldı"
            def objective(v):
                value=loglik(v)
                return value-.5*v*v/(sigma*sigma)if method=="MAP"else value
            audit=[]
            for h in(1e-4,5e-5):audit.append((objective(t+h)-objective(t-h))/(2*h))
            g=audit[-1];projected=t-np.clip(t+g,-10,10);residual[rows]=projected
            stable=np.isfinite(projected)&(abs(projected)<=1e-5)&(abs(audit[0]-audit[1])<=1e-6)
            good&=stable;reason[~stable]="Durağanlık denetimi geçmedi; puan bastırıldı"
            boundary=abs(t)>=10-1e-4;good&=~boundary;reason[boundary]="Arama sınırında; puan bastırıldı"
            if method=="MLE":
                raw=np.nansum(xx,1);extreme=(raw==0)|(raw==(C-1)*np.isfinite(xx).sum(1))
                good&=~extreme;reason[extreme]="Uç ordinal örüntü: sonlu MLE yok"
        theta[rows[good]]=t[good];uncertainty[rows[good]]=se[good]
        status[rows]=np.where(good,"Hesaplandı; maddelere koşullu",reason)
    terms={"MAP":"Ters log-posterior eğriliği; posterior SS/örnekleme SH değil",
           "MLE":"Gözlenen maddelerin beklenen Fisher bilgisine koşullu SH",
           "EAPsum":"Toplam puana koşullu posterior SS; örnekleme SH değil"}
    table=pd.DataFrame({"Birey":ids,"Ham puan":np.where(counts>0,np.nansum(x,1),np.nan),
        "Gözlenen madde":counts,"Yetenek (θ)":theta,"SH (θ)":uncertainty,"Yöntem":method,
        "Belirsizlik türü":terms[method],"Puanlama sonucu":status,"KKT artık":residual})
    table.attrs["numerical_evidence"]=("Observed-form total under a declared noninformative mask, validation/person_modes; no CI-coverage claim" if partial_total and declared_total else "Observed-form exact convolution, R reference47632717491; LIMITED fixed-point numerical evidence" if partial_total else "RSM fixed free-sigma reference, run47098527297; no CI-coverage claim")
    if conditional_intervals:
        table=_qualified_mle_intervals(f,table,method,known_items_declared)
    return table

def _qualified_mle_intervals(f,table,method,declared):
    """Only the archived known-item RSM point; no item estimation, rescore or simulation."""
    if method!="MLE" or declared is not True:
        raise ValueError("Known-item MLE assumptions must be explicitly declared; posterior intervals are excluded.")
    proof=json.loads((ROOT/"validation/global_output_batch2/RSM_EVIDENCE.json").read_text())
    point=json.loads(proof["files"]["point.json"])
    expected=np.asarray(point["delta"])[:,None]+np.asarray(point["tau"])[None,:]
    steps=np.asarray(f["steps"],float)
    if steps.shape!=(8,3) or not np.isfinite(steps).all() or not np.allclose(steps,expected,rtol=0,atol=1e-12) or abs(float(f["sd"])-point["sigma"])>1e-12:
        raise ValueError("Only the independently checked frozen RSM item/scale point is eligible.")
    t=table.copy()
    v=t["Yetenek (θ)"].to_numpy(float);se=t["SH (θ)"].to_numpy(float);score=t["KKT artık"].to_numpy(float)
    good=np.isfinite(v)&np.isfinite(se)&(se>0)&np.isfinite(score)&(abs(score)<=1e-5)
    # Original scorer already refuses extreme/all-missing/boundary/nonstationary rows.
    v=np.where(good,v,np.nan);se=np.where(good,se,np.nan)
    note="Asymptotic pointwise MLE Wald interval conditional on known frozen items; finite-test coverage unverified. Item-estimation uncertainty excluded."
    t["Estimate"]=v;t["Std. Error"]=se
    t["Lower 95%"]=v-1.96*se;t["Upper 95%"]=v+1.96*se;t["Method"]=note
    t.attrs["conditional_inference"]=note
    return t
