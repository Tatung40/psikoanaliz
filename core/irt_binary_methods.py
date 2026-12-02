"""Binary person-method adapter: native library calls, explicit refusal, no item fits.

EAP delegates to the existing certified path without changing its defaults.
Other methods condition on fitted items; uncertainty is never a coverage claim.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

METHODS=("EAP","MAP","MLE","WLE","EAPsum")
KKT_TOL=1e-5

def _inputs(outcome,responses,identifiers):
    if outcome.model not in ("1PL","2PL","3PL","4PL"):
        raise ValueError("Bu yol yalnız 1PL–4PL içindir.")
    if not bool(getattr(outcome.fit,"converged",False)):
        raise ValueError("Yakınsamayan madde kalibrasyonundan birey kestirimi üretilmez.")
    obj=outcome.fit.model
    if obj.n_factors!=1:
        raise ValueError("Yalnız tek boyutlu model destekleniyor.")
    for name,expected in (("latent_mean",[0.]),("latent_covariance",[[1.]])):
        value=getattr(outcome.fit,name,None)
        if value is not None and not np.array_equal(np.asarray(value,float),expected):
            raise ValueError("Yalnız N(0,1) ölçek doğrulandı.")
    x=np.asarray(responses,float)
    if x.ndim!=2 or x.shape[1]!=outcome.n_items or not len(x):
        raise ValueError("Yanıtların madde sayısı/sırası uyuşmuyor.")
    if np.isinf(x).any() or not np.isin(x[np.isfinite(x)],[0,1]).all():
        raise ValueError("Yanıtlar 0/1 veya eksik (NaN) olmalıdır.")
    ids=pd.Series(list(identifiers) if identifiers is not None else np.arange(1,len(x)+1))
    if len(ids)!=len(x) or ids.isna().any() or ids.duplicated().any():
        raise ValueError("Birey kimlikleri eksiksiz, benzersiz ve satır sırasıyla eşleşmelidir.")
    return x,ids

def _objective(model,x,theta,method):
    theta=np.asarray(theta,float)
    ll=np.asarray(model.log_likelihood(x,theta[:,None]),float)
    if method=="MAP":ll=ll-.5*theta**2
    if method=="WLE":
        info=np.zeros(len(theta))
        for item in range(x.shape[1]):
            info+=np.asarray(model.information(theta[:,None],item_idx=item),float).ravel()*np.isfinite(x[:,item])
        with np.errstate(divide="ignore"):ll=ll+.5*np.log(info)
    return ll

def modal_diagnostics(model,responses,theta,method):
    """Two-step numerical score audit of the actual model objective, no refit."""
    x=np.asarray(responses,float);t=np.asarray(theta,float).ravel()
    scores=[]
    for h in (1e-4,5e-5):
        scores.append((_objective(model,x,t+h,method)-_objective(model,x,t-h,method))/(2*h))
    g=scores[-1]
    projected=np.where(t<=-6+1e-4,np.maximum(g,0),np.where(t>=6-1e-4,np.minimum(g,0),g))
    return dict(score=g,projected_score=projected,derivative_step_difference=abs(scores[0]-scores[1]),
                objective=_objective(model,x,t,method))

def person_scores(outcome,responses,*,method="EAP",identifiers=None):
    """Reuse calibrated items; no fitting function or latent/item mutation."""
    if method not in METHODS:raise ValueError("Desteklenmeyen birey kestirim yöntemi.")
    if method=="EAP":
        from core.irt_binary_persons import binary_person_abilities
        return binary_person_abilities(outcome,responses,identifiers)
    import mirt
    x,ids=_inputs(outcome,responses,identifiers)
    if method=="EAPsum" and np.isnan(x).any():
        raise ValueError("EAPsum için eksiksiz yanıt gerekir; R referansının eksik-yanıt yolu karşılaştırılabilir değil.")
    observed=np.isfinite(x);counts=observed.sum(1)
    rows=np.flatnonzero(counts>0)
    theta=np.full(len(x),np.nan);uncertainty=np.full(len(x),np.nan);status=np.full(len(x),"Yanıt yok; puan bastırıldı",object)
    gradient=np.full(len(x),np.nan)
    if len(rows):
        kwargs=dict(method="ML" if method=="MLE" else method,person_ids=ids.iloc[rows].tolist())
        if method=="EAPsum":kwargs["n_quadpts"]=241
        else:kwargs["bounds"]=(-6.,6.)
        scored=mirt.fscores(outcome.fit,x[rows],**kwargs)
        t=np.asarray(scored.theta,float).ravel();se=np.asarray(scored.standard_error,float).ravel()
        if t.shape!=(len(rows),) or se.shape!=t.shape or list(scored.person_ids)!=ids.iloc[rows].tolist():
            raise ValueError("Birey kestirimi satır/kimlik sözleşmesi bozuldu.")
        good=np.isfinite(t)&np.isfinite(se)&(se>0)
        reasons=np.full(len(rows),"Sonlu kestirim/belirsizlik doğrulanamadı",object)
        if method=="EAPsum":
            finer=mirt.fscores(outcome.fit,x[rows],method=method,n_quadpts=481)
            delta=np.maximum(abs(t-np.asarray(finer.theta).ravel()),abs(se-np.asarray(finer.standard_error).ravel()))
            good&=delta<=1e-6;reasons[delta>1e-6]="EAPsum quadrature denetimi geçmedi"
        else:
            diagnostics=modal_diagnostics(outcome.fit.model,x[rows],t,"ML" if method=="MLE" else method)
            gradient[rows]=diagnostics["projected_score"]
            stationarity=np.isfinite(diagnostics["projected_score"])&(abs(diagnostics["projected_score"])<=KKT_TOL)&(diagnostics["derivative_step_difference"]<=1e-6)
            good&=stationarity
            reasons[~stationarity]="Durağanlık denetimi geçmedi; puan bastırıldı"
            boundary=abs(t)>=6-1e-4;good&=~boundary;reasons[boundary]="Yetenek arama sınırında; puan bastırıldı"
        if method=="MLE":
            raw=np.nansum(x[rows],axis=1);extreme=(raw==0)|(raw==counts[rows])
            good&=~extreme;reasons[extreme]="Uç yanıt örüntüsü: sonlu MLE yok"
        theta[rows[good]]=t[good];uncertainty[rows[good]]=se[good]
        status[rows]=np.where(good,"Hesaplandı; madde kestirimlerine koşullu",reasons)
    term={"MAP":"Ters log-posterior eğriliği; posterior SS veya örnekleme SH değil",
          "MLE":"Gözlenen maddelerin beklenen Fisher bilgisine koşullu SH",
          "WLE":"Gözlenen maddelerin beklenen Fisher bilgisine koşullu SH; ağırlıklı eğrilik değil",
          "EAPsum":"Toplam puana koşullu posterior SS; örnekleme SH değil"}[method]
    return pd.DataFrame({"Birey":ids,"Ham puan":np.where(counts>0,np.nansum(x,1),np.nan),
       "Gözlenen madde":counts,"Yetenek (θ)":theta,"SH (θ)":uncertainty,
       "Yöntem":method,"Model":outcome.model,"Belirsizlik türü":term,
       "Durum":status,"KKT artık":gradient})
