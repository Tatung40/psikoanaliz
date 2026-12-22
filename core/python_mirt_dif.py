"""Public Python mirt multigroup ML fits; no local psychometric estimator.

Explicit-anchor add design: H1 frees the selected families on every nonanchor;
H0 constrains one studied item. Retain both fits (unlike multigroup_dif's table).
No Wald or inferential release without multigroup regularity validation.
"""
import hashlib
import inspect
import platform
import numpy as np
import pandas as pd
from core.irt_b14 import prepare_polytomous
from core.irt_python_mirt_adapter import normalize_solver_settings
from reports.irt_b14_report import category_frequencies

MODELS=('Rasch','1PL','2PL','3PL','4PL','GRM','PCM','GPCM','NRM')
FAMILIES={'Uniform / konum':('intercepts',),'Nonuniform / eğim':('discrimination',),
          'Omnibus':('discrimination','intercepts')}
LIMITATION=('NOT CERTIFIED: bağımsız R çok gruplu DIF doğrulaması ve tasarıma özgü Tip-I/FDR '
            'kalibrasyonu yok. Çok gruplu Hessian/SE tanısı public API tarafından üretilmiyor; '
            'Optimizasyon sınırı tanısı yok; global optimum veya tam tanımlanabilirlik iddiası yok. '
            'p/q, karar ve Wald kapalıdır. LR, eğriler ve parametre farkları betimseldir. '
            'Çapaların değişmezliği varsayılır; otomatik çapa seçimi yapılmaz. '
            'NRM kategori kodları başarı sırası değildir. Eğim testi tek başına saf nonuniform '
            'DIF kanıtı değildir; uniform test eşit eğim varsayar. 3PL/4PL c/u gruplarda eşittir; '
            'önceki bootstrap çıkarım kapıları aynen korunur.')


def support_matrix():
    rows=[]
    for model in MODELS+('RSM',):
        fixed=model in ('Rasch','1PL','PCM')
        rows.append(dict(Model=model,Calibration=model!='RSM',LR=model!='RSM',Wald=False,
            Slope_test=not fixed and model!='RSM',Inferential_p=False,
            Note=('Public multigroup model factory RSM desteklemiyor' if model=='RSM' else
                  'Public multigroup 1PL a=1; ortak serbest a desteklenmiyor' if model in ('Rasch','1PL') else
                  'PCM a=1' if model=='PCM' else 'c/u DIF testi yok' if model in ('3PL','4PL') else
                  'NRM kategori0 A=D=0; nominal kontrastlar' if model=='NRM' else 'Konum/eğim aileleri')))
    return pd.DataFrame(rows)


def fingerprint(data,settings):
    frame=pd.DataFrame(data)
    payload=pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes()
    schema=(tuple(frame.columns),tuple(map(str,frame.dtypes)),frame.shape,settings,'mg-dif-v1')
    return hashlib.sha256(payload+repr(schema).encode()).hexdigest()


def prepare(data,items,group,reference,focal,model,labels=None):
    if model not in MODELS:raise ValueError('Desteklenmeyen çok gruplu model')
    if not data.columns.is_unique or any(not isinstance(c,str) for c in data.columns):
        raise ValueError('Sütun adları benzersiz metin olmalı')
    if len(items)<3 or len(set(items))!=len(items) or group in items:
        raise ValueError('En az üç benzersiz madde; grup maddelerden ayrı olmalı')
    if reference==focal or pd.isna(reference) or pd.isna(focal):raise ValueError('İki ayrı grup gerekli')
    if data[group].isna().any():raise ValueError('Eksik grup etiketi; otomatik satır silinmedi')
    selected=data.loc[data[group].isin([reference,focal])]
    g=np.where(selected[group].eq(reference),'reference','focal')
    if set(g)!=set(('reference','focal')):raise ValueError('İki seçili grup veride bulunmalı')
    if model in ('Rasch','1PL','2PL','3PL','4PL'):
        x=selected[items].apply(pd.to_numeric,errors='raise');lab=('0','1')
        if not np.isfinite(x.to_numpy(float)).all() or not x.isin([0,1]).all().all():
            raise ValueError('Eksiksiz 0/1 madde yanıtları gerekli')
        x=x.astype(int)
    else:x,lab=prepare_polytomous(selected[items],model,categories=labels if model=='NRM' else None)
    frames=[]
    for name in ('reference','focal'):
        sub=x.loc[g==name]
        if len(sub)<=len(items):raise ValueError('Her grubun N değeri madde sayısından büyük olmalı; bu yeterli örneklem güvencesi değildir')
        if any(set(sub[c])!=set(range(len(lab))) for c in items):
            raise ValueError('Her grupta her maddede tüm kategoriler gözlenmeli; kategori uydurulmaz')
        freq=category_frequencies(sub,lab);freq.insert(0,'Grup',name);frames.append(freq)
    return x,g,lab,pd.concat(frames,ignore_index=True),len(data)-len(selected)


def gate(constrained,free,model):
    """Never clip negative LR or infer validity from model name/convergence alone."""
    lr=2*(free.log_likelihood-constrained.log_likelihood)
    df=free.n_parameters-constrained.n_parameters
    reasons=[]
    if not (constrained.converged and free.converged):reasons.append('NOT CONVERGED')
    if not np.isfinite(lr) or lr<0 or df<=0:reasons.append('Geçersiz LR/df')
    for fit in (constrained,free):
        for blocks in fit.standard_errors.values():
            if any(not np.isfinite(v).all() or (np.asarray(v)<0).any() for v in blocks.values()):
                reasons.append('Geçersiz SE')
    if model in ('3PL','4PL'):reasons.append('3PL/4PL sınır/çıkarım kapısı')
    reasons.append('Hessian/SE düzenliliği bağımsız doğrulanmadı; p/q kapalı')
    return float(lr),int(df),'; '.join(dict.fromkeys(reasons))


def _fit_statistics(fit,name):
    return dict(Fit=name,LogLik=fit.log_likelihood,AIC=fit.aic,BIC=fit.bic,
                Parameters=fit.n_parameters,Converged=fit.converged,Iterations=fit.n_iterations)


def check_fit(fit,anchors):
    """Verify observable constraints; no claim that these replace a Hessian."""
    ref=fit.group_labels.index('reference')
    dist=fit.latent_distributions[ref]
    if not np.array_equal(dist.mean,np.zeros(1)) or not np.array_equal(dist.cov,np.ones((1,1))):
        raise ValueError('Referans N(0,1) tanımlaması bozuldu')
    reference=fit.model.get_group_model(ref)
    for gi in range(fit.n_groups):
        engine=fit.model.get_group_model(gi)
        if not all(np.isfinite(v).all() for v in engine.parameters.values()):raise ValueError('Sonlu olmayan parametre')
        if not np.isfinite(fit.latent_distributions[gi].cov).all() or fit.latent_distributions[gi].cov[0,0]<=0:
            raise ValueError('Geçersiz gizil varyans')
        for item in anchors:
            j=fit.model.item_names.index(item)
            a=reference.get_item_parameters(j);b=engine.get_item_parameters(j)
            if any(not np.array_equal(a[name],b[name]) for name in a):raise ValueError('Çapa eşitliği sağlanmadı')


def analyze(data,*,items,group,reference,focal,model,anchors,studied,parameters=('intercepts',),
            correction='fdr_bh',alpha=.05,labels=None,max_iter=500,tol=1e-4,n_quadpts=61):
    import mirt
    from mirt.multigroup.invariance import InvarianceSpec,invariance_lrt
    items=list(items);anchors=list(anchors);studied=list(studied);parameters=tuple(parameters)
    settings=normalize_solver_settings(max_iter=max_iter,tol=tol,n_quadpts=n_quadpts)
    if correction not in ('none','holm','bonferroni','fdr_bh') or not 0<alpha<1:
        raise ValueError('Geçersiz düzeltme/alpha')
    if not parameters or len(set(parameters))!=len(parameters) or not set(parameters)<=set(('intercepts','discrimination')):
        raise ValueError('Yalnız doğrulanmış konum/eğim aileleri')
    if model in ('Rasch','1PL','PCM') and 'discrimination' in parameters:
        raise ValueError('Sabit a=1 modelinde eğim DIF testi yok')
    if len(set(anchors))<2 or len(set(anchors))!=len(anchors) or not set(anchors)<=set(items):
        raise ValueError('En az iki benzersiz, önceden belirlenmiş çapa seçin (yeterlilik garantisi değildir)')
    if not studied or len(set(studied))!=len(studied) or not set(studied)<=set(items)-set(anchors):
        raise ValueError('İncelenen maddeler çapalardan ayrı, benzersiz ve seçili olmalı')
    x,g,lab,freq,excluded=prepare(data,items,group,reference,focal,model,labels)
    mapped='1PL' if model=='Rasch' else model
    def fit(freed):
        ix=[items.index(i) for i in freed] or None
        spec=InvarianceSpec('strict',free_discrimination=ix if 'discrimination' in parameters else None,
                           free_intercepts=ix if 'intercepts' in parameters else None)
        return mirt.fit_multigroup(x,g,model=mapped,invariance=spec,reference_group='reference',
                    n_categories=None if len(lab)==2 else len(lab),**settings)
    freed=[i for i in items if i not in anchors]
    free=fit(freed);check_fit(free,anchors)
    fits={'H1':free};rows=[];diagnostics=[_fit_statistics(free,'H1')]
    for item in studied:
        constrained=fit([i for i in freed if i!=item]);check_fit(constrained,anchors);fits['H0:'+item]=constrained
        lr,df,reason=gate(constrained,free,model)
        # Use the library LR API only when the actual signed statistic is valid.
        if np.isfinite(lr) and lr>=0 and df>0 and constrained.converged and free.converged:
            reference_lr=invariance_lrt(constrained,free)
            if reference_lr['chi2']!=lr or reference_lr['df']!=df:raise ValueError('Kütüphane LR tutarsızlığı')
        rows.append(dict(Item=item,LR=lr,df=df,p=np.nan,q=np.nan,Decision='ÇIKARIM KAPALI',
                         Delta_AIC=constrained.aic-free.aic,Delta_BIC=constrained.bic-free.bic,Reason=reason))
        diagnostics.append(_fit_statistics(constrained,'H0:'+item))
    tables={'DIF':pd.DataFrame(rows),'Fit':pd.DataFrame(diagnostics),'Categories':freq,
            'Latent':pd.DataFrame(free.latent_pars()),'Support':support_matrix()}
    counts=pd.Series(g).value_counts()
    metadata=dict(Model=model,Engine='Python mirt '+mirt.__version__,Python=platform.python_version(),
        Status='NOT CERTIFIED',Design='Explicit-anchor add; selected families free on all nonanchors',
        Reference=repr(reference),Focal=repr(focal),N_reference=int(counts['reference']),N_focal=int(counts['focal']),
        Excluded_other_groups=excluded,Items=items,Anchors=anchors,Studied=studied,Category_labels=lab,
        Parameters=parameters,Requested_correction=correction,Correction_applied=False,Alpha=alpha,Inference=False,**settings,
        Data_SHA256=fingerprint(data[items+[group]],()),
        fit_multigroup_signature=str(inspect.signature(mirt.fit_multigroup)),
        multigroup_dif_signature=str(inspect.signature(mirt.multigroup_dif)),Limitations=LIMITATION)
    tables['Summary']=pd.DataFrame([{'Setting':k,'Value':str(v)} for k,v in metadata.items()])
    coefs=[]
    for gi,name in enumerate(free.group_labels):
        for j,item in enumerate(items):
            for param,value in free.model.get_group_model(gi).get_item_parameters(j).items():
                for coordinate,val in np.ndenumerate(np.asarray(value,float)):
                    coefs.append(dict(Group=name,Item=item,Parameter=param,Coordinate=str(coordinate),Value=float(val)))
    coefficients=pd.DataFrame(coefs)
    tables['All_fit_parameters']=pd.concat([pd.DataFrame(f.coef(include_standard_errors=True)).assign(Fit=name) for name,f in fits.items()],ignore_index=True)
    tables['All_fit_latent']=pd.concat([pd.DataFrame(f.latent_pars()).assign(Fit=name) for name,f in fits.items()],ignore_index=True)
    tables['Parameters']=coefficients
    contrasts=coefficients.pivot(index=['Item','Parameter','Coordinate'],columns='Group',values='Value').reset_index()
    contrasts['Focal_minus_reference']=contrasts.focal-contrasts.reference
    tables['Contrasts']=contrasts
    tables.update(curve_tables(free,items,lab,model))
    return dict(metadata=metadata,tables=tables,fits=fits)


def curve_tables(fit,items,labels,model):
    theta=np.linspace(-4,4,81);curves=[];info=[]
    for gi,name in enumerate(fit.group_labels):
        engine=fit.model.get_group_model(gi)
        p=np.asarray(engine.probability(theta[:,None]),float)
        if p.ndim==2:p=np.stack([1-p,p],axis=-1)
        if p.shape!=(len(theta),len(items),len(labels)) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(-1),1,rtol=0,atol=1e-10):
            raise ValueError('Geçersiz kütüphane kategori olasılıkları')
        for j,item in enumerate(items):
            I=np.asarray(engine.information(theta[:,None],item_idx=j),float).reshape(-1)
            if I.shape!=theta.shape or not np.isfinite(I).all() or (I<0).any():raise ValueError('Geçersiz kütüphane bilgisi')
            info.extend(dict(Group=name,Item=item,Theta=t,Information=v) for t,v in zip(theta,I))
            for c,label in enumerate(labels):
                curves.extend(dict(Group=name,Item=item,Category=label,Theta=t,Probability=v) for t,v in zip(theta,p[:,j,c]))
    curves=pd.DataFrame(curves);information=pd.DataFrame(info)
    difference=curves.pivot(index=['Item','Category','Theta'],columns='Group',values='Probability').reset_index()
    difference['Focal_minus_reference']=difference.focal-difference.reference
    effect=difference.groupby('Item').Focal_minus_reference.agg(lambda v:float(np.abs(v).max())).rename('Max_abs_probability_difference_on_grid').reset_index()
    tables={'Curves':curves,'Difference':difference,'IIF':information,'TIF':information.groupby(['Group','Theta'],as_index=False).Information.sum(),'Effect':effect}
    if model in ('Rasch','1PL','2PL','3PL','4PL'):
        from core.dif_center import raju_area
        areas=[]
        for j,item in enumerate(items):
            row={'Item':item,'p':np.nan,'Status':'DESCRIPTIVE / NOT CERTIFIED','Converged':bool(fit.converged)}
            try:
                parameters=[]
                for name in ('reference','focal'):
                    pars=fit.model.get_group_model(list(fit.group_labels).index(name)).get_item_parameters(j)
                    required=['discrimination','difficulty']+(['guessing'] if model in ('3PL','4PL') else [])+(['upper'] if model=='4PL' else [])
                    if not set(required)<=set(pars):raise ValueError('Raju için gerekli katsayı API’si eksik')
                    parameters.append([float(np.asarray(pars.get(k,default)).item()) for k,default in
                        (('discrimination',1),('difficulty',0),('guessing',0),('upper',1))])
                row.update(raju_area(*parameters))
            except (ValueError,AttributeError,TypeError,KeyError) as exc:
                row.update(Signed_area=np.nan,Unsigned_area=np.nan,Reason=str(exc))
            if not fit.converged:row['Status']='NOT CONVERGED / DESCRIPTIVE / NOT CERTIFIED'
            areas.append(row)
        tables['Raju_area']=pd.DataFrame(areas)
    if model!='NRM':
        scores={str(label):c for c,label in enumerate(labels)}
        scored=curves.assign(Expected=curves.Probability*curves.Category.astype(str).map(scores))
        expected=scored.groupby(['Group','Theta'],as_index=False).Expected.sum()
        dtf=expected.pivot(index='Theta',columns='Group',values='Expected').reset_index()
        dtf['Focal_minus_reference']=dtf.focal-dtf.reference
        tables['DTF']=dtf
    return tables


# Joint G>=2 (intended G>=3) multigroup DIF. Same public library, anchors and gates as analyze().
JOINT_STATUS=('NUMERICAL ONLY / NOT CERTIFIED: joint p, Holm and decisions are WITHHELD until '
              'model x family x design certification exists; numerical equivalence alone is insufficient.')
JOINT_FAMILIES=('Omnibus','Uniform','Nonuniform')
# Independent R gate, exact mirt 1.48 (CI run 50332391353, PROTOCOL limits unchanged): v1 reported-value limits and
# v2 exact common-likelihood limits. Failing models keep fits and descriptive LR; p/Holm are withheld.
JOINT_R_EQUIVALENCE={'1PL':'PASS','Rasch':'PASS','2PL':'PASS','GRM':'PASS','GPCM':'PASS','PCM':'PASS',
                     'NRM':'FAIL: v3 common GH201 KKT exceeds 1e-5/person in rows 185 and 192 (max 1.297700334908737e-5); native KKT passes; inference withheld',
                     'RSM':'PASS',   # Dedicated block, exact R 1.48, corrected run 50544617971; inference withheld
                     '3PL':'PASS',
                     '4PL':'PASS'}


def joint_families(model):
    """Applicable joint DIF families; RSM uses the dedicated multigroup block (location DIF only)."""
    if model=='RSM':return ('Location',)
    if model in ('Rasch','1PL','PCM'):return ('Uniform',)
    if model=='NRM':return ('Omnibus',)
    return JOINT_FAMILIES


def joint_specs(family,freed,item):
    """(H1, H0) as (free_discrimination, free_intercepts) item-name lists.
    Omnibus: H0 equates all item families. Uniform: slopes equal everywhere, H0 equates intercepts.
    Nonuniform: intercepts free under H0 and H1, H0 equates the slope family only."""
    rest=[i for i in freed if i!=item]
    if family=='Omnibus':return (freed,freed),(rest,rest)
    if family=='Uniform':return ([],freed),([],rest)
    if family=='Nonuniform':return (freed,freed),(rest,freed)
    raise ValueError('Unknown joint DIF family')


def holm(p):
    """Holm step-down adjustment (identical to R stats::p.adjust(method='holm'))."""
    p=np.asarray(p,float);out=np.full(p.shape,np.nan);ok=np.isfinite(p)
    if ok.any():
        v=p[ok];o=np.argsort(v,kind='mergesort');m=len(v)
        adj=np.minimum(1,np.maximum.accumulate((m-np.arange(m))*v[o]))
        res=np.empty(m);res[o]=adj;out[ok]=res
    return out


def _joint_prepare(data,items,group,levels,model,labels):
    if model not in MODELS:raise ValueError('Unsupported joint multigroup model (RSM withheld)')
    if not data.columns.is_unique or any(not isinstance(c,str) for c in data.columns):raise ValueError('Column names must be unique strings')
    if len(items)<3 or len(set(items))!=len(items) or group in items:raise ValueError('At least three unique items; group separate from items')
    if len(levels)<2 or len(set(levels))!=len(levels) or any(pd.isna(v) for v in levels):raise ValueError('At least two distinct groups required')
    if data[group].isna().any():raise ValueError('Missing group labels; no automatic row deletion')
    names=['reference']+[str(v) for v in levels[1:]]
    if len(set(names))!=len(names):raise ValueError('Group labels collide after naming')
    selected=data.loc[data[group].isin(levels)]
    g=selected[group].map(dict(zip(levels,names))).to_numpy()
    if set(g)!=set(names):raise ValueError('Every selected group must be observed')
    if model in ('Rasch','1PL','2PL','3PL','4PL'):
        x=selected[items].apply(pd.to_numeric,errors='raise');lab=('0','1')
        if not np.isfinite(x.to_numpy(float)).all() or not x.isin([0,1]).all().all():raise ValueError('Complete 0/1 responses required')
        x=x.astype(int)
    else:x,lab=prepare_polytomous(selected[items],model,categories=labels if model=='NRM' else None)
    frames=[]
    for name in names:
        sub=x.loc[g==name]
        if len(sub)<=len(items):raise ValueError('Each group N must exceed the number of items (not a sample-size guarantee)')
        if any(set(sub[c])!=set(range(len(lab))) for c in items):raise ValueError('All categories must be observed for every item in every group')
        freq=category_frequencies(sub,lab);freq.insert(0,'Grup',name);frames.append(freq)
    return x,g,names,lab,pd.concat(frames,ignore_index=True),len(data)-len(selected)


def _check_equal(fit,items,disc_free,int_free):
    """Verify every item family that the spec shares is numerically identical in all groups."""
    ref=fit.model.get_group_model(fit.group_labels.index('reference'))
    for j,item in enumerate(items):
        a=ref.get_item_parameters(j)
        for gi in range(fit.n_groups):
            b=fit.model.get_group_model(gi).get_item_parameters(j)
            for name in a:
                slope=name in ('discrimination','slopes')
                free=(item in disc_free) if slope else (item in int_free) if name in ('difficulty','thresholds','steps','intercepts') else False
                if not free and not np.array_equal(a[name],b[name]):raise ValueError(f'Equality constraint violated: {item}/{name}')


def joint_design(items,anchors,studied,families,names):
    """Every fit to run: (scope groups, family, label, free_disc, free_int). Pairwise fits use two-group
    subsets with the pair's first group (reference order) as N(0,1) reference.
    Each pair defines its own fixed reference metric; changing it need not preserve a bounded/fixed-slope estimand."""
    freed=[i for i in items if i not in anchors];fits=[]
    scopes=[tuple(names)]+[(a,b) for k,a in enumerate(names) for b in names[k+1:]] if len(names)>2 else [tuple(names)]
    for scope in scopes:
        for family in families:
            for item in studied:
                (d1,i1),(d0,i0)=joint_specs(family,freed,item)
                fits.append(dict(scope=scope,family=family,item=item,H1=(d1,i1),H0=(d0,i0)))
    return fits


def _active_bounds(fit,tol=1e-6):
    """Item parameters within tol of the library's physical box (RECOVERY_PROTOCOL_V3: such contrasts keep p/Holm withheld)."""
    from mirt.estimation.base import _parameter_bounds
    hits=[]
    for gi in range(fit.n_groups):
        m=fit.model.get_group_model(gi)
        for j in range(m.n_items):
            for name,v in m.get_item_parameters(j).items():
                lo,hi=_parameter_bounds(m,name);v=np.atleast_1d(np.asarray(v,float))
                if np.any((np.abs(v-lo)<=tol)|(np.abs(hi-v)<=tol)):hits.append(f'{fit.model.item_names[j]}/{name}')
    from core.joint_dif_inference import native_latent_bounds
    return hits + native_latent_bounds(fit, tol)


def analyze_joint(data,*,items,group,levels,model,anchors,studied,families=None,labels=None,
                  max_iter=20000,tol=1e-9,n_quadpts=61,withhold_unverified=True):
    """Joint multigroup LR DIF: reference N(0,1), every other group mean/variance free, anchors equal in
    all groups. Omnibus G-group LR (df=(G-1)k) and all pairwise two-group LRs; Holm within each
    family over studied items (omnibus) and over items x pairs (pairwise). Decisions withheld."""
    import mirt
    import time
    analysis_start=time.perf_counter()
    from scipy.stats import chi2
    from mirt.multigroup.invariance import InvarianceSpec
    if model=='RSM':
        if families is not None and tuple(families)!=('Location',):raise ValueError("RSM joint DIF has only the 'Location' family")
        from core.python_mirt_dif_rsm import analyze_joint_rsm
        return analyze_joint_rsm(data,items=items,group=group,levels=levels,anchors=anchors,studied=studied,n_quadpts=n_quadpts,withhold_unverified=withhold_unverified)
    items=list(items);anchors=list(anchors);studied=list(studied);levels=list(levels)
    settings=normalize_solver_settings(max_iter=max_iter,tol=tol,n_quadpts=n_quadpts)
    allowed=joint_families(model)
    if not allowed:raise ValueError('RSM joint DIF withheld: public multigroup factory lacks RSM')
    families=tuple(allowed if families is None else families)
    if not families or len(set(families))!=len(families) or not set(families)<=set(allowed):raise ValueError(f'Families not applicable to {model}: {allowed}')
    if len(set(anchors))<2 or len(set(anchors))!=len(anchors) or not set(anchors)<=set(items):raise ValueError('At least two unique prespecified anchors')
    if not studied or len(set(studied))!=len(studied) or not set(studied)<=set(items)-set(anchors):raise ValueError('Studied items must be unique nonanchors')
    x,g,names,lab,freq,excluded=_joint_prepare(data,items,group,levels,model,labels)
    mapped='1PL' if model=='Rasch' else model;cache={}
    def run(scope,disc,inter):
        key=(scope,tuple(disc),tuple(inter))
        if key not in cache:
            mask=np.isin(g,scope);gg=g[mask]
            if scope[0]!='reference':gg=np.where(gg==scope[0],'reference',gg)
            ix=lambda L:[items.index(i) for i in L] or None
            spec=InvarianceSpec('strict',free_discrimination=ix(disc),free_intercepts=ix(inter))
            fit=mirt.fit_multigroup(x.loc[mask].to_numpy(),gg,model=mapped,invariance=spec,reference_group='reference',
                                    n_categories=None if len(lab)==2 else len(lab),item_names=items,**settings)
            check_fit(fit,anchors);_check_equal(fit,items,disc,inter);cache[key]=fit
        return cache[key]
    rows=[];fitrows=[]
    for d in joint_design(items,anchors,studied,families,names):
        free=run(d['scope'],*d['H1']);con=run(d['scope'],*d['H0'])
        lr,df,reason=gate(con,free,model)
        boundary=_active_bounds(con)+_active_bounds(free)
        if boundary:reason=reason+'; Active physical bound ('+', '.join(sorted(set(boundary)))+'): chi-square reference not established, p/Holm withheld'
        # No model x family x design has inferential certification. A numerical
        # override cannot release chi-square p, including apparently interior fits.
        p=np.nan
        reason+='; Inference WITHHELD: model x family x design not certified'
        rows.append(dict(Contrast='Omnibus' if len(d['scope'])==len(names) and len(names)>2 else 'Pairwise',
            Groups=' | '.join(d['scope']),Family=d['family'],Item=d['item'],LR=lr,df=df,p_uncertified=p,
            LogLik_H1=free.log_likelihood,LogLik_H0=con.log_likelihood,Params_H1=free.n_parameters,Params_H0=con.n_parameters,
            Converged=bool(free.converged and con.converged),Decision='WITHHELD',Reason=reason))
    table=pd.DataFrame(rows)
    table['Holm_uncertified']=np.nan
    from core.joint_dif_inference import planned_holm
    table['Planned_family_size']=0
    for (contrast,_),idx in table.groupby(['Contrast','Family']).groups.items():
        planned=len(studied)*(len(names)*(len(names)-1)//2 if contrast=='Pairwise' and len(names)>2 else 1)
        table.loc[idx,'Planned_family_size']=planned
        table.loc[idx,'Holm_uncertified']=planned_holm(table.loc[idx,'p_uncertified'],planned)
    table['R_equivalence']=JOINT_R_EQUIVALENCE.get(model,'NOT VALIDATED')
    table['R_evidence_scope']='Archived protocol fixtures only; current fit not independently R-validated'
    if withhold_unverified and table.R_equivalence.iloc[0]!='PASS':table[['p_uncertified','Holm_uncertified']]=np.nan
    for (scope,disc,inter),fit in cache.items():
        lat=[dict(Group=n,Mean=float(fit.latent_distributions[i].mean[0]),Variance=float(fit.latent_distributions[i].cov[0,0])) for i,n in enumerate(fit.group_labels)]
        fitrows.append(dict(Groups=' | '.join(scope),Free_slopes=','.join(disc),Free_intercepts=','.join(inter),LogLik=fit.log_likelihood,
            Parameters=fit.n_parameters,Converged=bool(fit.converged),Iterations=fit.n_iterations,Latent=lat))
    counts=pd.Series(g).value_counts()
    metadata=dict(Model=model,Engine='Python mirt '+mirt.__version__,Python=platform.python_version(),Status=JOINT_STATUS,
        Groups=names,Original_levels=[repr(v) for v in levels],N=dict(map(lambda kv:(kv[0],int(kv[1])),counts.items())),
        Excluded_other_groups=excluded,Items=items,Anchors=anchors,Studied=studied,Families=families,Category_labels=lab,
        Identification='Reference N(0,1); other group means/variances free; anchors fully equal; 3PL/4PL c/u equal in all groups',
        Holm='Prespecified family: studied items per omnibus family; items x pairs per pairwise family; unavailable members do not shrink planned m',Inference=False,**settings,
        R_evidence_scope='Archived protocol fixtures only; no general equivalence or current-fit stationarity/curvature guarantee',
        Unverified_numerical_p_withheld=True,
        Inferential_certification='NONE: model x family x design not certified; validation override cannot release p/Holm',
        Pairwise_metric='First group of each pair fixed at N(0,1); pair-specific estimand',
        Data_SHA256=fingerprint(data[items+[group]],()),
        Limitations='NOT CERTIFIED. 3PL/4PL/NRM numerical p/Holm withheld by default; NRM common GH201 KKT fails the fixed gate in archived rows 185/192. Any contrast with an active physical bound is withheld; a validation override never enables inference. '
        'No inference, size/power/anchor-robustness calibration, multigroup SE or global-optimum guarantee. '
        'Anchors assumed invariant. Python optimizer bounds apply. NRM codes have no success order.')
    result = dict(metadata=metadata,tables={'DIF':table,'Fits':pd.DataFrame(fitrows),'Categories':freq,
        'Support':pd.DataFrame([dict(Model=m,Families=', '.join(joint_families(m)) or 'WITHHELD') for m in MODELS+('RSM',)])},fits=cache)
    if model in ('3PL','4PL'):
        designs=joint_design(items,anchors,studied,families,names)
        from core.joint_dif_receipt import production_receipts
        selected_groups=data.loc[data[group].isin(levels),group].to_numpy()
        receipts=production_receipts(cache,designs,model=model,responses=x.to_numpy(int),
            original_groups=selected_groups,item_order=items,original_levels=levels,
            canonical_levels=names,category_labels=lab,anchors=anchors,settings=settings,
            total_wall_seconds=time.perf_counter()-analysis_start)
        from core.joint_dif_boundary import apply_boundary_inference
        # An explicit empty V2 roster keeps the new public p/Holm path disabled;
        # it must never fall through to the legacy #307 diagnostic adapter.
        result = apply_boundary_inference(result,cache,designs,receipt_pairs=[] if receipts is None else receipts)
    return result
